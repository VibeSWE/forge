use super::*;
use forge_interp::{Interpreter, Trap, Val};
use forge_ir::{MemFlags, Module, SwitchData, TrapCode, Type};

const DECLS: &str = "unwind
decl @side(i64) import
decl @drop(i64) import
decl @catch_fn(i64, i64) import
decl @cannot_unwind() import nounwind
decl @_Unwind_Resume(i64) import
";

fn module(body: &str) -> Module {
    let m = forge_ir::parse::parse_module(&format!("{DECLS}{body}")).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    m
}

fn func<'m>(m: &'m Module, name: &str) -> &'m Function {
    m.bodies[m.decls.func_by_name(name).unwrap().index()].as_ref().unwrap()
}

/// The block written `block{n}` (blocks are numbered as they are written).
fn block(f: &Function, n: usize) -> Block {
    f.layout[n]
}

/// The colors of the blocks as written.
fn colors_of(f: &Function, eh: &WinEh) -> Vec<Option<Color>> {
    f.layout.iter().map(|b| eh.color[b.index()].map(|c| written(f, c))).collect()
}

/// `color` with the catch pad's block number as written.
fn written(f: &Function, color: Color) -> Color {
    match color {
        Color::Catch(p) => Color::Catch(Block::new(f.layout.iter().position(|&b| b == p).unwrap())),
        c => c,
    }
}

/// States as `(to_state, cleanup pad)` and try blocks as
/// `(try_low, try_high, catch_high, pad)`, by block number as written.
type Tables = (Vec<(i32, Option<usize>)>, Vec<(i32, i32, i32, usize)>);

fn tables(f: &Function, eh: &WinEh) -> Tables {
    let n = |b: Block| f.layout.iter().position(|&x| x == b).unwrap();
    (
        eh.states.iter().map(|s| (s.to_state, s.cleanup.map(n))).collect(),
        eh.tries.iter().map(|t| (t.try_low, t.try_high, t.catch_high, n(t.pad))).collect(),
    )
}

#[test]
fn cleanups_that_resume_to_the_caller_are_top_level_states() {
    // Two `Drop` locals: the second cleanup drops both (shared code).
    let m = module(
        "func @two_drops(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block3
block1:
  call @drop(a)
  invoke block2, unwind block5
block2:
  call @drop(a)
  return
block3: cold
  e = landingpad
  call @drop(a)
  jump block4(e)
block4(e1: i64): cold
  call @drop(a)
  call @_Unwind_Resume(e1)
  trap 1
block5: cold
  e2 = landingpad
  jump block4(e2)
}",
    );
    let f = func(&m, "two_drops");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    let colors = colors_of(f, &eh);
    use Color::*;
    assert_eq!(colors, [Some(Parent), Some(Parent), Some(Parent), Some(Cleanup), Some(Cleanup), Some(Cleanup)]);
    assert_eq!(tables(f, &eh), (vec![(-1, Some(3)), (-1, Some(5))], vec![]));
    let pad = eh.pad(block(f, 5)).unwrap();
    assert_eq!((pad.invoker, pad.region, pad.dest, pad.state), (block(f, 1), Parent, Some(Dest::Caller), 1));
    assert_eq!(eh.base_state(Parent), -1);
    assert!(eh.dropped.is_empty());
}

#[test]
fn catch_unwind_with_a_terminate_pad_in_its_handler() {
    // As rustc's `catch_unwind` on MSVC: the handler takes the exception
    // and calls a nounwind function whose own unwind edge goes to a
    // terminate pad (`catch (...)` only). LLVM's tables for the same
    // shape: try map {0, 0, 3}, {2, 2, 3}; states all to -1 / 1.
    let m = module(
        "func @catch(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  ok = iconst.i8 1
  return ok
block2: cold
  e = landingpad
  call @catch_fn(a, e)
  invoke block3, catch block4
block3: cold
  caught = iconst.i8 0
  return caught
block4: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "catch");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!(eh.color[block(f, 2).index()], Some(Catch(block(f, 2))));
    assert_eq!(eh.color[block(f, 3).index()], Some(Catch(block(f, 2))));
    assert_eq!(eh.color[block(f, 4).index()], Some(Catch(block(f, 4))));
    assert_eq!(tables(f, &eh), (vec![(-1, None), (-1, None), (1, None), (1, None)], vec![(0, 0, 3, 2), (2, 2, 3, 4)]));
    let outer = eh.pad(block(f, 2)).unwrap();
    assert_eq!((outer.kind, outer.region, outer.dest, outer.state, outer.catch_low), (PadKind::Catch { rust: true }, Parent, None, 0, 1));
    let inner = eh.pad(block(f, 4)).unwrap();
    assert_eq!((inner.kind, inner.region, inner.dest, inner.state, inner.catch_low), (PadKind::Catch { rust: false }, Catch(block(f, 2)), None, 2, 3));
    assert_eq!(eh.base_state(Catch(block(f, 2))), 1);
}

#[test]
fn a_cleanup_inside_a_try_resumes_into_its_catch() {
    // `catch_unwind(|| { let _d = D; side() })` inlined: the cleanup of
    // the inner call resumes to a pad of the same handler. Its state lies
    // in the try range and unwinds to `tryLow`.
    let m = module(
        "func @f(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  one = iconst.i64 1
  b = iadd a, one
  call @side(b)
  invoke block2, unwind block5
block2:
  ok = iconst.i8 1
  return ok
block3: cold
  e = landingpad
  jump block4(e)
block4(x: i64): cold
  call @catch_fn(a, x)
  caught = iconst.i8 0
  return caught
block5: cold
  e2 = landingpad
  call @drop(a)
  call @_Unwind_Resume(e2)
  invoke block6, catch block7
block6: cold
  trap 1
block7: cold
  e3 = landingpad
  jump block4(e3)
}",
    );
    let mut f = func(&m, "f").clone();
    // The two catch pads share their handler's code.
    let c = colors(&f, &m.decls).unwrap();
    assert_eq!(c.of[block(&f, 4).index()].as_slice(), [Color::Catch(block(&f, 3)), Color::Catch(block(&f, 7))]);
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 7))[0];
    assert_ne!(copy, block(&f, 4));
    assert_eq!(eh.color[copy.index()], Some(Color::Catch(block(&f, 7))));
    // block3: try 0..0 (catch 1); block7: try 2..3 with the cleanup in
    // state 3 (catch 4).
    assert_eq!(
        tables(&f, &eh),
        (vec![(-1, None), (-1, None), (-1, None), (2, Some(5)), (-1, None)], vec![(0, 0, 1, 3), (2, 3, 4, 7)])
    );
    let cleanup = eh.pad(block(&f, 5)).unwrap();
    assert_eq!((cleanup.dest, cleanup.state), (Some(Dest::Pad(block(&f, 7))), 3));
    // 0: the inner call unwinds through the cleanup into the handler; 1:
    // the first call unwinds into it; 2: no unwinding.
    let caught = format!("{:?}", Ok::<_, Trap>(vec![Val::i8(0)]));
    let returned = format!("{:?}", Ok::<_, Trap>(vec![Val::i8(1)]));
    assert_eq!(same_behavior(&m, "f", &f, &[0, 1, 2]), [caught.clone(), caught, returned]);
}

#[test]
fn invokes_in_cleanup_code_are_plain_calls() {
    // A drop in a cleanup with its own cleanup (an inlined drop glue) and
    // a terminate pad: an exception leaving a cleanup funclet terminates,
    // so neither pad gets a state.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @drop(a)
  invoke block3, unwind block5
block3: cold
  call @drop(a)
  invoke block4, catch block6
block4: cold
  call @_Unwind_Resume(e)
  trap 1
block5: cold
  e2 = landingpad
  call @drop(a)
  call @_Unwind_Resume(e2)
  trap 1
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    assert_eq!(eh.dropped, [block(f, 2), block(f, 3)]);
    assert_eq!(eh.pads.len(), 1);
    assert_eq!(tables(f, &eh), (vec![(-1, Some(2))], vec![]));
    assert_eq!(eh.color[block(f, 5).index()], None);
    assert_eq!(eh.color[block(f, 6).index()], None);
}

#[test]
fn a_try_inside_a_catch_handler_returns_to_it() {
    // The handler of the outer try calls a function that may unwind under
    // an inner `catch_unwind`: the inner catch funclet continues in the
    // outer one, and the inner try's states lie in the outer catch range.
    let m = module(
        "func @f(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  ok = iconst.i8 1
  return ok
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @catch_fn(a, e)
  invoke block5, catch block6
block4: cold
  e2 = landingpad
  call @drop(a)
  jump block3
block5: cold
  caught = iconst.i8 0
  return caught
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    use Color::*;
    assert_eq!(eh.color[block(f, 3).index()], Some(Catch(block(f, 2))));
    assert_eq!(eh.color[block(f, 4).index()], Some(Catch(block(f, 4))));
    assert_eq!(
        tables(f, &eh),
        (vec![(-1, None), (-1, None), (1, None), (1, None), (1, None), (1, None)], vec![(0, 0, 5, 2), (2, 2, 3, 4), (4, 4, 5, 6)])
    );
    // `drop` in the inner handler may unwind: out of the outer handler.
    assert_eq!(eh.pad(block(f, 4)).unwrap().dest, Some(Dest::Caller));
    assert_eq!(eh.pad(block(f, 2)).unwrap().dest, Some(Dest::Caller));
}

#[test]
fn a_catch_inside_shared_handler_code_returns_to_its_own_copy() {
    // Two catch pads share the code they continue with (block6), and the
    // second handler's call has a catch of its own that continues there
    // too (as the inliner leaves an inlined `catch_unwind` whose cleanups
    // drop values that print). The inner handler returns to the second
    // handler's copy of block6, not to the first handler's.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  call @side(a)
  invoke block2, catch block4
block2:
  return a
block3: cold
  e = landingpad
  jump block6
block4: cold
  e2 = landingpad
  call @drop(a)
  invoke block6, catch block5
block5: cold
  e3 = landingpad
  jump block6
block6: cold
  call @drop(a)
  jump block2
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    use Color::*;
    let (outer, inner) = (block(&f, 4), block(&f, 5));
    let InstData::Invoke { normal, .. } = *f.inst(f.terminator(outer).unwrap()) else { panic!() };
    assert_ne!(normal.block, block(&f, 6));
    assert_eq!(f.successors(inner).as_slice(), [normal.block]);
    assert_eq!(eh.color[normal.block.index()], Some(Catch(outer)));
    assert_eq!(eh.color[block(&f, 6).index()], Some(Catch(block(&f, 3))));
    assert_eq!(eh.pad(inner).unwrap().region, Catch(outer));
    assert_eq!(tables(&f, &eh).1, [(0, 0, 1, 3), (2, 2, 5, 4), (4, 4, 5, 5)]);

    // The same with the inner call in code that two more handlers share:
    // its catch handler is copied with it and returns to each copy.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block4
block1:
  call @side(a)
  invoke block2, catch block5
block2:
  call @side(a)
  invoke block3, catch block6
block3:
  return a
block4: cold
  e = landingpad
  jump block8
block5: cold
  e2 = landingpad
  jump block7
block6: cold
  e3 = landingpad
  jump block7
block7: cold
  call @drop(a)
  invoke block8, catch block9
block8: cold
  call @drop(a)
  jump block3
block9: cold
  e4 = landingpad
  jump block8
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    for outer in [block(&f, 5), block(&f, 6)] {
        let invoker = f.successors(outer)[0];
        let InstData::Invoke { normal, unwind, .. } = *f.inst(f.terminator(invoker).unwrap()) else { panic!() };
        assert_eq!(f.successors(unwind.block).as_slice(), [normal.block]);
        assert_eq!(eh.color[normal.block.index()], Some(Catch(outer)));
        assert_eq!(eh.pad(unwind.block).unwrap().region, Catch(outer));
    }
    assert_eq!(eh.tries.len(), 5);
}

#[test]
fn a_lone_trap_is_copied_into_each_funclet() {
    // `panic` does not return: both its normal edge and the cleanup's next
    // call end in the same `trap`.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  trap 1
block2: cold
  e = landingpad
  call @side(a)
  invoke block1, unwind block3
block3: cold
  e2 = landingpad
  call @_Unwind_Resume(e)
  trap 1
}",
    );
    let mut f = func(&m, "f").clone();
    let c = colors(&f, &m.decls).unwrap();
    assert_eq!(c.of[block(&f, 1).index()].as_slice(), [Color::Parent, Color::Cleanup]);
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 2))[0];
    assert_ne!(copy, block(&f, 1));
    assert_eq!(eh.color[copy.index()], Some(Color::Cleanup));
    assert_eq!(eh.color[block(&f, 1).index()], Some(Color::Parent));
    assert_eq!(eh.dropped, [block(&f, 2)]);
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(2))], vec![]));
}

#[test]
fn a_shared_lone_trap_with_a_nested_catch_converges_in_any_block_order() {
    // An outer catch handler invokes a lone `trap` with a nested catch that
    // jumps to the same `trap`. When the inner catch pad is numbered before
    // the outer one, `c.of[trap]` starts with `Catch(inner)` and only
    // `Catch(outer)` is cloned: redirecting the inner pad's edge into the
    // outer handler's copy would leave the trap shared forever.
    let cases = [
        // Inner catch (`block4`, Block id 3) numbered before outer handler
        // (`block5`, Block id 6): `block4` appears in the IR before `block5`
        // is first referenced, so `Color::Catch(inner) < Color::Catch(outer)`.
        (
            "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block3: cold
  e0 = landingpad
  return
block4: cold
  e2 = landingpad
  jump block6
block1:
  call @side(a)
  invoke block2, catch block5
block2:
  return
block5: cold
  e1 = landingpad
  call @drop(a)
  invoke block6, catch block4
block6: cold
  trap 1
}",
            5,
            2,
            true,
        ),
        // Outer handler (`block4`) numbered before inner catch (`block5`).
        (
            "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  call @side(a)
  invoke block2, catch block4
block2:
  return
block3: cold
  e0 = landingpad
  return
block4: cold
  e1 = landingpad
  call @drop(a)
  invoke block6, catch block5
block5: cold
  e2 = landingpad
  jump block6
block6: cold
  trap 1
}",
            4,
            5,
            false,
        ),
    ];
    for (body, outer_idx, inner_idx, inner_first) in cases {
        let m = module(body);
        let mut f = func(&m, "f").clone();
        assert_eq!(f.layout.len(), 7);
        let (outer, inner) = (block(&f, outer_idx), block(&f, inner_idx));
        assert_eq!(inner < outer, inner_first);
        assert!(split_colors(&mut f, &m.decls).unwrap());
        assert!(f.layout.len() <= 8, "expected <= 8 blocks, got {}", f.layout.len());
        forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
        let eh = analyze(&f, &m.decls).unwrap().unwrap();
        let InstData::Invoke { normal, unwind, .. } = *f.inst(f.terminator(outer).unwrap()) else { panic!() };
        assert_eq!(unwind.block, inner);
        let inner_trap = f.successors(inner)[0];
        assert_ne!(normal.block, inner_trap);
        assert_eq!(eh.color[normal.block.index()], Some(Color::Catch(outer)));
        assert_eq!(eh.color[inner_trap.index()], Some(Color::Catch(inner)));
        assert_eq!(eh.pad(inner).unwrap().region, Color::Catch(outer));
        assert_eq!(eh.tries.len(), 3);
    }
}

#[test]
fn code_that_ends_in_a_trap_is_copied_into_each_funclet() {
    // A panic path (`side` does not return here) that the normal code and
    // the cleanup share, as for a `match` on the same value in both.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @drop(a)
  invoke block1, unwind block3
block1:
  brif a, block5, block2
block2:
  return
block3: cold
  e = landingpad
  brif a, block5, block4
block4: cold
  call @_Unwind_Resume(e)
  trap 1
block5: cold
  call @side(a)
  jump block6
block6: cold
  trap 1
}",
    );
    let mut f = func(&m, "f").clone();
    let c = colors(&f, &m.decls).unwrap();
    for n in [5, 6] {
        assert_eq!(c.of[block(&f, n).index()].as_slice(), [Color::Parent, Color::Cleanup], "block{n}");
    }
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 3))[0];
    assert_ne!(copy, block(&f, 5));
    assert_eq!(eh.color[copy.index()], Some(Color::Cleanup));
    assert_eq!(eh.color[f.successors(copy)[0].index()], Some(Color::Cleanup));
    assert_eq!(colors_of(&f, &eh)[..7], [Some(Color::Parent), Some(Color::Parent), Some(Color::Parent), Some(Color::Cleanup), Some(Color::Cleanup), Some(Color::Parent), Some(Color::Parent)]);
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(3))], vec![]));
    same_behavior(&m, "f", &f, &[0, 1, 2]);
    outline_alike(&m, "f", &[0, 1, 2]);

    // A catch handler that reaches it runs its own copy, whose call
    // unwinds to the caller.
    let m = module(
        "func @g(i64) export {
block0(a: i64):
  k = iconst.i64 98
  b = isub a, k
  call @drop(a)
  invoke block1, catch block3
block1:
  brif a, block4, block2
block2:
  return
block3: cold
  e = landingpad
  jump block4
block4: cold
  call @side(b)
  trap 1
}",
    );
    let mut f = func(&m, "g").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let pad = block(&f, 3);
    let copy = f.successors(pad)[0];
    assert_ne!(copy, block(&f, 4));
    assert_eq!(eh.color[copy.index()], Some(Color::Catch(pad)));
    assert_eq!(eh.pad(pad).unwrap().dest, Some(Dest::Caller));
    same_behavior(&m, "g", &f, &[0, 1, 99]);
    let (_, runs) = outline_alike(&m, "g", &[0, 1, 99]);
    assert_eq!(runs, ["0: drop 0 -> Ok([])", "1: drop 1, side -97 -> Err(User(1))", "99: drop 99, side 1 -> Err(Unwind(7))"]);
}

#[test]
fn code_that_can_return_is_not_copied() {
    // The shared block reaches a `return` after the trap path's branch: the
    // cleanup would continue in the function's normal code.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @drop(a)
  invoke block1, unwind block3
block1:
  jump block5
block2:
  return
block3: cold
  e = landingpad
  jump block5
block4: cold
  call @_Unwind_Resume(e)
  trap 1
block5: cold
  call @side(a)
  brif a, block6, block2
block6: cold
  trap 1
}",
    );
    let e = colors(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("cleanup code continues in the function's normal code"), "{e}");
}

#[test]
fn shapes_without_a_funclet_form_are_refused() {
    let cases = [
        // A cleanup that returns.
        ("block2: cold\n  e = landingpad\n  return", "cleanup code returns"),
        // A cleanup that continues in normal code.
        ("block2: cold\n  e = landingpad\n  jump block1", "continues in the function's normal code"),
        // A catch handler that resumes.
        ("block2: cold\n  e = landingpad\n  call @_Unwind_Resume(e)\n  trap 1", "a catch handler resumes"),
    ];
    for (k, (pad, message)) in cases.iter().enumerate() {
        let kind = if k == 2 { "catch" } else { "unwind" };
        let m = module(&format!(
            "func @f(i64) export {{
block0(a: i64):
  call @side(a)
  invoke block1, {kind} block2
block1:
  return
{pad}
}}"
        ));
        let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
        assert!(e.contains(message), "{e}");
    }
    // A cleanup that unwinds to two places.
    let m = module(
        "func @f(i64, i8) export {
block0(a: i64, c: i8):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  brif c, block3, block5
block3: cold
  call @_Unwind_Resume(e)
  invoke block4, unwind block6
block4: cold
  trap 1
block5: cold
  call @_Unwind_Resume(e)
  trap 1
block6: cold
  e2 = landingpad
  call @_Unwind_Resume(e2)
  trap 1
}",
    );
    let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("cleanup unwinds to several places"), "{e}");
    // `catch_unwind` in cleanup code.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @_Unwind_Resume(e)
  trap 1
block4: cold
  x = landingpad
  call @catch_fn(a, x)
  jump block3
}",
    );
    let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("a catch handler is reached from cleanup code"), "{e}");
    // A `catch (...)` in cleanup code that ignores the exception and
    // continues, there or by returning.
    for handler in ["jump block3", "return"] {
        let m = module(&format!(
            "func @f(i64) export {{
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @_Unwind_Resume(e)
  trap 1
block4: cold
  x = landingpad
  call @drop(a)
  {handler}
}}"
        ));
        let e = analyze(func(&m, "f"), &m.decls).unwrap_err();
        assert!(e.contains("a catch handler is reached from cleanup code"), "{handler}: {e}");
    }
}

/// `f` and the function `name` of `m` return and unwind alike for each
/// argument (`side` and `drop` unwind for 1, `catch_fn` records the call).
fn same_behavior(m: &Module, name: &str, f: &Function, args: &[i64]) -> Vec<String> {
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap() = f.clone();
    let run = |m: &Module| {
        let mut interp = Interpreter::new(m);
        for host in ["side", "drop"] {
            interp.register_host(host, |_, args| if args[0].bits == 1 { Err(Trap::Unwind(7)) } else { Ok(vec![]) });
        }
        interp.register_host("catch_fn", |_, args| if args[1].bits == 7 { Ok(vec![]) } else { Err(Trap::Unwind(9)) });
        args.iter().map(|&a| format!("{:?}", interp.call(name, &[Val::i64(a)]))).collect::<Vec<_>>()
    };
    let before = run(m);
    assert_eq!(run(&changed), before);
    before
}

// ---- outline ----

/// Runs the function `name` of `m` for each argument: `side` logs its
/// argument and unwinds (exception 7) for 1, `drop` for 99; `catch_fn`
/// logs and unwinds unless it gets exception 7. Returns each run's log
/// and result.
fn behavior(m: &Module, name: &str, args: &[i64]) -> Vec<String> {
    args.iter()
        .map(|&a| {
            let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let mut interp = Interpreter::new(m);
            for (host, throws) in [("side", 1), ("drop", 99)] {
                let log = log.clone();
                interp.register_host(host, move |_, args| {
                    log.borrow_mut().push(format!("{host} {}", args[0].bits as i64));
                    if args[0].bits == throws { Err(Trap::Unwind(7)) } else { Ok(vec![]) }
                });
            }
            let l = log.clone();
            interp.register_host("catch_fn", move |_, args| {
                l.borrow_mut().push(format!("catch_fn {} {}", args[0].bits, args[1].bits));
                if args[1].bits == 7 { Ok(vec![]) } else { Err(Trap::Unwind(9)) }
            });
            let r = interp.call(name, &[Val::i64(a)]);
            format!("{a}: {} -> {r:?}", log.borrow().join(", "))
        })
        .collect()
}

/// The outlined functions put back together as one function with landing
/// pads, which does what the CRT does with the tables: a call's pad runs
/// the cleanups of the states from the call's down to the first try block
/// containing it, then its catch funclet, which continues at its landing;
/// without a try block, the cleanups down to -1 and a resume.
fn reassemble(o: &Outlined, decls: &ModuleDecls) -> Function {
    let mut g = o.funclets[0].func.clone();
    g.emit_order.clear();
    let ptr = g.ptr_ty();
    let exc = g.create_stack_slot(8, 8);
    let cur = g.create_stack_slot(4, 4);
    let mut owner: FxHashMap<Block, usize> = FxHashMap::default();
    for (k, fl) in o.funclets.iter().enumerate().skip(1) {
        for &b in &fl.func.layout[1..] {
            g.layout.push(b);
            owner.insert(b, k);
        }
    }
    // Plain calls in funclets unwind from the funclet's base state (catch) or
    // terminate (cleanup).
    let mut extra: Vec<(Block, i32)> = Vec::new();
    let owned: Vec<(Block, usize)> = g.layout.iter().filter_map(|b| owner.get(b).map(|&k| (*b, k))).collect();
    for (b, k) in owned {
        let terminate = o.funclets[k].kind == FuncletKind::Cleanup;
        if !terminate && !matches!(o.funclets[k].kind, FuncletKind::Catch { .. }) {
            continue;
        }
        let base = o.funclets[k].base_state;
        let mut cur = b;
        loop {
            let insts = g.block_insts(cur).to_vec();
            let inv = g.invoking_call(cur);
            let pos = insts.iter().position(|&i| Some(i) != inv && may_unwind(&g, decls, i));
            let Some(p) = pos else { break };
            let nb = g.create_block();
            g.layout.push(nb);
            owner.insert(nb, k);
            let rest = insts[p + 1..].to_vec();
            g.blocks[cur.index()].insts.truncate(p + 1);
            for i in rest {
                g.append_inst(nb, i);
            }
            let pad = g.create_block();
            let lp = g.make_inst(InstData::LandingPad, &[ptr]);
            g.append_inst(pad, lp);
            let t = g.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
            g.append_inst(pad, t);
            let normal = g.block_call(nb, &[]);
            let unwind = g.block_call(pad, &[]);
            let iv = g.make_inst(InstData::Invoke { normal, unwind, catch: false }, &[]);
            g.append_inst(cur, iv);
            if terminate {
                g.layout.push(pad);
            } else {
                extra.push((pad, base));
            }
            cur = nb;
        }
    }
    let cleanup = o.funclets.iter().position(|fl| fl.kind == FuncletKind::Cleanup);
    let cleanup_pads: Vec<Block> = cleanup.map_or(Vec::new(), |k| {
        let h = &o.funclets[k].func;
        match *h.inst(h.terminator(h.layout[0]).unwrap()) {
            InstData::Jump { dest } => vec![dest.block],
            InstData::Switch { table, .. } => h.switches[table.index()].cases.iter().map(|c| c.1.block).collect(),
            _ => unreachable!(),
        }
    });
    let resume = decls.func_by_name(RESUME).unwrap();
    let add = |g: &mut Function, b: Block, d: InstData, tys: &[Type]| {
        let i = g.make_inst(d, tys);
        g.append_inst(b, i);
        g.inst_results(i).next()
    };
    let slot_addr = |g: &mut Function, b: Block, s| add(g, b, InstData::StackAddr { slot: s, offset: 0 }, &[ptr]).unwrap();
    let new = |g: &mut Function| {
        let b = g.create_block();
        g.layout.push(b);
        b
    };
    let after = new(&mut g);
    let mut after_cases: Vec<(u64, Block)> = Vec::new();
    let mut chains: FxHashMap<i32, Block> = FxHashMap::default();
    let pads: Vec<(Block, i32)> = o.funclets.iter().flat_map(|fl| fl.pad_states.iter().copied()).chain(extra).collect();
    for (pad, s) in pads {
        let entry = match chains.get(&s) {
            Some(&b) => b,
            None => {
                let t = o.tries.iter().find(|t| t.try_low <= s && s <= t.try_high);
                let stop = t.map_or(-1, |t| t.try_low);
                let mut sels = Vec::new();
                let mut k = s;
                while k != stop {
                    assert!(k > stop, "state {s} does not unwind to {stop}");
                    let st = o.states[k as usize];
                    sels.extend(st.cleanup);
                    k = st.to_state;
                }
                let last = new(&mut g);
                let e = slot_addr(&mut g, last, exc);
                let e = add(&mut g, last, InstData::Load { ty: ptr, flags: MemFlags::NOTRAP, addr: e, offset: 0 }, &[ptr]).unwrap();
                match t {
                    Some(t) => {
                        let FuncletKind::Catch { pad, .. } = o.funclets[t.funclet].kind else { unreachable!() };
                        if let Some(obj) = o.catch_obj.filter(|_| t.rust) {
                            let a = slot_addr(&mut g, last, obj);
                            add(&mut g, last, InstData::Store { flags: MemFlags::NOTRAP, value: e, addr: a, offset: 0 }, &[]);
                        }
                        let dest = g.block_call(pad, &[]);
                        add(&mut g, last, InstData::Jump { dest }, &[]);
                    }
                    None => {
                        let args = g.make_list(&[e]);
                        add(&mut g, last, InstData::Call { callee: resume, args }, &[]);
                        add(&mut g, last, InstData::Trap { code: TrapCode(1) }, &[]);
                    }
                }
                let mut next = last;
                for sel in sels.into_iter().rev() {
                    let b = new(&mut g);
                    let id = after_cases.len() as i64;
                    let v = add(&mut g, b, InstData::Iconst { ty: Type::I32, imm: id }, &[Type::I32]).unwrap();
                    let a = slot_addr(&mut g, b, cur);
                    add(&mut g, b, InstData::Store { flags: MemFlags::NOTRAP, value: v, addr: a, offset: 0 }, &[]);
                    let dest = g.block_call(cleanup_pads[sel as usize], &[]);
                    add(&mut g, b, InstData::Jump { dest }, &[]);
                    after_cases.push((id as u64, next));
                    next = b;
                }
                chains.insert(s, next);
                next
            }
        };
        // The call's pad saves the exception and starts the chain.
        let m = new(&mut g);
        let e = add(&mut g, m, InstData::LandingPad, &[ptr]).unwrap();
        let a = slot_addr(&mut g, m, exc);
        add(&mut g, m, InstData::Store { flags: MemFlags::NOTRAP, value: e, addr: a, offset: 0 }, &[]);
        let dest = g.block_call(entry, &[]);
        add(&mut g, m, InstData::Jump { dest }, &[]);
        for &b in &g.layout.clone() {
            if let Some(t) = g.terminator(b)
                && let InstData::Invoke { unwind, .. } = g.inst_mut(t)
                && unwind.block == pad
            {
                unwind.block = m;
            }
        }
    }
    // Funclet returns.
    for (&b, &k) in &owner {
        let t = g.terminator(b).unwrap();
        if let InstData::Return { .. } = *g.inst(t) {
            let to = match o.funclets[k].kind {
                FuncletKind::Catch { .. } => o.funclets[k].returns_to.unwrap().1,
                _ => after,
            };
            let dest = g.block_call(to, &[]);
            *g.inst_mut(t) = InstData::Jump { dest };
        }
    }
    let a = slot_addr(&mut g, after, cur);
    let v = add(&mut g, after, InstData::Load { ty: Type::I32, flags: MemFlags::NOTRAP, addr: a, offset: 0 }, &[Type::I32]).unwrap();
    let bad = new(&mut g);
    add(&mut g, bad, InstData::Trap { code: TrapCode(1) }, &[]);
    let cases = after_cases.iter().map(|&(id, b)| (id, g.block_call(b, &[]))).collect();
    let default = g.block_call(bad, &[]);
    let table = g.create_switch(SwitchData { cases, default });
    add(&mut g, after, InstData::Switch { arg: v, table }, &[]);
    g
}

/// Outlines the function `name` of `m`, checks that put back together
/// ([`reassemble`]) it behaves as before for each argument, and returns
/// the outlined form with the original behavior.
fn outline_alike(m: &Module, name: &str, args: &[i64]) -> (Outlined, Vec<String>) {
    let f = func(m, name);
    let o = outline(f, &m.decls).unwrap().unwrap();
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap() = reassemble(&o, &m.decls);
    let before = behavior(m, name, args);
    assert_eq!(behavior(&changed, name, args), before);
    // A landing that is not a call's pad expects nothing in registers.
    for fl in &o.funclets {
        let Some((to, l)) = fl.returns_to else { continue };
        let h = &o.funclets[to];
        if h.pad_states.iter().any(|p| p.0 == l) {
            continue;
        }
        let g = &h.func;
        let mut reach = rustc_hash::FxHashSet::default();
        let mut stack = vec![l];
        while let Some(b) = stack.pop() {
            if g.layout.contains(&b) && reach.insert(b) {
                stack.extend(normal_successors(g, b));
            }
        }
        for &b in &reach {
            for &i in g.block_insts(b) {
                g.for_each_arg(i, |v| {
                    let def = match g.value_def(v) {
                        forge_ir::ValueDef::Param(d, _) => d,
                        forge_ir::ValueDef::Result(d, _) => *g.layout.iter().find(|&&x| g.block_insts(x).contains(&d)).unwrap(),
                        forge_ir::ValueDef::Alias(_) => unreachable!(),
                    };
                    assert!(reach.contains(&def), "{v} is live into the landing {l}");
                });
            }
        }
    }
    (o, before)
}

#[test]
fn the_reassembled_function_follows_the_tables() {
    // Negative control: without its first cleanup action, the outlined
    // function does not drop on the first call's unwind edge.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @drop(a)
  call @_Unwind_Resume(e)
  trap 1
}",
    );
    let mut o = outline(func(&m, "f"), &m.decls).unwrap().unwrap();
    o.states[0].cleanup = None;
    let mut changed = m.clone();
    *changed.bodies[m.decls.func_by_name("f").unwrap().index()].as_mut().unwrap() = reassemble(&o, &m.decls);
    assert_eq!(behavior(&m, "f", &[1]), ["1: side 1, drop 1 -> Err(Unwind(7))"]);
    assert_eq!(behavior(&changed, "f", &[1]), ["1: side 1 -> Err(Unwind(7))"]);
}

#[test]
fn outlined_cleanups_read_parent_values_from_slots() {
    // Two calls with cleanups sharing code; the cleanups use values of the
    // parent, which go through slots.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  ten = iconst.i64 10
  b = iadd a, ten
  call @side(a)
  invoke block1, unwind block3
block1:
  two = iconst.i64 2
  a2 = isub a, two
  call @side(a2)
  invoke block2, unwind block5
block2:
  call @drop(b)
  return
block3: cold
  e = landingpad
  call @drop(b)
  jump block4(e)
block4(e1: i64): cold
  call @drop(ten)
  call @_Unwind_Resume(e1)
  trap 1
block5: cold
  e2 = landingpad
  call @drop(a2)
  jump block4(e2)
}",
    );
    let (o, runs) = outline_alike(&m, "f", &[0, 1, 3]);
    assert_eq!(runs[1], "1: side 1, drop 11, drop 10 -> Err(Unwind(7))");
    assert_eq!(runs[2], "3: side 3, side 1, drop 1, drop 10 -> Err(Unwind(7))");
    let kinds: Vec<FuncletKind> = o.funclets.iter().map(|fl| fl.kind).collect();
    assert_eq!(kinds, [FuncletKind::Parent, FuncletKind::Cleanup]);
    assert_eq!(o.states, [OutState { to_state: -1, cleanup: Some(0) }, OutState { to_state: -1, cleanup: Some(1) }]);
    assert!(o.tries.is_empty() && o.catch_obj.is_none());
    // The parent's calls keep an invoke, to a pad that only traps.
    let p = &o.funclets[0];
    assert_eq!(p.pad_states.iter().map(|x| x.1).collect::<Vec<_>>(), [0, 1]);
    for &(pad, _) in &p.pad_states {
        let insts = p.func.block_insts(pad);
        assert!(matches!(*p.func.inst(insts[1]), InstData::Trap { .. }));
    }
    // The cleanup function takes the selector and returns nothing.
    let c = &o.funclets[1].func;
    assert_eq!((c.sig.params.len(), c.sig.returns.len()), (1, 0));
    let text = forge_ir::print::function_to_string(c, Some(&m.decls));
    assert!(!text.contains("landingpad") && !text.contains("_Unwind_Resume"), "{text}");
    assert_eq!(text.matches("volatile").count(), 3, "{text}");
}

#[test]
fn an_outlined_catch_returns_to_its_landing() {
    let m = module(
        "func @catch(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  ok = iconst.i8 1
  return ok
block2: cold
  e = landingpad
  call @catch_fn(a, e)
  invoke block3, catch block4
block3: cold
  caught = iconst.i8 0
  return caught
block4: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let (o, runs) = outline_alike(&m, "catch", &[0, 1]);
    assert_eq!(runs, ["0: side 0 -> Ok([i8:1])", "1: side 1, catch_fn 1 7 -> Ok([i8:0])"]);
    let kinds: Vec<FuncletKind> = o.funclets.iter().map(|fl| fl.kind).collect();
    let (outer, inner) = (block(func(&m, "catch"), 2), block(func(&m, "catch"), 4));
    assert_eq!(
        kinds,
        [FuncletKind::Parent, FuncletKind::Catch { pad: outer, rust: true }, FuncletKind::Catch { pad: inner, rust: false }]
    );
    assert!(o.catch_obj.is_some());
    assert_eq!(o.tries.iter().map(|t| (t.try_low, t.try_high, t.catch_high, t.funclet, t.rust)).collect::<Vec<_>>(), [(0, 0, 3, 1, true), (2, 2, 3, 2, false)]);
    // The outer handler returns to the parent, the inner one to the outer
    // handler; its calls are in the catch state.
    let (landing, inner_landing) = (o.funclets[1].returns_to.unwrap(), o.funclets[2].returns_to.unwrap());
    assert_eq!((landing.0, inner_landing.0), (0, 1));
    assert_eq!(o.funclets[0].pad_states, [(landing.1, 0)]);
    assert_eq!(o.funclets[1].pad_states, [(inner_landing.1, 2)]);
    assert_eq!((o.funclets[1].base_state, o.funclets[2].base_state), (1, 3));
    // The landing loads what the handler returns.
    let p = &o.funclets[0].func;
    assert!(matches!(*p.inst(p.block_insts(landing.1)[0]), InstData::LandingPad));
    assert!(matches!(*p.inst(p.terminator(landing.1).unwrap()), InstData::Return { .. }));
}

#[test]
fn a_catch_reached_through_a_cleanup_has_a_shared_landing() {
    // The handler continues in two places: a parent block, with an
    // argument, and code of its own that returns. It is reached from two
    // calls, directly and through a cleanup, so what its landing's code
    // uses from before the calls comes from slots.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  k = iconst.i64 100
  s = iadd a, k
  call @side(a)
  invoke block1, catch block3
block1:
  two = iconst.i64 2
  a2 = isub a, two
  call @side(a2)
  invoke block2, unwind block6
block2:
  jump block5(s)
block3: cold
  e = landingpad
  jump block4(e)
block4(x: i64): cold
  call @catch_fn(a, x)
  one = iconst.i64 1
  c = icmp eq a, one
  brif c, block5(a), block8
block5(r: i64):
  t = iadd r, k
  return t
block6: cold
  e2 = landingpad
  call @drop(s)
  call @_Unwind_Resume(e2)
  invoke block7, catch block9
block7: cold
  trap 1
block8: cold
  m = imul s, s
  return m
block9: cold
  e3 = landingpad
  jump block4(e3)
}",
    );
    let (o, runs) = outline_alike(&m, "f", &[0, 1, 3]);
    assert_eq!(runs[0], "0: side 0, side -2 -> Ok([i64:200])");
    assert_eq!(runs[1], "1: side 1, catch_fn 1 7 -> Ok([i64:101])");
    assert_eq!(runs[2], "3: side 3, side 1, drop 103, catch_fn 3 7 -> Ok([i64:10609])");
    // The catch reached through the cleanup: its landing has no pad of its
    // own; both calls' pads jump to it.
    let shared = o.funclets.iter().find(|fl| matches!(fl.kind, FuncletKind::Catch { .. }) && fl.returns_to.is_some_and(|(_, l)| !o.funclets[0].pad_states.iter().any(|p| p.0 == l))).unwrap();
    let l = shared.returns_to.unwrap().1;
    let p = &o.funclets[0].func;
    assert!(!matches!(*p.inst(p.block_insts(l)[0]), InstData::LandingPad));
    assert!(o.funclets[0].pad_states.iter().filter(|&&(d, _)| p.successors(d).as_slice() == [l]).count() >= 1);
}

#[test]
fn a_catch_inside_a_handler_is_outlined_from_it() {
    let m = module(
        "func @f(i64) -> i8 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  ok = iconst.i8 1
  return ok
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @catch_fn(a, e)
  invoke block5, catch block6
block4: cold
  e2 = landingpad
  call @drop(a)
  jump block3
block5: cold
  caught = iconst.i8 0
  return caught
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    assert_eq!(runs[1], "1: side 1, side 1, drop 1, catch_fn 1 7 -> Ok([i8:0])");
    // The inner handler returns into the outer one.
    let inner = o.funclets.iter().position(|fl| fl.kind == FuncletKind::Catch { pad: block(func(&m, "f"), 4), rust: false }).unwrap();
    let outer = o.funclets.iter().position(|fl| fl.kind == FuncletKind::Catch { pad: block(func(&m, "f"), 2), rust: true }).unwrap();
    assert_eq!(o.funclets[inner].returns_to.unwrap().0, outer);
}

#[test]
fn a_catch_inside_a_handler_may_continue_where_the_handler_does() {
    // Nested `catch_unwind`s, inlined: the inner handler continues in the
    // parent code that the outer handler continues in. It returns to the
    // outer handler, which returns to the parent in turn.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @drop(a)
  invoke block1(a), catch block2
block1(r: i64):
  return r
block2: cold
  e = landingpad
  k = iconst.i64 98
  b = isub a, k
  call @side(b)
  invoke block1(b), catch block3
block3: cold
  e2 = landingpad
  ten = iconst.i64 10
  call @catch_fn(a, e2)
  invoke block1(ten), catch block4
block4: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let f = func(&m, "f");
    let eh = analyze(f, &m.decls).unwrap().unwrap();
    let (outer, inner) = (block(f, 2), block(f, 3));
    assert_eq!(colors_of(f, &eh), [Some(Color::Parent), Some(Color::Parent), Some(Color::Catch(Block::new(2))), Some(Color::Catch(Block::new(3))), Some(Color::Catch(Block::new(4)))]);
    assert_eq!(eh.pad(inner).unwrap().region, Color::Catch(outer));
    let (o, runs) = outline_alike(&m, "f", &[0, 98, 99]);
    assert_eq!(runs, ["0: drop 0 -> Ok([i64:0])", "98: drop 98 -> Ok([i64:98])", "99: drop 99, side 1, catch_fn 99 7 -> Ok([i64:10])"]);
    let at = |pad: Block| o.funclets.iter().position(|fl| matches!(fl.kind, FuncletKind::Catch { pad: p, .. } if p == pad)).unwrap();
    assert_eq!(o.funclets[at(inner)].returns_to.unwrap().0, at(outer));
    assert_eq!(o.funclets[at(outer)].returns_to.unwrap().0, 0);

    // Three levels: the innermost handler continues in the outermost one,
    // whose code it is not copied into.
    let m = module(
        "func @h(i64) -> i64 export {
block0(a: i64):
  call @drop(a)
  invoke block1(a), catch block2
block1(r: i64):
  return r
block2: cold
  e = landingpad
  k = iconst.i64 98
  b = isub a, k
  call @side(b)
  invoke block5(b), catch block3
block3: cold
  e2 = landingpad
  call @side(b)
  invoke block5(b), catch block4
block4: cold
  e3 = landingpad
  ten = iconst.i64 10
  call @catch_fn(a, e3)
  invoke block5(ten), catch block6
block5(x: i64): cold
  y = iadd x, x
  jump block1(y)
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let mut f = func(&m, "h").clone();
    assert!(!split_colors(&mut f, &m.decls).unwrap());
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    assert_eq!(colors_of(&f, &eh)[5], Some(Color::Catch(Block::new(2))));
    let (_, runs) = outline_alike(&m, "h", &[0, 99]);
    assert_eq!(runs, ["0: drop 0 -> Ok([i64:0])", "99: drop 99, side 1, side 1, catch_fn 99 7 -> Ok([i64:20])"]);
}

#[test]
fn outlined_cleanups_drop_their_invokes() {
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @drop(a)
  invoke block3, unwind block5
block3: cold
  call @drop(a)
  invoke block4, catch block6
block4: cold
  call @_Unwind_Resume(e)
  trap 1
block5: cold
  e2 = landingpad
  call @drop(a)
  call @_Unwind_Resume(e2)
  trap 1
block6: cold
  t = landingpad
  call @cannot_unwind()
  trap 1
}",
    );
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    assert_eq!(runs[1], "1: side 1, drop 1, drop 1 -> Err(Unwind(7))");
    let c = &o.funclets[1].func;
    let text = forge_ir::print::function_to_string(c, Some(&m.decls));
    assert!(!text.contains("invoke") && !text.contains("landingpad"), "{text}");
}

#[test]
fn a_cleanup_exception_used_otherwise_is_refused() {
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  return
block2: cold
  e = landingpad
  call @drop(e)
  call @_Unwind_Resume(e)
  trap 1
}",
    );
    let e = outline(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("the exception of a cleanup pad is used other than to resume"), "{e}");
}

#[test]
fn an_exception_passed_to_a_block_that_ignores_it_is_unused() {
    // Splitting unwind edges passes each pad's exception to the block the
    // pads share: the handler takes the exception only if that block reads it.
    let body = |read: &str| {
        format!(
            "func @f(i64) -> i64 export {{
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  return a
block2: cold
  e = landingpad
  jump block3(e)
block3(e1: i64): cold
  {read}
  return a
}}"
        )
    };
    for (read, rust) in [("call @drop(a)", false), ("call @catch_fn(a, e1)", true)] {
        let m = module(&body(read));
        let f = func(&m, "f");
        let eh = analyze(f, &m.decls).unwrap().unwrap();
        assert_eq!(eh.pad(block(f, 2)).unwrap().kind, PadKind::Catch { rust }, "{read}");
    }
}

#[test]
fn is_resume_ignores_libcall_func_ids() {
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  return
}",
    );
    let mut f = func(&m, "f").clone();
    let args = f.make_list(&[]);
    let libcall = crate::legalize::libcall_func_id(crate::LibCall::StackChkFail);
    let call = f.make_inst(InstData::Call { callee: libcall, args }, &[]);
    assert!(!is_resume(&f, &m.decls, call));
}

#[test]
fn a_catch_all_may_pass_its_exception_to_a_block_that_ignores_it() {
    // Split unwind edges: both pads pass their exception to the handler.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block3
block1:
  b = iadd a, a
  call @side(b)
  invoke block2, catch block4
block2:
  return a
block3: cold
  e = landingpad
  jump block5(e)
block4: cold
  e1 = landingpad
  jump block5(e1)
block5(e2: i64): cold
  call @drop(a)
  r = iconst.i64 -1
  return r
}",
    );
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    assert_eq!(runs, ["0: side 0, side 0 -> Ok([i64:0])", "1: side 1, drop 1 -> Ok([i64:-1])"]);
    assert!(o.tries.iter().all(|t| !t.rust) && o.catch_obj.is_none());
}

#[test]
fn copies_of_nested_funclets_keep_their_own_values() {
    // Three nested catch_unwinds whose handler code is shared by several pads
    // at each level: copies made for one color in a round must not be shared
    // by the copies made for another color in the same round.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block3, catch block4
block1(v1: i64): cold
  call @catch_fn(a, v1)
  call @side(a)
  invoke block11, catch block12
block2(v2: i64):
  return v2
block3:
  v4 = iconst.i64 512
  v5 = band a, v4
  brif v5, block5, block6
block4: cold
  v3 = landingpad
  jump block1(v3)
block5: cold
  call @cannot_unwind()
  trap 1
block6:
  call @drop(a)
  invoke block7, catch block8
block7:
  jump block2(a)
block8: cold
  v6 = landingpad
  jump block1(v6)
block9(v7: i64): cold
  v13 = bxor a, a
  call @side(v13)
  invoke block19, catch block20
block10(v8: i64): cold
  return v8
block11: cold
  v10 = iconst.i64 1024
  v11 = band a, v10
  brif v11, block13, block14
block12: cold
  v9 = landingpad
  jump block9(v9)
block13: cold
  call @cannot_unwind()
  trap 1
block14: cold
  call @drop(a)
  invoke block15, catch block16
block15: cold
  jump block10(a)
block16: cold
  v12 = landingpad
  jump block9(v12)
block17(v14: i64): cold
  call @catch_fn(a, v14)
  jump block2(v13)
block18(v15: i64): cold
  jump block10(a)
block19: cold
  call @side(v13)
  invoke block21, catch block22
block20: cold
  v16 = landingpad
  jump block17(v16)
block21: cold
  call @side(a)
  invoke block23, catch block24
block22: cold
  v17 = landingpad
  jump block17(v17)
block23: cold
  jump block18(a)
block24: cold
  v18 = landingpad
  jump block17(v18)
}
",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    same_behavior(&m, "f", &f, &[0, 1, 2, 3, 99]);
}

#[test]
fn parent_and_handler_cleanups_share_a_resume_in_either_order() {
    // #1705: the handler and the parent both run the guard, then resume
    // into the same terminate pad. A second exception in the guard aborts.
    let ir = "func @f(i64) export nounwind {
block0(a: i64):
  one = iconst.i64 1
  three = iconst.i64 3
  try = icmp ult a, three
  brif try, block1, block4
block1:
  call @side(a)
  invoke block3, catch block2
block2: cold
  e = landingpad
  call @side(one)
  invoke block3, unwind block5
block3:
  return
block4: cold
  call @side(one)
  invoke block8, unwind block6
block5: cold
  x = landingpad
  jump block7(x)
block6: cold
  y = landingpad
  jump block7(y)
block7(z: i64): cold
  call @drop(a)
  invoke block10, catch block11
block8: cold
  trap 1
block9: cold
  t = landingpad
  call @drop(one)
  trap 1
block10: cold
  call @_Unwind_Resume(z)
  invoke block8, catch block9
block11: cold
  u = landingpad
  trap 1
}";
    let mut m = module(ir);
    let id = m.decls.func_by_name("f").unwrap();
    let f = func(&m, "f");
    let (handler, inner, outer, terminate) = (block(f, 2), block(f, 5), block(f, 6), block(f, 9));
    for (inner_index, outer_index) in [(5, 6), (6, 5)] {
        if inner_index == 6 {
            m.bodies[id.index()].as_mut().unwrap().layout.swap(5, 6);
        }
        let mut f = func(&m, "f").clone();
        split_colors(&mut f, &m.decls).unwrap();
        let eh = analyze(&f, &m.decls).unwrap().unwrap();
        assert_eq!(eh.pad(terminate).unwrap().region, Color::Parent);
        assert_eq!(eh.pad(handler).unwrap().dest, Some(Dest::Pad(terminate)));
        assert_eq!(eh.pad(inner).unwrap().region, Color::Catch(handler));
        assert_eq!(eh.pad(outer).unwrap().region, Color::Parent);
        assert_eq!(eh.dropped, [block(&f, 7)]);
        assert_eq!(
            tables(&f, &eh),
            (
                vec![(-1, None), (0, None), (0, None), (2, Some(inner_index)), (0, Some(outer_index)), (-1, None)],
                vec![(1, 1, 3, 2), (0, 4, 5, 9)],
            )
        );
        let (_, runs) = outline_alike(&m, "f", &[1, 2, 3, 99]);
        assert_eq!(runs, [
            "1: side 1, side 1, drop 1, drop 1 -> Err(User(1))",
            "2: side 2 -> Ok([])",
            "3: side 1, drop 3, drop 1 -> Err(User(1))",
            "99: side 1, drop 99 -> Err(User(1))",
        ]);
    }

    // A plain call in the same handler can unwind to the caller. Its
    // catch state cannot also unwind to the shared pad.
    let m = module(&ir.replace("e = landingpad", "e = landingpad\n  call @drop(a)"));
    let err = outline(func(&m, "f"), &m.decls).unwrap_err();
    assert!(err.contains("catch handler unwinds to several places"), "{err}");
}

#[test]
fn sibling_handlers_resume_through_a_cleanup_in_their_enclosing_handler() {
    // The common region is itself a catch. Both inner handlers unwind
    // to the same cleanup, which in turn resumes into a returning catch.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  one = iconst.i64 1
  call @side(one)
  invoke block11, catch block1
block1: cold
  e = landingpad
  brif a, block2, block3
block2: cold
  call @side(one)
  invoke block11, catch block4
block3: cold
  call @side(one)
  invoke block11, catch block5
block4: cold
  s = landingpad
  call @side(one)
  invoke block11, unwind block6
block5: cold
  t = landingpad
  call @side(one)
  invoke block11, unwind block7
block6: cold
  x = landingpad
  jump block8(x)
block7: cold
  y = landingpad
  jump block8(y)
block8(z: i64): cold
  call @_Unwind_Resume(z)
  invoke block11, unwind block9
block9: cold
  u = landingpad
  call @drop(a)
  call @_Unwind_Resume(u)
  invoke block11, catch block10
block10: cold
  v = landingpad
  call @catch_fn(a, v)
  return
block11: cold
  trap 1
}",
    );
    let mut f = func(&m, "f").clone();
    split_colors(&mut f, &m.decls).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let outer = block(&f, 1);
    let target = block(&f, 10);
    assert_eq!(eh.pad(block(&f, 9)).unwrap().region, Color::Catch(outer));
    assert_eq!(eh.pad(target).unwrap().region, Color::Catch(outer));
    let (o, runs) = outline_alike(&m, "f", &[0, 1]);
    let handler = |p| o.funclets.iter().position(|fl| matches!(fl.kind, FuncletKind::Catch { pad, .. } if pad == p)).unwrap();
    assert_eq!(o.funclets[handler(target)].returns_to.unwrap().0, handler(outer));
    assert_eq!(runs, [
        "0: side 1, side 1, side 1, drop 0, catch_fn 0 7 -> Ok([])",
        "1: side 1, side 1, side 1, drop 1, catch_fn 1 7 -> Ok([])",
    ]);
}

#[test]
fn a_cleanup_in_a_handler_may_unwind_into_an_enclosing_try() {
    // A guard live across a nested catch_unwind, inside an outer one: the inner
    // handler's call unwinds through the guard's cleanup into the outer try,
    // whose landing is parent code.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block3, catch block4
block1(v1: i64): cold
  v16 = iadd a, a
  call @side(v16)
  jump block2(a)
block2(v2: i64):
  return a
block3:
  call @side(a)
  invoke block8, unwind block9
block4: cold
  v3 = landingpad
  jump block1(v3)
block5(v4: i64): cold
  v5 = iadd a, a
  call @drop(a)
  call @_Unwind_Resume(v4)
  invoke block6, catch block7
block6: cold
  trap 1
block7: cold
  v6 = landingpad
  jump block1(v6)
block8:
  call @side(a)
  invoke block12, catch block13
block9: cold
  v7 = landingpad
  jump block5(v7)
block10(v8: i64): cold
  call @catch_fn(a, v8)
  invoke block14, unwind block15
block11(v9: i64):
  call @drop(a)
  invoke block16, catch block17
block12:
  v11 = imul a, a
  v12 = iadd v11, v11
  jump block11(v11)
block13: cold
  v10 = landingpad
  jump block10(v10)
block14: cold
  v14 = iadd a, a
  jump block11(v14)
block15: cold
  v13 = landingpad
  jump block5(v13)
block16:
  jump block2(v9)
block17: cold
  v15 = landingpad
  jump block1(v15)
}
",
    );
    outline_alike(&m, "f", &[0, 1, 3, 99]);
}

#[test]
fn normal_code_that_cannot_return_is_copied_into_a_cleanup() {
    // tokio's `CurrentThread::shutdown` at -O2 (#1199): the normal code and
    // a cleanup (an inlined `Drop`) fail the same `RefCell::borrow_mut`,
    // and tail merging leaves one panic block for both. Its call may unwind,
    // so it is not a lone `trap`, but no `return` follows it: the cleanup
    // runs a copy of it, whose call is a plain call (an exception that
    // leaves cleanup code terminates); its pad stays with the normal code.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block4
block1:
  brif a, block2, block3
block2: cold
  call @drop(a)
  invoke block6, unwind block7
block3:
  return
block4: cold
  e = landingpad
  brif a, block2, block5(e)
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block6: cold
  trap 1
block7: cold
  e2 = landingpad
  jump block5(e2)
}",
    );
    let mut f = func(&m, "f").clone();
    let c = colors(&f, &m.decls).unwrap();
    for n in [2, 6] {
        assert_eq!(c.of[block(&f, n).index()].as_slice(), [Color::Parent, Color::Cleanup], "block{n}");
    }
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), 10);
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 4))[0];
    assert_ne!(copy, block(&f, 2));
    assert_eq!(eh.color[copy.index()], Some(Color::Cleanup));
    assert!(matches!(*f.inst(f.terminator(copy).unwrap()), InstData::Jump { .. }));
    assert_eq!(eh.color[f.successors(copy)[0].index()], Some(Color::Cleanup));
    use Color::*;
    assert_eq!(colors_of(&f, &eh)[..8], [Some(Parent), Some(Parent), Some(Parent), Some(Parent), Some(Cleanup), Some(Cleanup), Some(Parent), Some(Cleanup)]);
    assert_eq!(eh.pad(block(&f, 7)).unwrap().invoker, block(&f, 2));
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(4)), (-1, Some(7))], vec![]));
    assert!(eh.dropped.is_empty());
    same_behavior(&m, "f", &f, &[0, 1, 99]);
    let (o, runs) = outline_alike(&m, "f", &[0, 1, 99]);
    assert_eq!(runs, ["0: side 0 -> Ok([])", "1: side 1, drop 1 -> Err(User(1))", "99: side 99, drop 99 -> Err(Unwind(7))"]);
    let cleanup = &o.funclets.last().unwrap().func;
    assert_eq!(o.funclets.last().unwrap().kind, FuncletKind::Cleanup);
    let text = forge_ir::print::function_to_string(cleanup, Some(&m.decls));
    assert!(text.contains("call @drop") && !text.contains("invoke") && !text.contains("landingpad"), "{text}");
}

#[test]
fn a_loop_with_parameters_is_copied_into_a_cleanup_once() {
    // The shared code is a loop that takes a block parameter and ends in a
    // panic; the cleanup enters it with a value of its own. The loop is
    // copied once, its back edge to its copy.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block4
block1:
  brif a, block2(a), block3
block2(n: i64): cold
  call @drop(n)
  invoke block6, unwind block8
block3:
  return
block4: cold
  e = landingpad
  k = iconst.i64 3
  m = iadd a, k
  brif a, block2(m), block5(e)
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block6: cold
  one = iconst.i64 1
  n1 = isub n, one
  brif n1, block2(n1), block7
block7: cold
  trap 1
block8: cold
  e2 = landingpad
  jump block5(e2)
}",
    );
    let mut f = func(&m, "f").clone();
    let c = colors(&f, &m.decls).unwrap();
    for n in [2, 6, 7] {
        assert_eq!(c.of[block(&f, n).index()].as_slice(), [Color::Parent, Color::Cleanup], "block{n}");
    }
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), 12);
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let head = f.successors(block(&f, 4))[0];
    assert_ne!(head, block(&f, 2));
    let latch = f.successors(head)[0];
    assert_eq!(f.successors(latch)[0], head);
    for b in [head, latch] {
        assert_eq!(eh.color[b.index()], Some(Color::Cleanup));
    }
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(4)), (-1, Some(8))], vec![]));
    same_behavior(&m, "f", &f, &[0, 1, 5, 99]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 2, 99]);
    assert_eq!(
        runs,
        [
            "0: side 0 -> Ok([])",
            "1: side 1, drop 4, drop 3, drop 2, drop 1 -> Err(User(1))",
            "2: side 2, drop 2, drop 1 -> Err(User(1))",
            "99: side 99, drop 99 -> Err(Unwind(7))",
        ]
    );
}

#[test]
fn two_cleanups_share_one_copy_of_normal_code() {
    // Both calls' cleanups take the panic path of the normal code.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block5
block1:
  call @drop(a)
  invoke block2, unwind block6
block2:
  brif a, block3, block4
block3: cold
  k = iconst.i64 2
  b = iadd a, k
  call @side(b)
  invoke block8, unwind block9
block4:
  return
block5: cold
  e = landingpad
  brif a, block3, block7(e)
block6: cold
  e1 = landingpad
  brif a, block3, block7(e1)
block7(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block8: cold
  trap 1
block9: cold
  e2 = landingpad
  jump block7(e2)
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), 12);
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 5))[0];
    assert_eq!(f.successors(block(&f, 6))[0], copy);
    assert_ne!(copy, block(&f, 3));
    assert_eq!(eh.color[copy.index()], Some(Color::Cleanup));
    assert_eq!(eh.color[block(&f, 3).index()], Some(Color::Parent));
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(5)), (-1, Some(6)), (-1, Some(9))], vec![]));
    same_behavior(&m, "f", &f, &[0, 1, 2, -1, 99]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, -1, 99]);
    assert_eq!(
        runs,
        [
            "0: side 0, drop 0 -> Ok([])",
            "1: side 1, side 3 -> Err(User(1))",
            "-1: side -1, drop -1, side 1 -> Err(Unwind(7))",
            "99: side 99, drop 99, side 101 -> Err(User(1))",
        ]
    );
}

#[test]
fn a_catch_handler_in_normal_code_a_cleanup_reaches_is_refused() {
    // The copy would catch inside cleanup code, which MSVC cannot.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block3
block1:
  jump block2
block2:
  call @drop(a)
  invoke block4, catch block5
block3: cold
  e = landingpad
  jump block2
block4:
  trap 1
block5: cold
  t = landingpad
  call @catch_fn(a, t)
  trap 1
}",
    );
    let e = colors(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("a catch handler is reached from cleanup code"), "{e}");
}

#[test]
fn handler_code_that_cannot_return_is_copied_into_a_cleanup_inside_it() {
    // A cleanup inside a catch handler takes the handler's own panic path.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  return a
block2: cold
  e = landingpad
  k = iconst.i64 98
  d = iadd a, k
  call @drop(d)
  invoke block3, unwind block5
block3: cold
  brif a, block4, block7
block4: cold
  one = iconst.i64 1
  z = iadd a, one
  call @side(z)
  invoke block8, unwind block9
block5: cold
  e1 = landingpad
  brif a, block4, block6(e1)
block6(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block7: cold
  r = iconst.i64 -1
  return r
block8: cold
  trap 1
block9: cold
  e2 = landingpad
  jump block6(e2)
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let handler = Color::Catch(block(&f, 2));
    // block4 runs in the cleanup first (`Cleanup` orders before `Catch`):
    // the cleanup keeps it, and the handler continues in a copy.
    let in_cleanup = f.successors(block(&f, 5))[0];
    assert_eq!(in_cleanup, block(&f, 4));
    assert_eq!(eh.color[in_cleanup.index()], Some(Color::Cleanup));
    let in_handler = f.successors(block(&f, 3))[0];
    assert_ne!(in_handler, in_cleanup);
    assert_eq!(eh.color[in_handler.index()], Some(handler));
    same_behavior(&m, "f", &f, &[0, 1, 2]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 2]);
    assert_eq!(runs, ["0: side 0 -> Ok([i64:0])", "1: side 1, drop 99, side 2 -> Err(User(1))", "2: side 2 -> Ok([i64:2])"]);
}

#[test]
fn handler_code_that_can_return_is_not_copied_into_a_cleanup() {
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  return a
block2: cold
  e = landingpad
  call @drop(a)
  invoke block3, unwind block4
block3: cold
  call @side(a)
  r = iconst.i64 -1
  return r
block4: cold
  e1 = landingpad
  brif a, block3, block5(e1)
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
}",
    );
    let e = colors(func(&m, "f"), &m.decls).unwrap_err();
    assert!(e.contains("cleanup code continues in the code of catch handler"), "{e}");
}

#[test]
fn a_pad_left_with_the_original_reads_its_values() {
    // The call of the code copied into the cleanup is a plain call in the
    // copy, so its pad stays with the normal code. The pad reads a value of
    // the block copied (`unwrap_failed(&e)` whose pad drops `e`): it keeps
    // reading the original's, which dominates it.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block4
block1:
  brif a, block2, block3
block2: cold
  k = iconst.i64 5
  v = iadd a, k
  call @drop(v)
  invoke block6, unwind block7
block3:
  return
block4: cold
  e = landingpad
  brif a, block2, block5(e)
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block6: cold
  trap 1
block7: cold
  e2 = landingpad
  call @side(v)
  jump block5(e2)
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), 10);
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    assert_ne!(f.successors(block(&f, 4))[0], block(&f, 2));
    assert_eq!(eh.pad(block(&f, 7)).unwrap().invoker, block(&f, 2));
    assert_eq!(tables(&f, &eh), (vec![(-1, Some(4)), (-1, Some(7))], vec![]));
    same_behavior(&m, "f", &f, &[0, 1, -4, 94]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 94]);
    assert_eq!(runs, ["0: side 0 -> Ok([])", "1: side 1, drop 6 -> Err(User(1))", "94: side 94, drop 99, side 99 -> Err(Unwind(7))"]);
}

#[test]
fn a_pad_left_with_the_original_continues_in_a_copy_of_its_own() {
    // The pad continues in the successor of the block copied, which reads a
    // value of that block. The cleanup's copy of the successor reads the
    // copy's value, which does not dominate the pad: the pad keeps the
    // original successor, and the next round copies it for the pad, reading
    // the original's value.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block4
block1:
  brif a, block2, block3
block2: cold
  k = iconst.i64 5
  v = iadd a, k
  call @drop(v)
  invoke block6, unwind block7
block3:
  return
block4: cold
  e = landingpad
  brif a, block2, block5(e)
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block6: cold
  call @cannot_unwind()
  call @side(v)
  trap 1
block7: cold
  e2 = landingpad
  jump block6
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), 11);
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let copy = f.successors(block(&f, 4))[0];
    let after_pad = f.successors(block(&f, 7))[0];
    assert_ne!(after_pad, block(&f, 6));
    assert_ne!(after_pad, f.successors(copy)[0]);
    assert_eq!(eh.color[after_pad.index()], Some(Color::Cleanup));
    same_behavior(&m, "f", &f, &[0, 1, -4, 94]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 94]);
    assert_eq!(runs, ["0: side 0 -> Ok([])", "1: side 1, drop 6, side 6 -> Err(User(1))", "94: side 94, drop 99, side 99 -> Err(User(1))"]);
}

#[test]
fn a_pad_left_with_the_original_may_continue_in_the_copy() {
    // The pad of the block copied retries it: no other block copied
    // dominates the block, so the pad continues in the cleanup's copy,
    // with values of the original.
    let m = module(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block4
block1:
  brif a, block2(a), block3
block2(n: i64): cold
  k = iconst.i64 5
  v = iadd n, k
  call @drop(v)
  invoke block6, unwind block7
block3:
  return
block4: cold
  e = landingpad
  brif a, block2(a), block5(e)
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block6: cold
  trap 1
block7: cold
  e2 = landingpad
  call @side(v)
  one = iconst.i64 1
  n2 = iadd n, one
  jump block2(n2)
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), 10);
    let copy = f.successors(block(&f, 4))[0];
    assert_ne!(copy, block(&f, 2));
    assert_eq!(f.successors(block(&f, 7))[0], copy);
    same_behavior(&m, "f", &f, &[0, 1, -4, 2]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 94]);
    assert_eq!(runs, ["0: side 0 -> Ok([])", "1: side 1, drop 6 -> Err(User(1))", "94: side 94, drop 99, side 99, drop 100 -> Err(User(1))"]);
}

#[test]
fn catch_code_shared_with_a_cleanup_gets_its_copy_first() {
    // The catch handler's code (block3) also runs in a cleanup, and both
    // continue in normal code (block4) whose call unwinds to a cleanup.
    // The handler gets its own copy of block3 before the cleanup's copy of
    // block4 is made: that copy's call is a plain call, and a handler
    // continuing there would skip the cleanup of block7.
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @side(a)
  invoke block1, catch block2
block1:
  brif a, block4, block5
block2: cold
  e = landingpad
  jump block3
block3: cold
  call @cannot_unwind()
  jump block4
block4: cold
  k = iconst.i64 99
  call @drop(k)
  invoke block6, unwind block7
block5:
  k2 = iconst.i64 2
  call @side(k2)
  invoke block8, unwind block9
block6: cold
  trap 1
block7: cold
  e7 = landingpad
  k7 = iconst.i64 77
  call @side(k7)
  jump block10(e7)
block8:
  return a
block9: cold
  e9 = landingpad
  brif a, block3, block10(e9)
block10(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
}",
    );
    let c = colors(func(&m, "f"), &m.decls).unwrap();
    use Color::*;
    assert_eq!(c.of[block(func(&m, "f"), 3).index()].as_slice(), [Cleanup, Catch(block(func(&m, "f"), 2))]);
    assert_eq!(c.of[block(func(&m, "f"), 4).index()].as_slice(), [Parent, Cleanup]);
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let handler = f.successors(block(&f, 2))[0];
    assert_ne!(handler, block(&f, 3));
    assert_eq!(eh.color[handler.index()], Some(Catch(block(&f, 2))));
    assert_eq!(f.successors(handler)[0], block(&f, 4));
    assert_ne!(f.successors(block(&f, 3))[0], block(&f, 4));
    same_behavior(&m, "f", &f, &[0, 1, 5]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 5]);
    assert_eq!(
        runs,
        ["0: side 0, side 2 -> Ok([i64:0])", "1: side 1, drop 99, side 77 -> Err(Unwind(7))", "5: side 5, drop 99, side 77 -> Err(Unwind(7))"]
    );
}

#[test]
fn catch_code_inside_a_handler_shared_with_a_cleanup_gets_its_copy_first() {
    // As above, for a catch handler (block4) inside another (block2): its
    // code (block11) also runs in a cleanup inside the outer handler
    // (block6), and both continue in the function's normal code (block5).
    let m = module(
        "func @f(i64) -> i64 export {
block0(a: i64):
  call @catch_fn(a, a)
  invoke block1, catch block2
block1:
  brif a, block5, block8
block2: cold
  e = landingpad
  call @side(a)
  invoke block3, catch block4
block3: cold
  call @drop(a)
  invoke block12, unwind block6
block4: cold
  e2 = landingpad
  jump block11
block5: cold
  k = iconst.i64 98
  b = iadd a, k
  call @drop(b)
  invoke block9, unwind block10
block6: cold
  e3 = landingpad
  brif a, block11, block7(e3)
block7(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
block8:
  return a
block9: cold
  trap 1
block10: cold
  e4 = landingpad
  k3 = iconst.i64 77
  call @side(k3)
  jump block7(e4)
block11: cold
  call @cannot_unwind()
  jump block5
block12: cold
  jump block8
}",
    );
    let mut f = func(&m, "f").clone();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    let eh = analyze(&f, &m.decls).unwrap().unwrap();
    let inner = f.successors(block(&f, 4))[0];
    assert_ne!(inner, block(&f, 11));
    assert_eq!(eh.color[inner.index()], Some(Color::Catch(block(&f, 4))));
    assert_eq!(f.successors(inner)[0], block(&f, 5));
    same_behavior(&m, "f", &f, &[0, 1, 2, 7, 99]);
    let (_, runs) = outline_alike(&m, "f", &[0, 1, 2, 7, 99]);
    assert_eq!(
        runs,
        [
            "0: catch_fn 0 0, side 0, drop 0 -> Ok([i64:0])",
            "1: catch_fn 1 1, side 1, drop 99, side 77 -> Err(Unwind(7))",
            "2: catch_fn 2 2, side 2, drop 2 -> Ok([i64:2])",
            "7: catch_fn 7 7, drop 105 -> Err(User(1))",
            "99: catch_fn 99 99, side 99, drop 99, drop 197 -> Err(User(1))",
        ]
    );
}

#[test]
fn nested_diamonds_are_copied_into_a_cleanup_once() {
    // Normal code that a cleanup reaches: a chain of diamonds whose left
    // arms invoke a call. Each block is copied once, not once per path,
    // and the pads of the calls stay with the originals.
    let depth = 12;
    let mut ir = String::from(
        "func @f(i64) export {
block0(a: i64):
  call @side(a)
  invoke block1, unwind block2
block1:
  brif a, block4, block3
block2: cold
  e = landingpad
  brif a, block4, block5(e)
block3:
  return
block5(x: i64): cold
  call @_Unwind_Resume(x)
  trap 1
",
    );
    // Diamond `d` (from `block4`): head, left (with its pad), right, and
    // the head of the next.
    let mut head = 4;
    for d in 0..depth {
        let (l, r, j, pad) = (6 + 3 * d, 7 + 3 * d, 8 + 3 * d, 1000 + d);
        ir += &format!(
            "block{head}: cold
  brif a, block{l}, block{r}
block{l}: cold
  call @drop(a)
  invoke block{j}, unwind block{pad}
block{pad}: cold
  e{pad} = landingpad
  jump block5(e{pad})
block{r}: cold
  jump block{j}
"
        );
        head = j;
    }
    ir += &format!("block{head}: cold\n  trap 1\n}}");
    let m = module(&ir);
    let mut f = func(&m, "f").clone();
    let before = f.layout.len();
    assert!(split_colors(&mut f, &m.decls).unwrap());
    forge_ir::verify::verify_function(&f, Some(&m.decls)).unwrap();
    assert_eq!(f.layout.len(), before + 3 * depth + 1);
    same_behavior(&m, "f", &f, &[0, 1, 2]);
}
