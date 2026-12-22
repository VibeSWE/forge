//! Exit values of a one-block (bottom-tested) loop as params of its exit.
//!
//! `Vec::extend` and `collect` over a `TrustedLen` iterator run a self loop
//! `H` whose exit `E` stores the new length. `E` has `H` as its only
//! predecessor, so `cfg_simplify` drops `E`'s block params and `E` reads
//! the loop's values directly:
//!
//! ```text
//! H(i, l): ..                                  H(i, l): ..
//!          l' = l + 1                                   l' = l + 1
//!          brif c, H(i', l'), E          =>             brif c, H(i', l'), E(l')
//! E:       store l', len                       E(w):    store w, len
//! ```
//!
//! A pass that adds a second way into `E` (the vectorizer's exit after the
//! vector loop, the copy idiom's `memcpy` block) needs those values as
//! params of `E`, which each way in then passes. [`promote`] makes them
//! params: `E` is entered only from `H`, so every block that `H` dominates,
//! but `H` itself, is dominated by `E` (unreachable blocks are dominated by
//! everything), and a read of `v` outside `H` reads the value of the
//! iteration that left, which is what `E`'s new param holds.
//! Lean: `wave29_collect_lcssa.lean` (`Wave29Lcssa.promote_refines`).

use forge_ir::analysis::Cfg;
use forge_ir::*;
use smallvec::SmallVec;

use crate::util::{append_edge_args, clone_lists, edge, num_edges, resolve_args};

/// The exit edge of the self loop `h` when it is the loop's only way out
/// and the exit's only way in: `h` ends in a `brif` with one edge back to
/// `h` and the other to a block `E != h` whose only predecessor is `h`.
/// Returns `(terminator, edge index, E)`.
/// Lean: the premise `wfr` of `Wave29Lcssa.promote_refines` (without it:
/// `promote_needs_single_pred`, `promote_needs_two_way_exit`).
pub(crate) fn single_exit(f: &Function, cfg: &Cfg, h: Block) -> Option<(Inst, usize, Block)> {
    let t = f.terminator(h)?;
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t) else { return None };
    let (e, exit) = match (then_dest.block == h, else_dest.block == h) {
        (true, false) => (1, else_dest.block),
        (false, true) => (0, then_dest.block),
        _ => return None,
    };
    (num_edges(f, t) == 2 && cfg.preds(exit) == [h]).then_some((t, e, exit))
}

/// The values defined in `h` (its params and results) that instructions
/// outside `h` read, in layout order, each once. `h`'s own terminator (its
/// exit edge's args) is inside.
pub(crate) fn outside_uses(f: &Function, h: Block) -> SmallVec<[Value; 4]> {
    let defined = |v: Value| match f.value_def(v) {
        ValueDef::Param(b, _) => b == h,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i),
        ValueDef::Alias(_) => false,
    };
    let mut out: SmallVec<[Value; 4]> = SmallVec::new();
    for &b in &f.layout {
        if b == h {
            continue;
        }
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if !out.contains(&v) && defined(v) {
                    out.push(v);
                }
            });
        }
    }
    out
}

/// Makes each of `vals` (defined in `h`, see [`outside_uses`]) a param of
/// `h`'s exit, passes it on the exit edge, and has every instruction
/// outside `h` read the param instead. `(t, e, exit)` is [`single_exit`]'s.
pub(crate) fn promote(f: &mut Function, h: Block, (t, e, exit): (Inst, usize, Block), vals: &[Value]) {
    debug_assert_eq!(edge(f, t, e).block, exit);
    if vals.is_empty() {
        return;
    }
    let params: SmallVec<[Value; 4]> = vals.iter().map(|&v| f.append_block_param(exit, f.value_type(v))).collect();
    append_edge_args(f, t, e, vals);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if b == h {
            continue;
        }
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let mut hit = false;
            f.for_each_arg(i, |a| hit |= vals.contains(&f.resolve(a)));
            if hit {
                clone_lists(f, i);
                resolve_args(f, i);
                f.map_args(i, |a| vals.iter().position(|&v| v == a).map_or(a, |n| params[n]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// `collect`'s loop: the exit reads the new length directly.
    const SRC: &str = r#"
func @f(i64, i64, i64) -> i64 local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  e = icmp eq n, zero
  brif e, block3(zero), block1(zero, zero)
block1(i: i64, l: i64):
  one = iconst.i64 1
  a = iadd src, i
  x = load.i8 a
  b = iadd dst, l
  store x, b
  l2 = iadd l, one
  i2 = iadd i, one
  c = icmp eq i2, n
  brif c, block2, block1(i2, l2)
block2:
  seven = iconst.i64 7
  r = imul l2, seven
  s = iadd r, i
  jump block3(s)
block3(out: i64):
  return out
}
"#;

    /// The result and the destination bytes.
    fn run(m: &forge_ir::Module, n: u64) -> (u64, Vec<u8>) {
        let mut vm = Interpreter::new(m);
        let base = vm.mem.malloc(64).unwrap();
        let bytes: Vec<u8> = (0..64u8).map(|k| k.wrapping_mul(37) ^ 5).collect();
        vm.mem.slice_mut(base, 64).unwrap().copy_from_slice(&bytes);
        let r = vm.call("f", &[Val::ptr(base), Val::ptr(base + 32), Val::u64(n)]).unwrap()[0].as_u64();
        (r, vm.mem.slice(base, 64).unwrap().to_vec())
    }

    #[test]
    fn promoted_exit_values_are_the_last_iteration_values() {
        let mut m = parse_module(SRC).unwrap();
        let before: Vec<_> = (0..20).map(|n| run(&m, n)).collect();
        let f = m.bodies[0].as_mut().unwrap();
        let h = f.layout[1];
        let cfg = Cfg::compute(f);
        let ex = single_exit(f, &cfg, h).expect("one exit");
        let vals = outside_uses(f, h);
        // `l2` and the header param `i`.
        assert_eq!(vals.len(), 2);
        promote(f, h, ex, &vals);
        verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        assert_eq!(f.block_params(ex.2).len(), 2);
        assert!(outside_uses(f, h).is_empty());
        let after: Vec<_> = (0..20).map(|n| run(&m, n)).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn an_exit_with_another_way_in_is_not_single() {
        let src = SRC.replace("brif e, block3(zero), block1(zero, zero)", "brif e, block2, block1(zero, zero)");
        // `block2` now also follows `block0`; it reads `l2`, so the source is
        // no longer valid SSA, but `single_exit` refuses before any use.
        let m = parse_module(&src).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let cfg = Cfg::compute(f);
        assert!(single_exit(f, &cfg, f.layout[1]).is_none());
    }
}
