//! Hoists computations shared by every arm of a branch.
//!
//! ```text
//! d: brif c, y, x              d: s = fadd a, b
//! y: s1 = fadd a, b; ...  =>      brif c, y, x
//!    brif c2, body, x          y: ...; brif c2, body, x
//! x: s2 = fadd a, b; ...       x: ... (uses s)
//! ```
//! `y` is entered only from `d`, and `d` is the immediate dominator of `x`
//! (which may also be reached through `y`): every path leaving `d` computes
//! the value, so computing it in `d` costs nothing and makes the copy in
//! `x` redundant. This is the shape of a rotated `while i < n && f(a, b)`
//! loop whose exit recomputes `f`'s operand: the exit reuses the value of
//! the last test instead.
//!
//! When every arm has just the branch as predecessor, its common prefix
//! can also contain constants, addresses and nonvolatile, nontrapping
//! loads. Matching a prefix preserves the order of the loads and keeps
//! them ahead of any effects in the arms. Compares stay by their users
//! for instruction selection.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Instructions checked for arithmetic in each `brif` arm.
const WINDOW: usize = 12;
/// Keep load and address chains short and avoid matching large jump tables.
const MAX_PREFIX: usize = 4;
const MAX_EDGES: usize = 16;

fn arithmetic(d: &InstData) -> bool {
    match d {
        InstData::Binary { op, .. } => !op.can_trap(),
        InstData::Unary { .. } => true,
        _ => false,
    }
}

fn prefix_candidate(d: &InstData) -> bool {
    arithmetic(d)
        || matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::StackAddr { .. } | InstData::SymbolAddr { .. })
        || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))
}

fn same_computation(a: InstData, b: InstData) -> bool {
    a == b || matches!((a, b),
        (InstData::Binary { op, args: [x, y] }, InstData::Binary { op: other, args: [u, v] })
        if op == other && op.is_commutative() && !op.is_float() && x == v && y == u)
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let entry = f.entry_block();
    let mut todo = Vec::new();
    'blocks: for &d in &f.layout {
        let Some(t) = f.terminator(d) else { continue };
        let brif = matches!(f.inst(t), InstData::Brif { .. });
        if !brif && !matches!(f.inst(t), InstData::Switch { .. }) {
            continue;
        }
        let n = num_edges(f, t);
        if n > MAX_EDGES {
            continue;
        }
        let mut arms = SmallVec::<[Block; 4]>::new();
        for e in 0..n {
            let b = edge(f, t, e).block;
            if b == d || Some(b) == entry {
                continue 'blocks;
            }
            if !arms.contains(&b) {
                arms.push(b);
            }
        }
        if arms.len() < 2 {
            continue;
        }
        let prefix = arms.iter().all(|&b| f.block_insts(b).first().is_some_and(|&i| prefix_candidate(f.inst(i))));
        let loose = brif && arms.iter().all(|&b| f.block_insts(b).iter().take(WINDOW).any(|&i| arithmetic(f.inst(i))));
        if prefix || loose {
            todo.push((d, arms, prefix, loose));
        }
    }
    if todo.is_empty() {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut changed = false;
    for (d, arms, prefix, loose) in todo {
        if !dt.is_reachable(d) {
            continue;
        }
        if prefix && arms.iter().all(|&b| cfg.preds(b) == [d]) {
            changed |= hoist_prefix(f, d, &arms);
        }
        if !loose {
            continue;
        }
        let (s1, s2) = (arms[0], arms[1]);
        for (y, x) in [(s1, s2), (s2, s1)] {
            if cfg.preds(y) != [d] || dt.idom(x) != Some(d) {
                continue;
            }
            let mut k = 0;
            while k < f.blocks[x.index()].insts.len().min(WINDOW) {
                let xi = f.blocks[x.index()].insts[k];
                k += 1;
                if !arithmetic(f.inst(xi)) {
                    continue;
                }
                resolve_args(f, xi);
                // Operands come from above `x`.
                let mut local = false;
                f.for_each_arg(xi, |v| {
                    local |= match f.values[v.index()].def {
                        ValueDef::Param(pb, _) => pb == x,
                        ValueDef::Result(di, _) => f.block_insts(x).contains(&di),
                        _ => true,
                    }
                });
                if local {
                    continue;
                }
                let data = *f.inst(xi);
                let mut found = None;
                for j in 0..f.blocks[y.index()].insts.len().min(WINDOW) {
                    let yi = f.blocks[y.index()].insts[j];
                    if arithmetic(f.inst(yi)) {
                        resolve_args(f, yi);
                        if same_computation(*f.inst(yi), data) {
                            found = Some((j, yi));
                            break;
                        }
                    }
                }
                let Some((j, yi)) = found else { continue };
                f.blocks[y.index()].insts.remove(j);
                let at = f.blocks[d.index()].insts.len() - 1;
                f.blocks[d.index()].insts.insert(at, yi);
                let (old, new) = (f.first_result(xi), f.first_result(yi));
                f.replace_uses(old, new);
                k -= 1;
                f.blocks[x.index()].insts.remove(k);
                changed = true;
            }
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

fn hoist_prefix(f: &mut Function, d: Block, arms: &[Block]) -> bool {
    let (first, others) = (arms[0], &arms[1..]);
    let mut len = 0;
    for k in 0..MAX_PREFIX {
        let Some(&keep) = f.block_insts(first).get(k) else { break };
        if !prefix_candidate(f.inst(keep)) {
            break;
        }
        resolve_args(f, keep);
        let data = *f.inst(keep);
        let value = f.first_result(keep);
        // An identical operand in distinct single-predecessor arms is
        // available in `d` or defined by an earlier shared instruction.
        let matches = others.iter().all(|&b| {
            let Some(&i) = f.block_insts(b).get(k) else { return false };
            resolve_args(f, i);
            same_computation(*f.inst(i), data) && f.value_type(f.first_result(i)) == f.value_type(value)
        });
        if !matches {
            break;
        }
        for &b in others {
            f.replace_uses(f.first_result(f.block_insts(b)[k]), value);
        }
        len += 1;
    }
    if len == 0 {
        return false;
    }
    // Hoisting a load above the branch merges all arms before the branch
    // condition is known; drop any `ro_slice_loads` witness touching a hoisted
    // load so a tagged arm can never certify an untagged sibling arm.
    if !f.ro_slice_loads.is_empty() {
        let mut hoisted_loads: SmallVec<[Value; MAX_PREFIX]> = SmallVec::new();
        for &i in &f.block_insts(first)[..len] {
            if matches!(f.inst(i), InstData::Load { .. }) {
                hoisted_loads.push(f.resolve(f.first_result(i)));
            }
        }
        if !hoisted_loads.is_empty() {
            let mut kept = std::mem::take(&mut f.ro_slice_loads);
            kept.retain(|&(p, l, _)| {
                let (rp, rl) = (f.resolve(p), f.resolve(l));
                !hoisted_loads.contains(&rp) && !hoisted_loads.contains(&rl)
            });
            f.ro_slice_loads = kept;
        }
    }
    let prefix: SmallVec<[Inst; MAX_PREFIX]> = f.blocks[first.index()].insts.drain(..len).collect();
    let at = f.block_insts(d).len() - 1;
    f.blocks[d.index()].insts.splice(at..at, prefix);
    for &b in others {
        f.blocks[b.index()].insts.drain(..len);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn apply(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("hoist", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    #[test]
    fn switch_hoists_a_shared_address_load_and_cast() {
        let (orig, m, changed) = apply(r#"
data @bytes local rodata align 1 = "\00\0b"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  switch v0, block3 [0: block1, 1: block2, 2: block2]
block1:
  v2 = iconst.i64 1
  v3 = iadd v1, v2
  v4 = load.i8 notrap v3
  v5 = uext.i64 v4
  return v5
block2:
  v6 = iconst.i64 1
  v7 = iadd v6, v1
  v8 = load.i8 notrap v7
  v9 = uext.i64 v8
  v10 = iadd v9, v0
  return v10
block3:
  v11 = iconst.i64 1
  v12 = iadd v1, v11
  v13 = load.i8 notrap v12
  v14 = uext.i64 v13
  v15 = imul v14, v0
  return v15
}
"#);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(f.block_insts(f.entry_block().unwrap()).len(), 5);
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        assert_eq!(orig.body(id).unwrap().num_live_insts() - f.num_live_insts(), 8);
        let bytes = orig.decls.data_by_name("bytes").unwrap();
        let addr = Interpreter::new(&orig).symbol_addr(Symbol::Data(bytes));
        for (selector, expected) in [(0, 11), (1, 12), (2, 13), (3, 33)] {
            let args = [Val::u64(selector), Val::u64(addr)];
            let before = run_outcome(&orig, id, &args, 100);
            assert_eq!(before.result, Ok(vec![Val::u64(expected)]));
            check_refines(&before, &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn loads_stay_after_stores_and_in_arms_with_other_predecessors() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = load.i64 notrap v1
  store v0, v1
  brif v2, block2, block3
block2:
  v3 = load.i64 notrap v1
  return v3
block3:
  return v2
}
"#;
        assert!(!apply(src).2);
        let store_first = src.replace("  v2 = load.i64 notrap v1\n  store v0, v1", "  store v0, v1\n  v2 = load.i64 notrap v1")
            .replace("brif v2, block2, block3", "jump block3");
        assert!(!apply(&store_first).2);
    }

    #[test]
    fn keeps_volatile_or_trapping_operations_and_float_operand_order() {
        for op in ["load.i64 volatile notrap v1", "load.i64 v1", "udiv v1, v0"] {
            let src = format!(r#"
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  brif v0, block1, block2
block1:
  v2 = {op}
  return v2
block2:
  v3 = {op}
  return v3
}}
"#);
            assert!(!apply(&src).2, "{op}");
        }
        assert!(!apply(r#"
func @f(i8, f64, f64) -> f64 export {
block0(v0: i8, v1: f64, v2: f64):
  brif v0, block1, block2
block1:
  v3 = fadd v1, v2
  return v3
block2:
  v4 = fadd v2, v1
  return v4
}
"#).2);
    }
}
