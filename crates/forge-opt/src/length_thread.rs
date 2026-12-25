//! Thread repeated small equality tests through string-match content checks.
//! A compact set of possible selector values propagates along CFG edges;
//! skip only pure guards whose outcomes are proven on the incoming edge.

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    if cx.level == crate::OptLevel::O3
        && cx.decls.x86_64
        && f.opt_size == OptSize::None
        && f.pgo_entry_count.is_none()
        && has_length_candidates(f)
    {
        changed |= localize_branch_compares(f, cx);
        changed |= thread_equality_chain(f, cx);
    }
    changed
}

fn has_length_candidates(f: &Function) -> bool {
    // Cheaply reject functions without a repeated, narrow equality selector
    // before computing use counts and dominance.
    if f.layout.len() < 6 {
        return false;
    }
    let mut selectors = rustc_hash::FxHashMap::<Value, u64>::default();
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else {
            continue;
        };
        let InstData::Brif { cond, .. } = *f.inst(t) else {
            continue;
        };
        let Some(&InstData::Icmp {
            cc: IntCC::Eq | IntCC::Ne,
            args: [a, z],
        }) = f.value_inst_data(f.resolve(cond))
        else {
            continue;
        };
        let (v, k) = if let Some((_, k)) = crate::util::iconst_of(f, z) {
            (a, k)
        } else if let Some((_, k)) = crate::util::iconst_of(f, a) {
            (z, k)
        } else {
            continue;
        };
        if k >= 64 {
            continue;
        }
        let bits = selectors.entry(f.resolve(v)).or_default();
        *bits |= 1u64 << k;
        if bits.count_ones() >= 6 {
            return true;
        }
    }
    false
}

/// Re-materialize the cheap compare at each branch rather than preserving
/// a materialized boolean across unrelated control flow. A shared length
/// compare in a Rust string match otherwise needs SETcc at the first
/// branch, a live byte register across the content checks, and TEST at
/// later branches. Keep this late so CSE cannot merge the compares again.
fn localize_branch_compares(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64 || f.opt_size != OptSize::None {
        return false;
    }
    let mut branch_uses = vec![0u32; f.values.len()];
    let mut def_blocks = vec![None; f.insts.len()];
    for (b, i) in f.layout_insts() {
        def_blocks[i.index()] = Some(b);
        if let InstData::Brif { cond, .. } = *f.inst(i) {
            branch_uses[f.resolve(cond).index()] += 1;
        }
    }
    let uses = crate::util::use_counts(f);
    let mut edits = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Brif { cond, .. } = *f.inst(i) else {
            continue;
        };
        let cond = f.resolve(cond);
        let count = branch_uses[cond.index()];
        if !(2..=8).contains(&count) || uses[cond.index()] != count {
            continue;
        }
        let Some(d) = f.value_inst(cond) else {
            continue;
        };
        if def_blocks[d.index()] == Some(b) {
            continue;
        }
        let InstData::Icmp {
            cc: IntCC::Eq | IntCC::Ne,
            args: [x, y],
        } = *f.inst(d)
        else {
            continue;
        };
        let constant = crate::util::iconst_of(f, x).or_else(|| crate::util::iconst_of(f, y));
        let Some((ty, k)) = constant else {
            continue;
        };
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) || k >= 64 {
            continue;
        }
        edits.push((b, i, *f.inst(d)));
    }
    for (b, i, data) in &edits {
        let (j, v) = crate::util::make1(f, *data, Type::I8);
        f.copy_loc(*i, j);
        let at = f.block_insts(*b).len() - 1;
        f.blocks[b.index()].insts.insert(at, j);
        let InstData::Brif { cond, .. } = f.inst_mut(*i) else {
            unreachable!()
        };
        *cond = v;
    }
    if !edits.is_empty() {
        crate::dce::run(f, cx);
    }
    !edits.is_empty()
}

/// Remove repeated length tests from string-match chains without adding
/// an indirect branch. Only skip guards consisting of integer constants
/// and an equality consumed exclusively by its own branch.
fn thread_equality_chain(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3
        || !cx.decls.x86_64
        || f.opt_size != OptSize::None
        || f.pgo_entry_count.is_some()
    {
        return false;
    }
    let uses = crate::util::use_counts(f);
    let cfg = Cfg::compute(f);
    let dt = DomTree::compute(f, &cfg);
    let guard = |b: Block| -> Option<(Value, u64, Inst, BlockCall, BlockCall)> {
        let t = f.terminator(b)?;
        let InstData::Brif {
            cond,
            then_dest,
            else_dest,
        } = *f.inst(t)
        else {
            return None;
        };
        let cond = f.resolve(cond);
        if uses[cond.index()] != 1 {
            return None;
        }
        let cmp = f.value_inst(cond)?;
        if !f.block_insts(b).contains(&cmp) {
            return None;
        }
        let InstData::Icmp {
            cc: IntCC::Eq | IntCC::Ne,
            args: [x, y],
        } = *f.inst(cmp)
        else {
            return None;
        };
        let (arg, constant) = if crate::util::iconst_of(f, y).is_some() {
            (f.resolve(x), y)
        } else {
            (f.resolve(y), x)
        };
        let (ty, key) = crate::util::iconst_of(f, constant)?;
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) || key > 64 {
            return None;
        }
        let equal = matches!(*f.inst(cmp), InstData::Icmp { cc: IntCC::Eq, .. });
        let (hit, miss) = if equal {
            (then_dest, else_dest)
        } else {
            (else_dest, then_dest)
        };
        Some((arg, key as u64, cmp, hit, miss))
    };
    let mut plan = None;
    for &head in &f.layout {
        let Some((arg, k, _, hit, mut miss)) = guard(head) else {
            continue;
        };
        let mut cases = vec![(k, hit)];
        let mut blocks = Vec::new();
        while miss.args.is_empty()
            && blocks.len() < 32
            && miss.block != head
            && !blocks.contains(&miss.block)
            && dt.dominates(head, miss.block)
            && f.block_params(miss.block).is_empty()
        {
            let b = miss.block;
            let Some((a, k, cmp, hit, next)) = guard(b) else {
                break;
            };
            if a != arg
                || !f.block_insts(b).iter().all(|&i| {
                    i == cmp
                        || Some(i) == f.terminator(b)
                        || matches!(f.inst(i), InstData::Iconst { .. })
                })
            {
                break;
            }
            if !cases.iter().any(|&(key, _)| key == k) {
                cases.push((k, hit));
            }
            blocks.push(b);
            miss = next;
        }
        // A dense set of length keys is cheap to dispatch. A large sparse
        // switch would just reintroduce a comparison tree.
        let lo = cases.iter().map(|x| x.0).min().unwrap();
        let hi = cases.iter().map(|x| x.0).max().unwrap();
        if cases.len() >= 6
            && hi - lo < 3 * cases.len() as u64
            && blocks.iter().any(|&b| cfg.preds(b).len() > 1)
        {
            plan = Some((head, arg, cases, blocks, miss));
            break;
        }
    }
    let Some((head, arg, _cases, blocks, _default)) = plan else {
        return false;
    };
    let mut guards = vec![None; f.blocks.len()];
    for &b in &blocks {
        let (_, key, _, hit, miss) = guard(b).unwrap();
        guards[b.index()] = Some((key, hit, miss));
    }
    // Constants originally defined in the skipped blocks may be used on
    // content-check paths or in edge arguments; the head dominates all
    // of them and operand-free constants are safe to move there.
    let mut constants = Vec::new();
    for &b in &blocks {
        let local: Vec<_> = f
            .block_insts(b)
            .iter()
            .copied()
            .filter(|&i| matches!(f.inst(i), InstData::Iconst { .. }))
            .collect();
        f.blocks[b.index()].insts.retain(|i| !local.contains(i));
        constants.extend(local);
    }
    let moved = !constants.is_empty();
    let at = f.block_insts(head).len() - 1;
    f.blocks[head.index()].insts.splice(at..at, constants);
    // Keep the direct dispatch order. The known-length facts remove
    // repeated tests on both successful and unsuccessful content paths.
    let mut threaded = false;
    // Bypassing a side entrance can expose a more precise fact at a
    // downstream join. Repeat a small bounded number of times before DCE.
    for _ in 0..4 {
        if !thread_length_edges(f, &dt, head, arg, &guards) {
            break;
        }
        threaded = true;
    }
    if moved || threaded {
        crate::dce::run(f, cx);
        crate::cfg_simplify::run(f, cx);
    }
    moved || threaded
}

/// Represent all possible small selector values (0..=64), and one bit
/// for every other value. Union at joins and filter on each branch.
const LENGTH_VALUES: u128 = (1u128 << 66) - 1;
const OTHER_LENGTH: u128 = 1u128 << 65;

fn length_edge_fact(f: &Function, t: Inst, edge: usize, arg: Value, prev: u128) -> u128 {
    if prev == 0 {
        return 0;
    }
    match *f.inst(t) {
        InstData::Brif { cond, .. } => {
            if let Some(&InstData::Icmp {
                cc: IntCC::Eq | IntCC::Ne,
                args: [a, b],
            }) = f.value_inst_data(f.resolve(cond))
            {
                let (v, k) = if let Some((_, k)) = crate::util::iconst_of(f, b) {
                    (a, Some(k))
                } else {
                    (b, crate::util::iconst_of(f, a).map(|(_, k)| k))
                };
                if f.resolve(v) == arg
                    && let Some(k) = k
                {
                    let equal = matches!(
                        *f.value_inst_data(f.resolve(cond)).unwrap(),
                        InstData::Icmp { cc: IntCC::Eq, .. }
                    ) == (edge == 0);
                    if k <= 64 {
                        return if equal {
                            prev & (1u128 << k)
                        } else {
                            prev & !(1u128 << k)
                        };
                    }
                    if equal {
                        return prev & OTHER_LENGTH;
                    }
                }
            }
        }
        InstData::Switch {
            arg: selector,
            table,
        } if f.resolve(selector) == arg => {
            let sw = &f.switches[table.index()];
            if let Some(&(k, _)) = sw.cases.get(edge) {
                return prev & if k <= 64 { 1u128 << k } else { OTHER_LENGTH };
            }
            let excluded = sw
                .cases
                .iter()
                .filter(|&&(k, _)| k <= 64)
                .fold(0u128, |m, &(k, _)| m | (1u128 << k));
            return prev & !excluded;
        }
        _ => {}
    }
    prev
}

/// Skip guards whose outcomes follow from the possible lengths on an
/// incoming edge, including exclusions from failed equality tests.
/// Only bypass the original pure guard blocks.
fn thread_length_edges(
    f: &mut Function,
    dt: &DomTree,
    head: Block,
    arg: Value,
    guards: &[Option<(u64, BlockCall, BlockCall)>],
) -> bool {
    use crate::util::{edge, edge_mut, num_edges};
    let mut facts = vec![0u128; f.blocks.len()];
    facts[head.index()] = LENGTH_VALUES;
    let mut work = vec![head];
    while let Some(b) = work.pop() {
        let Some(t) = f.terminator(b) else {
            continue;
        };
        for e in 0..num_edges(f, t) {
            let to = edge(f, t, e).block;
            if to == head || !dt.dominates(head, to) {
                continue;
            }
            let next = length_edge_fact(f, t, e, arg, facts[b.index()]);
            if next == 0 {
                continue;
            }
            let old = facts[to.index()];
            let joined = old | next;
            if joined != old {
                facts[to.index()] = joined;
                work.push(to);
            }
        }
    }
    let mut edits = Vec::new();
    for &b in &f.layout {
        if facts[b.index()] == 0 {
            continue;
        }
        let Some(t) = f.terminator(b) else {
            continue;
        };
        for e in 0..num_edges(f, t) {
            if matches!(*f.inst(t), InstData::Invoke { .. }) && e == 1 {
                continue;
            }
            let possible = length_edge_fact(f, t, e, arg, facts[b.index()]);
            if possible == 0 {
                continue;
            }
            let orig = edge(f, t, e);
            let mut dest = orig;
            for _ in 0..32 {
                if !dest.args.is_empty() {
                    break;
                }
                let Some((key, hit, miss)) = guards[dest.block.index()] else {
                    break;
                };
                let bit = 1u128 << key;
                let next = if possible & bit == 0 {
                    miss
                } else if possible == bit {
                    hit
                } else {
                    break;
                };
                if next.block == dest.block || next.block == head {
                    break;
                }
                dest = next;
            }
            if dest.block != orig.block {
                edits.push((t, e, dest));
            }
        }
    }
    let changed = !edits.is_empty();
    for (t, e, dest) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let bc = f.block_call(dest.block, &vals);
        *edge_mut(f, t, e) = bc;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn length_thread_preserves_first_match_and_content_failure_side_entries() {
        use forge_interp::{Val, run_outcome};
        use forge_ir::{parse::parse_module, verify::verify_module};
        let src = "func @f(i64, i64) -> i64 export {
block0(len: i64, content: i64):
  k1 = iconst.i64 1
  c1 = icmp eq len, k1
  brif c1, block7, block1
block7:
  zero = iconst.i64 0
  match1 = icmp eq content, zero
  brif match1, block8, block1
block8:
  a = iconst.i64 100
  return a
block1:
  k2 = iconst.i64 2
  c2 = icmp eq len, k2
  brif c2, block9(k2), block2
block2:
  k3 = iconst.i64 3
  c3 = icmp eq len, k3
  brif c3, block9(k3), block3
block3:
  k4 = iconst.i64 4
  c4 = icmp eq len, k4
  brif c4, block9(k4), block4
block4:
  k5 = iconst.i64 5
  c5 = icmp eq len, k5
  brif c5, block9(k5), block5
block5:
  k6 = iconst.i64 6
  c6 = icmp eq len, k6
  brif c6, block9(k6), block6
block6:
  brif c1, block10, block11
block9(result: i64):
  return result
block10:
  fallback = iconst.i64 200
  return fallback
block11:
  miss = iconst.i64 999
  return miss
}";
        let mut original = parse_module(src).unwrap();
        original.decls.x86_64 = true;
        verify_module(&original).unwrap();
        let id = original.decls.func_by_name("f").unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx {
            decls: &optimized.decls,
            level: crate::OptLevel::O3,
            attrs: None,
        };
        let f = optimized.bodies[id.index()].as_mut().unwrap();
        assert!(run(f, &cx));
        let len = f.block_params(f.entry_block().unwrap())[0];
        let tests = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i),InstData::Icmp{args,..} if args.contains(&len)))
            .count();
        assert!(tests <= 6, "{f}");
        let original_branches = original
            .body(id)
            .unwrap()
            .layout_insts()
            .filter(|&(_, i)| matches!(*original.body(id).unwrap().inst(i), InstData::Brif { .. }))
            .count();
        let optimized_branches = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Brif { .. }))
            .count();
        assert!(optimized_branches < original_branches, "{f}");
        verify_module(&optimized).unwrap();
        for len in (0..=12).chain([u64::MAX, 1 << 63]) {
            for content in [0, 1, 2, u64::MAX] {
                let args = [Val::u64(len), Val::u64(content)];
                assert_eq!(
                    run_outcome(&original, id, &args, 100).result.unwrap(),
                    run_outcome(&optimized, id, &args, 100).result.unwrap(),
                    "len={len} content={content}"
                );
            }
        }
        // A side effect on a skipped path is not safe.
        let side_effect = src.replace("block3:\n  k4", "block3:\n  store content, content\n  k4");
        let mut m = parse_module(&side_effect).unwrap();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O3,
            attrs: None,
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(localize_branch_compares(f, &cx));
        // A store is not allowed to be skipped.
        assert!(!thread_equality_chain(f, &cx));
    }
}
