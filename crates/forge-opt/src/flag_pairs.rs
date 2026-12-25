//! Compress homogeneous disjunctions of paired mask predicates. For example
//! (s & 0x11 && t & 1) || (s & 0x22 && t & 2) || (s & 0x44 && t & 4)
//! is equivalent to ((s | (s >> 4)) & t & 7) != 0. Only already-available
//! integer values are read; the skipped blocks contain just tests.

use forge_ir::*;
use crate::{PassCtx, OptLevel};
use crate::util::*;

fn test(f: &Function, b: Block) -> Option<(Value, u128, BlockCall, BlockCall)> {
    let t = f.terminator(b)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return None };
    if then_dest.block == else_dest.block { return None; }
    let &InstData::Binary { op: BinaryOp::Band, args: [a, c] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let (x, m) = if let Some((_, k)) = iconst_of(f, c) { (f.resolve(a), k) }
        else { (f.resolve(c), iconst_of(f, a)?.1) };
    if m == 0 || !matches!(f.value_type(x), Type::I32 | Type::I64) { return None; }
    Some((x, m, then_dest, else_dest))
}

/// A uniform pair either tests the same bit on both sides, or includes one
/// additional source bit at the same displacement for every target bit.
fn shift_for(s: u128, t: u128) -> Option<i32> {
    if !t.is_power_of_two() || s & t == 0 { return None; }
    let other = s ^ t;
    if other == 0 { return Some(0); }
    if !other.is_power_of_two() { return None; }
    Some(other.trailing_zeros() as i32 - t.trailing_zeros() as i32)
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0
        || !f.pgo_block_counts.is_empty() || f.layout.len() < 7
    { return false; }
    // Don't construct CFG/dominators for the many functions with too few
    // masked branches to form a chain.
    if f.layout.iter().filter(|&&b| test(f, b).is_some()).take(6).count() < 6 { return false; }
    let ana = analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let home = inst_blocks(f);
    let mut outside = BitSet::new(f.values.len());
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if f.value_inst(v).is_some_and(|def| home[def.index()] != b) {
                    outside.insert(v.index());
                }
            });
        }
    }
    let available = |v: Value, b: Block| match f.value_def(f.resolve(v)) {
        ValueDef::Param(p, _) => p == b || dt.dominates(p, b),
        ValueDef::Result(i, _) => {
            let p = home[i.index()];
            p == b || dt.dominates(p, b)
        }
        _ => false,
    };
    let pure_test = |b: Block| {
        !f.blocks[b.index()].cold && f.block_params(b).is_empty() &&
        f.block_insts(b).iter().all(|&i| {
            Some(i) == f.terminator(b) ||
            (matches!(f.inst(i), InstData::Iconst { .. } | InstData::Binary { op: BinaryOp::Band, .. }) &&
             f.inst_results(i).all(|v| !outside.contains(v.index())))
        })
    };
    #[derive(Clone, Copy)]
    struct Plan { head: Block, hit: BlockCall, miss: BlockCall, x: Value, y: Value, shift: i32, mask: u128 }
    let mut plans = Vec::new();
    let mut claimed = BitSet::new(f.blocks.len());
    for &head in &f.layout {
        if claimed.contains(head.index()) || f.blocks[head.index()].cold || !dt.is_reachable(head) { continue; }
        let mut a = head;
        let mut pair_blocks: Vec<Block> = Vec::new();
        let mut pattern: Option<(Value, Value, i32, BlockCall)> = None;
        let mut mask = 0;
        let mut last_miss = None;
        for _ in 0..16 {
            let Some((x, sm, yes, miss)) = test(f, a) else { break };
            let b = yes.block;
            if !yes.args.is_empty() || !miss.args.is_empty() || b == a || miss.block == a
                || claimed.contains(a.index()) || claimed.contains(b.index())
                || pair_blocks.contains(&a) || pair_blocks.contains(&b)
                || cfg.preds(b) != [a] || !pure_test(b)
            { break; }
            let Some((y, tm, hit, miss2)) = test(f, b) else { break };
            if miss2.block != miss.block || !miss2.args.is_empty() || hit.block == head
                || hit.block == a || hit.block == b || pair_blocks.contains(&hit.block)
                || x == y || f.value_type(x) != f.value_type(y) || !available(x, head) || !available(y, head)
                || f.list(hit.args).iter().any(|&v| !available(v, head))
            { break; }
            let Some(shift) = shift_for(sm, tm) else { break };
            if mask & tm != 0 { break; }
            if let Some((px, py, ps, ph)) = pattern {
                if (px, py, ps) != (x, y, shift) || ph.block != hit.block || f.list(ph.args) != f.list(hit.args) { break; }
            } else {
                pattern = Some((x, y, shift, hit));
            }
            mask |= tm;
            pair_blocks.push(a);
            pair_blocks.push(b);
            last_miss = Some(miss);
            let n = miss.block;
            let preds = cfg.preds(n);
            if preds.len() != 2 || !preds.contains(&a) || !preds.contains(&b)
                || claimed.contains(n.index()) || pair_blocks.contains(&n) || !pure_test(n)
            { break; }
            a = n;
        }
        if pair_blocks.len() < 6 { continue; }
        let (x, y, shift, hit) = pattern.unwrap();
        let miss = last_miss.unwrap();
        // A former test block cannot be a live destination of the replacement.
        if pair_blocks.contains(&hit.block) || pair_blocks.contains(&miss.block) { continue; }
        for b in pair_blocks { claimed.insert(b.index()); }
        plans.push(Plan { head, hit, miss, x, y, shift, mask });
    }
    if plans.is_empty() { return false; }
    for Plan { head, hit, miss, x, y, shift, mask } in plans {
        let ty = f.value_type(x);
        let term = f.terminator(head).unwrap();
        let mut body = Vec::new();
        let s = if shift == 0 { x } else {
            let (ki, k) = make_const(f, ty, shift.unsigned_abs() as u128).unwrap();
            let (si, sv) = make1(f, InstData::Binary { op: if shift > 0 { BinaryOp::Ushr } else { BinaryOp::Ishl }, args: [x,k] }, ty);
            let (oi, ov) = make1(f, InstData::Binary { op: BinaryOp::Bor, args: [x,sv] }, ty);
            body.extend([ki,si,oi]);
            ov
        };
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [s,y] }, ty);
        let (ki, kv) = make_const(f, ty, mask).unwrap();
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [av,kv] }, ty);
        body.extend([ai,ki,bi]);
        let pos = f.blocks[head.index()].insts.len()-1;
        f.blocks[head.index()].insts.splice(pos..pos,body);
        f.insts[term.index()] = InstData::Brif { cond: bv, then_dest: hit, else_dest: miss };
    }
    pipe_fast_mark_cfg_dirty();
    remove_unreachable_blocks(f);
    crate::dce::dce(f);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse::parse_module, verify::verify_module};
    use forge_interp::{Val, run_outcome, check_refines};

    #[test]
    fn homogeneous_pairs_match_exhaustively() {
        for (m1,m2,m3,t1,t2,t3,folds) in [
            (17,34,68,1,2,4,true), // shift right four
            (17,34,68,16,32,64,true), // shift left four
            (1,2,4,1,2,4,true), // common bits
            (17,34,132,1,2,4,false), // inconsistent shift
        ] {
            let src = format!(r#"
func @f(i32, i32) -> i32 export {{
block0(x: i32, y: i32):
  m0 = iconst.i32 {m1}
  s0 = band x, m0
  brif s0, block1, block2
block1:
  k0 = iconst.i32 {t1}
  q0 = band y, k0
  brif q0, block6(x), block2
block2:
  m1 = iconst.i32 {m2}
  s1 = band x, m1
  brif s1, block3, block4
block3:
  k1 = iconst.i32 {t2}
  q1 = band y, k1
  brif q1, block6(x), block4
block4:
  m2 = iconst.i32 {m3}
  s2 = band x, m2
  brif s2, block5, block7
block5:
  k2 = iconst.i32 {t3}
  q2 = band y, k2
  brif q2, block6(x), block7
block6(z: i32):
  return z
block7:
  r = iconst.i32 255
  return r
}}
"#);
            let before = parse_module(&src).unwrap();
            let mut m = before.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(run(f, &cx), folds, "{f}");
            verify_module(&m).unwrap();
            for x in 0..256 {
                for y in 0..256 {
                    let args = [Val::i32(x), Val::i32(y)];
                    check_refines(&run_outcome(&before,id,&args,100), &run_outcome(&m,id,&args,100)).unwrap_or_else(|e| panic!("{x} {y}: {e}"));
                }
            }
        }
    }
}
