//! One test for two ranges a power of two apart.
//!
//! `'a'..='z' | 'A'..='Z'` is two tests with one destination. Counted from
//! `'A'`, the letters are 0 to 25 and 32 to 57: the same numbers, but for one
//! bit. One test answers both once that bit is cleared:
//!
//! ```text
//! b:  brif (c - 'a' <=u 25), hit, m         b:  brif ((c - 'A') & !32 <=u 25), hit, miss
//! m:  brif (c - 'A' <=u 25), hit, miss  =>
//! ```
//!
//! Which of the two cases a letter has is not known to the branch predictor:
//! each branch that asks it costs a misprediction every few characters.
//!
//! With `lo` the start of the lower range, `len` its last number from there
//! and `d` the distance, a power of two above `len`: `len` has no bit from
//! `d` up, so the numbers that clearing `d` takes to `0..=len` are those and
//! `d..=d + len`.

use forge_ir::*;

use crate::PassCtx;
use crate::util::*;

/// The most instructions of the second test before its branch.
const MAX_TEST: usize = 6;

/// The branch at the end of a block: `value` goes to `hit` if it is one of
/// `lo..=lo + len`, else to `miss`.
struct Range {
    value: Value,
    ty: Type,
    lo: u64,
    len: u64,
    hit: BlockCall,
    miss: BlockCall,
}

/// A value and a constant, whichever side it is on.
fn with_const(f: &Function, [a, b]: [Value; 2]) -> Option<(Value, u64, bool)> {
    match (iconst_of(f, a), iconst_of(f, b)) {
        (None, Some((_, k))) => Some((f.resolve(a), k as u64, false)),
        (Some((_, k)), None) => Some((f.resolve(b), k as u64, true)),
        _ => None,
    }
}

fn range(f: &Function, b: Block) -> Option<Range> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b)?) else { return None };
    let &InstData::Icmp { cc, args } = f.value_inst_data(f.resolve(cond))? else { return None };
    let ty = f.value_type(args[0]);
    if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
        return None;
    }
    let (value, k, swapped) = with_const(f, args)?;
    let (first, len, inside) = match if swapped { cc.swap() } else { cc } {
        IntCC::Eq => (k, 0, true),
        IntCC::Ne => (k, 0, false),
        IntCC::Ule => (0, k, true),
        IntCC::Ugt => (0, k, false),
        IntCC::Ult => (0, k.checked_sub(1)?, true),
        IntCC::Uge => (0, k.checked_sub(1)?, false),
        _ => return None,
    };
    let (value, lo) = match f.value_inst_data(value) {
        Some(&InstData::Binary { op: BinaryOp::Iadd, args }) => {
            let (v, k, _) = with_const(f, args)?;
            (v, first.wrapping_sub(k))
        }
        Some(&InstData::Binary { op: BinaryOp::Isub, args: [v, k] }) if let Some((_, k)) = iconst_of(f, k) => {
            (f.resolve(v), first.wrapping_add(k as u64))
        }
        _ => (value, first),
    };
    let lo = lo & ty.mask();
    if lo.checked_add(len)? > ty.mask() {
        return None;
    }
    let (hit, miss) = if inside { (then_dest, else_dest) } else { (else_dest, then_dest) };
    Some(Range { value, ty, lo, len, hit, miss })
}

/// The start of the lower range, and the distance to the other.
fn twins(a: &Range, b: &Range) -> Option<(u64, u64)> {
    let d = a.lo.abs_diff(b.lo);
    (a.value == b.value && a.ty == b.ty && a.len == b.len && d.is_power_of_two() && a.len < d).then_some((a.lo.min(b.lo), d))
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let mut preds: Vec<u32> = Vec::new();
    let mut changed = false;
    for at in 0..f.layout.len() {
        let b = f.layout[at];
        // (A second test that another block does by now.)
        if at > 0 && preds.get(b.index()) == Some(&0) {
            continue;
        }
        let Some(first) = range(f, b) else { continue };
        let m = first.miss.block;
        if m == b || m == first.hit.block || !f.block_params(m).is_empty() || f.block_insts(m).len() > MAX_TEST + 1 {
            continue;
        }
        let Some(second) = range(f, m) else { continue };
        let Some((lo, d)) = twins(&first, &second) else { continue };
        let same_hit = first.hit.block == second.hit.block && {
            let (x, y) = (f.list(first.hit.args), f.list(second.hit.args));
            x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
        };
        // Nothing but the test is in `m`: it can run before the branch.
        let (_, test) = f.block_insts(m).split_last().unwrap();
        let only_test = test.iter().all(|&i| {
            matches!(
                f.inst(i),
                InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
            )
        });
        if !same_hit || !only_test || second.miss.block == m {
            continue;
        }
        if preds.is_empty() {
            preds.resize(f.blocks.len(), 0);
            for &p in &f.layout {
                for s in f.successors(p) {
                    preds[s.index()] += 1;
                }
            }
        }
        if preds[m.index()] != 1 {
            continue;
        }
        // `miss` may be passed values of `m`: they move to `b`.
        let moved: Vec<Inst> = test.to_vec();
        let ty = first.ty;
        let (oi, o) = make_const(f, ty, lo as u128).unwrap();
        let (sub, x) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [first.value, o] }, ty);
        let (ki, k) = make_const(f, ty, (!d & ty.mask()) as u128).unwrap();
        let (and, x) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [x, k] }, ty);
        let (ni, n) = make_const(f, ty, first.len as u128).unwrap();
        let (cmp, cond) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [x, n] }, Type::I8);
        let t = f.terminator(b).unwrap();
        let insts = &mut f.blocks[b.index()].insts;
        insts.pop();
        insts.extend(moved);
        insts.extend([oi, sub, ki, and, ni, cmp, t]);
        f.insts[t.index()] = InstData::Brif { cond, then_dest: first.hit, else_dest: second.miss };
        // `m` keeps no instruction of its own and is not reached any more.
        preds[first.hit.block.index()] -= 1;
        preds[m.index()] = 0;
        let trap = f.terminator(m).unwrap();
        f.blocks[m.index()].insts = std::iter::once(trap).collect();
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}
