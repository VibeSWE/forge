//! Strength reduction of products of induction expressions (`poly_iv`).
//!
//! ```text
//! p:  jump h(j0, ..)                     p:  x0 = i + j0 ; y0 = x0 + 1
//!                                            m0 = x0 * y0 ; d0 = x0 + y0 + 1
//! h(j, ..):                                  jump h(j0, .., m0, d0)
//!     x = i + j                    =>    h(j, .., m, d):
//!     y = x + 1                              ... uses of x * y take m ...
//!     t = x * y                              m' = m + d ; d' = d + 2
//!     ...                                    jump h(j + 1, .., m', d')
//!     jump h(j + 1, ..)
//! ```
//! A product of two values that each move by a constant amount per trip of
//! an innermost loop (`x = x0 + a t`, `y = y0 + b t` on trip `t`) is a
//! polynomial of degree two in `t`: `x y = x0 y0 + (a y0 + b x0) t + ab t²`.
//! Its first difference moves by `2ab` per trip, so the loop can carry the
//! product and its difference (two additions a trip) instead of computing
//! the multiplication: the index of a triangular matrix
//! (`(i + j) * (i + j + 1) / 2`), a sum of squares of the counter.
//!
//! The values qualify when they are built from one counter of the loop
//! (a header parameter its latch advances by a constant `s`) and loop
//! invariants with `iadd`, `isub`, and `imul` or `ishl` by constants:
//! `a` and `b` are their coefficients of the counter times `s`. Starting
//! values are the same expressions of the counter's starting value, computed
//! on the way into the loop. Integer arithmetic wraps, and so does the ring
//! of integers modulo `2^n` in which the identity holds: the product the
//! loop carries is the one it computed, bit for bit, whatever the values
//! and however many trips (none, too: the starting values are then unused).
//!
//! Only innermost loops with one way in and one back edge, at most
//! [`MAX_PRODUCTS`] products each, and only products of two expressions of
//! the counter (a product with an invariant is an addressing mode's or a
//! shift's).

use forge_ir::analysis::Cfg;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Most products reduced per loop (each carries two values around it).
const MAX_PRODUCTS: usize = 2;
/// Most instructions an expression of the counter is followed through.
const MAX_DEPTH: u32 = 12;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let has_imul = f.layout.iter().any(|&b| {
        f.block_insts(b)
            .iter()
            .any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Imul, .. }))
    });
    if !has_imul {
        return false;
    }
    if !crate::util::pipe_operands_resolved(f) {
        f.resolve_all_aliases();
    }
    let ana = analyses_loops(f);
    let (cfg, li) = (&ana.cfg, ana.li());
    let iblock = inst_blocks(f);
    let mut plans: Vec<Plan> = Vec::new();
    let mut in_loop = BitSet::new(f.blocks.len());
    for (li_idx, l) in li.loops.iter().enumerate() {
        // Innermost only.
        if li.loops.iter().any(|o| o.parent == Some(li_idx as u32)) {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        if let Some(p) = plan(f, cfg, &iblock, &in_loop, l.header) {
            plans.push(p);
        }
    }
    drop(ana);
    if plans.is_empty() {
        return false;
    }
    for p in &plans {
        apply(f, p);
    }
    f.resolve_all_aliases();
    true
}

/// A counter: header param `k`, advanced by `step` on the back edge.
#[derive(Copy, Clone)]
struct Counter {
    param: usize,
    step: u128,
}

struct Product {
    /// The `imul`, its block and its operands.
    inst: Inst,
    x: Value,
    y: Value,
    /// The counter both operands follow, and their coefficients of it
    /// (masked to the type).
    counter: Counter,
    a: u128,
    b: u128,
}

struct Plan {
    header: Block,
    ty: Type,
    /// The entry edge, and the block computing the starting values (its source).
    entry: (Inst, usize),
    pre: Block,
    /// The back edge, and the block computing the next values (its source).
    back: (Inst, usize),
    latch: Block,
    products: SmallVec<[Product; MAX_PRODUCTS]>,
}

/// `Some(None)`: invariant; `Some(Some((k, c)))`: `c * counter k + invariant`.
type Aff = Option<Option<(usize, u128)>>;

struct Affine<'a> {
    f: &'a Function,
    iblock: &'a [Block],
    in_loop: &'a BitSet,
    header: Block,
    counters: &'a [Option<Counter>],
    ty: Type,
    memo: FxHashMap<Value, Aff>,
}

impl Affine<'_> {
    fn invariant(&self, v: Value) -> bool {
        match self.f.value_def(v) {
            ValueDef::Param(b, _) => !self.in_loop.contains(b.index()),
            ValueDef::Result(i, _) => {
                let b = self.iblock.get(i.index()).copied().unwrap_or(Block::INVALID);
                b.is_valid() && !self.in_loop.contains(b.index())
            }
            ValueDef::Alias(_) => false,
        }
    }

    fn of(&mut self, v: Value, depth: u32) -> Aff {
        let v = self.f.resolve(v);
        if self.f.value_type(v) != self.ty {
            return None;
        }
        if let Some(&a) = self.memo.get(&v) {
            return a;
        }
        let r = self.compute(v, depth);
        self.memo.insert(v, r);
        r
    }

    fn compute(&mut self, v: Value, depth: u32) -> Aff {
        let f = self.f;
        if self.invariant(v) || f.iconst_value(v).is_some() {
            return Some(None);
        }
        if let ValueDef::Param(b, k) = f.value_def(v) {
            return (b == self.header).then(|| self.counters.get(k as usize).copied().flatten()).flatten().map(|c| Some((c.param, 1)));
        }
        if depth >= MAX_DEPTH {
            return None;
        }
        let i = f.value_inst(v)?;
        let ty = self.ty;
        let m = |x: u128| mask(ty, x);
        match *f.inst(i) {
            InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                let (ax, ay) = (self.of(x, depth + 1)?, self.of(y, depth + 1)?);
                let neg = |c: u128| if op == BinaryOp::Isub { m(c.wrapping_neg()) } else { c };
                match (ax, ay) {
                    (None, None) => Some(None),
                    (Some(t), None) => Some(Some(t)),
                    (None, Some((k, c))) => Some(Some((k, neg(c)))),
                    (Some((k1, c1)), Some((k2, c2))) if k1 == k2 => {
                        let c = m(c1.wrapping_add(neg(c2)));
                        // Coefficients that cancel leave an invariant made
                        // from the counter: not worth following.
                        (c != 0).then_some(Some((k1, c)))
                    }
                    _ => None,
                }
            }
            InstData::Binary { op: BinaryOp::Imul, args: [x, y] } => {
                let (x, y) = (f.resolve(x), f.resolve(y));
                let (e, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                    (_, Some((_, k))) => (x, k),
                    (Some((_, k)), _) => (y, k),
                    _ => return None,
                };
                match self.of(e, depth + 1)? {
                    None => Some(None),
                    Some((c, a)) => {
                        let s = m(a.wrapping_mul(k));
                        (s != 0).then_some(Some((c, s)))
                    }
                }
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [x, y] } => {
                let (_, sh) = iconst_of(f, y)?;
                if sh >= ty.bits() as u128 {
                    return None;
                }
                let a = self.of(x, depth + 1)?;
                match a {
                    None => Some(None),
                    Some((c, a)) => {
                        let s = m(a << sh);
                        (s != 0).then_some(Some((c, s)))
                    }
                }
            }
            _ => None,
        }
    }
}

fn plan(f: &Function, cfg: &Cfg, iblock: &[Block], in_loop: &BitSet, h: Block) -> Option<Plan> {
    // One block in, one edge back.
    let mut entry = None;
    let mut back = None;
    for &p in cfg.preds(h) {
        let t = f.terminator(p)?;
        if !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return None;
        }
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block != h {
                continue;
            }
            let slot = if in_loop.contains(p.index()) { &mut back } else { &mut entry };
            if slot.is_some() {
                return None;
            }
            *slot = Some((p, t, e));
        }
    }
    let ((pre, et, ee), (latch, bt, be)) = (entry?, back?);
    // Counters: params the back edge passes as themselves plus a constant.
    let params = f.block_params(h);
    let back_args = f.list(edge(f, bt, be).args);
    let counters: SmallVec<[Option<Counter>; 8]> = params
        .iter()
        .zip(back_args)
        .enumerate()
        .map(|(k, (&p, &a))| {
            let ty = f.value_type(p);
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(f.resolve(a))? else { return None };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let s = if x == p { iconst_of(f, y) } else if y == p { iconst_of(f, x) } else { None }?.1;
            Some(Counter { param: k, step: s })
        })
        .collect();
    if counters.iter().all(Option::is_none) {
        return None;
    }
    let mut products: SmallVec<[Product; MAX_PRODUCTS]> = SmallVec::new();
    let mut by_ty: FxHashMap<Type, Affine> = FxHashMap::default();
    for bx in 0..f.blocks.len() {
        if !in_loop.contains(bx) {
            continue;
        }
        let b = Block::new(bx);
        for &i in f.block_insts(b) {
            let InstData::Binary { op: BinaryOp::Imul, args: [x, y] } = *f.inst(i) else { continue };
            let ty = f.value_type(f.first_result(i));
            if !ty.is_int() || ty.bits() > 64 || iconst_of(f, x).is_some() || iconst_of(f, y).is_some() {
                continue;
            }
            let an = by_ty.entry(ty).or_insert_with(|| Affine {
                f,
                iblock,
                in_loop,
                header: h,
                counters: &counters,
                ty,
                memo: FxHashMap::default(),
            });
            let (Some(Some((kx, a))), Some(Some((ky, b)))) = (an.of(x, 0), an.of(y, 0)) else { continue };
            if kx != ky {
                continue;
            }
            let counter = counters[kx].unwrap();
            if f.value_type(params[counter.param]) != ty {
                continue;
            }
            if products.len() == MAX_PRODUCTS {
                return None;
            }
            products.push(Product { inst: i, x: f.resolve(x), y: f.resolve(y), counter, a, b });
        }
    }
    let ty = products.first().map(|p| f.value_type(f.first_result(p.inst)))?;
    if products.iter().any(|p| f.value_type(f.first_result(p.inst)) != ty) {
        return None;
    }
    Some(Plan { header: h, ty, entry: (et, ee), pre, back: (bt, be), latch, products })
}

/// The loop a [`clone_at_entry`] copies out of: its header, the entry
/// edge's values for the header's params, and its blocks.
struct Entry<'a> {
    header: Block,
    start: &'a [Value],
    iblock: &'a [Block],
    in_loop: &'a BitSet,
}

/// Copies the expression `v` of the loop into `out`, with the counter
/// params replaced by the entry edge's values for them.
fn clone_at_entry(f: &mut Function, v: Value, at: &Entry, memo: &mut FxHashMap<Value, Value>, out: &mut Vec<Inst>) -> Value {
    let v = f.resolve(v);
    if let Some(&c) = memo.get(&v) {
        return c;
    }
    let r = match f.value_def(v) {
        ValueDef::Param(b, k) if b == at.header => at.start[k as usize],
        ValueDef::Result(i, _) if at.iblock.get(i.index()).is_some_and(|b| b.is_valid() && at.in_loop.contains(b.index())) => {
            let d = *f.inst(i);
            let ty = f.value_type(v);
            let args: SmallVec<[Value; 2]> = f.inst_args(i).iter().copied().collect();
            let mapped: SmallVec<[Value; 2]> = args.iter().map(|&a| clone_at_entry(f, a, at, memo, out)).collect();
            // Simplify algebraic identities introduced when entry values are 0 or 1
            // (`wave16_upstream_licm_guard_polyiv_runroll.lean` T12–T15).
            if let InstData::Binary { op, .. } = d {
                let c0 = iconst_of(f, mapped[0]).map(|(_, k)| k);
                let c1 = iconst_of(f, mapped[1]).map(|(_, k)| k);
                match op {
                    BinaryOp::Iadd | BinaryOp::Bor | BinaryOp::Bxor => {
                        if c1 == Some(0) {
                            memo.insert(v, mapped[0]);
                            return mapped[0];
                        }
                        if c0 == Some(0) {
                            memo.insert(v, mapped[1]);
                            return mapped[1];
                        }
                    }
                    BinaryOp::Isub | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr if c1 == Some(0) => {
                        memo.insert(v, mapped[0]);
                        return mapped[0];
                    }
                    BinaryOp::Imul => {
                        if c1 == Some(1) {
                            memo.insert(v, mapped[0]);
                            return mapped[0];
                        }
                        if c0 == Some(1) {
                            memo.insert(v, mapped[1]);
                            return mapped[1];
                        }
                        if c0 == Some(0) {
                            memo.insert(v, mapped[0]);
                            return mapped[0];
                        }
                        if c1 == Some(0) {
                            memo.insert(v, mapped[1]);
                            return mapped[1];
                        }
                    }
                    _ => {}
                }
            }
            let ni = f.make_inst(d, &[ty]);
            let mut n = 0;
            f.map_args(ni, |_| {
                n += 1;
                mapped[n - 1]
            });
            out.push(ni);
            f.first_result(ni)
        }
        _ => v,
    };
    memo.insert(v, r);
    r
}

fn apply(f: &mut Function, p: &Plan) {
    let ty = p.ty;
    let iblock = inst_blocks(f);
    let ana = analyses_loops(f);
    let mut in_loop = BitSet::new(f.blocks.len());
    if let Some(l) = ana.li().loops.iter().find(|l| l.header == p.header) {
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
    }
    drop(ana);
    let start: SmallVec<[Value; 8]> = f.list(edge(f, p.entry.0, p.entry.1).args).iter().map(|&v| f.resolve(v)).collect();
    let mut pre: Vec<Inst> = Vec::new();
    let mut lat: Vec<Inst> = Vec::new();
    let mut memo: FxHashMap<Value, Value> = FxHashMap::default();
    let mut init: SmallVec<[Value; 4]> = SmallVec::new();
    let mut next: SmallVec<[Value; 4]> = SmallVec::new();
    let mut params: SmallVec<[(Value, Value); MAX_PRODUCTS]> = SmallVec::new();
    for pr in &p.products {
        let m = |x: u128| mask(ty, x);
        // Per trip: x moves by `alpha`, y by `beta`.
        let alpha = m(pr.a.wrapping_mul(pr.counter.step));
        let beta = m(pr.b.wrapping_mul(pr.counter.step));
        let ab = m(alpha.wrapping_mul(beta));
        let at = Entry { header: p.header, start: &start, iblock: &iblock, in_loop: &in_loop };
        let x0 = clone_at_entry(f, pr.x, &at, &mut memo, &mut pre);
        let y0 = clone_at_entry(f, pr.y, &at, &mut memo, &mut pre);
        let bin = |f: &mut Function, out: &mut Vec<Inst>, op: BinaryOp, args: [Value; 2]| {
            let (i, v) = make1(f, InstData::Binary { op, args }, ty);
            out.push(i);
            v
        };
        let konst = |f: &mut Function, out: &mut Vec<Inst>, bits: u128| {
            let (i, v) = make_const(f, ty, bits).expect("integer constant");
            out.push(i);
            v
        };
        let add_val = |f: &mut Function, out: &mut Vec<Inst>, a: Value, b: Value| {
            if iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
                a
            } else if iconst_of(f, a).is_some_and(|(_, k)| k == 0) {
                b
            } else {
                bin(f, out, BinaryOp::Iadd, [a, b])
            }
        };
        let mul_const = |f: &mut Function, out: &mut Vec<Inst>, x: Value, k: u128| {
            if k == 0 {
                konst(f, out, 0)
            } else if k == 1 {
                x
            } else {
                let ck = konst(f, out, k);
                bin(f, out, BinaryOp::Imul, [x, ck])
            }
        };
        let m0 = if iconst_of(f, x0).is_some_and(|(_, k)| k == 0) || iconst_of(f, y0).is_some_and(|(_, k)| k == 0) {
            konst(f, &mut pre, 0)
        } else if iconst_of(f, y0).is_some_and(|(_, k)| k == 1) {
            x0
        } else if iconst_of(f, x0).is_some_and(|(_, k)| k == 1) {
            y0
        } else {
            bin(f, &mut pre, BinaryOp::Imul, [x0, y0])
        };
        // d0 = x0 beta + y0 alpha + alpha beta: the product's first step.
        let t1 = mul_const(f, &mut pre, x0, beta);
        let t2 = mul_const(f, &mut pre, y0, alpha);
        let t3 = add_val(f, &mut pre, t1, t2);
        let d0 = if ab == 0 {
            t3
        } else {
            let cab = konst(f, &mut pre, ab);
            add_val(f, &mut pre, t3, cab)
        };
        let mp = f.append_block_param(p.header, ty);
        let dp = f.append_block_param(p.header, ty);
        let m1 = bin(f, &mut lat, BinaryOp::Iadd, [mp, dp]);
        let step2 = m(ab.wrapping_mul(2));
        let d1 = if step2 == 0 {
            dp
        } else {
            let c2 = konst(f, &mut lat, step2);
            bin(f, &mut lat, BinaryOp::Iadd, [dp, c2])
        };
        init.extend([m0, d0]);
        next.extend([m1, d1]);
        params.push((mp, f.first_result(pr.inst)));
    }
    let pos = f.blocks[p.pre.index()].insts.len() - 1;
    f.blocks[p.pre.index()].insts.splice(pos..pos, pre);
    let pos = f.blocks[p.latch.index()].insts.len() - 1;
    f.blocks[p.latch.index()].insts.splice(pos..pos, lat);
    append_edge_args(f, p.entry.0, p.entry.1, &init);
    append_edge_args(f, p.back.0, p.back.1, &next);
    for (mp, old) in params {
        f.replace_uses(old, mp);
    }
    for pr in &p.products {
        let b = iblock[pr.inst.index()];
        f.blocks[b.index()].insts.retain(|&x| x != pr.inst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// `src` before and after the pass, and whether it changed.
    fn opt(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let mut changed = false;
        for k in 0..m.bodies.len() {
            let Some(mut f) = m.bodies[k].take() else { continue };
            changed |= run(&mut f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
            m.bodies[k] = Some(f);
        }
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        (orig, m, changed)
    }

    fn muls(m: &Module, name: &str) -> usize {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        f.layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Imul, args: [x, y] } if iconst_of(f, x).is_none() && iconst_of(f, y).is_none()))
            .count()
    }

    /// Starts and lengths around zero, and starts the products wrap from.
    const STARTS: [u64; 7] = [0, 1, 7, 1 << 31, (1 << 32) - 3, 1 << 63, u64::MAX - 4];
    const LENS: [u64; 6] = [0, 1, 2, 3, 9, 40];

    fn same(orig: &Module, m: &Module, name: &str) {
        let id = orig.decls.func_by_name(name).unwrap();
        for a in STARTS {
            for b in STARTS {
                for n in LENS {
                    let args = [Val::u64(a), Val::u64(b), Val::u64(n)];
                    let before = run_outcome(orig, id, &args, 100_000);
                    assert!(before.result.is_ok(), "{before:?}");
                    check_refines(&before, &run_outcome(m, id, &args, 100_000)).unwrap_or_else(|e| panic!("{name}({a}, {b}, {n}): {e}\n{m}"));
                }
            }
        }
    }

    #[test]
    fn a_triangular_index_is_carried_with_its_difference() {
        // `(i + j) * (i + j + 1)` over `j in s..s + n` (at least one trip).
        let src = r#"
func @tri(i64, i64, i64) -> i64 export {
block0(i: i64, s: i64, n: i64):
  zero = iconst.i64 0
  some = icmp ne n, zero
  brif some, block1, block3(zero)
block1:
  end = iadd s, n
  jump block2(s, zero)
block2(j: i64, acc: i64):
  x = iadd i, j
  one = iconst.i64 1
  y = iadd x, one
  t = imul x, y
  h = ushr t, one
  acc2 = bxor acc, h
  j2 = iadd j, one
  more = icmp ne j2, end
  brif more, block2(j2, acc2), block3(acc2)
block3(r: i64):
  return r
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(changed);
        assert_eq!(muls(&m, "tri"), 1, "only the starting product, before the loop:\n{m}");
        same(&orig, &m, "tri");
    }

    #[test]
    fn steps_down_shifts_differences_and_two_counters() {
        // A counter stepping by -3 and one by 1; `(k - 7) * ((k << 2) + a)`
        // and `(5c + a) * (c - b)`, all of them wrapping, over `n` trips
        // tested at the top (none when `n` is 0).
        let src = r#"
func @two(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, a, zero)
block1(c: i64, k: i64, acc: i64):
  go = icmp ult c, n
  brif go, block2, block3
block2:
  seven = iconst.i64 7
  x = isub k, seven
  two = iconst.i64 2
  ks = ishl k, two
  y = iadd ks, a
  p = imul x, y
  five = iconst.i64 5
  c5 = imul c, five
  u = iadd c5, a
  v = isub c, b
  q = imul u, v
  pq = bxor p, q
  acc2 = iadd acc, pq
  one = iconst.i64 1
  c2 = iadd c, one
  down = iconst.i64 -3
  k2 = iadd k, down
  jump block1(c2, k2, acc2)
block3:
  return acc
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(changed);
        assert_eq!(muls(&m, "two"), 2, "{m}");
        let f = m.body(m.decls.func_by_name("two").unwrap()).unwrap();
        let entry = f.entry_block().unwrap();
        assert!(f.layout_insts().all(|(b, i)| b == entry || !matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Imul, args: [x, y] } if iconst_of(f, x).is_none() && iconst_of(f, y).is_none())), "{m}");
        same(&orig, &m, "two");
    }

    #[test]
    fn narrow_products_wrap_the_same() {
        // `i32` products of `k * 0x9e3779b9` and `k + 0x7fffffff`, stepping by 0x10001.
        let src = r#"
func @narrow(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  k0 = trunc.i32 a
  z32 = iconst.i32 0
  jump block1(zero, k0, z32)
block1(c: i64, k: i32, acc: i32):
  go = icmp ult c, n
  brif go, block2, block3
block2:
  g = iconst.i32 0x9e3779b9
  x = imul k, g
  big = iconst.i32 0x7fffffff
  y = iadd k, big
  p = imul x, y
  acc2 = bxor acc, p
  one = iconst.i64 1
  c2 = iadd c, one
  st = iconst.i32 0x10001
  k2 = iadd k, st
  jump block1(c2, k2, acc2)
block3:
  r = uext.i64 acc
  return r
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(changed);
        same(&orig, &m, "narrow");
    }

    #[test]
    fn products_it_leaves_alone() {
        // Of two counters (`k * c`), with a value the loop loads, and more
        // than two products in one loop.
        let src = r#"
data @mem local rodata align 8 = "0102030405060708"
func @mixed(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, a, zero)
block1(c: i64, k: i64, acc: i64):
  go = icmp ult c, n
  brif go, block2, block3
block2:
  p = imul k, c
  base = symbol_addr @mem
  w = load.i64 notrap base
  x = iadd c, w
  q = imul x, c
  pq = bxor p, q
  acc2 = iadd acc, pq
  one = iconst.i64 1
  c2 = iadd c, one
  k2 = iadd k, one
  jump block1(c2, k2, acc2)
block3:
  return acc
}
func @three(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(c: i64, acc: i64):
  go = icmp ult c, n
  brif go, block2, block3
block2:
  x = iadd c, a
  y = iadd c, b
  p = imul x, y
  q = imul x, x
  r = imul y, y
  s1 = iadd p, q
  s2 = iadd s1, r
  acc2 = iadd acc, s2
  one = iconst.i64 1
  c2 = iadd c, one
  jump block1(c2, acc2)
block3:
  return acc
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(!changed, "{m}");
        assert_eq!((muls(&m, "mixed"), muls(&m, "three")), (2, 3));
        same(&orig, &m, "mixed");
        same(&orig, &m, "three");
    }

    #[test]
    fn unit_slope_simplifies_mul_one_and_add_zero() {
        let src = r#"
func @unit(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(c: i64, acc: i64):
  go = icmp ult c, n
  brif go, block2, block3
block2:
  x = iadd c, a
  one = iconst.i64 1
  y = iadd x, one
  p = imul x, y
  acc2 = iadd acc, p
  c2 = iadd c, one
  jump block1(c2, acc2)
block3:
  return acc
}
"#;
        let (orig, m, changed) = opt(src);
        assert!(changed, "{m}");
        assert_eq!(muls(&m, "unit"), 1, "only initial m0 = x0*y0 should remain, no imul by 1:\n{m}");
        let f = m.bodies[m.decls.func_by_name("unit").unwrap().index()].as_ref().unwrap();
        for (_, i) in f.layout_insts() {
            if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(i) {
                assert!(
                    iconst_of(f, x).is_none_or(|(_, k)| k != 0) && iconst_of(f, y).is_none_or(|(_, k)| k != 0),
                    "polyiv must not emit identity iadd by 0:\n{f}"
                );
            }
        }
        same(&orig, &m, "unit");
    }
}
