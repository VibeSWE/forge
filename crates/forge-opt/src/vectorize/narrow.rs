//! Pair the low halves of two consecutive parts before emitting either.
//! With VF=2 and UF=2 a scalar value uniquely identifies the ordered pair
//! (value in part 0, value in part 1). Walking back from the single store
//! therefore matches identical operations by construction, including shared
//! subexpressions. Only the two loads at each narrowing need separate parts.

use super::*;
use BinaryOp::*;
use VecShape::I32x4;

const MAX_DEPTH: usize = 20;
const MAX_PAIRS: usize = 32;

#[derive(Clone, Copy)]
enum Pair {
    Loads,
    Splat,
    Lane,
    Words { src: Value, high: bool },
    Sign(Value),
    Refinement { mag: Value, shift: Value, flag: Value },
}

pub(super) struct Pairs {
    nodes: FxHashMap<Value, Pair>,
}

struct Planner<'a> {
    f: &'a Function,
    plan: &'a Plan,
    uses: &'a FxHashMap<Value, u32>,
    nodes: FxHashMap<Value, Pair>,
}

pub(super) fn plan(f: &Function, p: &Plan, uses: &FxHashMap<Value, u32>) -> Option<Pairs> {
    // analyze checked the dependence distance for all four iterations.
    // Keep its memory order, guard loads and scalar epilogue. The sole
    // store joins parts [0,1] and [2,3] at consecutive addresses.
    if !p.rev.is_empty() || !p.stride2_pairs.is_empty()
        || !p.stride2_store_pairs.is_empty() || !p.strided.groups.is_empty()
    {
        return None;
    }
    let root = p.body.iter().find_map(|&i| match *f.inst(i) {
        InstData::Store { value, flags, .. } if flags.contains(MemFlags::NOTRAP) && f.value_type(value).bits() == 32 => Some(f.resolve(value)),
        _ => None,
    })?;
    let mut planner = Planner { f, plan: p, uses, nodes: FxHashMap::default() };
    planner.visit(root, 0)?;
    planner.profitable().then_some(Pairs { nodes: planner.nodes })
}

fn invariant(p: &Plan, v: Value) -> bool {
    matches!(p.kinds.get(&v), Some(Kind::Uni { stride: 0, hoist: true, .. }))
}

fn binary(f: &Function, v: Value, want: BinaryOp) -> Option<[Value; 2]> {
    let InstData::Binary { op, args } = *f.value_inst_data(v)? else { return None };
    (op == want).then(|| args.map(|a| f.resolve(a)))
}

// Instcombine can remove an explicit &31 at the shift but keep it
// on the use in the addition. Both counts depend only on the low five bits.
fn shift_count(f: &Function, v: Value) -> Value {
    match binary(f, v, Band) {
        Some([x, mask]) if f.iconst_value(mask) == Some(31) => x,
        _ => v,
    }
}

impl Planner<'_> {
    fn visit(&mut self, v: Value, depth: usize) -> Option<()> {
        let (f, p) = (self.f, self.plan);
        let kind = *p.kinds.get(&v)?;
        if f.value_type(v).bits() != 32 && kind != Kind::Mask(32) {
            return None;
        }
        if self.nodes.contains_key(&v) {
            return Some(());
        }
        if depth >= MAX_DEPTH {
            return None;
        }
        let node = if invariant(p, v) {
            Pair::Splat
        } else if matches!(kind, Kind::Vec | Kind::Mask(32)) {
            let i = f.value_inst(v)?;
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg } => {
                    let arg = f.resolve(arg);
                    let (src, high) = match binary(f, arg, Ushr) {
                        Some([x, n]) if f.iconst_value(n) == Some(32) && self.single(arg) => (x, true),
                        _ => (arg, false),
                    };
                    self.loads(src)?;
                    Pair::Words { src, high }
                }
                InstData::Binary { op: Ishl, args: [x, n] }
                    if f.iconst_value(n) == Some(31) && let Some(src) = self.sign_source(f.resolve(x)) =>
                {
                    self.loads(src)?;
                    Pair::Sign(src)
                }
                InstData::Binary { op: Ishl, args: [one, n] }
                    if f.iconst_value(one) == Some(1)
                        && let Some((mag, shift, flag)) = self.refinement(f.resolve(n)) =>
                {
                    self.visit(mag, depth + 1)?;
                    Pair::Refinement { mag, shift, flag }
                }
                // The ordinary emitter already uses four lanes for these
                // operations. Reject resizing, including masks of other widths.
                InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::Bnot | UnaryOp::Ineg | UnaryOp::UToF | UnaryOp::SToF, arg, .. }
                    if f.value_type(arg).bits() == 32 =>
                {
                    self.visit(f.resolve(arg), depth + 1)?;
                    Pair::Lane
                }
                InstData::Binary { .. } | InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::Select { .. } => {
                    for a in f.inst_args(i) {
                        self.visit(f.resolve(a), depth + 1)?;
                    }
                    Pair::Lane
                }
                _ => return None,
            }
        } else {
            return None;
        };
        self.nodes.insert(v, node);
        (self.nodes.len() <= MAX_PAIRS).then_some(())
    }

    fn loads(&mut self, src: Value) -> Option<()> {
        if self.plan.kinds.get(&src) != Some(&Kind::Vec)
            || !matches!(self.f.value_inst_data(src), Some(InstData::Load { ty: Type::I64, .. }))
        {
            return None;
        }
        self.nodes.insert(src, Pair::Loads);
        Some(())
    }

    fn single(&self, v: Value) -> bool {
        self.uses.get(&v) == Some(&1)
    }

    fn sign_source(&self, x: Value) -> Option<Value> {
        let f = self.f;
        let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg } = *f.value_inst_data(x)? else { return None };
        let [src, n] = binary(f, arg, Ushr)?;
        (self.single(x) && self.single(f.resolve(arg)) && f.iconst_value(n) == Some(63)).then_some(src)
    }

    // Match l + (q & !(m >> l)) in either operand order. Only replace
    // single-use intermediates, so the two masks displace both shift chains.
    fn refinement(&self, n: Value) -> Option<(Value, Value, Value)> {
        let (f, p) = (self.f, self.plan);
        let [a, b] = binary(f, n, Iadd)?;
        let (shift, add) = if invariant(p, a) { (a, b) } else { (b, a) };
        let [x, y] = binary(f, add, Band)?;
        let (flag, inv) = if invariant(p, x) { (x, y) } else { (y, x) };
        let InstData::Unary { op: UnaryOp::Bnot, arg, .. } = *f.value_inst_data(inv)? else { return None };
        let [mag, count] = binary(f, arg, Ushr)?;
        (shift_count(f, shift) == shift_count(f, count)
            && invariant(p, count) && invariant(p, shift) && invariant(p, flag)
            && crate::instcombine::umax_of(f, flag, 0) <= 1
            && [n, add, inv, f.resolve(arg)].into_iter().all(|v| self.single(v)))
            .then_some((mag, shift, flag))
    }

    fn profitable(&self) -> bool {
        // Count each pair once. Charge setup instructions and an extra
        // instruction per new live mask, even for a single vector trip.
        // Conservatively budget registers as if all results overlapped.
        let (mut separate, mut packed) = (0, 0);
        let mut regs = self.nodes.len();
        for (&v, &node) in &self.nodes {
            match node {
                Pair::Loads => regs += 1,
                Pair::Splat => {}
                Pair::Lane if matches!(self.f.value_inst_data(v), Some(InstData::Unary { op: UnaryOp::Bitcast, .. })) => {}
                Pair::Words { .. } | Pair::Lane => {
                    separate += 2;
                    packed += 1;
                }
                Pair::Sign(_) => {
                    separate += 2 * 3; // right shift, truncate, left shift
                    packed += 2 + 1 + 1; // unzip and AND, constant, live mask
                    regs += 2;
                }
                Pair::Refinement { .. } => {
                    separate += 2 * 5; // right shift, NOT, AND, add, left shift
                    // AND, compare, select. Preheader: one, add, two shifts and two splats.
                    packed += 3 + 6 + 2;
                    regs += 5; // two masks, zero, intersection and predicate
                }
            }
        }
        packed < separate && regs <= MAX_UF_REGS
    }
}

impl Pairs {
    pub(super) fn emit(&self, f: &mut Function, em: &mut Emitter) {
        debug_assert_eq!((em.plan.vf(), em.uf), (2, 2));
        for &i in &em.plan.body {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i) {
                let a = em.uni(f, addr, Ctx::Body);
                let v = em.vec(f, value, 0);
                em.emit_store_lanes(f, flags.widened(), v, a, offset, 128);
                continue;
            }
            if f.num_results(i) != 1 {
                continue;
            }
            let v = f.first_result(i);
            let Some(&node) = self.nodes.get(&v) else { continue };
            let packed = match node {
                Pair::Splat => continue,
                Pair::Loads => {
                    em.emit_vec_inst(f, i, 0..2);
                    continue;
                }
                Pair::Lane => {
                    em.emit_vec_inst(f, i, 0..1);
                    continue;
                }
                Pair::Words { src, high } => words(f, em, src, high),
                Pair::Sign(src) => {
                    let hi = words(f, em, src, true);
                    let mask = em.vsplat_const(f, I32x4, 1 << 31);
                    push(f, &mut em.vb_insts, InstData::VBinary { op: Band, shape: I32x4, args: [hi, mask] }, Type::V128)
                }
                Pair::Refinement { mag, shift, flag } => refinement(f, em, mag, shift, flag),
            };
            let mut parts = [Value::INVALID; MAX_UF];
            parts[0] = packed;
            em.vecs.insert(v, parts);
        }
    }
}

fn words(f: &mut Function, em: &mut Emitter, src: Value, high: bool) -> Value {
    // In little-endian lane order the low words are 0,2 then 4,6.
    let [a, b, ..] = em.vecs[&src];
    let idx = lane_shuffle(if high { [1, 3, 5, 7] } else { [0, 2, 4, 6] });
    push(f, &mut em.vb_insts, InstData::Shuffle { args: [a, b], idx }, Type::V128)
}

fn refinement(f: &mut Function, em: &mut Emitter, mag: Value, shift: Value, flag: Value) -> Value {
    // Let k = l mod 32. Only bit zero of !(m >> l) survives q <= 1.
    // Thus add 0 if bit k is set, and q otherwise. Scalar IR shifts
    // also reduce the count mod 32, so l=31, q=1 gives alt=1, even
    // when the original shift count or the addition itself wraps.
    let l = em.uni(f, shift, Ctx::Hoist);
    let q = em.uni(f, flag, Ctx::Hoist);
    let one = konst(f, &mut em.vph_insts, Type::I32, 1);
    let sum = push(f, &mut em.vph_insts, InstData::Binary { op: Iadd, args: [l, q] }, Type::I32);
    let mut mask = |n| {
        let arg = push(f, &mut em.vph_insts, InstData::Binary { op: Ishl, args: [one, n] }, Type::I32);
        push(f, &mut em.vph_insts, InstData::Splat { shape: I32x4, arg }, Type::V128)
    };
    let base = mask(l);
    let alt = mask(sum);
    let m = em.vec(f, mag, 0);
    let zero = em.vconst(f, 0);
    let bit = push(f, &mut em.vb_insts, InstData::VBinary { op: Band, shape: I32x4, args: [m, base] }, Type::V128);
    let has = push(f, &mut em.vb_insts, InstData::VIcmp { cc: IntCC::Ne, shape: I32x4, args: [bit, zero] }, Type::V128);
    push(f, &mut em.vb_insts, InstData::VSelect { args: [has, base, alt] }, Type::V128)
}
