//! Lower the vectorizer's fully used three- and four-field 32-bit
//! deinterleaves. The permutation is bitwise, so this works for integer
//! and float records.
//!
//! Three fields always become LD3.4S. Four fields first look at what
//! consumes them. Q-form LD4.4S is no faster than the two LDP and eight
//! ZIPs it replaces on current cores, and slower on short loops and on a
//! plain AoS to SoA split, so it is chosen only in a size-optimized
//! function, where it saves code. Common arithmetic on the fields is
//! instead computed from the four row loads with half the shuffles or none
//! (see [`Recipe`]). Everything else keeps the generic shuffles.
use super::*;

pub(super) struct Strided {
    pub(super) anchor: Inst,
    /// Position of `anchor` in its block.
    pos: usize,
    kind: Kind,
}

enum Kind {
    /// LD3/LD4.4S at `addr + offset` into the fields `out`.
    Load { addr: Value, offset: i32, out: SmallVec<[Value; 4]> },
    /// The four 16-byte rows stay ordinary loads (paired into LDP);
    /// `recipe` computes the consumers of the fields from them.
    Rows { rows: [Value; 4], recipe: Recipe },
}

/// A first-level shuffle of two rows `r, s` (records `A` and `B`) that
/// gives `[A.x, A.y, B.x, B.y]` for a pair of fields `x < y`: `uzp1`/`uzp2`
/// of the 32-bit lanes for fields `(0, 2)`/`(1, 3)`, of the 64-bit halves
/// for `(0, 1)`/`(2, 3)`. Its complement (the other `uzp`) gives the
/// other two fields in the same layout.
#[derive(Clone, Copy)]
struct Half {
    op: VecOp3,
    size: u8,
}

impl Half {
    fn of(x: usize, y: usize) -> Option<Half> {
        Some(match (x, y) {
            (0, 2) => Half { op: VecOp3::Uzp1, size: 2 },
            (1, 3) => Half { op: VecOp3::Uzp2, size: 2 },
            (0, 1) => Half { op: VecOp3::Uzp1, size: 3 },
            (2, 3) => Half { op: VecOp3::Uzp2, size: 3 },
            _ => return None,
        })
    }

    fn complement(self) -> Half {
        Half { op: if self.op == VecOp3::Uzp1 { VecOp3::Uzp2 } else { VecOp3::Uzp1 }, ..self }
    }
}

/// How a [`Kind::Rows`] plan computes its outputs from the rows `r0..r3`
/// (records `A..D`). Each output lane depends on the same record as in
/// the generic lowering, and every floating-point operation keeps its
/// operands and their order.
enum Recipe {
    /// `root` combines the four fields of each record with one associative
    /// and commutative integer `op` (any tree shape): `op(op(r0, r1),
    /// op(r2, r3))` with the pairwise form of `op`, no shuffle.
    Reduce { op: VecOp3, root: Value },
    /// `root = op2(op1(a, b), op1(c, d))` for fields `a, b, c, d`. Rows
    /// `p = [A.a, A.c, B.a, B.c]` and `q = [A.b, A.d, B.b, B.d]` give
    /// `m = op1(p, q) = [A.ab, A.cd, B.ab, B.cd]`, or straight `op1p(r0, r1)`
    /// when `direct`. Then `root = op2p(m01, m23)`, or
    /// `op2(uzp1(m01, m23), uzp2(m01, m23))` without a pairwise `op2`.
    Tree { p: Half, q: Half, op1: VecOp3, direct: bool, op2: VecOp3, pairwise: bool, size: u8, root: Value },
    /// `pair = op(a, b)` for a pairwise `op`: `op_p(half(r0, r1), half(r2,
    /// r3))`. The other two fields are output as they are: `uzp1`/`uzp2`
    /// of the complementary halves.
    Pair { half: Half, op: VecOp3, pair: Value, rest: [Value; 2] },
}

fn available(f: &Function, c: &LowerCtx, b: Block, i: Inst) -> bool {
    c.inst_block[i.index()] == b.0 && !c.fused[i.index()] && c.hoist_to[i.index()] == NONE
        && !c.sink_cold[i.index()] && f.resolve(f.first_result(i)) == f.first_result(i)
}

/// Walk back exactly three shuffles: a permutation of `mid`, which
/// combines `lo` and one load, where `lo` combines the other two loads.
/// Return the field number and the instructions that produce it.
fn field(f: &Function, c: &LowerCtx, b: Block, loads: [Value; 3], last: Inst) -> Option<(usize, [Inst; 3])> {
    let shuffle = |i: Inst| {
        let InstData::Shuffle { args, idx } = *f.inst(i) else { return None };
        available(f, c, b, i).then(|| (args.map(|v| f.resolve(v)), idx))
    };
    let ([x, y], top) = shuffle(last)?;
    if x != y || c.uses[x.index()] != 2 || c.uses[f.first_result(last).index()] == 0 {
        return None;
    }
    let mid = f.value_inst(x)?;
    let (pair, mix) = shuffle(mid)?;
    let direct = pair.iter().position(|v| loads.contains(v))?;
    let other = pair[1 - direct];
    if c.uses[other.index()] != 1 {
        return None;
    }
    let lo = f.value_inst(other)?;
    let (bottom, pick) = shuffle(lo)?;
    let base = |v| loads.iter().position(|&q| q == v).map(|k| 16 * k);
    let bases = [base(bottom[0])?, base(bottom[1])?];
    let third = base(pair[direct])?;
    // Compose byte indices back to the original 48 bytes. Checking every
    // byte also proves that all three loads are distinct inputs to the chain.
    let source = |j: usize| {
        let i = top[j] as usize;
        let m = mix[i & 15] as usize;
        if i >= 32 || m >= 32 {
            return None;
        }
        if m / 16 == direct {
            Some(third + m % 16)
        } else {
            let k = pick[m % 16] as usize;
            Some(bases.get(k / 16)? + k % 16)
        }
    };
    let field = source(0)? / 4;
    if field >= 3 || !(0..16).all(|j| source(j) == Some(12 * (j / 4) + 4 * field + j % 4)) {
        return None;
    }
    Some((field, [lo, mid, last]))
}

struct LoadGroup<const N: usize> {
    loads: [Value; N],
    mem: [Inst; N],
    addr: Value,
    offset: i32,
    end: usize,
}

// Match an exact contiguous footprint at the first load. The remaining
// loads must be the next effects, so the widened operation cannot cross
// a store, a trap, or an unrelated read.
fn match_loads<const N: usize>(f: &Function, c: &LowerCtx, b: Block, insts: &[Inst], uses: u32) -> Option<LoadGroup<N>> {
    let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(insts[0]) else { return None };
    if flags.contains(MemFlags::VOLATILE) || !flags.contains(MemFlags::NOTRAP) {
        return None;
    }
    let addr = f.resolve(addr);
    let mut rest = insts.iter().copied().enumerate();
    let mut loads = [Value::INVALID; N];
    let mut mem = [Inst::INVALID; N];
    let mut end = 0;
    for k in 0..N {
        let (pos, i) = rest.find(|&(_, i)| {
            let d = f.inst(i);
            !d.is_pure() || d.reads_memory() || d.writes_memory()
        })?;
        let InstData::Load { ty: Type::V128, flags: fl, addr: p, offset: off } = *f.inst(i) else { return None };
        if fl != flags || off != offset.checked_add(16 * k as i32)? || f.resolve(p) != addr || !available(f, c, b, i) {
            return None;
        }
        loads[k] = f.first_result(i);
        if c.uses[loads[k].index()] != uses {
            return None;
        }
        mem[k] = i;
        end = pos + 1;
    }
    Some(LoadGroup { loads, mem, addr, offset, end })
}

fn match_ld3(f: &Function, c: &mut LowerCtx, b: Block, insts: &[Inst]) -> Option<Kind> {
    let LoadGroup { loads, mem, addr, offset, end } = match_loads::<3>(f, c, b, insts, 3)?;
    let mut out = [Value::INVALID; 3];
    let mut chains = [[Inst::INVALID; 3]; 3];
    for &last in &insts[end..] {
        let Some((k, chain)) = field(f, c, b, loads, last) else { continue };
        if out[k] != Value::INVALID {
            return None;
        }
        out[k] = f.first_result(last);
        chains[k] = chain;
        if !out.contains(&Value::INVALID) {
            // Each chain consumes each load once. The exact use counts of
            // lo and mid exclude sharing. Only the final results stay live.
            for [lo, mid, last] in chains {
                c.fused[last.index()] = true;
                for i in [lo, mid] {
                    c.fused[i.index()] = true;
                    c.uses[f.first_result(i).index()] = 0;
                }
            }
            for &i in &mem[1..] {
                c.fused[i.index()] = true;
                c.uses[f.first_result(i).index()] = 0;
            }
            // Leave the anchor live for backward selection. Its original
            // base operand already dominates it, even at a nonzero offset.
            return Some(Kind::Load { addr, offset, out: out.into_iter().collect() });
        }
    }
    None
}

// The regular four-field deinterleave uses two shuffles for each pair
// of fields, then two output shuffles that share those intermediates.
// Compose two levels back to the four original loads. Check every byte
// rather than depending on the order of the shuffle operands.
fn field4(f: &Function, c: &LowerCtx, b: Block, loads: [Value; 4], last: Inst) -> Option<(usize, [Inst; 2])> {
    let InstData::Shuffle { args, idx } = *f.inst(last) else { return None };
    if !available(f, c, b, last) || c.uses[f.first_result(last).index()] == 0 {
        return None;
    }
    let mut mids = [Inst::INVALID; 2];
    let mut picks = [[0; 16]; 2];
    let mut bases = [[0; 2]; 2];
    for (k, v) in args.into_iter().map(|v| f.resolve(v)).enumerate() {
        let i = f.value_inst(v)?;
        let InstData::Shuffle { args, idx } = *f.inst(i) else { return None };
        if !available(f, c, b, i) || c.uses[v.index()] != 2 {
            return None;
        }
        mids[k] = i;
        picks[k] = idx;
        for (a, v) in args.into_iter().enumerate() {
            bases[k][a] = 16 * loads.iter().position(|&q| q == f.resolve(v))?;
        }
    }
    let source = |j: usize| {
        let top = usize::from(idx[j]);
        let inner = usize::from(*picks.get(top / 16)?.get(top % 16)?);
        Some(*bases.get(top / 16)?.get(inner / 16)? + inner % 16)
    };
    let field = source(0)? / 4;
    if field >= 4 || !(0..16).all(|j| source(j) == Some(16 * (j / 4) + 4 * field + j % 4)) {
        return None;
    }
    Some((field, mids))
}

/// A complete four-field deinterleave: the fields `out` (by field number)
/// are the shuffles `finals` of the intermediates `mids`, which read only
/// the loads `mem`. Nothing else reads the loads or the intermediates.
struct Group4 {
    loads: [Value; 4],
    mem: [Inst; 4],
    addr: Value,
    offset: i32,
    out: [Value; 4],
    finals: [Inst; 4],
    mids: [Inst; 4],
}

fn match_group4(f: &Function, c: &LowerCtx, b: Block, insts: &[Inst]) -> Option<Group4> {
    let LoadGroup { loads, mem, addr, offset, end } = match_loads::<4>(f, c, b, insts, 2)?;
    let mut out = [Value::INVALID; 4];
    let mut finals = [Inst::INVALID; 4];
    let mut mids = SmallVec::<[(Inst, u8); 4]>::new();
    for &last in &insts[end..] {
        let Some((k, pair)) = field4(f, c, b, loads, last) else { continue };
        if out[k] != Value::INVALID {
            return None;
        }
        out[k] = f.first_result(last);
        finals[k] = last;
        for i in pair {
            if let Some((_, n)) = mids.iter_mut().find(|(prior, _)| *prior == i) {
                *n += 1;
            } else {
                mids.push((i, 1));
            }
        }
        if !out.contains(&Value::INVALID) {
            // Exact use counts exclude extra consumers of the loads or
            // intermediates; only the four final field values stay live.
            if mids.len() != 4 || mids.iter().any(|&(_, n)| n != 2) {
                return None;
            }
            let mids = [mids[0].0, mids[1].0, mids[2].0, mids[3].0];
            return Some(Group4 { loads, mem, addr, offset, out, finals, mids });
        }
    }
    None
}

/// The lane-wise vector instruction of `op` on 32-bit lanes that these
/// recipes may move: no other lowering would have fused into it. Also
/// whether its operands commute exactly. Float operands never do: with
/// two NaN operands AArch64 returns the first one, or the first signaling
/// NaN (quieted) when either is signaling, so they must never be swapped.
fn simple_op(op: BinaryOp, shape: VecShape) -> Option<(VecOp3, bool)> {
    use BinaryOp::*;
    Some(match (op, shape) {
        (Iadd, VecShape::I32x4) => (VecOp3::Add, true),
        (Isub, VecShape::I32x4) => (VecOp3::Sub, false),
        (Imul, VecShape::I32x4) => (VecOp3::Mul, true),
        (Band, VecShape::I32x4) => (VecOp3::And, true),
        (Bor, VecShape::I32x4) => (VecOp3::Orr, true),
        (Bxor, VecShape::I32x4) => (VecOp3::Eor, true),
        (Smin, VecShape::I32x4) => (VecOp3::Smin, true),
        (Smax, VecShape::I32x4) => (VecOp3::Smax, true),
        (Umin, VecShape::I32x4) => (VecOp3::Umin, true),
        (Umax, VecShape::I32x4) => (VecOp3::Umax, true),
        (Fadd, VecShape::F32x4) => (VecOp3::Fadd, false),
        (Fsub, VecShape::F32x4) => (VecOp3::Fsub, false),
        (Fmul, VecShape::F32x4) => (VecOp3::Fmul, false),
        (Fdiv, VecShape::F32x4) => (VecOp3::Fdiv, false),
        _ => return None,
    })
}

/// A lane-wise binary instruction in `b` that may be computed elsewhere.
fn vbinary(f: &Function, c: &LowerCtx, b: Block, i: Inst) -> Option<(BinaryOp, VecShape, [Value; 2])> {
    let InstData::VBinary { op, shape, args } = *f.inst(i) else { return None };
    (available(f, c, b, i) && simple_op(op, shape).is_some()).then(|| (op, shape, args.map(|v| f.resolve(v))))
}

/// The only user of `v`, which must be in `insts` (the rest of the block).
fn sole_user(f: &Function, c: &LowerCtx, insts: &[Inst], v: Value) -> Option<Inst> {
    if c.uses[v.index()] != 1 {
        return None;
    }
    insts.iter().copied().find(|&i| {
        let mut hit = false;
        f.for_each_arg(i, |a| hit |= f.resolve(a) == v);
        hit
    })
}

/// The integer root of all four fields under one associative and
/// commutative `op`, in any tree shape, and its three nodes.
fn match_reduce(f: &Function, c: &LowerCtx, b: Block, g: &Group4, rest: &[Inst]) -> Option<(Recipe, [Inst; 3])> {
    let (op, shape, _) = vbinary(f, c, b, sole_user(f, c, rest, g.out[0])?)?;
    let pop = vec::pairwise_op(op, shape).filter(|_| shape == VecShape::I32x4)?;
    let mut tops: SmallVec<[Value; 4]> = g.out.into_iter().collect();
    let mut nodes = SmallVec::<[Inst; 3]>::new();
    for &i in rest {
        let Some((o, s, [x, y])) = vbinary(f, c, b, i) else { continue };
        if o != op || s != shape || x == y || !tops.contains(&x) || !tops.contains(&y) {
            continue;
        }
        if c.uses[x.index()] != 1 || c.uses[y.index()] != 1 {
            return None;
        }
        tops.retain(|t| *t != x && *t != y);
        tops.push(f.first_result(i));
        nodes.push(i);
        if nodes.len() == 3 {
            return Some((Recipe::Reduce { op: pop, root: tops[0] }, [nodes[0], nodes[1], nodes[2]]));
        }
    }
    None
}

/// `root = op2(op1(a, b), op1(c, d))` over the four fields, and its nodes.
fn match_tree(f: &Function, c: &LowerCtx, b: Block, g: &Group4, rest: &[Inst]) -> Option<(Recipe, [Inst; 3])> {
    let field = |v: Value| g.out.iter().position(|&o| o == v);
    let n1 = sole_user(f, c, rest, g.out[0])?;
    let (op1, shape, [a, b1]) = vbinary(f, c, b, n1)?;
    let (vop1, comm1) = simple_op(op1, shape)?;
    let root = sole_user(f, c, rest, f.first_result(n1))?;
    let (op2, s2, [u, v]) = vbinary(f, c, b, root)?;
    let (vop2, comm2) = simple_op(op2, s2)?;
    let first = u == f.first_result(n1);
    let n2 = f.value_inst(if first { v } else { u })?;
    let (o, s, [c1, d]) = vbinary(f, c, b, n2)?;
    if s2 != shape || o != op1 || s != shape || n2 == n1 || c.uses[f.first_result(n2).index()] != 1 {
        return None;
    }
    let ab = [field(a)?, field(b1)?];
    let cd = [field(c1)?, field(d)?];
    let mut seen = [false; 4];
    for k in ab.into_iter().chain(cd) {
        if seen[k] || c.uses[g.out[k].index()] != 1 {
            return None;
        }
        seen[k] = true;
    }
    // The operands of `root` in order, the operands of each node in
    // order; swapped only where the operation commutes exactly.
    let (lo, hi) = if first { (ab, cd) } else { (cd, ab) };
    let size = vec::esize(shape);
    let pairwise = vec::pairwise_op(op2, shape);
    let direct_op = vec::pairwise_op(op1, shape);
    let mut best: Option<Recipe> = None;
    for (x, y) in [(lo, hi), (hi, lo)].into_iter().take(1 + usize::from(comm2)) {
        for sx in 0..1 + usize::from(comm1) {
            for sy in 0..1 + usize::from(comm1) {
                let [xa, xb] = if sx == 0 { x } else { [x[1], x[0]] };
                let [ya, yb] = if sy == 0 { y } else { [y[1], y[0]] };
                // `p` holds the first operands of both nodes, `q` the second.
                let (Some(p), Some(q)) = (Half::of(xa, ya), Half::of(xb, yb)) else { continue };
                let direct = [xa, xb, ya, yb] == [0, 1, 2, 3] && direct_op.is_some();
                if best.is_some() && !direct {
                    continue;
                }
                best = Some(Recipe::Tree {
                    p,
                    q,
                    op1: if direct { direct_op? } else { vop1 },
                    direct,
                    op2: pairwise.unwrap_or(vop2),
                    pairwise: pairwise.is_some(),
                    size,
                    root: f.first_result(root),
                });
            }
        }
    }
    Some((best?, [n1, n2, root]))
}

/// A pairwise operation on two fields whose other two fields stay plain.
fn match_pair(f: &Function, c: &LowerCtx, b: Block, g: &Group4, rest: &[Inst]) -> Option<(Recipe, Inst)> {
    let field = |v: Value| g.out.iter().position(|&o| o == v);
    for k in 0..4 {
        let Some(n) = sole_user(f, c, rest, g.out[k]) else { continue };
        let Some((op, shape, [x, y])) = vbinary(f, c, b, n) else { continue };
        let Some(pop) = vec::pairwise_op(op, shape) else { continue };
        let (Some(a), Some(b2)) = (field(x), field(y)) else { continue };
        if a == b2 || c.uses[g.out[a].index()] != 1 || c.uses[g.out[b2].index()] != 1 {
            continue;
        }
        let Some((_, comm)) = simple_op(op, shape) else { continue };
        let half = Half::of(a, b2).or_else(|| if comm { Half::of(b2, a) } else { None });
        let Some(half) = half else { continue };
        let mut rest_fields = (0..4).filter(|&j| j != a && j != b2);
        let (c0, c1) = (rest_fields.next()?, rest_fields.next()?);
        return Some((Recipe::Pair { half, op: pop, pair: f.first_result(n), rest: [g.out[c0], g.out[c1]] }, n));
    }
    None
}

fn match_four_fields(f: &Function, c: &mut LowerCtx, b: Block, insts: &[Inst], pos: usize) -> Option<(usize, Inst, Kind)> {
    let g = match_group4(f, c, b, insts)?;
    let block = f.block_insts(b);
    let rest = &block[pos..];
    let kill = |c: &mut LowerCtx, i: Inst| {
        c.fused[i.index()] = true;
        c.uses[f.first_result(i).index()] = 0;
    };
    if f.opt_size != OptSize::None {
        // Only the four final field values stay live.
        for i in g.finals {
            c.fused[i.index()] = true;
        }
        for i in g.mids.into_iter().chain(g.mem[1..].iter().copied()) {
            kill(c, i);
        }
        let out = g.out.into_iter().collect();
        return Some((pos, g.mem[0], Kind::Load { addr: g.addr, offset: g.offset, out }));
    }
    // The fields are all computed at the first of the final shuffles:
    // after the four loads, before any user of a field.
    let anchor = *g.finals.iter().min_by_key(|&&i| block[pos..].iter().position(|&j| j == i))?;
    let at = pos + rest.iter().position(|&j| j == anchor)?;
    let (recipe, internal, outputs): (Recipe, SmallVec<[Inst; 7]>, SmallVec<[Value; 3]>) =
        if let Some((r, [n0, n1, root])) = match_reduce(f, c, b, &g, rest).or_else(|| match_tree(f, c, b, &g, rest)) {
            let mut internal: SmallVec<[Inst; 7]> = g.finals.into_iter().collect();
            internal.extend([n0, n1]);
            (r, internal, [f.first_result(root)].into_iter().collect())
        } else if let Some((r, n)) = match_pair(f, c, b, &g, rest) {
            let Recipe::Pair { rest: plain, .. } = r else { unreachable!() };
            let internal = g.finals.into_iter().filter(|&i| !plain.contains(&f.first_result(i))).collect();
            (r, internal, [f.first_result(n), plain[0], plain[1]].into_iter().collect())
        } else {
            return None;
        };
    // The recipe reads the rows in place of these shuffles. The row loads
    // keep their use count of 2: a nonzero count keeps them live, and one
    // above 1 keeps any single-use load folder (LD1R, for one) from taking
    // a row.
    for i in g.mids {
        kill(c, i);
    }
    // Leave the anchor live so that backward selection reaches it.
    for i in internal.into_iter().filter(|&i| i != anchor) {
        kill(c, i);
    }
    for v in outputs {
        let i = f.value_inst(v)?;
        if i != anchor {
            c.fused[i.index()] = true;
        } else {
            // A plain field of a pair can be the anchor. Its consumers must
            // not fuse it either: that would read the removed intermediate
            // shuffles and skip the anchor, so the plan would never be
            // lowered. One extra use fails every exact use count check.
            c.uses[v.index()] += 1;
        }
    }
    Some((at, anchor, Kind::Rows { rows: g.loads, recipe }))
}

pub(super) fn recognize(f: &Function, c: &mut LowerCtx, b: Block) -> Vec<Strided> {
    let mut plans = Vec::new();
    let insts = f.block_insts(b);
    if c.fast || f.ptr_32 || insts.len() < 13 {
        return plans;
    }
    // A part takes 12 instructions. Allow interleaving with nearby work
    // but bound the search per load even in large unrolled blocks.
    const WINDOW: usize = 64;
    for pos in 0..insts.len() - 12 {
        let inst = insts[pos];
        if !matches!(f.inst(inst), InstData::Load { ty: Type::V128, .. }) {
            continue;
        }
        let window = &insts[pos..insts.len().min(pos + WINDOW)];
        let plan = match c.uses[f.first_result(inst).index()] {
            3 => match_ld3(f, c, b, window).map(|kind| Strided { anchor: inst, pos, kind }),
            2 => match_four_fields(f, c, b, window, pos).map(|(pos, anchor, kind)| Strided { anchor, pos, kind }),
            _ => None,
        };
        plans.extend(plan);
    }
    // Lowering runs backward and takes plans from the end.
    plans.sort_by_key(|p| p.pos);
    plans
}

impl Lower<'_> {
    pub(super) fn lower_strided(&mut self, p: Strided) {
        match p.kind {
            Kind::Load { addr, offset, out } => self.lower_strided_load(p.anchor, addr, offset, &out),
            Kind::Rows { rows, recipe } => self.lower_strided_rows(rows, recipe),
        }
    }

    fn lower_strided_load(&mut self, anchor: Inst, addr: Value, offset: i32, out: &[Value]) {
        // VecLdSt models all registers in the fixed tuple as physical defs.
        const FIRST: u8 = 28;
        let word = match out.len() {
            3 => 0x4c40_4800, // LD3.4S
            4 => 0x4c40_0800, // LD4.4S
            _ => unreachable!(),
        };
        debug_assert!(crate::inst::ldst_valid(word) && usize::from(crate::inst::ldst_regs(word)) == out.len());
        // Only one of the original address uses remains.
        for _ in 1..out.len() {
            self.consume(addr);
        }
        let rn = self.addr_reg(addr, i64::from(offset), 16, anchor);
        self.emit(MInst::VecLdSt { word, rn, first: FIRST });
        for (k, &v) in out.iter().enumerate() {
            let rd = self.vreg(v);
            self.emit(MInst::VMov { rd, rn: vr(FIRST + k as u8) });
        }
    }

    fn lower_strided_rows(&mut self, rows: [Value; 4], recipe: Recipe) {
        let r = rows.map(|v| self.reg(v));
        // One instruction on each pair of rows: records A, B and C, D.
        let both = |s: &mut Self, op: VecOp3, size: u8| [s.vec_tmp(op, size, r[0], r[1]), s.vec_tmp(op, size, r[2], r[3])];
        match recipe {
            Recipe::Reduce { op, root } => {
                let [lo, hi] = both(self, op, 2);
                self.vec_out(root, op, 2, lo, hi);
            }
            Recipe::Tree { p, q, op1, direct, op2, pairwise, size, root } => {
                let m = if direct {
                    both(self, op1, size)
                } else {
                    let [p0, p1] = both(self, p.op, p.size);
                    let [q0, q1] = both(self, q.op, q.size);
                    [self.vec_tmp(op1, size, p0, q0), self.vec_tmp(op1, size, p1, q1)]
                };
                if pairwise {
                    self.vec_out(root, op2, size, m[0], m[1]);
                } else {
                    let e = self.vec_tmp(VecOp3::Uzp1, 2, m[0], m[1]);
                    let o = self.vec_tmp(VecOp3::Uzp2, 2, m[0], m[1]);
                    self.vec_out(root, op2, size, e, o);
                }
            }
            Recipe::Pair { half, op, pair, rest } => {
                let [p0, p1] = both(self, half.op, half.size);
                self.vec_out(pair, op, 2, p0, p1);
                let other = half.complement();
                let [q0, q1] = both(self, other.op, other.size);
                self.vec_out(rest[0], VecOp3::Uzp1, 2, q0, q1);
                self.vec_out(rest[1], VecOp3::Uzp2, 2, q0, q1);
            }
        }
    }

    fn vec_tmp(&mut self, op: VecOp3, size: u8, rn: Reg, rm: Reg) -> Reg {
        let rd = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecRRR { op, size, rd, rn, rm });
        rd
    }

    fn vec_out(&mut self, v: Value, op: VecOp3, size: u8, rn: Reg, rm: Reg) {
        let rd = self.vreg(v);
        self.emit(MInst::VecRRR { op, size, rd, rn, rm });
    }
}
