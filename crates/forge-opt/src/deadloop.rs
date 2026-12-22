//! Removal of loops whose work is never used.
//!
//! ```text
//! h(p): x = load p            (no stores, calls, traps)
//!       brif (x == 5), b, exit(a)
//! b:    q = iadd p, 32
//!       jump h(q)             =>   entry edges jump to exit(a)
//! ```
//! A loop qualifies when it has no side effects (only pure instructions and
//! non-volatile loads), none of its values is used outside it, and all its
//! exit edges go to one block with the same arguments (defined outside the
//! loop). Rust has no forward-progress guarantee, so the loop must also
//! provably terminate. Both accepted proofs require an integer header
//! parameter advanced by the same nonzero constant on every back edge and an
//! acyclic body apart from those back edges. A header load through that
//! parameter proves termination: an endless run would read ever further away
//! from any allocation, which is undefined behavior. Alternatively, a test
//! dominating every latch can compare the parameter (or its next value) with
//! a loop-invariant bound: `!=` requires an odd step, ordered tests require a
//! unit step in the appropriate direction, and inclusive tests also require a
//! non-extreme constant bound. Every defined execution therefore leaves the
//! loop through the one exit with the same arguments. (This is syn's `Cursor`
//! walk over `None` groups whose result
//! `peek_keyword` drops; LLVM keeps it: it cannot assume progress for Rust.)

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    for _ in 0..8 {
        if !remove_one(f) && !fold_closed_form_loop(f) {
            break;
        }
        changed = true;
        remove_unreachable_blocks(f);
        resolve_aliases(f);
    }
    changed
}

fn strip(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

/// A lower bound on the number of trailing zero bits of `v` (`bits`, its
/// width, when `v` is known to be zero).
fn known_tz(f: &Function, v: Value, depth: u32) -> u32 {
    let v = strip(f, v);
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return 0;
    }
    let bits = ty.bits();
    if let Some((_, c)) = iconst_of(f, v) {
        let c = mask(ty, c);
        return if c == 0 { bits } else { c.trailing_zeros().min(bits) };
    }
    if depth == 0 {
        return 0;
    }
    let tz = |x: Value| known_tz(f, x, depth - 1);
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, y] }) => match iconst_of(f, y) {
            Some((_, k)) if k < u128::from(bits) => (tz(x) + k as u32).min(bits),
            _ => 0,
        },
        Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => (tz(x) + tz(y)).min(bits),
        Some(&InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] }) => {
            tz(x).min(tz(y))
        }
        Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] }) => tz(x).max(tz(y)),
        Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) => {
            let narrow = f.value_type(f.resolve(arg)).bits();
            let t = tz(arg);
            if t >= narrow { bits } else { t }
        }
        _ => 0,
    }
}

/// Appends the terms of `v` as a sum (`iadd` and `isub` trees flattened a
/// few levels deep), each with its sign (`true`: subtracted).
fn sum_terms(f: &Function, v: Value, neg: bool, depth: u32, out: &mut SmallVec<[(bool, Value); 8]>) {
    let v = strip(f, v);
    if depth > 0 && out.len() < 8 {
        match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                sum_terms(f, x, neg, depth - 1, out);
                sum_terms(f, y, neg, depth - 1, out);
                return;
            }
            Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                sum_terms(f, x, neg, depth - 1, out);
                sum_terms(f, y, !neg, depth - 1, out);
                return;
            }
            _ => {}
        }
    }
    out.push((neg, v));
}

/// A lower bound on the trailing zero bits of `a - b` (wrapping): the terms
/// both sides share cancel, `p + 4 * n` minus `p` leaves `4 * n`.
fn diff_tz(f: &Function, a: Value, b: Value) -> u32 {
    let mut terms: SmallVec<[(bool, Value); 8]> = SmallVec::new();
    sum_terms(f, a, false, 4, &mut terms);
    sum_terms(f, b, true, 4, &mut terms);
    let mut i = 0;
    while i < terms.len() {
        let (neg, v) = terms[i];
        if let Some(j) = (i + 1..terms.len()).find(|&j| terms[j] == (!neg, v)) {
            terms.remove(j);
            terms.remove(i);
        } else {
            i += 1;
        }
    }
    let bits = f.value_type(f.resolve(a)).bits();
    terms.iter().map(|&(_, v)| known_tz(f, v, 6)).min().unwrap_or(bits)
}

fn body_is_acyclic(f: &Function, header: Block, blocks: &[Block], in_loop: &BitSet) -> bool {
    if blocks.len() <= 1 {
        return true;
    }
    // Kahn's algorithm on the subgraph induced by `blocks`, excluding edges back to `header`.
    let mut indeg = vec![0u32; f.blocks.len()];
    for &b in blocks {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let s = edge(f, t, e).block;
            if s != header && in_loop.contains(s.index()) {
                indeg[s.index()] += 1;
            }
        }
    }
    let mut ready: SmallVec<[Block; 8]> = blocks.iter().copied().filter(|&b| indeg[b.index()] == 0).collect();
    let mut visited = 0usize;
    while let Some(b) = ready.pop() {
        visited += 1;
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let s = edge(f, t, e).block;
            if s != header && in_loop.contains(s.index()) {
                indeg[s.index()] -= 1;
                if indeg[s.index()] == 0 {
                    ready.push(s);
                }
            }
        }
    }
    visited == blocks.len()
}

fn remove_one(f: &mut Function) -> bool {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    'loops: for l in li.loops.iter().rev() {
        let h = l.header;
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // Defined in the loop.
        let mut def = BitSet::new(f.values.len());
        for &b in &l.blocks {
            for &p in f.block_params(b) {
                def.insert(p.index());
            }
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    def.insert(r.index());
                }
            }
        }
        // Side effects and exits.
        let mut exit: Option<(Block, SmallVec<[Value; 4]>)> = None;
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                let ok = match d {
                    InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
                    InstData::Trap { .. } => false,
                    InstData::Binary { op: BinaryOp::Udiv | BinaryOp::Sdiv | BinaryOp::Urem | BinaryOp::Srem, args: [_, y] } => {
                        iconst_of(f, *y).is_some_and(|(_, c)| c != 0)
                    }
                    d if d.is_terminator() => true,
                    d => !d.writes_memory() && !d.is_call() && !d.reads_memory(),
                };
                if !ok {
                    continue 'loops;
                }
            }
            let Some(t) = f.terminator(b) else { continue 'loops };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if in_loop.contains(bc.block.index()) {
                    continue;
                }
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                if args.iter().any(|a| def.contains(a.index())) {
                    continue 'loops;
                }
                match &exit {
                    None => exit = Some((bc.block, args)),
                    Some((eb, ea)) if *eb == bc.block && *ea == args => {}
                    _ => continue 'loops,
                }
            }
        }
        let Some((eb, eargs)) = exit else { continue };
        // No other use outside the loop.
        for &b in &f.layout {
            if in_loop.contains(b.index()) {
                continue;
            }
            let mut used = false;
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| used |= def.contains(f.resolve(v).index()));
            }
            if used {
                continue 'loops;
            }
        }
        // Termination: either (a) a header param advanced by a nonzero constant
        // on every back edge and used as a load address in the header, or (b) a
        // counting loop with no inner cycle whose dominating exit test compares
        // a unit/odd-stepped integer header param (or its next value) against a
        // loop-invariant bound such that the test must eventually become false.
        let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(h));
        let mut latches: SmallVec<[Block; 4]> = SmallVec::new();
        for &b in &l.blocks {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    if !latches.contains(&b) {
                        latches.push(b);
                    }
                    break;
                }
            }
        }
        let step_of = |f: &Function, v: Value, p: Value| -> Option<u128> {
            let a = strip(f, v);
            let ty = f.value_type(p);
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            match *f.value_inst_data(a)? {
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let k = if strip(f, x) == p {
                        y
                    } else if strip(f, y) == p {
                        x
                    } else {
                        return None;
                    };
                    let (_, c) = iconst_of(f, k)?;
                    let c = mask(ty, c);
                    (c != 0).then_some(c)
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if strip(f, x) == p => {
                    let (_, c) = iconst_of(f, y)?;
                    let c = mask(ty, 0u128.wrapping_sub(c));
                    (c != 0).then_some(c)
                }
                _ => None,
            }
        };
        let progress = !latches.is_empty() && params.iter().enumerate().any(|(pi, &p)| {
            let mut same_step: Option<u128> = None;
            let mut uniform_step = true;
            for &b in &l.blocks {
                let Some(t) = f.terminator(b) else { return false };
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block != h {
                        continue;
                    }
                    let Some(st) = step_of(f, f.list(bc.args)[pi], p) else { return false };
                    match same_step {
                        None => same_step = Some(st),
                        Some(prev) if prev == st => {}
                        Some(_) => uniform_step = false,
                    }
                }
            }
            let (true, Some(step)) = (uniform_step, same_step) else { return false };
            // Check that the loop body (excluding back edges to `h`) is acyclic,
            // so no inner cycle can prevent reaching the exit test on every turn.
            if !body_is_acyclic(f, h, &l.blocks, &in_loop) {
                return false;
            }
            if f.block_insts(h).iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if strip(f, addr) == p)) {
                return true;
            }
            let ty = f.value_type(p);
            let umax = mask(ty, u128::MAX);
            let smax = crate::fold::signed_max_bits(ty) as i128;
            let smin = -(smax + 1);
            // What the parameter starts from on each entry edge.
            let mut inits: SmallVec<[Value; 2]> = SmallVec::new();
            for &pred in cfg.preds(h) {
                if in_loop.contains(pred.index()) {
                    continue;
                }
                let Some(t) = f.terminator(pred) else { return false };
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block == h {
                        inits.push(f.resolve(f.list(bc.args)[pi]));
                    }
                }
            }
            // The tested value walks `init + k * step` (or one step ahead):
            // when `bound - init` is a multiple of the power of two in
            // `step`, some `k` makes it equal `bound` (modulo 2^bits), and
            // a power-of-two step reaches it without wrapping past it.
            let meets = |bound: Value, step: u128| {
                let need = step.trailing_zeros();
                !inits.is_empty() && inits.iter().all(|&init| diff_tz(f, bound, init) >= need)
            };
            let down = mask(ty, 0u128.wrapping_sub(step));
            l.blocks.iter().any(|&b| {
                if !latches.iter().all(|&lt| dt.dominates(b, lt)) {
                    return false;
                }
                let Some(t) = f.terminator(b) else { return false };
                let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
                let then_in = in_loop.contains(then_dest.block.index());
                let else_in = in_loop.contains(else_dest.block.index());
                if then_in == else_in {
                    return false;
                }
                let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else {
                    return false;
                };
                let stay_cc = if then_in { cc } else { cc.inverse() };
                let is_iv = |v: Value| {
                    let v = strip(f, v);
                    v == p || step_of(f, v, p) == Some(step)
                };
                // A constant is the same on every turn wherever it is made.
                let fixed = |v: Value| !def.contains(f.resolve(v).index()) || iconst_of(f, f.resolve(v)).is_some();
                let (stay_cc, bound) = if is_iv(x) && fixed(y) {
                    (stay_cc, f.resolve(y))
                } else if is_iv(y) && fixed(x) {
                    (stay_cc.swap(), f.resolve(x))
                } else {
                    return false;
                };
                if f.value_type(bound) != ty {
                    return false;
                }
                match stay_cc {
                    IntCC::Ne => step & 1 == 1 || meets(bound, step),
                    IntCC::Ult | IntCC::Slt => step == 1 || (step.is_power_of_two() && meets(bound, step)),
                    IntCC::Ugt | IntCC::Sgt => step == umax || (down.is_power_of_two() && meets(bound, down)),
                    IntCC::Ule => step == 1 && iconst_of(f, bound).is_some_and(|(_, c)| mask(ty, c) < umax),
                    IntCC::Sle => step == 1 && iconst_of(f, bound).is_some_and(|(_, c)| sext(ty, c) < smax),
                    IntCC::Uge => step == umax && iconst_of(f, bound).is_some_and(|(_, c)| mask(ty, c) > 0),
                    IntCC::Sge => step == umax && iconst_of(f, bound).is_some_and(|(_, c)| sext(ty, c) > smin),
                    IntCC::Eq => false,
                }
            })
        });
        if !progress {
            continue;
        }
        // Redirect the entry edges to the exit.
        let preds: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        for p in preds {
            let Some(t) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    let bc = f.block_call(eb, &eargs);
                    *edge_mut(f, t, e) = bc;
                }
            }
        }
        return true;
    }
    false
}

/// Supported integer widths for closed-form SCEV exit-value folding (`I8`, `I16`, `I32`, `I64`).
fn is_scev_ty(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
}

/// Modular inverse of `3` modulo `2^w` (Lean `inv3_concrete_widths`, Theorem 4C).
fn inv3_const(ty: Type) -> Option<u128> {
    match ty {
        Type::I8 => Some(0xab),
        Type::I16 => Some(0xaaab),
        Type::I32 => Some(0xaaaaaaab),
        Type::I64 => Some(0xaaaaaaaaaaaaaaab),
        _ => None,
    }
}

#[derive(Copy, Clone)]
enum InvVal {
    Const(u128),
    Val(Value),
}

impl InvVal {
    fn from_val(f: &Function, def: &BitSet, v: Value, ty: Type) -> Option<Self> {
        let v = f.resolve(v);
        if f.value_type(v) != ty {
            return None;
        }
        if let Some((_, c)) = iconst_of(f, v) {
            Some(Self::Const(mask(ty, c)))
        } else if !def.contains(v.index()) {
            Some(Self::Val(v))
        } else {
            None
        }
    }

    fn emit(self, f: &mut Function, ty: Type, out: &mut Vec<Inst>) -> Value {
        match self {
            Self::Const(c) => {
                let (ins, val) = make1(f, const_data(ty, mask(ty, c)).unwrap(), ty);
                out.push(ins);
                val
            }
            Self::Val(v) => v,
        }
    }
}

#[derive(Clone)]
enum SymExpr {
    Zero,
    Const(u128),
    Inv(Value),
    InitParam(usize),
    Neg(Box<SymExpr>),
    Add(Box<SymExpr>, Box<SymExpr>),
    Sub(Box<SymExpr>, Box<SymExpr>),
    Mul(Box<SymExpr>, Box<SymExpr>),
}

impl SymExpr {
    fn is_zero(&self) -> bool {
        matches!(self, Self::Zero)
    }

    fn constant(ty: Type, c: u128) -> Self {
        let m = mask(ty, c);
        if m == 0 { Self::Zero } else { Self::Const(m) }
    }

    fn neg(self, ty: Type) -> Self {
        match self {
            Self::Zero => Self::Zero,
            Self::Const(c) => Self::constant(ty, 0u128.wrapping_sub(c)),
            Self::Neg(inner) => *inner,
            other => Self::Neg(Box::new(other)),
        }
    }

    fn add(self, other: Self, ty: Type) -> Self {
        match (self, other) {
            (Self::Zero, b) | (b, Self::Zero) => b,
            (Self::Const(a), Self::Const(b)) => Self::constant(ty, a.wrapping_add(b)),
            (a, b) => Self::Add(Box::new(a), Box::new(b)),
        }
    }

    fn sub(self, other: Self, ty: Type) -> Self {
        match (self, other) {
            (a, Self::Zero) => a,
            (Self::Zero, b) => b.neg(ty),
            (Self::Const(a), Self::Const(b)) => Self::constant(ty, a.wrapping_sub(b)),
            (a, b) => Self::Sub(Box::new(a), Box::new(b)),
        }
    }

    fn mul(self, other: Self, ty: Type) -> Self {
        match (self, other) {
            (Self::Zero, _) | (_, Self::Zero) => Self::Zero,
            (Self::Const(1), b) | (b, Self::Const(1)) => b,
            (Self::Const(a), Self::Const(b)) => Self::constant(ty, a.wrapping_mul(b)),
            (a, b) => Self::Mul(Box::new(a), Box::new(b)),
        }
    }

    fn emit(&self, f: &mut Function, ty: Type, eval_params: &[Value], out: &mut Vec<Inst>) -> Value {
        match self {
            Self::Zero => {
                let (ins, v) = make1(f, const_data(ty, 0).unwrap(), ty);
                out.push(ins);
                v
            }
            Self::Const(c) => {
                let (ins, v) = make1(f, const_data(ty, mask(ty, *c)).unwrap(), ty);
                out.push(ins);
                v
            }
            Self::Inv(v) => *v,
            Self::InitParam(k) => eval_params[*k],
            Self::Neg(a) => {
                let av = a.emit(f, ty, eval_params, out);
                let (ins, v) = make1(f, InstData::Unary { op: UnaryOp::Ineg, ty, arg: av }, ty);
                out.push(ins);
                v
            }
            Self::Add(a, b) => {
                let av = a.emit(f, ty, eval_params, out);
                let bv = b.emit(f, ty, eval_params, out);
                let (ins, v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, bv] }, ty);
                out.push(ins);
                v
            }
            Self::Sub(a, b) => {
                let av = a.emit(f, ty, eval_params, out);
                let bv = b.emit(f, ty, eval_params, out);
                let (ins, v) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [av, bv] }, ty);
                out.push(ins);
                v
            }
            Self::Mul(a, b) => {
                let av = a.emit(f, ty, eval_params, out);
                let bv = b.emit(f, ty, eval_params, out);
                let (ins, v) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [av, bv] }, ty);
                out.push(ins);
                v
            }
        }
    }
}

/// Degree ≤ 2 polynomial `c0 + c1 * k + c2 * k^2` in loop iteration `k ∈ {0..n-1}`.
#[derive(Clone)]
struct Poly2 {
    c0: SymExpr,
    c1: SymExpr,
    c2: SymExpr,
}

impl Poly2 {
    fn deg(&self) -> u8 {
        if !self.c2.is_zero() {
            2
        } else if !self.c1.is_zero() {
            1
        } else {
            0
        }
    }

    fn constant(c0: SymExpr) -> Self {
        Self { c0, c1: SymExpr::Zero, c2: SymExpr::Zero }
    }

    fn neg(self, ty: Type) -> Self {
        Self { c0: self.c0.neg(ty), c1: self.c1.neg(ty), c2: self.c2.neg(ty) }
    }

    fn add(self, other: Self, ty: Type) -> Self {
        Self {
            c0: self.c0.add(other.c0, ty),
            c1: self.c1.add(other.c1, ty),
            c2: self.c2.add(other.c2, ty),
        }
    }

    fn sub(self, other: Self, ty: Type) -> Self {
        Self {
            c0: self.c0.sub(other.c0, ty),
            c1: self.c1.sub(other.c1, ty),
            c2: self.c2.sub(other.c2, ty),
        }
    }

    fn mul(self, other: Self, ty: Type) -> Option<Self> {
        if self.deg() + other.deg() > 2 {
            return None;
        }
        let c0 = self.c0.clone().mul(other.c0.clone(), ty);
        let c1 = self
            .c0
            .clone()
            .mul(other.c1.clone(), ty)
            .add(self.c1.clone().mul(other.c0.clone(), ty), ty);
        let c2 = self
            .c0
            .mul(other.c2, ty)
            .add(self.c1.mul(other.c1, ty), ty)
            .add(self.c2.mul(other.c0, ty), ty);
        Some(Self { c0, c1, c2 })
    }
}

#[derive(Copy, Clone)]
enum TripKind {
    TopUlt { bound: InvVal },
    TopSlt { bound: InvVal },
    TopNeUp { bound: InvVal },
    TopNeDown { bound: InvVal },
    TopUgt { bound: InvVal },
    TopSgt { bound: InvVal },
    BottomUp { bound: InvVal },
    BottomDown { bound: InvVal },
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum GuardRel {
    Ne,
    Ult,
    Slt,
    Ugt,
    Sgt,
}

/// Checks if a branch condition `cond` with polarity `is_then` proves `lhs <rel> rhs`.
fn cond_proves_rel(
    f: &Function,
    cond: Value,
    is_then: bool,
    lhs: Value,
    rhs: InvVal,
    ty: Type,
    rel: GuardRel,
) -> bool {
    let cond = f.resolve(cond);
    let lhs = f.resolve(lhs);
    let rhs_is_zero = matches!(rhs, InvVal::Const(0));
    let lhs_is_zero = iconst_of(f, lhs).is_some_and(|(_, c)| mask(ty, c) == 0);
    // Bare `brif v, ...` tests `v != 0`.
    if matches!(rhs, InvVal::Val(rv) if cond == rv) && lhs_is_zero {
        return is_then && matches!(rel, GuardRel::Ne | GuardRel::Ult);
    }
    if cond == lhs && rhs_is_zero {
        return is_then && matches!(rel, GuardRel::Ne | GuardRel::Ugt);
    }
    let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) else {
        return false;
    };
    let eff = if is_then { cc } else { cc.inverse() };
    let (a, b) = (f.resolve(a), f.resolve(b));
    // Constants are matched by value below: `256` as an `i64` is not `0` as an `i8`.
    if f.value_type(a) != ty {
        return false;
    }
    let matches_rhs = |v: Value| match rhs {
        InvVal::Val(rv) => v == rv,
        InvVal::Const(c) => iconst_of(f, v).is_some_and(|(_, vc)| mask(ty, vc) == c),
    };
    let matches_lhs = |v: Value| {
        v == lhs
            || iconst_of(f, lhs)
                .zip(iconst_of(f, v))
                .is_some_and(|((_, c1), (_, c2))| mask(ty, c1) == mask(ty, c2))
    };
    let check_pair = |cc: IntCC| match rel {
        GuardRel::Ne => matches!(cc, IntCC::Ne | IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt),
        GuardRel::Ult => cc == IntCC::Ult || (lhs_is_zero && cc == IntCC::Ne),
        GuardRel::Slt => cc == IntCC::Slt,
        GuardRel::Ugt => cc == IntCC::Ugt || (rhs_is_zero && cc == IntCC::Ne),
        GuardRel::Sgt => cc == IntCC::Sgt,
    };
    if matches_lhs(a) && matches_rhs(b) && check_pair(eff) {
        return true;
    }
    if matches_lhs(b) && matches_rhs(a) && check_pair(eff.swap()) {
        return true;
    }
    false
}

/// Strictly proves `lhs <rel> rhs` on the entry edge `pred -> h`.
#[allow(clippy::too_many_arguments)]
fn proves_rel_on_edge(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    pred: Block,
    h: Block,
    lhs: Value,
    rhs: InvVal,
    ty: Type,
    rel: GuardRel,
) -> bool {
    let lhs = f.resolve(lhs);
    // Constant comparison check.
    if let (Some((_, lc)), InvVal::Const(rc)) = (iconst_of(f, lhs), rhs) {
        let lu = mask(ty, lc);
        let ru = mask(ty, rc);
        let ls = sext(ty, lc);
        let rs = sext(ty, rc);
        let ok = match rel {
            GuardRel::Ne => lu != ru,
            GuardRel::Ult => lu < ru,
            GuardRel::Slt => ls < rs,
            GuardRel::Ugt => lu > ru,
            GuardRel::Sgt => ls > rs,
        };
        if ok {
            return true;
        }
    }
    // Check `pred`'s own branch into `h`.
    if let Some(t) = f.terminator(pred)
        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
        && then_dest.block != else_dest.block
    {
        if then_dest.block == h && cond_proves_rel(f, cond, true, lhs, rhs, ty, rel) {
            return true;
        }
        if else_dest.block == h && cond_proves_rel(f, cond, false, lhs, rhs, ty, rel) {
            return true;
        }
    }
    // Walk up dominating branches above `pred`.
    let mut cur = pred;
    for _ in 0..16 {
        let Some(dom) = dt.idom(cur) else { break };
        if let Some(t) = f.terminator(dom)
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && then_dest.block != else_dest.block
        {
            if dt.dominates(then_dest.block, pred)
                && cfg.preds(then_dest.block).len() == 1
                && cond_proves_rel(f, cond, true, lhs, rhs, ty, rel)
            {
                return true;
            }
            if dt.dominates(else_dest.block, pred)
                && cfg.preds(else_dest.block).len() == 1
                && cond_proves_rel(f, cond, false, lhs, rhs, ty, rel)
            {
                return true;
            }
        }
        cur = dom;
    }
    false
}

/// Flattens an `iadd`/`isub` tree and checks if `acc` appears exactly once with
/// `+` sign; if so, returns all other additive terms `(is_sub, val)`.
fn extract_accum_delta(f: &Function, v: Value, acc: Value) -> Option<SmallVec<[(bool, Value); 8]>> {
    let mut terms: SmallVec<[(bool, Value); 8]> = SmallVec::new();
    sum_terms(f, v, false, 6, &mut terms);
    let mut acc_pos = None;
    for (idx, &(neg, tv)) in terms.iter().enumerate() {
        if tv == acc {
            if neg || acc_pos.is_some() {
                return None;
            }
            acc_pos = Some(idx);
        }
    }
    let pos = acc_pos?;
    terms.remove(pos);
    Some(terms)
}

#[derive(Clone)]
enum ParamClass {
    Invariant,
    Linear { step: SymExpr },
    Accum { delta: Poly2 },
    Unknown,
}

/// Parses a pure expression `v: ty` inside the loop into a degree ≤ 2 polynomial in `k`.
#[allow(clippy::too_many_arguments)]
fn parse_poly2(
    f: &Function,
    def: &BitSet,
    h: Block,
    ty: Type,
    classes: &[ParamClass],
    init_consts: &[Option<u128>],
    v: Value,
    depth: u32,
) -> Option<Poly2> {
    if depth == 0 {
        return None;
    }
    let v = strip(f, v);
    if f.value_type(v) != ty {
        return None;
    }
    if let Some((_, c)) = iconst_of(f, v) {
        return Some(Poly2::constant(SymExpr::constant(ty, c)));
    }
    if !def.contains(v.index()) {
        return Some(Poly2::constant(SymExpr::Inv(v)));
    }
    if let ValueDef::Param(b, k) = f.value_def(v) {
        if b != h {
            return None;
        }
        let k = k as usize;
        let init = match init_consts[k] {
            Some(c) => SymExpr::constant(ty, c),
            None => SymExpr::InitParam(k),
        };
        return match classes.get(k)? {
            ParamClass::Invariant => Some(Poly2::constant(init)),
            ParamClass::Linear { step } => Some(Poly2 { c0: init, c1: step.clone(), c2: SymExpr::Zero }),
            ParamClass::Accum { .. } | ParamClass::Unknown => None,
        };
    }
    match *f.value_inst_data(v)? {
        InstData::Unary { op: UnaryOp::Ineg, arg, .. } => {
            Some(parse_poly2(f, def, h, ty, classes, init_consts, arg, depth - 1)?.neg(ty))
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let pa = parse_poly2(f, def, h, ty, classes, init_consts, a, depth - 1)?;
            let pb = parse_poly2(f, def, h, ty, classes, init_consts, b, depth - 1)?;
            Some(pa.add(pb, ty))
        }
        InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
            let pa = parse_poly2(f, def, h, ty, classes, init_consts, a, depth - 1)?;
            let pb = parse_poly2(f, def, h, ty, classes, init_consts, b, depth - 1)?;
            Some(pa.sub(pb, ty))
        }
        InstData::Binary { op: BinaryOp::Imul, args: [a, b] } => {
            let pa = parse_poly2(f, def, h, ty, classes, init_consts, a, depth - 1)?;
            let pb = parse_poly2(f, def, h, ty, classes, init_consts, b, depth - 1)?;
            pa.mul(pb, ty)
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [a, sh] } => {
            let (_, k) = iconst_of(f, sh)?;
            if k >= u128::from(ty.bits()) {
                return None;
            }
            let pa = parse_poly2(f, def, h, ty, classes, init_consts, a, depth - 1)?;
            let factor = Poly2::constant(SymExpr::constant(ty, 1u128 << k));
            pa.mul(factor, ty)
        }
        _ => None,
    }
}

/// Closed-form SCEV exit-value folding (Wave 31 Pillar 31D.2, Lean-proved in
/// `wave31_scev_and_bit_idioms.lean` Theorems 3C, 4C, 4D, 4E, 5):
///
/// Folds pure single-header, single-latch, single-exit innermost loops carrying
/// linear IVs and degree ≤ 2 polynomial accumulators (`acc' = acc ± (p0 + p1*k + p2*k^2)`)
/// directly to `O(1)` branchless, division-free, overflow-exact modular arithmetic.
pub(crate) fn fold_closed_form_loop(f: &mut Function) -> bool {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());

    'loops: for (li_idx, l) in li.loops.iter().enumerate().rev() {
        // Innermost loops only.
        if li.loops.iter().any(|o| o.parent == Some(li_idx as u32)) {
            continue;
        }
        let h = l.header;
        let nparams = f.block_params(h).len();
        if nparams == 0 {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        if !body_is_acyclic(f, h, &l.blocks, &in_loop) {
            continue;
        }

        // Strict purity check + collect all values defined in the loop.
        let mut def = BitSet::new(f.values.len());
        for &b in &l.blocks {
            for &p in f.block_params(b) {
                def.insert(p.index());
            }
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                if !d.is_terminator()
                    && (!d.is_pure()
                        || matches!(d, InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::TlsAddr { .. }))
                {
                    continue 'loops;
                }
                for r in f.inst_results(i) {
                    def.insert(r.index());
                }
            }
        }

        // Single latch (single back edge to `h`) and single exiting edge; straight-line body.
        let mut back_edge: Option<(Block, usize)> = None;
        let mut exit_info: Option<(Block, BlockCall)> = None;
        for &b in &l.blocks {
            let Some(t) = f.terminator(b) else { continue 'loops };
            let mut in_count = 0usize;
            let mut out_count = 0usize;
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if in_loop.contains(bc.block.index()) {
                    in_count += 1;
                    if bc.block == h {
                        if back_edge.is_some() {
                            continue 'loops;
                        }
                        back_edge = Some((b, e));
                    } else if !f.block_params(bc.block).is_empty() {
                        continue 'loops;
                    }
                } else {
                    out_count += 1;
                    if exit_info.is_some() {
                        continue 'loops;
                    }
                    exit_info = Some((b, bc));
                }
            }
            if out_count == 0 {
                if !matches!(f.inst(t), InstData::Jump { .. }) || in_count != 1 {
                    continue 'loops;
                }
            } else if !matches!(f.inst(t), InstData::Brif { .. }) || in_count != 1 || out_count != 1 {
                continue 'loops;
            }
        }
        let (Some((latch, back_e)), Some((exit_src, exit_bc))) = (back_edge, exit_info) else {
            continue;
        };
        if exit_src != h && exit_src != latch {
            continue;
        }

        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        let latch_t = f.terminator(latch).unwrap();
        let back_args: SmallVec<[Value; 8]> = f.list(edge(f, latch_t, back_e).args).iter().map(|&v| f.resolve(v)).collect();

        // Collect all outside entry edges to `h`.
        let mut entries: SmallVec<[(Block, SmallVec<[Value; 8]>); 4]> = SmallVec::new();
        for &pred in cfg.preds(h) {
            if in_loop.contains(pred.index()) {
                continue;
            }
            let Some(pt) = f.terminator(pred) else { continue 'loops };
            for e in 0..num_edges(f, pt) {
                let bc = edge(f, pt, e);
                if bc.block == h {
                    let args: SmallVec<[Value; 8]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                    entries.push((pred, args));
                }
            }
        }
        if entries.is_empty() {
            continue;
        }

        // Parse exit condition in `exit_src`.
        let exit_t = f.terminator(exit_src).unwrap();
        let InstData::Brif { cond, then_dest, .. } = *f.inst(exit_t) else { continue };
        let stay_is_then = in_loop.contains(then_dest.block.index());
        let Some(&InstData::Icmp { cc, args: [cx, cy] }) = f.value_inst_data(f.resolve(cond)) else {
            continue;
        };
        let stay_cc = if stay_is_then { cc } else { cc.inverse() };
        let (cx, cy) = (strip(f, cx), strip(f, cy));

        // Find unit-stepped integer induction variable controlling the exit branch.
        let mut found_iv: Option<(usize, Type, bool, TripKind)> = None;
        for (pi, &p) in params.iter().enumerate() {
            let ty = f.value_type(p);
            if !is_scev_ty(ty) {
                continue;
            }
            let umax = mask(ty, u128::MAX);
            let smax = crate::fold::signed_max_bits(ty) as i128;
            let smin = -(smax + 1);
            let p_next = strip(f, back_args[pi]);
            // Check unit step +1 or -1.
            let unit_step = match f.value_inst_data(p_next) {
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => {
                    let (a, b) = (strip(f, a), strip(f, b));
                    let k = if a == p {
                        iconst_of(f, b).map(|(_, c)| mask(ty, c))
                    } else if b == p {
                        iconst_of(f, a).map(|(_, c)| mask(ty, c))
                    } else {
                        None
                    };
                    match k {
                        Some(1) => Some(1i8),
                        Some(c) if c == umax => Some(-1i8),
                        _ => None,
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [a, b] }) if strip(f, a) == p => {
                    match iconst_of(f, b).map(|(_, c)| mask(ty, c)) {
                        Some(1) => Some(-1i8),
                        Some(c) if c == umax => Some(1i8),
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some(step_dir) = unit_step else { continue };

            let (eff_cc, bound_val, is_bottom) = if cx == p && exit_src == h {
                (stay_cc, cy, false)
            } else if cy == p && exit_src == h {
                (stay_cc.swap(), cx, false)
            } else if cx == p_next && exit_src == latch {
                (stay_cc, cy, true)
            } else if cy == p_next && exit_src == latch {
                (stay_cc.swap(), cx, true)
            } else {
                continue;
            };
            let Some(bound) = InvVal::from_val(f, &def, bound_val, ty) else { continue };

            let trip = if !is_bottom {
                match (eff_cc, step_dir) {
                    (IntCC::Ult, 1) => Some(TripKind::TopUlt { bound }),
                    (IntCC::Slt, 1) => Some(TripKind::TopSlt { bound }),
                    (IntCC::Ne, 1) => Some(TripKind::TopNeUp { bound }),
                    (IntCC::Ne, -1) => Some(TripKind::TopNeDown { bound }),
                    (IntCC::Ugt, -1) => Some(TripKind::TopUgt { bound }),
                    (IntCC::Sgt, -1) => Some(TripKind::TopSgt { bound }),
                    (IntCC::Ule, 1) => match bound {
                        InvVal::Const(c) if c < umax => Some(TripKind::TopUlt { bound: InvVal::Const(c + 1) }),
                        _ => None,
                    },
                    (IntCC::Sle, 1) => match bound {
                        InvVal::Const(c) if sext(ty, c) < smax => {
                            Some(TripKind::TopSlt { bound: InvVal::Const(mask(ty, (sext(ty, c) + 1) as u128)) })
                        }
                        _ => None,
                    },
                    (IntCC::Uge, -1) => match bound {
                        InvVal::Const(c) if c > 0 => Some(TripKind::TopUgt { bound: InvVal::Const(c - 1) }),
                        _ => None,
                    },
                    (IntCC::Sge, -1) => match bound {
                        InvVal::Const(c) if sext(ty, c) > smin => {
                            Some(TripKind::TopSgt { bound: InvVal::Const(mask(ty, (sext(ty, c) - 1) as u128)) })
                        }
                        _ => None,
                    },
                    _ => None,
                }
            } else {
                // Bottom-tested: MUST prove strict wraparound guard on EVERY outside entry edge!
                let guard = |b: InvVal, rel: GuardRel| {
                    entries
                        .iter()
                        .all(|(pred, args)| proves_rel_on_edge(f, cfg, dt, *pred, h, args[pi], b, ty, rel))
                };
                match (eff_cc, step_dir) {
                    (IntCC::Ne, 1) if guard(bound, GuardRel::Ne) => Some(TripKind::BottomUp { bound }),
                    (IntCC::Ult, 1) if guard(bound, GuardRel::Ult) => Some(TripKind::BottomUp { bound }),
                    (IntCC::Slt, 1) if guard(bound, GuardRel::Slt) => Some(TripKind::BottomUp { bound }),
                    (IntCC::Ne, -1) if guard(bound, GuardRel::Ne) => Some(TripKind::BottomDown { bound }),
                    (IntCC::Ugt, -1) if guard(bound, GuardRel::Ugt) => Some(TripKind::BottomDown { bound }),
                    (IntCC::Sgt, -1) if guard(bound, GuardRel::Sgt) => Some(TripKind::BottomDown { bound }),
                    (IntCC::Ule, 1) => match bound {
                        InvVal::Const(c) if c < umax && guard(InvVal::Const(c + 1), GuardRel::Ult) => {
                            Some(TripKind::BottomUp { bound: InvVal::Const(c + 1) })
                        }
                        _ => None,
                    },
                    (IntCC::Sle, 1) => match bound {
                        InvVal::Const(c) if sext(ty, c) < smax => {
                            let b2 = InvVal::Const(mask(ty, (sext(ty, c) + 1) as u128));
                            guard(b2, GuardRel::Slt).then_some(TripKind::BottomUp { bound: b2 })
                        }
                        _ => None,
                    },
                    _ => None,
                }
            };
            if let Some(trip) = trip {
                found_iv = Some((pi, ty, is_bottom, trip));
                break;
            }
        }
        let Some((iv_idx, ty, is_bottom, trip)) = found_iv else { continue };
        let Some(inv3) = inv3_const(ty) else { continue };

        // Detect uniform constant initial values across all outside entry edges (for clean simplification).
        let init_consts: SmallVec<[Option<u128>; 8]> = (0..nparams)
            .map(|k| {
                let pty = f.value_type(params[k]);
                if !is_scev_ty(pty) {
                    return None;
                }
                let first = iconst_of(f, entries[0].1[k]).map(|(_, c)| mask(pty, c))?;
                entries[1..]
                    .iter()
                    .all(|(_, args)| iconst_of(f, args[k]).is_some_and(|(_, c)| mask(pty, c) == first))
                    .then_some(first)
            })
            .collect();

        // Pass 1: classify Invariant and Linear header params of type `ty`.
        let mut classes: SmallVec<[ParamClass; 8]> = smallvec::smallvec![ParamClass::Unknown; nparams];
        for (k, &p) in params.iter().enumerate() {
            let next = strip(f, back_args[k]);
            if next == p {
                classes[k] = ParamClass::Invariant;
                continue;
            }
            if f.value_type(p) != ty {
                continue;
            }
            if let Some(terms) = extract_accum_delta(f, next, p) {
                // Check if all delta terms are loop-invariant -> Linear IV!
                let mut step_expr = SymExpr::Zero;
                let mut all_inv = true;
                for &(neg, tv) in &terms {
                    let Some(iv) = InvVal::from_val(f, &def, tv, ty) else {
                        all_inv = false;
                        break;
                    };
                    let se = match iv {
                        InvVal::Const(c) => SymExpr::constant(ty, c),
                        InvVal::Val(v) => SymExpr::Inv(v),
                    };
                    step_expr = if neg { step_expr.sub(se, ty) } else { step_expr.add(se, ty) };
                }
                if all_inv {
                    classes[k] = ParamClass::Linear { step: step_expr };
                }
            }
        }

        // Pass 2: classify Degree ≤ 2 Polynomial Accumulators of type `ty`.
        for (k, &p) in params.iter().enumerate() {
            if !matches!(classes[k], ParamClass::Unknown) || f.value_type(p) != ty {
                continue;
            }
            let next = strip(f, back_args[k]);
            let Some(terms) = extract_accum_delta(f, next, p) else { continue };
            let mut delta = Poly2::constant(SymExpr::Zero);
            let mut ok = true;
            for &(neg, tv) in &terms {
                let Some(poly) = parse_poly2(f, &def, h, ty, &classes, &init_consts, tv, 10) else {
                    ok = false;
                    break;
                };
                delta = if neg { delta.sub(poly, ty) } else { delta.add(poly, ty) };
            }
            if ok {
                classes[k] = ParamClass::Accum { delta };
            }
        }

        // Collect every loop-defined value escaping via `exit_bc.args` or direct outside uses.
        #[derive(Copy, Clone, PartialEq, Eq)]
        enum EscKind {
            /// Value after `n` trips (`params[k]` for top-tested, `back_args[k]` for bottom-tested).
            AfterN(usize),
            /// Value after `n - 1` trips (`params[k]` for bottom-tested; only valid for Linear/Invariant).
            AfterNm1(usize),
        }
        let classify_escape = |v: Value| -> Option<EscKind> {
            let v = f.resolve(v);
            if !is_bottom {
                let k = params.iter().position(|&p| p == v)?;
                (!matches!(classes[k], ParamClass::Unknown)).then_some(EscKind::AfterN(k))
            } else if let Some(k) = back_args.iter().position(|&b| b == v) {
                (!matches!(classes[k], ParamClass::Unknown)).then_some(EscKind::AfterN(k))
            } else if let Some(k) = params.iter().position(|&p| p == v) {
                matches!(classes[k], ParamClass::Invariant | ParamClass::Linear { .. })
                    .then_some(EscKind::AfterNm1(k))
            } else {
                None
            }
        };

        let exit_args: SmallVec<[Value; 4]> = f.list(exit_bc.args).iter().map(|&v| f.resolve(v)).collect();
        let mut escapes: SmallVec<[(Value, EscKind); 4]> = SmallVec::new();
        let mut record_escape = |v: Value| -> bool {
            let v = f.resolve(v);
            if !def.contains(v.index()) {
                return true;
            }
            if escapes.iter().any(|&(ev, _)| ev == v) {
                return true;
            }
            let Some(kind) = classify_escape(v) else { return false };
            escapes.push((v, kind));
            true
        };
        for &a in &exit_args {
            if !record_escape(a) {
                continue 'loops;
            }
        }
        for &b in &f.layout {
            if in_loop.contains(b.index()) {
                continue;
            }
            for &i in f.block_insts(b) {
                let mut ok = true;
                f.for_each_arg(i, |v| {
                    if ok && !record_escape(v) {
                        ok = false;
                    }
                });
                if !ok {
                    continue 'loops;
                }
            }
        }

        // Everything verified! Drop analyses borrow and emit closed-form evaluation block `eval_blk`.
        let exit_block = exit_bc.block;
        let param_tys: SmallVec<[Type; 8]> = params.iter().map(|&p| f.value_type(p)).collect();
        let loop_blocks: SmallVec<[Block; 8]> = l.blocks.iter().copied().collect();
        drop(ana);

        let eval_blk = f.create_block();
        let eval_params: SmallVec<[Value; 8]> = param_tys.iter().map(|&pt| f.append_block_param(eval_blk, pt)).collect();

        let mut gi: Vec<Inst> = Vec::new();
        let emit = |f: &mut Function, gi: &mut Vec<Inst>, data: InstData, t: Type| -> Value {
            let (ins, val) = make1(f, data, t);
            gi.push(ins);
            val
        };
        let emit_c = |f: &mut Function, gi: &mut Vec<Inst>, t: Type, c: u128| -> Value {
            emit(f, gi, const_data(t, mask(t, c)).unwrap(), t)
        };

        // 1. Emit exact trip count `n: ty` (`0 <= n < 2^w`).
        let s_val = eval_params[iv_idx];
        let s_is_zero = init_consts[iv_idx] == Some(0);
        let n_val = match trip {
            TripKind::TopUlt { bound } => {
                let b = bound.emit(f, ty, &mut gi);
                if s_is_zero {
                    b
                } else {
                    let cmp = emit(f, &mut gi, InstData::Icmp { cc: IntCC::Ult, args: [s_val, b] }, Type::I8);
                    let diff = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [b, s_val] }, ty);
                    let zero = emit_c(f, &mut gi, ty, 0);
                    emit(f, &mut gi, InstData::Select { cond: cmp, args: [diff, zero] }, ty)
                }
            }
            TripKind::TopSlt { bound } => {
                let b = bound.emit(f, ty, &mut gi);
                let cmp = emit(f, &mut gi, InstData::Icmp { cc: IntCC::Slt, args: [s_val, b] }, Type::I8);
                let diff = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [b, s_val] }, ty);
                let zero = emit_c(f, &mut gi, ty, 0);
                emit(f, &mut gi, InstData::Select { cond: cmp, args: [diff, zero] }, ty)
            }
            TripKind::TopNeUp { bound } | TripKind::BottomUp { bound } => {
                let b = bound.emit(f, ty, &mut gi);
                if s_is_zero {
                    b
                } else {
                    emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [b, s_val] }, ty)
                }
            }
            TripKind::TopNeDown { bound } | TripKind::BottomDown { bound } => {
                if matches!(bound, InvVal::Const(0)) {
                    s_val
                } else {
                    let b = bound.emit(f, ty, &mut gi);
                    emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [s_val, b] }, ty)
                }
            }
            TripKind::TopUgt { bound } => {
                if matches!(bound, InvVal::Const(0)) {
                    s_val
                } else {
                    let b = bound.emit(f, ty, &mut gi);
                    let cmp = emit(f, &mut gi, InstData::Icmp { cc: IntCC::Ugt, args: [s_val, b] }, Type::I8);
                    let diff = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [s_val, b] }, ty);
                    let zero = emit_c(f, &mut gi, ty, 0);
                    emit(f, &mut gi, InstData::Select { cond: cmp, args: [diff, zero] }, ty)
                }
            }
            TripKind::TopSgt { bound } => {
                let b = bound.emit(f, ty, &mut gi);
                let cmp = emit(f, &mut gi, InstData::Icmp { cc: IntCC::Sgt, args: [s_val, b] }, Type::I8);
                let diff = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [s_val, b] }, ty);
                let zero = emit_c(f, &mut gi, ty, 0);
                emit(f, &mut gi, InstData::Select { cond: cmp, args: [diff, zero] }, ty)
            }
        };

        // 2. Lazily compute `halfTriMod(w, n)` and `sumK2Mod(w, inv3, n)` only if needed.
        let need_sq = escapes.iter().any(|&(_, kind)| {
            matches!(kind, EscKind::AfterN(k) if matches!(&classes[k], ParamClass::Accum { delta } if !delta.c2.is_zero()))
        });
        let need_tri = need_sq
            || escapes.iter().any(|&(_, kind)| {
                matches!(kind, EscKind::AfterN(k) if matches!(&classes[k], ParamClass::Accum { delta } if !delta.c1.is_zero()))
            });
        let need_nm1 = need_tri || escapes.iter().any(|&(_, kind)| matches!(kind, EscKind::AfterNm1(_)));

        let one = if need_nm1 || need_tri || need_sq { Some(emit_c(f, &mut gi, ty, 1)) } else { None };
        let nm1 = if need_nm1 {
            Some(emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [n_val, one.unwrap()] }, ty))
        } else {
            None
        };
        let tri = if need_tri {
            let one_v = one.unwrap();
            let nm1_v = nm1.unwrap();
            let odd = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Band, args: [n_val, one_v] }, ty);
            let nh = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Ushr, args: [n_val, one_v] }, ty);
            let nm1h = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Ushr, args: [nm1_v, one_v] }, ty);
            let f1 = emit(f, &mut gi, InstData::Select { cond: odd, args: [n_val, nh] }, ty);
            let f2 = emit(f, &mut gi, InstData::Select { cond: odd, args: [nm1h, nm1_v] }, ty);
            Some(emit(f, &mut gi, InstData::Binary { op: BinaryOp::Imul, args: [f1, f2] }, ty))
        } else {
            None
        };
        let sq_sum = if need_sq {
            let one_v = one.unwrap();
            let tri_v = tri.unwrap();
            let two_n = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Iadd, args: [n_val, n_val] }, ty);
            let two_n_m1 = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Isub, args: [two_n, one_v] }, ty);
            let prod = emit(f, &mut gi, InstData::Binary { op: BinaryOp::Imul, args: [tri_v, two_n_m1] }, ty);
            let inv3_v = emit_c(f, &mut gi, ty, inv3);
            Some(emit(f, &mut gi, InstData::Binary { op: BinaryOp::Imul, args: [prod, inv3_v] }, ty))
        } else {
            None
        };

        // 3. Emit closed-form values for each escaping loop value.
        let mut repl: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for &(old_v, kind) in &escapes {
            let new_v = match kind {
                EscKind::AfterN(k) => match &classes[k] {
                    ParamClass::Invariant => eval_params[k],
                    ParamClass::Linear { step } => {
                        let term = match step {
                            SymExpr::Zero => None,
                            SymExpr::Const(1) => Some(n_val),
                            _ => {
                                let sv = step.emit(f, ty, &eval_params, &mut gi);
                                Some(emit(f, &mut gi, InstData::Binary { op: BinaryOp::Imul, args: [sv, n_val] }, ty))
                            }
                        };
                        match term {
                            None => eval_params[k],
                            Some(t) => {
                                if init_consts[k] == Some(0) {
                                    t
                                } else {
                                    emit(f, &mut gi, InstData::Binary { op: BinaryOp::Iadd, args: [eval_params[k], t] }, ty)
                                }
                            }
                        }
                    }
                    ParamClass::Accum { delta } => {
                        let mut acc = if init_consts[k] == Some(0) { None } else { Some(eval_params[k]) };
                        for (coeff, basis_opt) in [
                            (&delta.c0, Some(n_val)),
                            (&delta.c1, tri),
                            (&delta.c2, sq_sum),
                        ] {
                            let Some(basis) = basis_opt else { continue };
                            if coeff.is_zero() {
                                continue;
                            }
                            let term = match coeff {
                                SymExpr::Const(1) => basis,
                                _ => {
                                    let cv = coeff.emit(f, ty, &eval_params, &mut gi);
                                    emit(f, &mut gi, InstData::Binary { op: BinaryOp::Imul, args: [cv, basis] }, ty)
                                }
                            };
                            acc = Some(match acc {
                                None => term,
                                Some(cur) => emit(f, &mut gi, InstData::Binary { op: BinaryOp::Iadd, args: [cur, term] }, ty),
                            });
                        }
                        acc.unwrap_or_else(|| emit_c(f, &mut gi, ty, 0))
                    }
                    ParamClass::Unknown => unreachable!(),
                },
                EscKind::AfterNm1(k) => match &classes[k] {
                    ParamClass::Invariant => eval_params[k],
                    ParamClass::Linear { step } => {
                        let nm1_v = nm1.unwrap();
                        let term = match step {
                            SymExpr::Zero => None,
                            SymExpr::Const(1) => Some(nm1_v),
                            _ => {
                                let sv = step.emit(f, ty, &eval_params, &mut gi);
                                Some(emit(f, &mut gi, InstData::Binary { op: BinaryOp::Imul, args: [sv, nm1_v] }, ty))
                            }
                        };
                        match term {
                            None => eval_params[k],
                            Some(t) => {
                                if init_consts[k] == Some(0) {
                                    t
                                } else {
                                    emit(f, &mut gi, InstData::Binary { op: BinaryOp::Iadd, args: [eval_params[k], t] }, ty)
                                }
                            }
                        }
                    }
                    ParamClass::Accum { .. } | ParamClass::Unknown => unreachable!(),
                },
            };
            repl.push((old_v, new_v));
        }

        // Build exit BlockCall and append Jump to `eval_blk`.
        let new_exit_args: SmallVec<[Value; 4]> = exit_args
            .iter()
            .map(|&a| repl.iter().find(|&&(o, _)| o == a).map_or(a, |&(_, nv)| nv))
            .collect();
        let ec = f.block_call(exit_block, &new_exit_args);
        gi.push(f.make_inst(InstData::Jump { dest: ec }, &[]));
        for ins in gi {
            f.append_inst(eval_blk, ins);
        }

        // Insert `eval_blk` right before `h`, redirect outside entry edges `-> h` to `-> eval_blk`.
        let at = f.layout.iter().position(|&b| b == h).unwrap();
        f.layout.insert(at, eval_blk);
        for blk in f.layout.clone() {
            if blk == eval_blk || loop_blocks.contains(&blk) {
                continue;
            }
            let Some(t) = f.terminator(blk) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    edge_mut(f, t, e).block = eval_blk;
                }
            }
        }
        for &(old_v, new_v) in &repl {
            f.replace_uses(old_v, new_v);
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// The guard and the loop have to compare in the same type: `0 <u 256` as
    /// `i64` says nothing about `0 <u 0`, which is what is left of it in `i8`.
    #[test]
    fn guard_in_another_type_proves_nothing_about_the_loop() {
        let m = parse_module(
            r#"
func @f() -> i8, i8 export {
block0:
  z = iconst.i8 0
  z64 = iconst.i64 0
  k = iconst.i64 256
  other = icmp ult z64, k
  one = iconst.i8 1
  same = icmp ult z, one
  return other, same
}
"#,
        )
        .unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let named = |n: usize| f.first_result(f.block_insts(f.layout[0])[n]);
        let (zero, other, same) = (named(0), named(3), named(5));
        let proves = |cond, bound| cond_proves_rel(f, cond, true, zero, InvVal::Const(bound), Type::I8, GuardRel::Ult);
        assert!(!proves(other, 0));
        assert!(proves(same, 1) && !proves(same, 0));
    }

    #[test]
    fn eliminates_empty_counting_loop_and_keeps_possibly_infinite_ones() {
        // Post-increment `!=` with step +1 (e.g. `drop_glue<Vec<u8>>`).
        let mut m = parse_module(r#"
func @f(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  c0 = icmp ne z, n
  brif c0, block1(z), block2
block1(i: i32):
  i1 = iadd i, one
  c1 = icmp ne i1, n
  brif c1, block1(i1), block2
block2:
  return n
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run(f, &cx));
        assert!(!may_have_loops(f));
        verify_module(&m).unwrap();

        // Even step `2` with `!=` can skip an odd bound (infinite loop): must NOT remove.
        let mut even = parse_module(r#"
func @g(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  two = iconst.i32 2
  jump block1(z)
block1(i: i32):
  i1 = iadd i, two
  c1 = icmp ne i1, n
  brif c1, block1(i1), block2
block2:
  return n
}
"#).unwrap();
        let id = even.decls.func_by_name("g").unwrap();
        let cx = PassCtx { decls: &even.decls, level: OptLevel::O2, attrs: None };
        let f = even.bodies[id.index()].as_mut().unwrap();
        assert!(!run(f, &cx));
        assert!(may_have_loops(f));

        // Dynamic `ule` can be infinite when `n == u32::MAX`: must NOT remove.
        let mut ule = parse_module(r#"
func @h(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  jump block1(z)
block1(i: i32):
  i1 = iadd i, one
  c1 = icmp ule i1, n
  brif c1, block1(i1), block2
block2:
  return n
}
"#).unwrap();
        let id = ule.decls.func_by_name("h").unwrap();
        let cx = PassCtx { decls: &ule.decls, level: OptLevel::O2, attrs: None };
        let f = ule.bodies[id.index()].as_mut().unwrap();
        assert!(!run(f, &cx));
        assert!(may_have_loops(f));
    }

    #[test]
    fn a_constant_bound_is_invariant_inside_the_loop_too() {
        // What is left of `for i in 0..64 { a[i] = 0 }` once the stores are a
        // `memset`: the bound is an `iconst` of the loop block.
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  one = iconst.i64 1
  last = iconst.i64 63
  done = icmp eq i, last
  i1 = iadd i, one
  brif done, block2, block1(i1)
block2:
  return n
}
"#;
        let pass = |src: &str| {
            let mut m = parse_module(src).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
            let changed = run(m.bodies[0].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            (changed, may_have_loops(m.bodies[0].as_ref().unwrap()))
        };
        assert_eq!(pass(src), (true, false));
        assert_eq!(pass(&src.replace("icmp eq i, last", "icmp eq last, i")), (true, false));
        // A bound of the loop that moves with the counter is never met.
        assert_eq!(pass(&src.replace("last = iconst.i64 63", "last = bxor i, one")), (false, true));
        // A constant bound an even step jumps over.
        assert_eq!(pass(&src.replace("one = iconst.i64 1", "one = iconst.i64 2")), (false, true));
    }

    /// Runs the pass on the only function of `src`: (changed, loops left).
    fn run_on(src: &str) -> (bool, bool) {
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let changed = run(m.bodies[0].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (changed, may_have_loops(m.bodies[0].as_ref().unwrap()))
    }

    #[test]
    fn removes_strided_pointer_walk_to_a_multiple_of_the_stride() {
        // What `for x in s.iter_mut() { *x = x.to_le() }` leaves of a
        // `&mut [u32]` once the store of the loaded value is gone: the end
        // is the start plus `len << 2`, so a step of 4 meets it.
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(p0: i64, n: i64):
  two = iconst.i64 2
  four = iconst.i64 4
  bytes = ishl n, two
  end = iadd p0, bytes
  jump block1(p0)
block1(p: i64):
  done = icmp eq end, p
  brif done, block2, block3
block2:
  return n
block3:
  p1 = iadd four, p
  jump block1(p1)
}
"#;
        assert_eq!(run_on(src), (true, false));
        // `len * 4` and `len * 12` are multiples of 4 too.
        assert_eq!(run_on(&src.replace("bytes = ishl n, two", "bytes = imul n, four")), (true, false));
        let twelve = src.replace("bytes = ishl n, two", "twelve = iconst.i64 12\n  bytes = imul twelve, n");
        assert_eq!(run_on(&twelve), (true, false));
        // A fixed array: `end = p0 + 256`.
        let fixed = src.replace("bytes = ishl n, two", "bytes = iconst.i64 256");
        assert_eq!(run_on(&fixed), (true, false));
        // The bound is tested against the next value.
        let next = src.replace("done = icmp eq end, p\n  brif done, block2, block3", "q = iadd p, four\n  done = icmp eq q, end\n  brif done, block2, block3");
        assert_eq!(run_on(&next), (true, false));
        // `p0 + n` need not be a multiple of 4 away: an odd `n` never ends.
        assert_eq!(run_on(&src.replace("end = iadd p0, bytes", "end = iadd p0, n")), (false, true));
        // `len << 1` is only even: a step of 4 can jump over it.
        let one = src.replace("two = iconst.i64 2", "two = iconst.i64 1");
        assert_eq!(run_on(&one), (false, true));
        // A start that is not the one the bound was computed from.
        let other = src.replace("func @f(i64, i64) -> i64 export {\nblock0(p0: i64, n: i64):", "func @f(i64, i64, i64) -> i64 export {\nblock0(p0: i64, n: i64, s: i64):").replace("jump block1(p0)", "jump block1(s)");
        assert_eq!(run_on(&other), (false, true));
    }

    #[test]
    fn ordered_tests_take_power_of_two_steps_to_a_multiple() {
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  eight = iconst.i64 8
  three = iconst.i64 3
  end = ishl n, three
  jump block1(z)
block1(i: i64):
  more = icmp ult i, end
  brif more, block3, block2
block2:
  return n
block3:
  i1 = iadd i, eight
  jump block1(i1)
}
"#;
        assert_eq!(run_on(src), (true, false));
        assert_eq!(run_on(&src.replace("icmp ult i, end", "icmp slt i, end")), (true, false));
        // `n * 8` is not known to be a multiple of 16: `i` may jump past
        // a bound near the top of the range and wrap.
        assert_eq!(run_on(&src.replace("eight = iconst.i64 8", "eight = iconst.i64 16")), (false, true));
        // A step that is not a power of two.
        let six = src.replace("eight = iconst.i64 8", "eight = iconst.i64 24");
        assert_eq!(run_on(&six), (false, true));
        // Counting down by 8 to a multiple of 8.
        let down = src
            .replace("jump block1(z)", "jump block1(end)")
            .replace("icmp ult i, end", "icmp ugt i, z")
            .replace("i1 = iadd i, eight", "i1 = isub i, eight");
        assert_eq!(run_on(&down), (true, false));
        // ... but not to `n`, which 8 may step over.
        let down_n = down.replace("icmp ugt i, z", "icmp ugt i, n");
        assert_eq!(run_on(&down_n), (false, true));
    }

    #[test]
    fn strided_removal_refines_the_original() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(p0: i64, n: i64):
  two = iconst.i64 2
  four = iconst.i64 4
  bytes = ishl n, two
  end = iadd p0, bytes
  jump block1(p0)
block1(p: i64):
  done = icmp eq end, p
  brif done, block2, block3
block2:
  return n
block3:
  p1 = iadd four, p
  jump block1(p1)
}
"#;
        let before = parse_module(src).unwrap();
        let mut after = before.clone();
        let id = after.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: OptLevel::O2, attrs: None };
        assert!(run(after.bodies[id.index()].as_mut().unwrap(), &cx));
        for n in [0i64, 1, 5, 64] {
            let args = [forge_interp::Val::i64(0x1000), forge_interp::Val::i64(n)];
            forge_interp::check_refines(
                &forge_interp::run_outcome(&before, id, &args, 10_000),
                &forge_interp::run_outcome(&after, id, &args, 10_000),
            )
            .unwrap();
        }
    }

    #[test]
    fn keeps_pointer_loop_that_oscillates_or_has_inner_cycle() {
        let mut osc = parse_module(r#"
func @osc(i32) -> i64 export {
  ss0 = slot 8 align 8
block0(stop: i32):
  base = stack_addr ss0
  one = iconst.i32 1
  store one, base
  store one, base+4
  four = iconst.i64 4
  jump block1(base)
block1(p: i64):
  v = load.i32 notrap p
  c = icmp eq v, stop
  brif c, block5, block2
block2:
  at_base = icmp eq p, base
  brif at_base, block3, block4
block3:
  p1 = iadd p, four
  jump block1(p1)
block4:
  p2 = isub p, four
  jump block1(p2)
block5:
  z = iconst.i64 7
  return z
}
"#).unwrap();
        verify_module(&osc).unwrap();
        let before_osc = osc.clone();
        let id = osc.decls.func_by_name("osc").unwrap();
        let cx = PassCtx { decls: &osc.decls, level: OptLevel::O2, attrs: None };
        let changed = run(osc.bodies[id.index()].as_mut().unwrap(), &cx);
        assert!(!changed, "oscillating infinite pointer loop was removed");
        forge_interp::check_refines(
            &forge_interp::run_outcome(&before_osc, id, &[forge_interp::Val::i32(0)], 500),
            &forge_interp::run_outcome(&osc, id, &[forge_interp::Val::i32(0)], 500),
        ).unwrap();

        let mut inner = parse_module(r#"
func @inner(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(flag: i64):
  base = stack_addr ss0
  one = iconst.i32 1
  store one, base
  four = iconst.i64 4
  jump block1(base)
block1(p: i64):
  v = load.i32 notrap p
  brif v, block2, block4
block2:
  brif flag, block2, block3
block3:
  p1 = iadd p, four
  jump block1(p1)
block4:
  z = iconst.i64 7
  return z
}
"#).unwrap();
        verify_module(&inner).unwrap();
        let before_inner = inner.clone();
        let id = inner.decls.func_by_name("inner").unwrap();
        let cx = PassCtx { decls: &inner.decls, level: OptLevel::O2, attrs: None };
        let changed = run(inner.bodies[id.index()].as_mut().unwrap(), &cx);
        assert!(!changed, "outer pointer loop with infinite inner cycle was removed");
        forge_interp::check_refines(
            &forge_interp::run_outcome(&before_inner, id, &[forge_interp::Val::i64(1)], 500),
            &forge_interp::run_outcome(&inner, id, &[forge_interp::Val::i64(1)], 500),
        ).unwrap();
    }

    #[test]
    fn scev_folds_arith_and_quad_sums_differentially_across_all_widths() {
        use forge_interp::{Interpreter, Val};

        for (ty, ty_name, test_ns) in [
            (Type::I8, "i8", &[0u64, 1, 2, 3, 17, 127, 255][..]),
            (Type::I16, "i16", &[0, 1, 2, 3, 17, 255, 1000][..]),
            (Type::I32, "i32", &[0, 1, 2, 3, 17, 255, 1024][..]),
            (Type::I64, "i64", &[0, 1, 2, 3, 17, 255, 1024][..]),
        ] {
            // Degree-1 arithmetic sum: `∑_{i=0}^{n-1} i`
            let arith_src = format!(
                "func @arith({ty_name}) -> {ty_name} export {{
block0(n: {ty_name}):
  z = iconst.{ty_name} 0
  one = iconst.{ty_name} 1
  jump block1(z, z)
block1(i: {ty_name}, acc: {ty_name}):
  go = icmp ult i, n
  brif go, block2, block3(acc)
block2:
  nacc = iadd acc, i
  ni = iadd i, one
  jump block1(ni, nacc)
block3(res: {ty_name}):
  return res
}}"
            );
            let orig_a = parse_module(&arith_src).unwrap();
            verify_module(&orig_a).unwrap();
            let mut opt_a = orig_a.clone();
            let cx = PassCtx { decls: &opt_a.decls, level: OptLevel::O2, attrs: None };
            assert!(run(opt_a.bodies[0].as_mut().unwrap(), &cx), "arith {ty_name} must fold");
            verify_module(&opt_a).unwrap();
            assert!(!may_have_loops(opt_a.bodies[0].as_ref().unwrap()), "arith {ty_name} loop must vanish");
            let mut vma0 = Interpreter::new(&orig_a);
            let mut vma1 = Interpreter::new(&opt_a);
            for &n in test_ns {
                let arg = [Val::new(ty, n.into())];
                assert_eq!(vma0.call("arith", &arg).unwrap(), vma1.call("arith", &arg).unwrap(), "arith {ty_name} n={n}");
            }

            // Degree-2 quadratic sum: `∑_{i=0}^{n-1} i^2`
            let quad_src = format!(
                "func @quad({ty_name}) -> {ty_name} export {{
block0(n: {ty_name}):
  z = iconst.{ty_name} 0
  one = iconst.{ty_name} 1
  jump block1(z, z)
block1(i: {ty_name}, acc: {ty_name}):
  go = icmp ult i, n
  brif go, block2, block3(acc)
block2:
  sq = imul i, i
  nacc = iadd acc, sq
  ni = iadd i, one
  jump block1(ni, nacc)
block3(res: {ty_name}):
  return res
}}"
            );
            let orig_q = parse_module(&quad_src).unwrap();
            verify_module(&orig_q).unwrap();
            let mut opt_q = orig_q.clone();
            let cxq = PassCtx { decls: &opt_q.decls, level: OptLevel::O2, attrs: None };
            assert!(run(opt_q.bodies[0].as_mut().unwrap(), &cxq), "quad {ty_name} must fold");
            verify_module(&opt_q).unwrap();
            assert!(!may_have_loops(opt_q.bodies[0].as_ref().unwrap()), "quad {ty_name} loop must vanish");
            let mut vmq0 = Interpreter::new(&orig_q);
            let mut vmq1 = Interpreter::new(&opt_q);
            for &n in test_ns {
                let arg = [Val::new(ty, n.into())];
                assert_eq!(vmq0.call("quad", &arg).unwrap(), vmq1.call("quad", &arg).unwrap(), "quad {ty_name} n={n}");
            }
        }

        // Large-n exactness check for i64 including `n = 65537`, `1_000_000`, and Lean counterexample `2^32 + 1`!
        let arith_i64 = r#"
func @arith64(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  nacc = iadd acc, i
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}
"#;
        let mut m64 = parse_module(arith_i64).unwrap();
        let cx64 = PassCtx { decls: &m64.decls, level: OptLevel::O2, attrs: None };
        assert!(run(m64.bodies[0].as_mut().unwrap(), &cx64));
        verify_module(&m64).unwrap();
        assert!(!may_have_loops(m64.bodies[0].as_ref().unwrap()));
        let mut vm64 = Interpreter::new(&m64);
        for n in [65_537u64, 1_000_000, (1u64 << 32) + 1] {
            let expected = (((n as u128) * ((n - 1) as u128)) / 2) as u64;
            let got = vm64.call("arith64", &[Val::u64(n)]).unwrap()[0].as_u64();
            assert_eq!(got, expected, "exact mod-2^64 arith sum for n={n}");
        }

        let quad_i64 = r#"
func @quad64(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sq = imul i, i
  nacc = iadd acc, sq
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}
"#;
        let mut mq64 = parse_module(quad_i64).unwrap();
        // Verify full O2 pipeline (`pipeline_late` includes `deadloop` before `loop_vectorize`).
        crate::optimize_module(&mut mq64, OptLevel::O2);
        verify_module(&mq64).unwrap();
        assert!(!may_have_loops(mq64.bodies[0].as_ref().unwrap()), "O2 must fold quad64 to O(1)");
        let mut vmq64 = Interpreter::new(&mq64);
        for n in [0u64, 1, 2, 3, 17, 255, 65_537, 1_000_000] {
            let expected = if n == 0 {
                0
            } else {
                (((n as u128) * ((n - 1) as u128) * ((2 * n - 1) as u128)) / 6) as u64
            };
            let got = vmq64.call("quad64", &[Val::u64(n)]).unwrap()[0].as_u64();
            assert_eq!(got, expected, "exact mod-2^64 quad sum for n={n}");
        }
    }

    #[test]
    fn scev_guards_bottom_tested_wraparound_and_rejects_degree_3() {
        use forge_interp::{Interpreter, Val};

        // Negative: unguarded bottom-tested `i1 != n` wraps around 2^8 times when `s == n`!
        let unguarded_ne = r#"
func @bad_bt_ne(i8) -> i8 export {
block0(n: i8):
  z = iconst.i8 0
  one = iconst.i8 1
  jump block1(z, z)
block1(i: i8, acc: i8):
  nacc = iadd acc, i
  i1 = iadd i, one
  c = icmp ne i1, n
  brif c, block1(i1, nacc), block2(nacc)
block2(res: i8):
  return res
}
"#;
        let mut m_bad1 = parse_module(unguarded_ne).unwrap();
        let cx1 = PassCtx { decls: &m_bad1.decls, level: OptLevel::O2, attrs: None };
        assert!(!run(m_bad1.bodies[0].as_mut().unwrap(), &cx1), "unguarded bottom-tested `ne` must NOT fold");

        // Negative: unguarded bottom-tested `i1 <u n` runs 1 trip (not 0) when `n == 0`!
        let unguarded_ult = unguarded_ne.replace("icmp ne i1, n", "icmp ult i1, n");
        let mut m_bad2 = parse_module(&unguarded_ult).unwrap();
        let cx2 = PassCtx { decls: &m_bad2.decls, level: OptLevel::O2, attrs: None };
        assert!(!run(m_bad2.bodies[0].as_mut().unwrap(), &cx2), "unguarded bottom-tested `ult` must NOT fold");

        // Positive: guarded bottom-tested `i1 != n` with preheader `0 != n` guard folds cleanly!
        let guarded_ne = r#"
func @good_bt_ne(i8) -> i8 export {
block0(n: i8):
  z = iconst.i8 0
  one = iconst.i8 1
  c0 = icmp ne z, n
  brif c0, block1(z, z), block2(z)
block1(i: i8, acc: i8):
  nacc = iadd acc, i
  i1 = iadd i, one
  c = icmp ne i1, n
  brif c, block1(i1, nacc), block2(nacc)
block2(res: i8):
  return res
}
"#;
        let orig_g = parse_module(guarded_ne).unwrap();
        let mut opt_g = orig_g.clone();
        let cxg = PassCtx { decls: &opt_g.decls, level: OptLevel::O2, attrs: None };
        assert!(run(opt_g.bodies[0].as_mut().unwrap(), &cxg), "guarded bottom-tested `ne` must fold");
        verify_module(&opt_g).unwrap();
        assert!(!may_have_loops(opt_g.bodies[0].as_ref().unwrap()));
        let mut vm0 = Interpreter::new(&orig_g);
        let mut vm1 = Interpreter::new(&opt_g);
        for n in [0u8, 1, 2, 3, 17, 127, 255] {
            let arg = [Val::new(Type::I8, n.into())];
            assert_eq!(vm0.call("good_bt_ne", &arg).unwrap(), vm1.call("good_bt_ne", &arg).unwrap(), "n={n}");
        }

        // Negative: degree-3 accumulator (`i * i * i`) must NOT fold.
        let deg3 = r#"
func @cube(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  one = iconst.i32 1
  jump block1(z, z)
block1(i: i32, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3(acc)
block2:
  sq = imul i, i
  cb = imul sq, i
  nacc = iadd acc, cb
  ni = iadd i, one
  jump block1(ni, nacc)
block3(res: i32):
  return res
}
"#;
        let mut m_d3 = parse_module(deg3).unwrap();
        let cxd3 = PassCtx { decls: &m_d3.decls, level: OptLevel::O2, attrs: None };
        assert!(!run(m_d3.bodies[0].as_mut().unwrap(), &cxd3), "degree-3 sum must NOT fold");
    }
}
