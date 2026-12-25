//! Read-only reductions outside the general vectorizer's unit-stride model.
//! Use a single 32-byte vector per stream, then re-enter the original header
//! (including every bounds check) with the two updated header arguments.

use super::*;
use BinaryOp::{Band, Bor, Bxor, Iadd, Imul, Ishl, Isub, Smax, Smin, Umax, Umin, Ushr};
use VecShape::{I8x32, I16x16, I64x4};

/// Stride-3 byte triple body: either 3 widened byte adds or a 2-op byte tree
/// (`op2(op1(load(d0), load(d1)), load(d2))` or right-nested) zero-extended to `i64`.
#[derive(Clone, Copy)]
enum Group3Body {
    AddWide,
    ByteOps { op1: BinaryOp, op2: BinaryOp, order: [u8; 3], left_nested: bool },
}

#[derive(Clone, Copy)]
enum Walk {
    Reverse,
    Group(u32),
    Window { start: u32 },
    Indexed,
    /// `for i in 0..bound { acc += body(a[3*i], a[3*i+1], a[3*i+2]); }`
    /// with optional in-range checks `(3*i + d) <u len`.
    Group3Idx { bound: Value, body: Group3Body },
    /// `for c in a.chunks_exact(3) { acc += body(c[0], c[1], c[2]); }`
    /// with `(ptr += 3, rem -= 3, rem >=u 3)` and no side checks.
    Group3Ptr { ptr_idx: usize, rem_idx: usize, acc_idx: usize, body: Group3Body },
}

struct Plan {
    walk: Walk,
    ptr: Value,
    len: Value,
    bytes: u32,
    iv: usize,
    /// The terminator and edge that enter the loop.
    entry: (Inst, usize),
    header: Block,
}

fn binary(f: &Function, v: Value, op: BinaryOp) -> Option<[Value; 2]> {
    let &InstData::Binary { op: actual, args } = f.value_inst_data(v)? else { return None };
    (op == actual).then(|| args.map(|x| f.resolve(x)))
}

fn other([a, b]: [Value; 2], x: Value) -> Option<Value> {
    if a == x {
        Some(b)
    } else if b == x {
        Some(a)
    } else {
        None
    }
}

/// Match x + k, allowing either operand order.
fn plus(f: &Function, v: Value, x: Value, k: i64) -> bool {
    (k == 0 && x == v) || binary(f, v, Iadd).and_then(|ab| other(ab, x)).and_then(|c| iconst_sext(f, c)) == Some(k)
}

/// Match `nonnull?(nonnull?(x) + k)` or `nonnull?(nonnull?(x) - (-k))`.
fn plus_nonnull(f: &Function, v: Value, x: Value, k: i64) -> bool {
    let v = strip_nonnull(f, v);
    if k == 0 && v == x {
        return true;
    }
    if let Some([a, b]) = binary(f, v, Iadd) {
        let o = if strip_nonnull(f, a) == x {
            Some(b)
        } else if strip_nonnull(f, b) == x {
            Some(a)
        } else {
            None
        };
        if o.and_then(|c| iconst_sext(f, c)) == Some(k) {
            return true;
        }
    }
    if let Some([a, b]) = binary(f, v, Isub)
        && strip_nonnull(f, a) == x
        && iconst_sext(f, b) == k.checked_neg()
    {
        return true;
    }
    false
}

/// Pure lane-wise `i8` binary ops lowered natively to 1 AVX2 `I8x32` instruction.
fn group3_byte_op(op: BinaryOp) -> bool {
    matches!(op, Bxor | Band | Bor | Iadd | Isub | Umin | Umax | Smin | Smax)
}

/// Matches `3 * i` as `imul(i, 3)`, `i + (i << 1)`, or `i + (i + i)`.
fn is_mul3(f: &Function, v: Value, i: Value) -> bool {
    let v = f.resolve(v);
    if let Some(ab) = binary(f, v, Imul)
        && other(ab, i).and_then(|c| iconst_sext(f, c)) == Some(3)
    {
        return true;
    }
    if let Some(ab) = binary(f, v, Iadd)
        && let Some(o) = other(ab, i)
    {
        if matches!(binary(f, o, Ishl), Some([a, s]) if a == i && iconst_sext(f, s) == Some(1)) {
            return true;
        }
        if binary(f, o, Iadd) == Some([i, i]) {
            return true;
        }
    }
    false
}

/// Matches `3 * i + d` for constant `d`.
fn is_mul3_plus(f: &Function, v: Value, i: Value, d: i64) -> bool {
    let v = f.resolve(v);
    if d == 0 && is_mul3(f, v, i) {
        return true;
    }
    if let Some([a, b]) = binary(f, v, Iadd) {
        if iconst_sext(f, b) == Some(d) && is_mul3(f, a, i) {
            return true;
        }
        if iconst_sext(f, a) == Some(d) && is_mul3(f, b, i) {
            return true;
        }
    }
    false
}

/// Matches a non-volatile `load.i8` at `base + 3*i + d` (`d in 0..=2`), returning `Some(d)`.
fn match_idx3_load_i8(f: &Function, base: Value, i: Value, x: Value) -> Option<u8> {
    let x = f.resolve(x);
    let &InstData::Load { addr, offset, ty: Type::I8, flags } = f.value_inst_data(x)? else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let addr = strip_nonnull(f, addr);
    let [a, b] = binary(f, addr, Iadd)?;
    for (p, idx) in [(a, b), (b, a)] {
        if strip_nonnull(f, p) == base {
            for d in 0..=2i64 {
                if let Some(rem) = d.checked_sub(i64::from(offset))
                    && is_mul3_plus(f, idx, i, rem)
                {
                    return Some(d as u8);
                }
            }
        }
        if let Some(c) = iconst_sext(f, idx)
            && let Some(total) = c.checked_add(i64::from(offset))
            && (0..=2).contains(&total)
            && let Some([pa, pb]) = binary(f, strip_nonnull(f, p), Iadd)
            && ((strip_nonnull(f, pa) == base && is_mul3(f, pb, i))
                || (strip_nonnull(f, pb) == base && is_mul3(f, pa, i)))
        {
            return Some(total as u8);
        }
    }
    None
}

/// Matches a non-volatile `load.i8` at `ptr_param + d` (`d in 0..=2`), returning `Some(d)`.
fn match_ptr3_load_i8(f: &Function, ptr_param: Value, x: Value) -> Option<u8> {
    let x = f.resolve(x);
    let &InstData::Load { addr, offset, ty: Type::I8, flags } = f.value_inst_data(x)? else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let addr = strip_nonnull(f, addr);
    if addr == ptr_param {
        return (0..=2).contains(&offset).then_some(offset as u8);
    }
    if let Some([a, b]) = binary(f, addr, Iadd) {
        for (p, c_val) in [(a, b), (b, a)] {
            if strip_nonnull(f, p) == ptr_param
                && let Some(c) = iconst_sext(f, c_val)
                && let Some(total) = c.checked_add(i64::from(offset))
                && (0..=2).contains(&total)
            {
                return Some(total as u8);
            }
        }
    }
    None
}

/// Matches either `uext.i64(op2(op1(load(d0), load(d1)), load(d2)))` (or right-nested)
/// or `uext.i64(load(d0)) + uext.i64(load(d1)) + uext.i64(load(d2))` where `{d0, d1, d2} = {0, 1, 2}`.
fn match_group3_body(f: &Function, term: Value, load_lane: impl Fn(Value) -> Option<u8>) -> Option<Group3Body> {
    let term = f.resolve(term);
    let distinct3 = |a: u8, b: u8, c: u8| ((1u8 << a) | (1u8 << b) | (1u8 << c)) == 0b111;
    if let Some(&InstData::Unary { op: UnaryOp::Uext, arg, ty: Type::I64 }) = f.value_inst_data(term) {
        let expr = f.resolve(arg);
        if f.value_type(expr) != Type::I8 {
            return None;
        }
        let &InstData::Binary { op: op2, args: [l, r] } = f.value_inst_data(expr)? else { return None };
        if !group3_byte_op(op2) {
            return None;
        }
        let (l, r) = (f.resolve(l), f.resolve(r));
        if let Some(d2) = load_lane(r)
            && let Some(&InstData::Binary { op: op1, args: [a, b] }) = f.value_inst_data(l)
            && group3_byte_op(op1)
            && let (Some(d0), Some(d1)) = (load_lane(a), load_lane(b))
            && distinct3(d0, d1, d2)
        {
            return Some(Group3Body::ByteOps { op1, op2, order: [d0, d1, d2], left_nested: true });
        }
        if let Some(d0) = load_lane(l)
            && let Some(&InstData::Binary { op: op1, args: [a, b] }) = f.value_inst_data(r)
            && group3_byte_op(op1)
            && let (Some(d1), Some(d2)) = (load_lane(a), load_lane(b))
            && distinct3(d0, d1, d2)
        {
            return Some(Group3Body::ByteOps { op1, op2, order: [d0, d1, d2], left_nested: false });
        }
        return None;
    }
    let uext_lane = |v: Value| -> Option<u8> {
        let &InstData::Unary { op: UnaryOp::Uext, arg, ty: Type::I64 } = f.value_inst_data(f.resolve(v))? else { return None };
        load_lane(arg)
    };
    let [a, b] = binary(f, term, Iadd)?;
    for (single, pair) in [(a, b), (b, a)] {
        if let Some(d2) = uext_lane(single)
            && let Some([x, y]) = binary(f, pair, Iadd)
            && let (Some(d0), Some(d1)) = (uext_lane(x), uext_lane(y))
            && distinct3(d0, d1, d2)
        {
            return Some(Group3Body::AddWide);
        }
    }
    None
}

fn defined_in_chain(f: &Function, chain: &[Block], v: Value) -> bool {
    match f.value_def(f.resolve(v)) {
        ValueDef::Param(b, _) => chain.contains(&b),
        ValueDef::Result(i, _) => chain.iter().any(|&b| f.block_insts(b).contains(&i)),
        ValueDef::Alias(_) => unreachable!(),
    }
}

/// 256-bit byte mask keeping lanes with `lane % 3 == r` (`r in 0..3`).
/// Partitions `{0..31}` into 11 + 10 + 11 disjoint lanes (Lean `Wave29Stride.pack32_lane`).
fn mask_mod3(r: usize) -> (u128, u128) {
    let mut lo = 0u128;
    let mut hi = 0u128;
    for j in 0..16 {
        if j % 3 == r {
            lo |= 0xffu128 << (j * 8);
        }
        if (j + 16) % 3 == r {
            hi |= 0xffu128 << (j * 8);
        }
    }
    (lo, hi)
}

fn test(f: &Function, block: Block, stay: Block) -> Option<(Value, bool)> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(block)?) else { return None };
    Some((f.resolve(cond), then_dest.block == stay && else_dest.block != stay))
}

/// Normalize to lhs < rhs, lhs <= rhs, or lhs != rhs on the continuing edge.
fn compare(f: &Function, (cond, yes): (Value, bool)) -> Option<(IntCC, Value, Value)> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let cc = if yes { cc } else { cc.inverse() };
    let (a, b) = (f.resolve(a), f.resolve(b));
    Some(match cc {
        IntCC::Ugt | IntCC::Uge => (cc.swap(), b, a),
        _ => (cc, a, b),
    })
}

struct Slice<'a> {
    f: &'a Function,
    ptr: Value,
    len: Value,
    bytes: u32,
    i: Value,
}

impl Slice<'_> {
    /// Recognize exactly zext(load(ptr + (i+k)*bytes)), including the
    /// precomputed (ptr-1)+i of a window starting at index one.
    fn load(&self, mut x: Value, k: i64) -> bool {
        let Self { f, ptr, bytes, i, .. } = *self;
        if bytes < 8 {
            let Some(&InstData::Unary { op: UnaryOp::Uext, arg, ty: Type::I64 }) = f.value_inst_data(x) else { return false };
            x = arg;
        }
        let Some(&InstData::Load { addr, offset: 0, ty, .. }) = f.value_inst_data(x) else { return false };
        if !ty.is_int() || ty.bytes() != bytes {
            return false;
        }
        let Some([a, b]) = binary(f, addr, Iadd) else { return false };
        [(a, b), (b, a)].into_iter().any(|(base, idx)| {
            let base = strip_nonnull(f, base);
            if bytes == 1
                && idx == i
                && k == -1
                && let Some([a, b]) = binary(f, base, Iadd)
            {
                return [(a, b), (b, a)].into_iter().any(|(p, c)| strip_nonnull(f, p) == ptr && iconst_sext(f, c) == Some(-1));
            }
            if base != ptr {
                return false;
            }
            if bytes == 1 {
                return plus(f, idx, i, k);
            }
            matches!(binary(f, idx, Ishl), Some([v,s]) if iconst_sext(f,s) == Some(i64::from(bytes.ilog2())) && plus(f,v,i,k))
        })
    }

    fn group(&self, mut term: Value, size: u32) -> Option<()> {
        for k in (1..size).rev() {
            let [a, b] = binary(self.f, term, Iadd)?;
            term = if self.load(a, k.into()) {
                b
            } else if self.load(b, k.into()) {
                a
            } else {
                return None;
            };
        }
        self.load(term, 0).then_some(())
    }

    fn recognize(&self, cond: (Value, bool), init: Value, next: Value, term: Value, loads: u32) -> Option<Walk> {
        let Self { f, i, len, bytes, .. } = *self;
        let cmp = compare(f, cond);
        if init == len
            && loads == 1
            && plus(f, next, i, -1)
            && self.load(term, -1)
            && (cond == (i, true) || matches!(cmp, Some((IntCC::Ne,a,b)) if other([a,b],i).is_some_and(|x| iconst_sext(f,x) == Some(0))))
        {
            return Some(Walk::Reverse);
        }
        let start = iconst_sext(f, init)?;
        let (cc, l, r) = cmp?;
        if bytes == 1
            && start == 0
            && matches!(loads, 2 | 4 | 8)
            && plus(f, next, i, loads.into())
            && cc == IntCC::Ule
            && ((r == len && plus(f, l, i, loads.into()))
                || (binary(f, r, Isub) == Some([len, i]) && iconst_sext(f, l) == Some(loads.into())))
        {
            self.group(term, loads)?;
            return Some(Walk::Group(loads));
        }
        if cc != IntCC::Ult || !plus(f, next, i, 1) {
            return None;
        }
        let [a, b] = binary(f, term, Imul)?;
        if bytes == 1
            && loads == 2
            && matches!(start, 0 | 1)
            && r == len
            && plus(f, l, i, 1 - start)
            && [(a, b), (b, a)].into_iter().any(|(x, y)| self.load(x, -start) && self.load(y, 1 - start))
        {
            return Some(Walk::Window { start: u32::try_from(start).ok()? });
        }
        // Slice iterators recover the count from (len << 2) >> 2. The
        // ro_slices size limit makes the mask an identity.
        if bytes == 4
            && loads == 1
            && start == 0
            && l == i
            && (r == len || binary(f, r, Band).and_then(|ab| other(ab, len)).and_then(|m| iconst_sext(f, m)) == Some(i64::MAX >> 1))
            && self.load(other([a, b], i)?, 0)
        {
            return Some(Walk::Indexed);
        }
        None
    }
}

// Wave28Vec.refine: chain_loops supplies a single path to the latch.
// Check every skipped instruction, including dead ones and header effects.
// Side exits may be arbitrary (including unwind paths): only a proved
// in-range comparison can be bypassed, and only in the complete prefix.
fn analyze(f: &Function, cfg: &Cfg, chain: &[Block]) -> Option<Plan> {
    let &[header, second, ..] = chain else { return None };
    let latch = *chain.last()?;
    let &[p, q] = cfg.preds(header) else { return None };
    let pre = if p == latch {
        q
    } else if q == latch {
        p
    } else {
        return None;
    };
    if f.ro_slices.is_empty() || chain.contains(&pre) || chain.contains(&f.entry_block()?) || f.ptr_32 {
        return None;
    }
    // A versioned loop is entered from an arm of the test for its fast copy.
    // Only that edge moves to the vector guard, so the branch stays as it is.
    let term = f.terminator(pre)?;
    let arm = match f.inst(term) {
        InstData::Jump { .. } => 0,
        InstData::Brif { then_dest, .. } => usize::from(then_dest.block != header),
        _ => return None,
    };
    let entry = (term, arm);
    let init = edge(f, term, arm);
    let InstData::Jump { dest: back } = *f.inst(f.terminator(latch)?) else { return None };
    let params = f.block_params(header);
    if init.block != header
        || back.block != header
        || !matches!(params.len(), 2 | 3)
        || params.iter().any(|&p| f.value_type(p) != Type::I64)
    {
        return None;
    }
    let mut loads = 0;
    let mut checks = SmallVec::<[_; 4]>::new();
    for (k, &b) in chain.iter().enumerate() {
        if k != 0 && (!f.block_params(b).is_empty() || cfg.preds(b) != [chain[k - 1]]) {
            return None;
        }
        let (last, body) = f.block_insts(b).split_last()?;
        if k != 0 && b != latch && !matches!(f.inst(*last), InstData::Jump { .. }) {
            checks.push(compare(f, test(f, b, chain[k + 1])?)?);
        }
        for &inst in body {
            match *f.inst(inst) {
                InstData::Iconst { .. }
                | InstData::Icmp { .. }
                | InstData::Unary { op: UnaryOp::Uext | UnaryOp::NonNull, .. }
                | InstData::Binary { op: Iadd | Isub | Imul | Ishl | Band | Bor | Bxor | Umin | Umax | Smin | Smax, .. } => (),
                InstData::Load { flags, .. } if k != 0 && !flags.contains(MemFlags::VOLATILE) => loads += 1,
                _ => return None,
            }
        }
    }
    let args = f.block_params(f.entry_block()?);
    let cond = test(f, header, second)?;
    let next = |k: usize| f.resolve(f.list(back.args)[k]);
    if params.len() == 3 {
        // Wave29Stride.group3_ptr_refine: pointer + countdown `chunks_exact(3)` reduction.
        if !checks.is_empty() || loads != 3 {
            return None;
        }
        let cmp = compare(f, cond)?;
        let init_args = f.list(init.args);
        for &(p, n, bytes) in &f.ro_slices {
            if bytes != 1 {
                continue;
            }
            let (base, len) = (*args.get(p as usize)?, *args.get(n as usize)?);
            for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                let [acc_idx, ptr_idx, rem_idx] = perm;
                if strip_nonnull(f, f.resolve(init_args[ptr_idx])) != base {
                    continue;
                }
                if !plus_nonnull(f, next(ptr_idx), params[ptr_idx], 3)
                    || !plus_nonnull(f, next(rem_idx), params[rem_idx], -3)
                {
                    continue;
                }
                let rem_ok = matches!(cmp, (IntCC::Ule, c, r) if r == params[rem_idx] && iconst_sext(f, c) == Some(3))
                    || matches!(cmp, (IntCC::Ult, c, r) if r == params[rem_idx] && iconst_sext(f, c) == Some(2));
                if !rem_ok {
                    continue;
                }
                let Some(term) = binary(f, next(acc_idx), Iadd).and_then(|ab| other(ab, params[acc_idx])) else {
                    continue;
                };
                if let Some(body) = match_group3_body(f, term, |x| match_ptr3_load_i8(f, params[ptr_idx], x)) {
                    return Some(Plan {
                        walk: Walk::Group3Ptr { ptr_idx, rem_idx, acc_idx, body },
                        ptr: base,
                        len,
                        bytes: 1,
                        iv: rem_idx,
                        entry,
                        header,
                    });
                }
            }
        }
        return None;
    }
    for iv in 0..2 {
        let i = params[iv];
        let Some(term) = binary(f, next(1 - iv), Iadd).and_then(|ab| other(ab, params[1 - iv])) else { continue };
        for &(p, n, bytes) in &f.ro_slices {
            if !matches!(bytes, 1 | 2 | 4 | 8) {
                continue;
            }
            let (ptr, len) = (*args.get(p as usize)?, *args.get(n as usize)?);
            let slice = Slice { f, ptr, len, bytes, i };
            if let Some(walk) = slice.recognize(cond, f.resolve(f.list(init.args)[iv]), next(iv), term, loads) {
                let (lo, hi) = match walk {
                    Walk::Reverse => (-1, -1),
                    Walk::Group(g) => (0, i64::from(g) - 1),
                    Walk::Window { start } => (-i64::from(start), 1 - i64::from(start)),
                    Walk::Indexed => (0, 0),
                    Walk::Group3Idx { .. } | Walk::Group3Ptr { .. } => unreachable!(),
                };
                if checks.iter().all(|&(cc, x, y)| cc == IntCC::Ult && y == len && (lo..=hi).any(|k| plus(f, x, i, k))) {
                    return Some(Plan { walk, ptr, len, bytes, iv, entry, header });
                }
            }
            // Wave29Stride.group3_idx_refine: indexed `0..bound` stride-3 reduction (`probe/three`).
            if bytes == 1
                && loads == 3
                && iconst_sext(f, f.resolve(f.list(init.args)[iv])) == Some(0)
                && plus_nonnull(f, next(iv), i, 1)
                && let Some((IntCC::Ult, l, bound)) = compare(f, cond)
                && l == i
                && !defined_in_chain(f, chain, bound)
                && let Some(body) = match_group3_body(f, term, |x| match_idx3_load_i8(f, ptr, i, x))
                && checks.iter().all(|&(cc, x, y)| cc == IntCC::Ult && y == len && (0..=2).any(|d| is_mul3_plus(f, x, i, d)))
            {
                return Some(Plan { walk: Walk::Group3Idx { bound, body }, ptr, len, bytes: 1, iv, entry, header });
            }
        }
    }
    None
}

/// The same low mask / high shift / add tree as Emitter::widen_pairs.
/// Each sum fits its doubled lane. x86 recognizes the byte sum as vpsadbw.
#[derive(Default)]
struct Vectors {
    pre: Vec<Inst>,
    body: Vec<Inst>,
}

impl Vectors {
    fn constant(&mut self, f: &mut Function, lo: u128, hi: u128) -> Value {
        let mut half = |bits| push(f, &mut self.pre, vconst_data(bits), Type::V128);
        let args = [half(lo), half(hi)];
        push(f, &mut self.pre, InstData::VConcat { args }, Type::V256)
    }

    fn splat(&mut self, f: &mut Function, shape: VecShape, x: u128) -> Value {
        let bits = crate::fold::vsplat(shape.half(), x);
        self.constant(f, bits, bits)
    }

    fn op(&mut self, f: &mut Function, shape: VecShape, op: BinaryOp, a: Value, b: Value) -> Value {
        push(f, &mut self.body, InstData::VBinary { shape, op, args: [a, b] }, Type::V256)
    }

    fn split(&mut self, f: &mut Function, shape: VecShape, v: Value) -> (Value, Value) {
        let bits = shape.lane_bits() / 2;
        let mask = self.splat(f, shape, (1u128 << bits) - 1);
        let by = self.splat(f, shape, bits.into());
        (self.op(f, shape, Band, v, mask), self.op(f, shape, Ushr, v, by))
    }

    fn widen(&mut self, f: &mut Function, mut v: Value, mut bytes: u32) -> Value {
        while bytes < 8 {
            bytes *= 2;
            let shape = VecShape::with_lane(Type::int(bytes * 8).unwrap(), 256).unwrap();
            let (a, b) = self.split(f, shape, v);
            v = self.op(f, shape, Iadd, a, b);
        }
        v
    }

    fn load(&mut self, f: &mut Function, addr: Value, offset: i32) -> Value {
        let flags = MemFlags::READONLY.with(MemFlags::SCOPED);
        push(f, &mut self.body, InstData::Load { ty: Type::V256, flags, addr, offset }, Type::V256)
    }
}

/// Zero-shuffle 32-triple (96-byte) stride-3 AVX2 kernel: processes 11 + 10 + 11
/// triples via overlapping 32-byte loads at offsets `{0, 31, 62}`, combines them into
/// one `I8x32` register via disjoint mod-3 byte masks (`Wave29Stride.pack32_lane`,
/// `Wave29Stride.group3_one_block`), and sums all 32 byte results with one `vpsadbw`
/// (`Vectors::widen`).
fn emit_group3_delta(f: &mut Function, v: &mut Vectors, addr: Value, body: Group3Body) -> Value {
    match body {
        Group3Body::AddWide => {
            let v0 = v.load(f, addr, 0);
            let v1 = v.load(f, addr, 32);
            let v2 = v.load(f, addr, 64);
            let w0 = v.widen(f, v0, 1);
            let w1 = v.widen(f, v1, 1);
            let w2 = v.widen(f, v2, 1);
            let s01 = v.op(f, I64x4, Iadd, w0, w1);
            v.op(f, I64x4, Iadd, s01, w2)
        }
        Group3Body::ByteOps { op1, op2, order, left_nested } => {
            let mut chunk = |base_off: i32, mod3: usize| {
                let loads = [v.load(f, addr, base_off), v.load(f, addr, base_off + 1), v.load(f, addr, base_off + 2)];
                let a = loads[order[0] as usize];
                let b = loads[order[1] as usize];
                let c = loads[order[2] as usize];
                let res = if left_nested {
                    let ab = v.op(f, I8x32, op1, a, b);
                    v.op(f, I8x32, op2, ab, c)
                } else {
                    let bc = v.op(f, I8x32, op1, b, c);
                    v.op(f, I8x32, op2, a, bc)
                };
                let (lo, hi) = mask_mod3(mod3);
                let mask = v.constant(f, lo, hi);
                v.op(f, I8x32, Band, res, mask)
            };
            let x0 = chunk(0, 0);
            let x1 = chunk(31, 2);
            let x2 = chunk(62, 1);
            let x01 = v.op(f, I8x32, Bor, x0, x1);
            let packed = v.op(f, I8x32, Bor, x01, x2);
            v.widen(f, packed, 1)
        }
    }
}

fn emit_group3(f: &mut Function, plan: Plan) -> bool {
    let Plan { walk, ptr, len, iv, entry, header, .. } = plan;
    let guard = f.create_block();
    let pre = f.create_block();
    let body = f.create_block();
    let mid = f.create_block();
    let init = f.list(edge(f, entry.0, entry.1).args).to_vec();
    *edge_mut(f, entry.0, entry.1) = f.block_call(guard, &[]);
    let mut g = Vec::new();
    let mut v = Vectors::default();
    let mut m = Vec::new();
    let bin = |f: &mut Function, out: &mut Vec<Inst>, op, x, y| push(f, out, InstData::Binary { op, args: [x, y] }, Type::I64);
    let step96 = konst(f, &mut g, Type::I64, 96);
    let z = v.constant(f, 0, 0);
    let mut resume = init.clone();
    match walk {
        Walk::Group3Idx { bound, body: gbody } => {
            // Guard: k = bound & !31; go = (k != 0) & (k <= u64::MAX / 3) & (k * 3 <= len).
            // Matches Lean `Wave29Stride.group3_idx_refine`.
            let round_mask = konst(f, &mut g, Type::I64, (!31u64).into());
            let k = bin(f, &mut g, Band, bound, round_mask);
            let zero = konst(f, &mut g, Type::I64, 0);
            let nz = push(f, &mut g, InstData::Icmp { cc: IntCC::Ne, args: [k, zero] }, Type::I8);
            let max_k = konst(f, &mut g, Type::I64, (u64::MAX / 3).into());
            let no_ovf = push(f, &mut g, InstData::Icmp { cc: IntCC::Ule, args: [k, max_k] }, Type::I8);
            let three = konst(f, &mut g, Type::I64, 3);
            let bytes = bin(f, &mut g, Imul, k, three);
            let in_bounds = push(f, &mut g, InstData::Icmp { cc: IntCC::Ule, args: [bytes, len] }, Type::I8);
            let go0 = push(f, &mut g, InstData::Binary { op: Band, args: [nz, no_ovf] }, Type::I8);
            let go = push(f, &mut g, InstData::Binary { op: Band, args: [go0, in_bounds] }, Type::I8);
            let then_dest = f.block_call(pre, &[]);
            let else_dest = f.block_call(header, &init);
            g.push(f.make_inst(InstData::Brif { cond: go, then_dest, else_dest }, &[]));

            let end_ptr = bin(f, &mut v.pre, Iadd, ptr, bytes);
            let cur_ptr = f.append_block_param(body, Type::I64);
            let sum = f.append_block_param(body, Type::V256);

            let delta = emit_group3_delta(f, &mut v, cur_ptr, gbody);
            let total = v.op(f, I64x4, Iadd, sum, delta);
            let dest = f.block_call(body, &[ptr, z]);
            v.pre.push(f.make_inst(InstData::Jump { dest }, &[]));
            let next_ptr = bin(f, &mut v.body, Iadd, cur_ptr, step96);
            let more = push(f, &mut v.body, InstData::Icmp { cc: IntCC::Ne, args: [next_ptr, end_ptr] }, Type::I8);
            let then_dest = f.block_call(body, &[next_ptr, total]);
            let else_dest = f.block_call(mid, &[]);
            v.body.push(f.make_inst(InstData::Brif { cond: more, then_dest, else_dest }, &[]));

            let reduced = push(f, &mut m, InstData::VReduce { op: Iadd, shape: I64x4, arg: total }, Type::I64);
            resume[iv] = k;
            resume[1 - iv] = bin(f, &mut m, Iadd, resume[1 - iv], reduced);
        }
        Walk::Group3Ptr { ptr_idx, rem_idx, acc_idx, body: gbody } => {
            // Guard: go = (rem0 >=u 96) & (rem0 <=u len).
            // Matches Lean `Wave29Stride.group3_ptr_refine`.
            let rem0 = init[rem_idx];
            let enough = push(f, &mut g, InstData::Icmp { cc: IntCC::Uge, args: [rem0, step96] }, Type::I8);
            let in_bounds = push(f, &mut g, InstData::Icmp { cc: IntCC::Ule, args: [rem0, len] }, Type::I8);
            let go = push(f, &mut g, InstData::Binary { op: Band, args: [enough, in_bounds] }, Type::I8);
            let then_dest = f.block_call(pre, &[]);
            let else_dest = f.block_call(header, &init);
            g.push(f.make_inst(InstData::Brif { cond: go, then_dest, else_dest }, &[]));

            let cur_ptr = f.append_block_param(body, Type::I64);
            let cur_rem = f.append_block_param(body, Type::I64);
            let sum = f.append_block_param(body, Type::V256);

            let delta = emit_group3_delta(f, &mut v, cur_ptr, gbody);
            let total = v.op(f, I64x4, Iadd, sum, delta);
            let dest = f.block_call(body, &[init[ptr_idx], rem0, z]);
            v.pre.push(f.make_inst(InstData::Jump { dest }, &[]));
            let next_ptr = bin(f, &mut v.body, Iadd, cur_ptr, step96);
            let next_rem = bin(f, &mut v.body, Isub, cur_rem, step96);
            let more = push(f, &mut v.body, InstData::Icmp { cc: IntCC::Uge, args: [next_rem, step96] }, Type::I8);
            let then_dest = f.block_call(body, &[next_ptr, next_rem, total]);
            let else_dest = f.block_call(mid, &[]);
            v.body.push(f.make_inst(InstData::Brif { cond: more, then_dest, else_dest }, &[]));

            let reduced = push(f, &mut m, InstData::VReduce { op: Iadd, shape: I64x4, arg: total }, Type::I64);
            resume[ptr_idx] = next_ptr;
            resume[rem_idx] = next_rem;
            resume[acc_idx] = bin(f, &mut m, Iadd, resume[acc_idx], reduced);
        }
        _ => unreachable!(),
    }
    let dest = f.block_call(header, &resume);
    m.push(f.make_inst(InstData::Jump { dest }, &[]));
    f.blocks[guard.index()].insts = g;
    f.blocks[pre.index()].insts = v.pre;
    f.blocks[body.index()].insts = v.body;
    f.blocks[mid.index()].insts = m;
    let pos = f.layout.iter().position(|&b| b == header).unwrap();
    f.layout.splice(pos..pos, [guard, pre, body, mid]);
    true
}

pub(super) fn try_vectorize(f: &mut Function, cfg: &Cfg, chain: &[Block]) -> bool {
    let Some(plan) = analyze(f, cfg, chain) else { return false };
    if matches!(plan.walk, Walk::Group3Idx { .. } | Walk::Group3Ptr { .. }) {
        return emit_group3(f, plan);
    }
    let Plan { walk, ptr, len, bytes, iv, entry, header } = plan;
    let guard = f.create_block();
    let pre = f.create_block();
    let body = f.create_block();
    let mid = f.create_block();
    let init = f.list(edge(f, entry.0, entry.1).args).to_vec();
    *edge_mut(f, entry.0, entry.1) = f.block_call(guard, &[]);
    let mut g = Vec::new();
    let bin = |f: &mut Function, out: &mut Vec<Inst>, op, x, y| push(f, out, InstData::Binary { op, args: [x, y] }, Type::I64);
    let zero = konst(f, &mut g, Type::I64, 0);
    let width = 32 / bytes;
    let stride = konst(f, &mut g, Type::I64, width.into());
    let window = matches!(walk, Walk::Window { .. });
    let reverse = matches!(walk, Walk::Reverse);
    // For windows, one extra byte must exist. len-1 may wrap at zero
    // but that case fails the guard on the original length.
    let min = konst(f, &mut g, Type::I64, (width + u32::from(window)).into());
    let mut go = push(f, &mut g, InstData::Icmp { cc: IntCC::Uge, args: [len, min] }, Type::I8);
    let n = if window {
        let one = konst(f, &mut g, Type::I64, 1);
        bin(f, &mut g, Isub, len, one)
    } else {
        len
    };
    let mask = u128::from(width - 1);
    let mask = konst(f, &mut g, Type::I64, if reverse { mask } else { !mask });
    let end = bin(f, &mut g, Band, n, mask);
    let mut v = Vectors::default();
    let z = v.constant(f, 0, 0);
    let cursor = f.append_block_param(body, Type::I64);
    let sum = f.append_block_param(body, Type::V256);
    let mut first: SmallVec<[Value; 3]> = smallvec::smallvec![if reverse { len } else { zero }, z];
    let next = bin(f, &mut v.body, if reverse { Isub } else { Iadd }, cursor, stride);
    let mut back: SmallVec<[Value; 3]> = smallvec::smallvec![next, Value::INVALID];
    let index = if reverse { next } else { cursor };
    let offset = if bytes == 1 {
        index
    } else {
        let shift = konst(f, &mut g, Type::I64, bytes.ilog2().into());
        bin(f, &mut v.body, Ishl, index, shift)
    };
    let addr = bin(f, &mut v.body, Iadd, ptr, offset);
    let raw = v.load(f, addr, 0);
    let delta = match walk {
        Walk::Reverse | Walk::Group(_) => v.widen(f, raw, bytes),
        Walk::Window { .. } => {
            // Even and odd windows are adjacent bytes of two overlapping
            // loads. No shuffle, and 255*255 fits in an unsigned word.
            let shifted = v.load(f, addr, 1);
            let mut products = |x| {
                let (a, b) = v.split(f, I16x16, x);
                let prod = v.op(f, I16x16, Imul, a, b);
                v.widen(f, prod, 2)
            };
            let (even, odd) = (products(raw), products(shifted));
            v.op(f, I64x4, Iadd, even, odd)
        }
        Walk::Indexed => {
            // vpmuludq consumes the low dwords. Keep the entire loop
            // scalar if an index might exceed u32::MAX.
            let limit = konst(f, &mut g, Type::I64, 1 << 32);
            let fits = push(f, &mut g, InstData::Icmp { cc: IntCC::Ule, args: [len, limit] }, Type::I8);
            go = push(f, &mut g, InstData::Binary { op: Band, args: [go, fits] }, Type::I8);
            let indices = f.append_block_param(body, Type::V256);
            first.push(v.constant(f, 2 << 64, (6 << 64) | 4));
            let step = v.splat(f, I64x4, width.into());
            back.push(v.op(f, I64x4, Iadd, indices, step));
            let one = v.splat(f, I64x4, 1);
            let odd = v.op(f, I64x4, Iadd, indices, one);
            let mask = v.splat(f, I64x4, u32::MAX.into());
            let even = v.op(f, I64x4, Band, indices, mask);
            let odd = v.op(f, I64x4, Band, odd, mask);
            let (lo, hi) = v.split(f, I64x4, raw);
            let a = v.op(f, I64x4, Imul, lo, even);
            let b = v.op(f, I64x4, Imul, hi, odd);
            v.op(f, I64x4, Iadd, a, b)
        }
        Walk::Group3Idx { .. } | Walk::Group3Ptr { .. } => unreachable!(),
    };
    let total = v.op(f, I64x4, Iadd, sum, delta);
    back[1] = total;
    let more = push(f, &mut v.body, InstData::Icmp { cc: IntCC::Ne, args: [next, end] }, Type::I8);
    let then_dest = f.block_call(body, &back);
    let else_dest = f.block_call(mid, &[]);
    v.body.push(f.make_inst(InstData::Brif { cond: more, then_dest, else_dest }, &[]));
    let dest = f.block_call(body, &first);
    v.pre.push(f.make_inst(InstData::Jump { dest }, &[]));
    let then_dest = f.block_call(pre, &[]);
    let else_dest = f.block_call(header, &init);
    g.push(f.make_inst(InstData::Brif { cond: go, then_dest, else_dest }, &[]));

    let mut m = Vec::new();
    let reduced = push(f, &mut m, InstData::VReduce { op: Iadd, shape: I64x4, arg: total }, Type::I64);
    let mut resume = init;
    resume[1 - iv] = bin(f, &mut m, Iadd, resume[1 - iv], reduced);
    resume[iv] = if matches!(walk, Walk::Window { start: 1 }) {
        let one = konst(f, &mut m, Type::I64, 1);
        bin(f, &mut m, Iadd, next, one)
    } else {
        next
    };
    let dest = f.block_call(header, &resume);
    m.push(f.make_inst(InstData::Jump { dest }, &[]));
    f.blocks[guard.index()].insts = g;
    f.blocks[pre.index()].insts = v.pre;
    f.blocks[body.index()].insts = v.body;
    f.blocks[mid.index()].insts = m;
    let pos = f.layout.iter().position(|&b| b == header).unwrap();
    f.layout.splice(pos..pos, [guard, pre, body, mid]);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};
    use std::fmt::Write;

    const REVERSE: &str = r#"
  jump block1(n, seed)
block1(i: i64, acc: i64):
  brif i, block2, block3
block2:
  j = iadd i, minus
  addr = iadd base, j
  x = load.i8 notrap aligned addr
  term = uext.i64 x
  sum = iadd term, acc
  jump block1(j, sum)
block3:
  return acc
"#;

    const GROUP: &str = r#"
  jump block1(z, seed)
block1(i: i64, acc: i64):
  j = iadd i, four
  ok = icmp uge n, j
  brif ok, block2, block4
block2:
  valid = icmp ult i, n
  brif valid, block3, block5
block3:
  p0 = iadd base, i
  a0 = load.i8 p0
  x0 = uext.i64 a0
  j1 = iadd i, one
  p1 = iadd base, j1
  a1 = load.i8 p1
  x1 = uext.i64 a1
  j2 = iadd i, two
  p2 = iadd base, j2
  a2 = load.i8 p2
  x2 = uext.i64 a2
  j3 = iadd i, three
  p3 = iadd base, j3
  a3 = load.i8 p3
  x3 = uext.i64 a3
  s1 = iadd x0, x1
  s2 = iadd s1, x2
  term = iadd s2, x3
  sum = iadd term, acc
  jump block1(j, sum)
block4:
  return acc
block5:
  trap 1
"#;

    const PAIRS: &str = r#"
  jump block1(z, seed)
block1(i: i64, acc: i64):
  j = iadd i, one
  ok = icmp ult j, n
  brif ok, block2, block3
block2:
  p0 = iadd base, i
  p1 = iadd base, j
  a0 = load.i8 p0
  a1 = load.i8 p1
  x0 = uext.i64 a0
  x1 = uext.i64 a1
  term = imul x0, x1
  sum = iadd acc, term
  jump block1(j, sum)
block3:
  return acc
"#;

    const INDEXED: &str = r#"
  mask = iconst.i64 4611686018427387903
  bound = band n, mask
  jump block1(seed, z)
block1(acc: i64, i: i64):
  off = ishl i, two
  p = iadd base, off
  done = icmp uge i, bound
  brif done, block3, block2
block2:
  x = load.i32 p
  w = uext.i64 x
  term = imul i, w
  sum = iadd acc, term
  j = iadd i, one
  jump block1(sum, j)
block3:
  return acc
"#;

    fn source(body: &str, bytes: u32) -> String {
        let mut data = String::new();
        for k in 0..(100 * bytes) {
            let b = if k % 7 < 3 { 255 } else { (k * 173 + 27) % 256 };
            write!(data, "\\{b:02x}").unwrap();
        }
        format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i64) -> i64 local target_features "avx2" {{
  ro_slices 0 1 {bytes}
block0(base: i64, n: i64):
  seed = iconst.i64 -100
  minus = iconst.i64 -1
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
  four = iconst.i64 4
{body}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  r = call @kernel(base, n)
  return r
}}
"#
        )
    }

    fn optimize(source: &str, expect: bool) -> (Module, Module) {
        let mut m = parse_module(source).unwrap();
        m.decls.x86_64 = true;
        verify_module(&m).unwrap();
        let original = m.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[0].as_mut().unwrap();
        super::super::run(f, &cx);
        let mut wide = 0;
        for (_, i) in f.layout_insts() {
            if let InstData::Load { ty: Type::V256, flags, .. } = *f.inst(i) {
                assert_eq!(flags, MemFlags::READONLY.with(MemFlags::SCOPED));
                wide += 1;
            }
        }
        assert_eq!(wide != 0, expect, "{f}");
        verify_module(&m).unwrap();
        (original, m)
    }

    fn check(body: &str, bytes: u32) {
        let (before, after) = optimize(&source(body, bytes), true);
        let driver = before.decls.func_by_name("drive").unwrap();
        for n in 0..=100 {
            let args = [Val::i64(n)];
            let scalar = run_outcome(&before, driver, &args, 10000);
            assert!(scalar.result.is_ok());
            check_refines(&scalar, &run_outcome(&after, driver, &args, 10000)).unwrap_or_else(|e| panic!("n={n}: {e}"));
        }
    }

    #[test]
    fn every_remainder_and_wrapping_seed() {
        check(REVERSE, 1);
        check(&REVERSE.replace("brif i,", "go = icmp ne i, z\n  brif go,"), 1);
        for (bytes, sh) in [(2, "one"), (4, "two"), (8, "three")] {
            let body = REVERSE
                .replace("addr = iadd base, j", &format!("off = ishl j, {sh}\n  addr = iadd base, off"))
                .replace("load.i8", &format!("load.i{}", 8 * bytes));
            let body = if bytes == 8 { body.replace("term = uext.i64 x\n  sum = iadd term", "sum = iadd x") } else { body };
            check(&body, bytes);
        }
        check(GROUP, 1);
        check(&GROUP.replace("ok = icmp uge n, j", "left = isub n, i\n  ok = icmp uge left, four"), 1);
        check(PAIRS, 1);
        let tail = PAIRS
            .replace("jump block1(z, seed)", "prev = iadd base, minus\n  jump block1(one, seed)")
            .replace("ult j, n", "ult i, n")
            .replace("p0 = iadd base, i", "p0 = iadd prev, i")
            .replace("p1 = iadd base, j", "p1 = iadd base, i");
        check(&tail, 1);
        check(INDEXED, 4);
    }

    #[test]
    fn reverse_requires_backend_avx2() {
        let src = source(REVERSE, 1);
        // X86Features::from_names gives no YMM registers without a feature
        // that has them. Even a dead v256 value would cause VecRegs::of to
        // reject this function.
        let (_, m) = optimize(&src.replace("\"avx2\"", "\"sse4.2\""), false);
        let f = m.bodies[0].as_ref().unwrap();
        assert_eq!(f.vector_widths(), (false, false));
        assert!(f.values.iter().all(|v| !v.ty.is_vector()), "{f}");
        for name in ["avx2", "vaes", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512ifma", "avx512vbmi", "avx512cd"] {
            optimize(&src.replace("avx2", name), true);
        }
    }

    #[test]
    fn reject_unsafe_neighbors() {
        for bad in [
            source(REVERSE, 1).replace(" target_features \"avx2\"", ""),
            source(REVERSE, 1).replace("ro_slices 0 1 1", ""),
            source(REVERSE, 1).replace("notrap aligned", "volatile"),
            source(REVERSE, 1).replace("jump block1(j, sum)", "bad = iadd i, one\n  jump block1(bad, sum)"),
            source(REVERSE, 1).replace("iadd term, acc", "isub term, acc"),
            source(REVERSE, 1).replace("iadd base, j", "iadd base, i"),
            source(REVERSE, 1).replace("  brif i,", "  store z, base\n  brif i,"),
            source(REVERSE, 1).replace("  brif i,", "  brif n,"),
            source(GROUP, 1).replace("valid = icmp ult i, n", "valid = icmp ult j, n"),
            source(GROUP, 1).replace("load.i8 p3", "load.i8 p2"),
            source(PAIRS, 1).replace("jump block1(z, seed)", "jump block1(one, seed)"),
            source(PAIRS, 1).replace("icmp ult j, n", "icmp ule j, n"),
            source(INDEXED, 4).replace("4611686018427387903", "65535"),
        ] {
            optimize(&bad, false);
        }
    }

    const GROUP3_IDX: &str = r#"
  bound = udiv n, three
  jump block1(z, seed)
block1(i: i64, acc: i64):
  ok = icmp ult i, bound
  brif ok, block2, block6
block2:
  i3 = imul i, three
  c0 = icmp ult i3, n
  brif c0, block3, block7
block3:
  i3p1 = iadd i3, one
  c1 = icmp ult i3p1, n
  brif c1, block4, block7
block4:
  i3p2 = iadd i3, two
  c2 = icmp ult i3p2, n
  brif c2, block5, block7
block5:
  p0 = iadd base, i3
  a0 = load.i8 p0
  p1 = iadd base, i3p1
  a1 = load.i8 p1
  p2 = iadd base, i3p2
  a2 = load.i8 p2
  t0 = bxor a0, a1
  t1 = bxor t0, a2
  term = uext.i64 t1
  sum = iadd acc, term
  j = iadd i, one
  jump block1(j, sum)
block6:
  return acc
block7:
  trap 1
"#;

    const GROUP3_PTR: &str = r#"
  pinit = nonnull.i64 base
  jump block1(pinit, n, seed)
block1(p: i64, rem: i64, acc: i64):
  ok = icmp uge rem, three
  brif ok, block2, block3
block2:
  q = nonnull.i64 p
  a0 = load.i8 q
  a1 = load.i8 q+1
  a2 = load.i8 q+2
  t0 = bxor a0, a1
  t1 = bxor t0, a2
  term = uext.i64 t1
  sum = iadd acc, term
  p1 = iadd q, three
  pnext = nonnull.i64 p1
  rnext = isub rem, three
  jump block1(pnext, rnext, sum)
block3:
  off = isub p, base
  r1 = bxor acc, off
  r2 = bxor r1, rem
  return r2
"#;

    fn source_len(body: &str, len: usize) -> String {
        let mut data = String::new();
        for k in 0..len {
            let b = if k % 7 < 3 { 255 } else { (k * 173 + 27) % 256 };
            write!(data, "\\{b:02x}").unwrap();
        }
        format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i64) -> i64 local target_features "avx2" {{
  ro_slices 0 1 1
block0(base: i64, n: i64):
  seed = iconst.i64 -100
  minus = iconst.i64 -1
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
  four = iconst.i64 4
{body}
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @buf
  r = call @kernel(base, n)
  return r
}}
"#
        )
    }

    fn source_arg3(body: &str, len: usize) -> String {
        let mut data = String::new();
        for k in 0..len {
            let b = if k % 7 < 3 { 255 } else { (k * 173 + 27) % 256 };
            write!(data, "\\{b:02x}").unwrap();
        }
        format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i64, i64) -> i64 local target_features "avx2" {{
  ro_slices 0 1 1
block0(base: i64, n: i64, extra: i64):
  seed = iconst.i64 -100
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  three = iconst.i64 3
{body}
}}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, extra: i64):
  base = symbol_addr @buf
  r = call @kernel(base, n, extra)
  return r
}}
"#
        )
    }

    #[test]
    fn group3_idx_and_ptr_every_remainder_and_op_refines() {
        let check_all_lens = |src: &str, max_n: i64| {
            let (before, after) = optimize(src, true);
            let driver = before.decls.func_by_name("drive").unwrap();
            for n in 0..=max_n {
                let args = [Val::i64(n)];
                let scalar = run_outcome(&before, driver, &args, 20000);
                assert!(scalar.result.is_ok(), "scalar failed n={n}: {:?}", scalar.result);
                check_refines(&scalar, &run_outcome(&after, driver, &args, 20000))
                    .unwrap_or_else(|e| panic!("n={n}: {e}"));
            }
        };

        // Indexed stride-3 (`probe/three`) across lengths 0..=210 (0, 1, 2+ full 96B blocks + all mod-3/mod-32 remainders).
        check_all_lens(&source_len(GROUP3_IDX, 210), 210);
        // `3*i` as `i + (i << 1)` and `i + (i + i)` and offset loads.
        check_all_lens(
            &source_len(
                &GROUP3_IDX.replace("i3 = imul i, three", "i2 = ishl i, one\n  i3 = iadd i, i2"),
                120,
            ),
            120,
        );
        check_all_lens(
            &source_len(
                &GROUP3_IDX.replace("i3 = imul i, three", "i2 = iadd i, i\n  i3 = iadd i2, i"),
                120,
            ),
            120,
        );

        // Pointer + countdown stride-3 (`chunks_exact(3)`) across lengths 0..=210, verifying live-out ptr & rem.
        check_all_lens(&source_len(GROUP3_PTR, 210), 210);

        // Every supported lane-wise byte op (left-nested and right-nested, non-commutative, permuted lanes).
        for (op1, op2, right) in [
            ("bxor", "bxor", false),
            ("band", "bor", false),
            ("iadd", "isub", false),
            ("isub", "iadd", true),
            ("umin", "umax", false),
            ("smin", "smax", true),
        ] {
            let tree = if right {
                format!("t0 = {op1} a2, a0\n  t1 = {op2} a1, t0")
            } else {
                format!("t0 = {op1} a2, a0\n  t1 = {op2} t0, a1")
            };
            check_all_lens(&source_len(&GROUP3_IDX.replace("t0 = bxor a0, a1\n  t1 = bxor t0, a2", &tree), 120), 120);
            check_all_lens(&source_len(&GROUP3_PTR.replace("t0 = bxor a0, a1\n  t1 = bxor t0, a2", &tree), 120), 120);
        }

        // `AddWide` body: `uext.i64(a0) + uext.i64(a1) + uext.i64(a2)`.
        let add_wide = "w0 = uext.i64 a0\n  w1 = uext.i64 a1\n  w2 = uext.i64 a2\n  s0 = iadd w0, w1\n  term = iadd s0, w2";
        check_all_lens(&source_len(&GROUP3_IDX.replace("t0 = bxor a0, a1\n  t1 = bxor t0, a2\n  term = uext.i64 t1", add_wide), 120), 120);
        check_all_lens(&source_len(&GROUP3_PTR.replace("t0 = bxor a0, a1\n  t1 = bxor t0, a2\n  term = uext.i64 t1", add_wide), 120), 120);

        // Guard soundness controls with independent `bound` / `rem0`:
        // - `bound * 3` wrapping `u64` (`extra = (u64::MAX / 3) + 1 + 32 = 0x5555_5555_5555_5576`, masked to `0x5555_5555_5555_5560`)
        // - `bound * 3 > n` (must trap identically, never OOB-load)
        // - `rem0 > n` on `GROUP3_PTR` (must take scalar path, never OOB-load beyond `ro_slices` len)
        let idx_bound = GROUP3_IDX.replace("bound = udiv n, three", "bound = iadd extra, z");
        let (before_i, after_i) = optimize(&source_arg3(&idx_bound, 200), true);
        let drive_i = before_i.decls.func_by_name("drive").unwrap();
        for (n, bound) in [
            (0i64, 0i64),
            (96, 32),
            (96, 33),
            (95, 32),
            (100, 64),
            (192, 64),
            (191, 64),
            (100, 0x5555_5555_5555_5560u64 as i64),
            (200, u64::MAX as i64),
        ] {
            let args = [Val::i64(n), Val::i64(bound)];
            let scalar = run_outcome(&before_i, drive_i, &args, 5000);
            check_refines(&scalar, &run_outcome(&after_i, drive_i, &args, 5000))
                .unwrap_or_else(|e| panic!("idx n={n} bound={bound:#x}: {e}"));
        }

        let ptr_rem = GROUP3_PTR.replace("jump block1(pinit, n, seed)", "jump block1(pinit, extra, seed)");
        let (before_p, after_p) = optimize(&source_arg3(&ptr_rem, 200), true);
        let drive_p = before_p.decls.func_by_name("drive").unwrap();
        // When `rem0 <= n`, both succeed with identical results; when `rem0 > n` (with `n = 60, rem0 = 96`),
        // `go` guard (`rem0 <=u len`) sends it to scalar so `rem0` only accesses within the actual backing
        // buffer (200 bytes) without reading past `rem0` or taking the vector path when `rem0 > n`.
        for (n, rem0) in [(0, 0), (96, 96), (120, 96), (195, 195), (60, 96), (10, 99), (120, 120)] {
            let args = [Val::i64(n), Val::i64(rem0)];
            let scalar = run_outcome(&before_p, drive_p, &args, 5000);
            check_refines(&scalar, &run_outcome(&after_p, drive_p, &args, 5000))
                .unwrap_or_else(|e| panic!("ptr n={n} rem0={rem0}: {e}"));
        }
    }

    /// A loop that `range_version` freed of its bounds checks is entered from
    /// an arm of the version test: both arms, and the other arm keeps its target.
    #[test]
    fn group3_enters_from_a_version_test() {
        let free = GROUP3_IDX
            .replace("brif c0, block3, block7", "jump block3")
            .replace("brif c1, block4, block7", "jump block4")
            .replace("brif c2, block5, block7", "jump block5")
            .replace("block7:\n  trap 1", "block7:\n  return minus");
        assert_eq!(free.matches("brif").count(), 1);
        for brif in ["fits = icmp ule b3, n\n  brif fits, block1(z, seed), block7", "over = icmp ugt b3, n\n  brif over, block7, block1(z, seed)"] {
            let body = free
                .replace("bound = udiv n, three", "bound = iadd extra, z\n  b3 = imul bound, three")
                .replace("jump block1(z, seed)", brif)
                .replace("return minus", "return z");
            assert_eq!(body.matches(brif).count(), 1);
            let (before, after) = optimize(&source_arg3(&body, 210), true);
            let driver = before.decls.func_by_name("drive").unwrap();
            for n in [0i64, 1, 95, 96, 97, 100, 191, 192, 210] {
                for bound in 0..=71 {
                    let args = [Val::i64(n), Val::i64(bound)];
                    let scalar = run_outcome(&before, driver, &args, 20000);
                    assert!(scalar.result.is_ok(), "scalar failed n={n} bound={bound}: {:?}", scalar.result);
                    check_refines(&scalar, &run_outcome(&after, driver, &args, 20000))
                        .unwrap_or_else(|e| panic!("n={n} bound={bound}: {e}"));
                }
            }
        }
    }

    #[test]
    fn group3_reject_unsafe_neighbors() {
        for bad in [
            source_len(GROUP3_IDX, 100).replace(" target_features \"avx2\"", ""),
            source_len(GROUP3_IDX, 100).replace("ro_slices 0 1 1", ""),
            source_len(GROUP3_IDX, 100).replace("a0 = load.i8 p0", "a0 = load.i8 volatile p0"),
            // Duplicate lane (violates `distinct3` / `pack32_lane` bijection).
            source_len(GROUP3_IDX, 100).replace("t1 = bxor t0, a2", "t1 = bxor t0, a1"),
            // Unsupported byte op (`imul` is not a native `I8x32` op).
            source_len(GROUP3_IDX, 100).replace("t0 = bxor a0, a1", "t0 = imul a0, a1"),
            // Non-stride-3 scale.
            source_len(GROUP3_IDX, 100).replace("i3 = imul i, three", "i3 = imul i, four"),
            // Wrong header exit comparison (`ule` instead of `ult`).
            source_len(GROUP3_IDX, 100).replace("ok = icmp ult i, bound", "ok = icmp ule i, bound"),
            // Non-zero start IV.
            source_len(GROUP3_IDX, 100).replace("jump block1(z, seed)", "jump block1(one, seed)"),
            // Wrong side bounds check (`ule` instead of `ult`).
            source_len(GROUP3_IDX, 100).replace("c0 = icmp ult i3, n", "c0 = icmp ule i3, n"),
            // Non-add accumulator.
            source_len(GROUP3_IDX, 100).replace("sum = iadd acc, term", "sum = isub acc, term"),
            // Loop-carried store.
            source_len(GROUP3_IDX, 100).replace("  ok = icmp ult", "  store z, base\n  ok = icmp ult"),
            // `Group3Ptr` negative controls:
            source_len(GROUP3_PTR, 100).replace(" target_features \"avx2\"", ""),
            source_len(GROUP3_PTR, 100).replace("ro_slices 0 1 1", ""),
            source_len(GROUP3_PTR, 100).replace("a2 = load.i8 q+2", "a2 = load.i8 q+1"),
            source_len(GROUP3_PTR, 100).replace("ok = icmp uge rem, three", "ok = icmp ugt rem, three"),
            source_len(GROUP3_PTR, 100).replace("p1 = iadd q, three", "p1 = iadd q, four"),
            source_len(GROUP3_PTR, 100).replace("rnext = isub rem, three", "rnext = isub rem, four"),
            source_len(GROUP3_PTR, 100).replace("pinit = nonnull.i64 base", "pinit = iadd base, one"),
            source_len(GROUP3_PTR, 100).replace("sum = iadd acc, term", "sum = bxor acc, term"),
            source_len(GROUP3_PTR, 100).replace("a0 = load.i8 q", "a0 = load.i8 volatile q"),
        ] {
            optimize(&bad, false);
        }
    }
}
