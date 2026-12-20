//! Read-only reductions outside the general vectorizer's unit-stride model.
//! Use a single 32-byte vector per stream, then re-enter the original header
//! (including every bounds check) with the two updated header arguments.

use super::*;
use BinaryOp::{Band, Iadd, Imul, Ishl, Isub, Ushr};
use VecShape::{I16x16, I64x4};

#[derive(Clone, Copy)]
enum Walk {
    Reverse,
    Group(u32),
    Window { start: u32 },
    Indexed,
}

struct Plan {
    walk: Walk,
    ptr: Value,
    len: Value,
    bytes: u32,
    iv: usize,
    entry: Inst,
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
    let entry = f.terminator(pre)?;
    let InstData::Jump { dest: init } = *f.inst(entry) else { return None };
    let InstData::Jump { dest: back } = *f.inst(f.terminator(latch)?) else { return None };
    let params = f.block_params(header);
    if init.block != header || back.block != header || params.len() != 2 || params.iter().any(|&p| f.value_type(p) != Type::I64) {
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
                | InstData::Unary { op: UnaryOp::Uext, .. }
                | InstData::Binary { op: Iadd | Isub | Imul | Ishl | Band, .. } => (),
                InstData::Load { flags, .. } if k != 0 && !flags.contains(MemFlags::VOLATILE) => loads += 1,
                _ => return None,
            }
        }
    }
    let args = f.block_params(f.entry_block()?);
    let cond = test(f, header, second)?;
    let next = |k: usize| f.resolve(f.list(back.args)[k]);
    for iv in 0..2 {
        let i = params[iv];
        let Some(term) = binary(f, next(1 - iv), Iadd).and_then(|ab| other(ab, params[1 - iv])) else { continue };
        for &(p, n, bytes) in &f.ro_slices {
            if !matches!(bytes, 1 | 2 | 4 | 8) {
                continue;
            }
            let (ptr, len) = (*args.get(p as usize)?, *args.get(n as usize)?);
            let slice = Slice { f, ptr, len, bytes, i };
            let Some(walk) = slice.recognize(cond, f.resolve(f.list(init.args)[iv]), next(iv), term, loads) else { continue };
            let (lo, hi) = match walk {
                Walk::Reverse => (-1, -1),
                Walk::Group(g) => (0, i64::from(g) - 1),
                Walk::Window { start } => (-i64::from(start), 1 - i64::from(start)),
                Walk::Indexed => (0, 0),
            };
            if checks.iter().all(|&(cc, x, y)| cc == IntCC::Ult && y == len && (lo..=hi).any(|k| plus(f, x, i, k))) {
                return Some(Plan { walk, ptr, len, bytes, iv, entry, header });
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

pub(super) fn try_vectorize(f: &mut Function, cfg: &Cfg, chain: &[Block]) -> bool {
    let Some(Plan { walk, ptr, len, bytes, iv, entry, header }) = analyze(f, cfg, chain) else { return false };
    let guard = f.create_block();
    let pre = f.create_block();
    let body = f.create_block();
    let mid = f.create_block();
    let init = f.list(edge(f, entry, 0).args).to_vec();
    *edge_mut(f, entry, 0) = f.block_call(guard, &[]);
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
        // AVX512CD alone is ignored by X86Features::from_names. Even a
        // dead v256 value would cause VecRegs::of to reject this function.
        let (_, m) = optimize(&src.replace("\"avx2\"", "\"avx512cd\""), false);
        let f = m.bodies[0].as_ref().unwrap();
        assert_eq!(f.vector_widths(), (false, false));
        assert!(f.values.iter().all(|v| !v.ty.is_vector()), "{f}");
        for name in ["avx2", "vaes", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512ifma", "avx512vbmi"] {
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
}
