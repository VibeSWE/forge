//! A failed predicate here continues with the next element, unlike a
//! side exit in `chain_loops`. Pack the pure floating-point calculation
//! and predicates, then execute the guarded stores in lane order.
use super::*;
use crate::unroll::remap_inst;
use BinaryOp::*;
use VecShape::{F64x2, I64x2};

struct Plan {
    header: Block,
    entry: Inst,
    resume: Inst,
    end: Value,
    offset: i64,
    convert: Value,
    math: Vec<Inst>,
    stores: Vec<Inst>,
}

pub(super) fn run(f: &mut Function, cfg: &Cfg) -> bool {
    // Bound code growth to one versioned loop per function.
    let Some(p) = f.layout.iter().find_map(|&h| find(f, cfg, h)) else { return false };
    emit(f, p);
    true
}

fn increment(f: &Function, v: Value, base: Value) -> Option<i64> {
    let InstData::Binary { op: Iadd, args: [a, b] } = *f.value_inst_data(f.resolve(v))? else { return None };
    if f.resolve(a) == base {
        iconst_sext(f, b)
    } else if f.resolve(b) == base {
        iconst_sext(f, a)
    } else {
        None
    }
}

// The only loop-carried values are a pointer and an enumeration index.
// Each predicate either continues with exactly the same two increments
// as the store, or falls through to a private, parameterless successor.
fn find(f: &Function, cfg: &Cfg, h: Block) -> Option<Plan> {
    let &[ptr, index] = f.block_params(h) else { return None };
    if f.value_type(ptr) != Type::I64 || f.value_type(index) != Type::I64 || f.blocks[h.index()].cold {
        return None;
    }
    let &[nn, test, br] = f.block_insts(h) else { return None };
    let InstData::Unary { op: UnaryOp::NonNull, arg, .. } = *f.inst(nn) else { return None };
    let cursor = f.first_result(nn);
    let InstData::Icmp { cc: IntCC::Eq, args: [end, cur] } = *f.inst(test) else { return None };
    let InstData::Brif { cond, then_dest: exit, else_dest } = *f.inst(br) else { return None };
    let end = f.resolve(end);
    if f.entry_block() == Some(h)
        || f.resolve(index) != index
        || f.resolve(arg) != ptr
        || f.resolve(cur) != cursor
        || f.resolve(cond) != f.first_result(test)
        || [ptr, index, cursor].contains(&end)
        || exit.block == h
        || exit.block == else_dest.block
    {
        return None;
    }
    let mut prev = h;
    let mut block = else_dest.block;
    let mut back = None;
    let mut chain = vec![];
    let mut math = vec![];
    let mut convert = None;
    let mut projected = Vec::new();
    let mut varying = Vec::new();
    let stores = loop {
        if chain.len() >= 7
            || chain.contains(&block)
            || block == h
            || block == exit.block
            || f.entry_block() == Some(block)
            || cfg.preds(block) != [prev]
            || !f.block_params(block).is_empty()
            || f.blocks[block.index()].cold
        {
            return None;
        }
        chain.push(block);
        let (&term, body) = f.block_insts(block).split_last()?;
        if body.len() > 32 {
            return None;
        }
        let (bc, next) = match *f.inst(term) {
            InstData::Brif { cond, then_dest, else_dest }
                if matches!(f.inst(*body.last()?), InstData::Fcmp { .. }) && f.resolve(cond) == f.first_result(*body.last()?) =>
            {
                (else_dest, Some(then_dest.block))
            }
            InstData::Jump { dest } => (dest, None),
            _ => return None,
        };
        let &[a, b] = f.list(bc.args) else { return None };
        let step = [f.resolve(a), f.resolve(b)];
        if bc.block != h
            || back.replace(step).is_some_and(|old| old != step)
            || increment(f, a, cursor) != Some(4)
            || increment(f, b, index) != Some(1)
        {
            return None;
        }
        let Some(next) = next else {
            let (&store, suffix) = body.split_last()?;
            let InstData::Store { addr, value, flags, .. } = *f.inst(store) else { return None };
            if f.resolve(addr) != ptr
                || flags.contains(MemFlags::VOLATILE)
                || f.value_type(value) != Type::I32
                || suffix.len() > 16
                || chain.len() < 3
                || projected.is_empty()
            {
                return None;
            }
            // Only the final conversions and integer operations remain scalar.
            let mut scalar = vec![];
            for &i in suffix {
                let v = f.inst_results(i).next()?;
                if f.resolve(v) != v {
                    return None;
                }
                match *f.inst(i) {
                    InstData::Fconst { ty: Type::F64, .. } | InstData::Binary { op: Fmul | Fadd | Fsub | Fmax, .. }
                        if f.value_type(v) == Type::F64 =>
                    {
                        math.push(i)
                    }
                    InstData::Unary { op: UnaryOp::FToUSat, ty: Type::I32, arg } if f.value_type(arg) == Type::F64 => scalar.push(i),
                    InstData::Iconst { ty: Type::I32, .. } | InstData::Binary { op: Iadd | Imul, .. } if f.value_type(v) == Type::I32 => {
                        scalar.push(i)
                    }
                    _ => return None,
                }
            }
            scalar.push(store);
            break scalar;
        };
        for &i in body {
            let v = f.inst_results(i).next()?;
            if f.resolve(v) != v {
                return None;
            }
            match *f.inst(i) {
                InstData::Iconst { ty: Type::I64, .. } | InstData::Binary { op: Iadd, .. } if f.value_type(v) == Type::I64 => (),
                InstData::Unary { op: UnaryOp::UToF, ty: Type::F64, arg } if convert.is_none() => {
                    convert = Some((v, increment(f, arg, index)?));
                    varying.push(v);
                }
                InstData::Fconst { ty: Type::F64, .. } => math.push(i),
                InstData::Binary { op: op @ (Fadd | Fsub | Fmul | Fdiv), args } if f.value_type(v) == Type::F64 => {
                    if !args.iter().any(|&a| varying.contains(&f.resolve(a))) {
                        return None;
                    }
                    if op == Fdiv {
                        if !projected.is_empty() {
                            return None;
                        }
                        projected.push(v);
                    } else if args.iter().any(|&a| projected.contains(&f.resolve(a))) {
                        projected.push(v);
                    }
                    varying.push(v);
                    math.push(i);
                }
                InstData::Fcmp { args, .. } if Some(&i) == body.last() && args.iter().any(|&a| projected.contains(&f.resolve(a))) => {
                    math.push(i)
                }
                _ => return None,
            }
        }
        prev = block;
        block = next;
    };
    // Every other predecessor is a continue or the final store's backedge.
    let mut entries = cfg.preds(h).iter().filter(|b| !chain.contains(b));
    let entry = f.terminator(*entries.next()?)?;
    if entries.next().is_some() || !matches!(f.inst(entry), InstData::Jump { dest } if dest.block == h) {
        return None;
    }
    let (convert, offset) = convert?;
    if math.len() > 32 {
        return None;
    }
    Some(Plan { header: h, entry, resume: f.terminator(block)?, end, offset, convert, math, stores })
}

fn emit(f: &mut Function, p: Plan) {
    let pre = f.create_block();
    let guard = f.create_block();
    let body = f.create_block();
    let first = f.create_block();
    let check = f.create_block();
    let second = f.create_block();
    let pos = f.layout.iter().position(|&b| b == p.header).unwrap();
    f.layout.splice(pos..pos, [pre, guard, body, first, check, second]);
    let params = [f.append_block_param(guard, Type::I64), f.append_block_param(guard, Type::I64)];
    let mut init = vec![];
    let mut code = vec![];
    let four = konst(f, &mut init, Type::I64, 4);
    let eight = konst(f, &mut init, Type::I64, 8);
    let two = konst(f, &mut init, Type::I64, 2);
    // Modular distance >= 8 excludes both possible exits: ptr == end
    // and ptr + 4 == end. Leave any remainder to the unchanged loop.
    let left = push(f, &mut code, InstData::Binary { op: Isub, args: [p.end, params[0]] }, Type::I64);
    let cond = push(f, &mut code, InstData::Icmp { cc: IntCC::Uge, args: [left, eight] }, Type::I8);
    let then_dest = f.block_call(body, &[]);
    let else_dest = f.block_call(p.header, &params);
    code.push(f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]));
    f.blocks[guard.index()].insts = std::mem::take(&mut code);

    let delta = push(f, &mut init, InstData::Vconst { bits: [p.offset as u64, p.offset.wrapping_add(1) as u64] }, Type::V128);
    let base = push(f, &mut code, InstData::Splat { shape: I64x2, arg: params[1] }, Type::V128);
    let indices = push(f, &mut code, InstData::VBinary { op: Iadd, shape: I64x2, args: [base, delta] }, Type::V128);
    let x = push(f, &mut code, InstData::VUnary { op: UnaryOp::UToF, shape: F64x2, arg: indices }, Type::V128);
    let mut wide = FxHashMap::default();
    wide.insert(p.convert, x);
    let mut mask = None;
    // `find` accounts for every loop-local f64 definition in program
    // order, so any missing operand is invariant and dominates the entry.
    for i in p.math {
        let v = f.first_result(i);
        let mut operands = |f: &mut Function, args: [Value; 2]| {
            args.map(|a| {
                let arg = f.resolve(a);
                *wide.entry(arg).or_insert_with(|| push(f, &mut init, InstData::Splat { shape: F64x2, arg }, Type::V128))
            })
        };
        let value = match *f.inst(i) {
            InstData::Fconst { bits, .. } => push(f, &mut init, InstData::Vconst { bits: [bits; 2] }, Type::V128),
            InstData::Binary { op, args } => {
                let args = operands(f, args);
                push(f, &mut code, InstData::VBinary { op, shape: F64x2, args }, Type::V128)
            }
            InstData::Fcmp { cc, args } => {
                let args = operands(f, args);
                let test = push(f, &mut code, InstData::VFcmp { cc, shape: F64x2, args }, Type::V128);
                mask = Some(if let Some(m) = mask {
                    push(f, &mut code, InstData::VBinary { op: Band, shape: I64x2, args: [m, test] }, Type::V128)
                } else {
                    test
                });
                continue;
            }
            _ => unreachable!(),
        };
        wide.insert(v, value);
    }
    let addr = push(f, &mut code, InstData::Binary { op: Iadd, args: [params[0], four] }, Type::I64);
    // Stay scalar across rejected spans: short-circuiting the first
    // predicate is cheaper than projecting both coordinates there. A
    // successful scalar store resumes the pair loop. A rejected last
    // lane hands the *next* pixel back to the original loop.
    let ptr = push(f, &mut code, InstData::Binary { op: Iadd, args: [params[0], eight] }, Type::I64);
    let index = push(f, &mut code, InstData::Binary { op: Iadd, args: [params[1], two] }, Type::I64);
    for (lane, from, to, dst) in [(0, body, first, params[0]), (1, check, second, addr)] {
        let cond = push(f, &mut code, InstData::ExtractLane { shape: I64x2, lane, arg: mask.unwrap() }, Type::I64);
        let then_dest = f.block_call(to, &[]);
        let else_dest = if lane == 0 { f.block_call(check, &[]) } else { f.block_call(p.header, &[ptr, index]) };
        code.push(f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]));
        f.blocks[from.index()].insts = std::mem::take(&mut code);
        let mut map = FxHashMap::default();
        map.insert(f.block_params(p.header)[0], dst);
        for &i in &p.stores {
            let data = *f.inst(i);
            if let InstData::Unary { arg, .. } = data {
                let key = f.resolve(arg);
                if let Some(&arg) = wide.get(&key) {
                    map.entry(key).or_insert_with(|| push(f, &mut code, InstData::ExtractLane { shape: F64x2, lane, arg }, Type::F64));
                }
            }
            let copy = if matches!(data, InstData::Store { .. }) {
                f.make_inst(data, &[])
            } else {
                let (copy, result) = make1(f, data, Type::I32);
                map.insert(f.first_result(i), result);
                copy
            };
            remap_inst(f, copy, &map);
            f.copy_loc(i, copy);
            code.push(copy);
        }
        let dest = if lane == 0 { f.block_call(check, &[]) } else { f.block_call(guard, &[ptr, index]) };
        code.push(f.make_inst(InstData::Jump { dest }, &[]));
        f.blocks[to.index()].insts = std::mem::take(&mut code);
    }
    edge_mut(f, p.resume, 0).block = guard;
    let dest = edge(f, p.entry, 0);
    init.push(f.make_inst(InstData::Jump { dest }, &[]));
    f.blocks[pre.index()].insts = init;
    let dest = f.block_call(pre, &[]);
    *edge_mut(f, p.entry, 0) = dest;
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
data @pixels local data align 16 zero 128
func @kernel(i64, i64, f64) export {
block0(n: i64, start: i64, scale: f64):
  base = symbol_addr @pixels
  four = iconst.i64 4
  len = imul n, four
  end = iadd base, len
  one = iconst.i64 1
  limit = fconst.f64 0x4010000000000000
  jump block1(base, start)
block1(ptr: i64, k: i64):
  cursor = nonnull.i64 ptr
  done = icmp eq end, cursor
  brif done, block5, block2
block2:
  next = iadd cursor, four
  inc = iadd k, one
  coord = iadd k, one
  x = utof.f64 coord
  u = fdiv scale, x
  zero = fconst.f64 0x0
  inside = fcmp le zero, u
  brif inside, block3, block1(next, inc)
block3:
  ok = fcmp lt u, limit
  brif ok, block4, block1(next, inc)
block4:
  sx = fmul u, limit
  a = ftou_sat.i32 sx
  bias = iconst.i32 42
  pixel = iadd a, bias
  store aligned pixel, ptr
  jump block1(next, inc)
block5:
  return
}
"#;

    fn optimize(src: &str, arm: bool, level: crate::OptLevel) -> (Module, Module, bool) {
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        m.decls.aarch64 = arm;
        m.decls.x86_64 = !arm;
        let original = m.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &m.decls, level, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::run_pass("loop_vectorize", f, &cx);
        let packed = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::VBinary { op: Fdiv, shape: F64x2, .. }));
        verify_module(&m).unwrap();
        (original, m, packed)
    }

    #[test]
    fn conditional_projection_refines() {
        // Ascending and descending values cross either edge of a pair.
        for src in [SOURCE.to_owned(), SOURCE.replace("fdiv scale, x", "fdiv x, scale")] {
            let (original, optimized, packed) = optimize(&src, true, crate::OptLevel::O3);
            assert!(packed);
            let id = original.decls.func_by_name("kernel").unwrap();
            for n in [0, 1, 2, 3, 4, 7, 16, 17] {
                for start in [-2, -1, 0, 1, i64::MAX] {
                    for scale in [-1., -0., 0., 1., 1.25, 3., 4., 8., f64::INFINITY, f64::NAN] {
                        let args = [Val::i64(n), Val::i64(start), Val::f64(scale)];
                        let before = run_outcome(&original, id, &args, 2000);
                        assert!(before.result.is_ok());
                        check_refines(&before, &run_outcome(&optimized, id, &args, 2000)).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn conditional_projection_fallbacks() {
        use crate::OptLevel::{O2, O3};
        assert!(!optimize(SOURCE, false, O3).2);
        assert!(!optimize(SOURCE, true, O2).2);
        for (from, to) in [
            ("block3, block1(next, inc)", "block3, block1(next, k)"),
            ("store aligned", "store volatile"),
            ("coord = ", "store scale, ptr\n  coord = "),
            ("coord = ", "unused = load.i32 ptr\n  coord = "),
            ("fdiv scale, x", "fmul scale, x"),
            ("fcmp lt u, limit", "fcmp lt x, limit"),
            ("iadd cursor, four", "iadd cursor, one"),
            ("fcmp le zero, u", "fcmp le zero, scale"),
            ("iadd k, one", "iadd k, four"),
            ("icmp eq end, cursor", "icmp eq k, cursor"),
            ("block4:", "block4: cold"),
        ] {
            assert!(!optimize(&SOURCE.replace(from, to), true, O3).2, "{to}");
        }
    }
}
