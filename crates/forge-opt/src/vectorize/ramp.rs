//! A contiguous wrapping i32 ramp with a runtime-invariant step. The scalar
//! loop stores the current accumulator and adds the step to it. Carry a
//! vector of consecutive values instead, without changing any i32 overflow
//! semantics. Only version exact, single-store pointer loops.

use forge_ir::analysis::Cfg;
use forge_ir::*;

use crate::util::*;

struct Ramp {
    header: Block,
    ptr_index: usize,
    val_index: usize,
    bound: Value,
    step: Value,
    flags: MemFlags,
    exit: Block,
    entries: Vec<(Inst, usize)>,
}

fn match_ramp(f: &Function, cfg: &Cfg, chain: &[Block]) -> Option<Ramp> {
    let h = chain[0];
    let b = *chain.last()?;
    let bottom = chain.len() == 1;
    let hp = f.block_params(h);
    if hp.len() != 2 || f.entry_block() == Some(h) || (!bottom && !f.block_params(b).is_empty()) {
        return None;
    }
    let pi = hp.iter().position(|&v| f.value_type(v) == Type::I64)?;
    let vi = 1 - pi;
    let (p, v) = (hp[pi], hp[vi]);
    if f.value_type(v) != Type::I32 {
        return None;
    }
    let (test, latch) = (f.terminator(h)?, f.terminator(b)?);
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(test)
    else {
        return None;
    };
    let stay = if bottom { h } else { b };
    let (back, exit, invert) = if then_dest.block == stay {
        (then_dest, else_dest, false)
    } else if else_dest.block == stay {
        (else_dest, then_dest, true)
    } else {
        return None;
    };
    if chain.contains(&exit.block) || !exit.args.is_empty() || (!bottom && !back.args.is_empty()) {
        return None;
    }
    let latch_dest = if bottom {
        back
    } else {
        let InstData::Jump { dest } = *f.inst(latch) else {
            return None;
        };
        if dest.block != h || cfg.preds(b) != [h] {
            return None;
        }
        dest
    };
    let next = f.list(latch_dest.args);
    if next.len() != 2 {
        return None;
    }
    let pn = crate::unroll::strip_nonnull(f, next[pi]);
    let vn = f.resolve(next[vi]);
    let other = |r: Value, base: Value| {
        let InstData::Binary {
            op: BinaryOp::Iadd,
            args: [x, y],
        } = *f.value_inst_data(r)?
        else {
            return None;
        };
        let (x, y) = (
            crate::unroll::strip_nonnull(f, x),
            crate::unroll::strip_nonnull(f, y),
        );
        if x == base {
            Some(y)
        } else if y == base {
            Some(x)
        } else {
            None
        }
    };
    if iconst_of(f, other(pn, p)?).map(|(_, x)| x) != Some(4) {
        return None;
    }
    let step = other(vn, v)?;
    if iconst_of(f, step).is_some() || f.value_type(step) != Type::I32 {
        return None;
    }
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(f.resolve(cond))? else {
        return None;
    };
    if (if invert { cc.inverse() } else { cc }) != IntCC::Ne {
        return None;
    }
    let (x, y) = (
        crate::unroll::strip_nonnull(f, x),
        crate::unroll::strip_nonnull(f, y),
    );
    let tested = if bottom { pn } else { p };
    let bound = if x == tested {
        y
    } else if y == tested {
        x
    } else {
        return None;
    };
    let blocks_of = inst_blocks(f);
    let invariant = |r| match f.value_def(r) {
        ValueDef::Param(bb, _) => !chain.contains(&bb),
        ValueDef::Result(i, _) => {
            blocks_of[i.index()].is_valid() && !chain.contains(&blocks_of[i.index()])
        }
        ValueDef::Alias(_) => false,
    };
    if !invariant(step) || !invariant(bound) {
        return None;
    }

    let mut flags = None;
    for &bb in chain {
        for &i in f.block_insts(bb) {
            match *f.inst(i) {
                InstData::Store {
                    value,
                    addr,
                    offset,
                    flags: fl,
                } => {
                    let addr = crate::unroll::strip_nonnull(f, addr);
                    if bb != b
                        || f.resolve(value) != v
                        || !((addr == p && offset == 0) || (addr == pn && offset == -4))
                        || !fl.contains(MemFlags::NOTRAP)
                        || fl.contains(MemFlags::VOLATILE)
                        || flags.replace(fl).is_some()
                    {
                        return None;
                    }
                }
                InstData::Iconst { .. }
                | InstData::Binary {
                    op: BinaryOp::Iadd, ..
                }
                | InstData::Unary {
                    op: UnaryOp::NonNull,
                    ..
                }
                | InstData::Icmp { .. }
                | InstData::Jump { .. }
                | InstData::Brif { .. } => {}
                _ => return None,
            }
        }
    }
    let flags = flags?.widened();
    let mut in_loop = BitSet::new(f.blocks.len());
    for &bb in chain {
        in_loop.insert(bb.index());
    }
    if crate::unroll::loop_values_used_outside(f, chain, &in_loop) {
        return None;
    }
    let mut entries = Vec::new();
    for &pred in cfg.preds(h) {
        if chain.contains(&pred) {
            continue;
        }
        let term = f.terminator(pred)?;
        // Other terminators can share switch tables or carry unwind state.
        if !matches!(f.inst(term), InstData::Jump { .. } | InstData::Brif { .. }) {
            return None;
        }
        for e in 0..num_edges(f, term) {
            if edge(f, term, e).block == h {
                entries.push((term, e));
            }
        }
    }
    if entries.is_empty() {
        return None;
    }
    Some(Ramp {
        header: h,
        ptr_index: pi,
        val_index: vi,
        bound,
        step,
        flags,
        exit: exit.block,
        entries,
    })
}

fn emit(f: &mut Function, b: Block, d: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, d, ty);
    f.append_inst(b, i);
    v
}

fn icon(f: &mut Function, b: Block, ty: Type, x: u128) -> Value {
    let (i, v) = make_const(f, ty, x).unwrap();
    f.append_inst(b, i);
    v
}

fn bin(f: &mut Function, b: Block, op: BinaryOp, x: Value, y: Value) -> Value {
    emit(f, b, InstData::Binary { op, args: [x, y] }, f.value_type(x))
}

fn cmp(f: &mut Function, b: Block, cc: IntCC, x: Value, y: Value) -> Value {
    emit(f, b, InstData::Icmp { cc, args: [x, y] }, Type::I8)
}

fn branch(f: &mut Function, b: Block, c: Value, t: BlockCall, e: BlockCall) {
    let i = f.make_inst(
        InstData::Brif {
            cond: c,
            then_dest: t,
            else_dest: e,
        },
        &[],
    );
    f.append_inst(b, i);
}

fn jump(f: &mut Function, b: Block, d: Block, args: &[Value]) {
    let dest = f.block_call(d, args);
    let i = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(b, i);
}

fn transform(f: &mut Function, r: Ramp, wide: bool) {
    let shape = if wide {
        VecShape::I32x8
    } else {
        VecShape::I32x4
    };
    let ty = shape.vec_type();
    let lanes = shape.lanes();
    // Four independent offsets from a single loop-carried vector; no
    // serial four-add dependency chain. Leave small tails scalar.
    let bytes = u128::from(lanes * 4 * 4);
    let g = f.append_block();
    let checks = f.append_block();
    let setup = f.append_block();
    let body = f.append_block();
    let tail = f.append_block();
    for bb in [g, checks, setup, body, tail] {
        f.blocks[bb.index()].cold = f.blocks[r.header.index()].cold;
    }
    let mut ga = [Value::INVALID; 2];
    for (k, a) in ga.iter_mut().enumerate() {
        *a = f.append_block_param(
            g,
            if k == r.ptr_index {
                Type::I64
            } else {
                Type::I32
            },
        );
    }
    let (p, v) = (ga[r.ptr_index], ga[r.val_index]);
    let n = bin(f, g, BinaryOp::Isub, r.bound, p);
    // Let tiny fills fall back after one comparison, without computing
    // the remaining legality checks or materializing their booleans.
    let minimum = icon(f, g, Type::I64, bytes);
    let enough = cmp(f, g, IntCC::Uge, n, minimum);
    let yes = f.block_call(checks, &[]);
    let no = f.block_call(r.header, &ga);
    branch(f, g, enough, yes, no);
    let four_mask = icon(f, checks, Type::I64, 3);
    let rem = bin(f, checks, BinaryOp::Band, n, four_mask);
    let zero = icon(f, checks, Type::I64, 0);
    let aligned = cmp(f, checks, IntCC::Eq, rem, zero);
    let forward = cmp(f, checks, IntCC::Ule, p, r.bound);
    let ok = bin(f, checks, BinaryOp::Band, aligned, forward);
    let yes = f.block_call(setup, &[]);
    let no = f.copy_block_call(no);
    branch(f, checks, ok, yes, no);
    let mask = icon(f, setup, Type::I64, 0u128.wrapping_sub(bytes));
    let k = bin(f, setup, BinaryOp::Band, n, mask);
    let end = bin(f, setup, BinaryOp::Iadd, p, k);
    let shift = icon(f, setup, Type::I64, 2);
    let trips = bin(f, setup, BinaryOp::Ushr, k, shift);
    let count = emit(
        f,
        setup,
        InstData::Unary {
            op: UnaryOp::Trunc,
            ty: Type::I32,
            arg: trips,
        },
        Type::I32,
    );
    let advance = bin(f, setup, BinaryOp::Imul, count, r.step);
    let scalar = bin(f, setup, BinaryOp::Iadd, v, advance);

    // SSE2 needs no vector multiply: assemble the four lanes once using
    // wrapping scalar additions. AVX2 can make eight lanes in one multiply.
    let splat = |f: &mut Function, arg| emit(f, setup, InstData::Splat { shape, arg }, ty);
    let initial = if wide {
        let a = emit(
            f,
            setup,
            vconst_data(0x00000003_00000002_00000001_00000000),
            Type::V128,
        );
        let b = emit(
            f,
            setup,
            vconst_data(0x00000007_00000006_00000005_00000004),
            Type::V128,
        );
        let ids = emit(f, setup, InstData::VConcat { args: [a, b] }, ty);
        let s = splat(f, r.step);
        let offsets = emit(
            f,
            setup,
            InstData::VBinary {
                op: BinaryOp::Imul,
                shape,
                args: [s, ids],
            },
            ty,
        );
        let base = splat(f, v);
        emit(
            f,
            setup,
            InstData::VBinary {
                op: BinaryOp::Iadd,
                shape,
                args: [base, offsets],
            },
            ty,
        )
    } else {
        let mut a = splat(f, v);
        let mut value = v;
        for lane in 1..4 {
            value = bin(f, setup, BinaryOp::Iadd, value, r.step);
            a = emit(
                f,
                setup,
                InstData::InsertLane {
                    shape,
                    lane,
                    args: [a, value],
                },
                ty,
            );
        }
        a
    };
    let mut offsets = Vec::new();
    for j in 1..=4 {
        let amount = icon(f, setup, Type::I32, u128::from(lanes * j));
        let delta = bin(f, setup, BinaryOp::Imul, r.step, amount);
        offsets.push(splat(f, delta));
    }
    let bp = f.append_block_param(body, Type::I64);
    let bv = f.append_block_param(body, ty);
    jump(f, setup, body, &[p, initial]);
    for j in 0..4 {
        let value = if j == 0 {
            bv
        } else {
            emit(
                f,
                body,
                InstData::VBinary {
                    op: BinaryOp::Iadd,
                    shape,
                    args: [bv, offsets[j - 1]],
                },
                ty,
            )
        };
        let i = f.make_inst(
            InstData::Store {
                flags: r.flags,
                value,
                addr: bp,
                offset: (j as u32 * lanes * 4) as i32,
            },
            &[],
        );
        f.append_inst(body, i);
    }
    let next = emit(
        f,
        body,
        InstData::VBinary {
            op: BinaryOp::Iadd,
            shape,
            args: [bv, offsets[3]],
        },
        ty,
    );
    let block_bytes = icon(f, body, Type::I64, bytes);
    let np = bin(f, body, BinaryOp::Iadd, bp, block_bytes);
    let more = cmp(f, body, IntCC::Ne, np, end);
    let again = f.block_call(body, &[np, next]);
    let done = f.block_call(tail, &[]);
    branch(f, body, more, again, done);
    let left = cmp(f, tail, IntCC::Ne, end, r.bound);
    let mut args = [Value::INVALID; 2];
    args[r.ptr_index] = end;
    args[r.val_index] = scalar;
    let rest = f.block_call(r.header, &args);
    let done = f.block_call(r.exit, &[]);
    branch(f, tail, left, rest, done);
    for (t, e) in r.entries {
        edge_mut(f, t, e).block = g;
    }
}

pub(super) fn run(f: &mut Function, wide: bool) -> bool {
    if f.opt_size != OptSize::None
        || f.ptr_32
        || !f.layout.iter().any(|&b| {
            let params = f.block_params(b);
            params.len() == 2
                && params.iter().any(|&v| f.value_type(v) == Type::I64)
                && params.iter().any(|&v| f.value_type(v) == Type::I32)
        })
    {
        return false;
    }
    let mut changed = false;
    let mut cands = super::two_block_loops(f)
        .into_iter()
        .map(|(a, b)| vec![a, b])
        .collect::<Vec<_>>();
    cands.extend(super::self_loops(f));
    cands.retain(|chain| {
        let params = f.block_params(chain[0]);
        params.len() == 2
            && params.iter().any(|&v| f.value_type(v) == Type::I64)
            && params.iter().any(|&v| f.value_type(v) == Type::I32)
    });
    if cands.is_empty() {
        return false;
    }
    let mut cfg = Cfg::compute(f);
    for chain in cands {
        if let Some(r) = match_ramp(f, &cfg, &chain) {
            transform(f, r, wide);
            cfg = Cfg::compute(f);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    fn source(bottom: bool) -> String {
        let data = "\\00".repeat(512);
        let body = if bottom {
            r#"block1(p: i64, v: i32):
  store notrap v, p
  pn = iadd p, four
  vn = iadd v, inc
  more = icmp ne pn, end
  brif more, block1(pn, vn), block3"#
        } else {
            r#"block1(p: i64, v: i32):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  store notrap v, p
  pn = iadd p, four
  vn = iadd v, inc
  jump block1(pn, vn)"#
        };
        let entry = if bottom {
            "  has = icmp ne p0, end\n  brif has, block1(p0, initial), block3"
        } else {
            "  jump block1(p0, initial)"
        };
        format!(
            r#"
data @mem local data align 16 = "{data}"
func @ramp(i64, i64, i32, i32) local {{
block0(p0: i64, end: i64, initial: i32, inc: i32):
  four = iconst.i64 4
{entry}
{body}
block3:
  return
}}
func @drive(i64, i32, i32) export {{
block0(n: i64, start: i32, inc: i32):
  p = symbol_addr @mem
  one = iconst.i64 4
  p0 = iadd p, one
  bytes = imul n, one
  end = iadd p0, bytes
  call @ramp(p0, end, start, inc)
  return
}}
"#
        )
    }

    #[test]
    fn runtime_ramps_wrap_and_preserve_tails() {
        for bottom in [false, true] {
            let src = source(bottom);
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&orig).unwrap();
            for wide in [false, true] {
                let mut m = orig.clone();
                let f = m.bodies[0].as_mut().unwrap();
                assert!(run(f, wide), "{f}");
                forge_ir::verify::verify_module(&m).unwrap();
                let f = m.bodies[0].as_ref().unwrap();
                let ty = if wide { Type::V256 } else { Type::V128 };
                assert_eq!(f.layout_insts().filter(|(_,i)| matches!(f.inst(*i),InstData::Store{value,..} if f.value_type(*value)==ty)).count(),4);
                let id = orig.decls.func_by_name("drive").unwrap();
                for n in [0, 1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127] {
                    for (start, inc) in [
                        (0, 0),
                        (7, 1),
                        (7, -1),
                        (i32::MAX - 1, 3),
                        (i32::MIN + 1, -7),
                        (123, i32::MIN),
                    ] {
                        let args = [Val::i64(n), Val::i32(start), Val::i32(inc)];
                        let before = run_outcome(&orig, id, &args, 10000);
                        let after = run_outcome(&m, id, &args, 10000);
                        check_refines(&before, &after).unwrap();
                        assert_eq!(
                            before.data, after.data,
                            "bottom={bottom} wide={wide} n={n} start={start} inc={inc}"
                        );
                    }
                }
            }
            for bad in [
                src.replace("store notrap v, p", "store volatile v, p"),
                src.replace(
                    "store notrap v, p",
                    "store notrap v, p\n  store notrap v, p+4",
                ),
            ] {
                let mut m = forge_ir::parse::parse_module(&bad).unwrap();
                assert!(!run(m.bodies[0].as_mut().unwrap(), true));
            }
        }
    }
}
