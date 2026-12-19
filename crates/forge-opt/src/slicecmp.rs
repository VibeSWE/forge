//! Compare the first byte inline for lexicographic slice comparisons.
//! Tree searches over strings often decide the ordering on this byte.

use crate::{PassCtx, util::make1};
use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::*;

fn min_length(f: &Function, len: Value) -> bool {
    match f.value_inst_data(len) {
        Some(InstData::Binary { op: BinaryOp::Umin, .. }) => true,
        Some(&InstData::Select { cond, args }) => match f.value_inst_data(cond) {
            Some(InstData::Icmp {
                cc: IntCC::Ult | IntCC::Ule,
                args: cmp,
            }) => args == *cmp,
            Some(InstData::Icmp {
                cc: IntCC::Ugt | IntCC::Uge,
                args: [a, b],
            }) => args == [*b, *a],
            _ => false,
        },
        _ => false,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut sites = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Call { callee, args } = *f.inst(i) else { continue };
        let d = &cx.decls.funcs[callee.index()];
        if d.linkage != Linkage::Import || d.name != "memcmp" || f.blocks[b.index()].cold {
            continue;
        }
        let &[a, rhs, len] = f.list(args) else { continue };
        if f.num_results(i) == 1
            && f.value_type(f.first_result(i)) == Type::I32
            && [a, rhs, len].iter().all(|&v| f.value_type(v) == f.ptr_ty())
            && min_length(f, len)
            && !matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Invoke { .. }))
        {
            sites.push((b, i, [a, rhs, len]));
        }
    }
    if sites.is_empty() {
        return false;
    }
    let uses = crate::util::use_counts(f);
    // Split from the end so earlier sites stay in the original block.
    // The inline short compare costs ~35 instructions per site: O3 only,
    // not on wasm32 (where it grows a module by kilobytes and runs more
    // instructions than `memcmp`). For giant functions with > 16 sites (such as
    // `regex_syntax::unicode::class` dispatch tables), keep non-loop sites
    // compact to avoid ~10 KB of duplicate inline ladders while still expanding
    // hot loop sites (e.g. `drift_sort`/`ipnsort` slice comparators).
    let allow_short = cx.level == crate::OptLevel::O3 && f.ptr_ty() == Type::I64;
    let loop_blocks: Option<Vec<bool>> = if allow_short && sites.len() > 16 {
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let li = LoopInfo::compute(f, &cfg, &dt);
        Some(li.block_loop.iter().map(Option::is_some).collect())
    } else {
        None
    };
    for &(b, i, args) in sites.iter().rev() {
        let short = allow_short
            && match &loop_blocks {
                Some(in_loop) => in_loop[b.index()],
                None => true,
            };
        expand(f, b, i, args, &uses, short);
    }
    crate::util::resolve_aliases(f);
    true
}

fn emit(f: &mut Function, b: Block, data: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, data, ty);
    f.append_inst(b, i);
    v
}

fn finish(f: &mut Function, b: Block, data: InstData) {
    let i = f.make_inst(data, &[]);
    f.append_inst(b, i);
}

#[derive(Clone, Copy)]
struct TieBreak {
    extend: Inst,
    select: Inst,
    equal: Value,
}

/// Rust slice ordering uses the length difference when the prefix matches.
/// On the unequal edge the byte difference already decides the result.
fn tie_break(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<TieBreak> {
    let &[extend, select, ..] = after else { return None };
    if !matches!(*f.inst(extend), InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg } if arg == cmp) {
        return None;
    }
    let wide = f.first_result(extend);
    let InstData::Select { cond, args: [nonzero, equal] } = *f.inst(select) else { return None };
    (cond == wide && nonzero == wide && uses[cmp.index()] == 1 && uses[wide.index()] == 2)
        .then_some(TieBreak { extend, select, equal })
}

/// A match on the sign of the comparison can branch directly on the
/// unsigned bytes. The join still handles empty slices and equal bytes.
fn ordering_targets(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<[BlockCall; 2]> {
    let &[left, right, order, term] = after else { return None };
    if ![left, right].iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. })) {
        return None;
    }
    let [l, r] = [left, right].map(|i| f.first_result(i));
    let InstData::Binary { op: BinaryOp::Isub, args } = *f.inst(order) else { return None };
    let InstData::Switch { arg, table } = *f.inst(term) else { return None };
    // A direct edge skips all four instructions. None of their results,
    // or the comparison itself, may be used in a successor.
    if (args != [l, r] && args != [r, l])
        || arg != f.first_result(order)
        || uses[cmp.index()] != 2
        || [l, r, arg].iter().any(|v| uses[v.index()] != 1)
    {
        return None;
    }
    let (x, y, true, vals) = crate::instcombine::ord3(f, arg, 0)? else { return None };
    let outcomes = if x == cmp && f.iconst_value(y) == Some(0) {
        [vals[0], vals[2]]
    } else if y == cmp && f.iconst_value(x) == Some(0) {
        [vals[2], vals[0]]
    } else {
        return None;
    };
    let table = &f.switches[table.index()];
    Some(outcomes.map(|v| table.cases.iter().find(|(k, _)| *k as u128 == v).map_or(table.default, |c| c.1)))
}

/// Whether every use of `v` reads at most its sign: an `icmp` of it against
/// zero. (A branch on it tests zero as well, but is left out: a use in a
/// terminator is not worth the extra matching.)
fn sign_compared(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    for (_, i) in f.layout_insts() {
        let InstData::Icmp { args: [x, y], .. } = *f.inst(i) else {
            let mut uses = false;
            f.for_each_arg(i, |a| uses |= f.resolve(a) == v);
            if uses {
                return false;
            }
            continue;
        };
        for (a, b) in [(x, y), (y, x)] {
            if f.resolve(a) == v && !matches!(f.iconst_value(f.resolve(b)), Some(0)) {
                return false;
            }
        }
    }
    true
}

fn expand(f: &mut Function, b: Block, call: Inst, [a, rhs, len]: [Value; 3], uses: &[u32], can_short: bool) {
    let pos = f.block_insts(b).iter().position(|&i| i == call).unwrap();
    let tie = tie_break(f, &f.block_insts(b)[pos + 1..], f.first_result(call), uses);
    let last = tie.map_or(call, |t| t.select);
    let old = f.first_result(last);
    let after = pos + if tie.is_some() { 3 } else { 1 };
    let targets = ordering_targets(f, &f.block_insts(b)[after..], old, uses);
    // The short expansion computes memcmp's sign, not its value: it may stand
    // in for the result only where every use reads it as a sign. The ordering
    // pattern above proved that for its two compares; otherwise every use of
    // the replaced value must be an `icmp` against zero.
    let short = can_short && (targets.is_some() || sign_compared(f, old));
    let ty = f.value_type(old);
    let tail = f.blocks[b.index()].insts.split_off(after);
    f.blocks[b.index()].insts.truncate(pos);
    let [first, fallback, cont] = [(); 3].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == b).unwrap() + 1;
    f.layout.splice(at..at, [first, fallback, cont]);
    f.emit_order.clear();
    f.blocks[cont.index()].insts = tail;
    let result = f.append_block_param(cont, ty);
    let empty = tie.map_or_else(|| emit(f, b, InstData::Iconst { ty: Type::I32, imm: 0 }, Type::I32), |t| t.equal);
    let then_dest = f.block_call(first, &[]);
    let else_dest = f.block_call(cont, &[empty]);
    finish(f, b, InstData::Brif { cond: len, then_dest, else_dest });

    let [x, y] = [a, rhs].map(|addr| {
        let byte = emit(
            f,
            first,
            InstData::Load {
                ty: Type::I8,
                addr,
                offset: 0,
                flags: MemFlags::default(),
            },
            Type::I8,
        );
        emit(
            f,
            first,
            InstData::Unary {
                op: UnaryOp::Uext,
                ty,
                arg: byte,
            },
            ty,
        )
    });
    let (cond, then_dest) = if let Some(targets) = targets {
        let unequal = f.create_block();
        f.layout.insert(at + 1, unequal);
        let less = emit(f, unequal, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
        let [then_dest, else_dest] = targets.map(|edge| {
            let args: smallvec::SmallVec<[Value; 4]> = f.list(edge.args).iter().copied().collect();
            f.block_call(edge.block, &args)
        });
        finish(f, unequal, InstData::Brif { cond: less, then_dest, else_dest });
        let ne = emit(f, first, InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
        (ne, f.block_call(unequal, &[]))
    } else {
        let diff = emit(f, first, InstData::Binary { op: BinaryOp::Isub, args: [x, y] }, ty);
        (diff, f.block_call(cont, &[diff]))
    };
    let else_dest = f.block_call(fallback, &[]);
    finish(
        f,
        first,
        InstData::Brif {
            cond,
            then_dest,
            else_dest,
        },
    );

    let (tail_block, raw) = if short {
        let (join, raw) = short_compare(f, fallback, call, [a, rhs, len]);
        (join, Some(raw))
    } else {
        (fallback, None)
    };
    let dest_arg = match (tie, raw) {
        (None, Some(raw)) => raw,
        _ => {
            if let Some(t) = tie {
                match raw {
                    Some(raw) => {
                        let InstData::Unary { arg, .. } = f.inst_mut(t.extend) else { unreachable!() };
                        *arg = raw;
                    }
                    None => f.append_inst(tail_block, call),
                }
                f.append_inst(tail_block, t.extend);
            }
            let (slow_inst, slow_result) = make1(f, *f.inst(last), ty);
            f.append_inst(tail_block, slow_inst);
            copy_loc(f, last, slow_inst);
            slow_result
        }
    };
    let dest = f.block_call(cont, &[dest_arg]);
    finish(f, tail_block, InstData::Jump { dest });
    f.replace_uses(old, result);
}

fn copy_loc(f: &mut Function, from: Inst, to: Inst) {
    if let Some(&loc) = f.locs.get(from.index()) && loc != 0 {
        f.locs.resize(f.insts.len(), 0);
        f.locs[to.index()] = loc;
    }
}

/// Longest prefix [`short_compare`] orders without calling `memcmp`.
const SHORT_MAX: i64 = 16;

/// Orders the `len` (1 to `SHORT_MAX`) byte prefixes that share their first
/// byte without a call:
/// - `len == 1`: returns `0` immediately (byte 0 already matched in `first`,
///   zero extra loads).
/// - `len ∈ {2, 3}`: loads byte `1` and byte `len - 1` and packs
///   `(byte[1] << 8) | byte[len - 1]` into `order` (zero unaligned loads,
///   zero `bswap`).
/// - `len ∈ 4..=SHORT_MAX`: as in `instcombine`'s constant-length `memcmp`,
///   each prefix is read as two big-endian words of 4 or 8 bytes, the second
///   one ending at `len` (overlapping the first: the shared bytes are equal
///   when it decides).
///
/// Longer prefixes still call `memcmp`. Returns the block that joins both
/// paths and its parameter, which stands for `memcmp`'s result (only its sign
/// is meaningful).
fn short_compare(f: &mut Function, entry: Block, call: Inst, [a, rhs, len]: [Value; 3]) -> (Block, Value) {
    let pty = f.ptr_ty();
    let rty = f.value_type(f.first_result(call));
    let [slow, small, le8, le3, w8, w4, w23, order, join] = [(); 9].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == entry).unwrap() + 1;
    f.layout.splice(at..at, [small, le8, le3, w8, w4, w23, order, slow, join]);
    let raw = f.append_block_param(join, rty);
    let iconst = |f: &mut Function, b: Block, imm: i64| emit(f, b, InstData::Iconst { ty: pty, imm }, pty);
    let above = |f: &mut Function, b: Block, imm: i64| {
        let k = iconst(f, b, imm);
        emit(f, b, InstData::Icmp { cc: IntCC::Ugt, args: [len, k] }, Type::I8)
    };
    let branch = |f: &mut Function, b: Block, cond: Value, then: Block, other: Block| {
        let then_dest = f.block_call(then, &[]);
        let else_dest = f.block_call(other, &[]);
        finish(f, b, InstData::Brif { cond, then_dest, else_dest });
    };
    let c = above(f, entry, SHORT_MAX);
    branch(f, entry, c, slow, small);
    let c = above(f, small, 8);
    branch(f, small, c, w8, le8);
    let c = above(f, le8, 3);
    branch(f, le8, c, w4, le3);
    // `1 <= len <= 3` and byte 0 already matched: `len == 1` is identically equal.
    let zero = emit(f, le3, InstData::Iconst { ty: rty, imm: 0 }, rty);
    let c = above(f, le3, 1);
    let then_dest = f.block_call(w23, &[]);
    let else_dest = f.block_call(join, &[zero]);
    finish(f, le3, InstData::Brif { cond: c, then_dest, else_dest });

    let [x, y] = [(); 2].map(|_| f.append_block_param(order, Type::I64));
    // `len ∈ {2, 3}`: pack `(byte[1] << 8) | byte[len - 1]` in `I32` (zero-cost
    // `Uext` to `I64` on x86-64) and fold `-1` directly into `[base + len - 1]`.
    {
        let sh8 = emit(f, w23, InstData::Iconst { ty: Type::I32, imm: 8 }, Type::I32);
        let pack = |f: &mut Function, base: Value| {
            let b1 = emit(f, w23, InstData::Load { ty: Type::I8, addr: base, offset: 1, flags: MemFlags::default() }, Type::I8);
            let end_addr = emit(f, w23, InstData::Binary { op: BinaryOp::Iadd, args: [base, len] }, pty);
            let bl = emit(f, w23, InstData::Load { ty: Type::I8, addr: end_addr, offset: -1, flags: MemFlags::default() }, Type::I8);
            let b1 = emit(f, w23, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: b1 }, Type::I32);
            let bl = emit(f, w23, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: bl }, Type::I32);
            let hi = emit(f, w23, InstData::Binary { op: BinaryOp::Ishl, args: [b1, sh8] }, Type::I32);
            let packed = emit(f, w23, InstData::Binary { op: BinaryOp::Bor, args: [hi, bl] }, Type::I32);
            emit(f, w23, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: packed }, Type::I64)
        };
        let [xa, xb] = [a, rhs].map(|base| pack(f, base));
        let dest = f.block_call(order, &[xa, xb]);
        finish(f, w23, InstData::Jump { dest });
    }
    for (b, size) in [(w8, 8u32), (w4, 4)] {
        let ty = Type::int(size * 8).unwrap();
        let word = |f: &mut Function, base: Value, at_end: bool| {
            let (addr, offset) = if at_end {
                (emit(f, b, InstData::Binary { op: BinaryOp::Iadd, args: [base, len] }, pty), -(size as i32))
            } else {
                (base, 0)
            };
            let l = emit(f, b, InstData::Load { ty, addr, offset, flags: MemFlags::default() }, ty);
            emit(f, b, InstData::Unary { op: UnaryOp::Bswap, ty, arg: l }, ty)
        };
        let [x0, y0, x1, y1] = [(a, false), (rhs, false), (a, true), (rhs, true)].map(|(base, end)| word(f, base, end));
        let ne = emit(f, b, InstData::Icmp { cc: IntCC::Ne, args: [x0, y0] }, Type::I8);
        let [mut xs, mut ys] = [[x0, x1], [y0, y1]].map(|[p, q]| emit(f, b, InstData::Select { cond: ne, args: [p, q] }, ty));
        if size < 8 {
            [xs, ys] = [xs, ys].map(|arg| emit(f, b, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64));
        }
        let dest = f.block_call(order, &[xs, ys]);
        finish(f, b, InstData::Jump { dest });
    }
    let gt = emit(f, order, InstData::Icmp { cc: IntCC::Ugt, args: [x, y] }, Type::I8);
    let lt = emit(f, order, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
    let [gt, lt] = [gt, lt].map(|arg| emit(f, order, InstData::Unary { op: UnaryOp::Uext, ty: rty, arg }, rty));
    let sign = emit(f, order, InstData::Binary { op: BinaryOp::Isub, args: [gt, lt] }, rty);
    let dest = f.block_call(join, &[sign]);
    finish(f, order, InstData::Jump { dest });

    let (slow_call, slow_raw) = make1(f, *f.inst(call), rty);
    f.append_inst(slow, slow_call);
    copy_loc(f, call, slow_call);
    let dest = f.block_call(join, &[slow_raw]);
    finish(f, slow, InstData::Jump { dest });
    (join, raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::function_to_string;
    use forge_ir::verify::{verify_function, verify_module};

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{src}"));
        m
    }

    fn apply_at(m: &mut Module, level: crate::OptLevel) -> bool {
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        let mut changed = false;
        for b in m.bodies.iter_mut().flatten() {
            let did = run(b, &cx);
            changed |= did;
            verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("verify after slicecmp: {e}\n{b}"));
        }
        changed
    }

    #[test]
    fn short_compare_inlines_len_1_2_3_without_memcmp() {
        let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @cmp_sign(i64, i64, i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  len = umin n, k
  raw = call @memcmp(left, right, len)
  z = iconst.i32 0
  gt = icmp sgt raw, z
  lt = icmp slt raw, z
  gt32 = uext.i32 gt
  lt32 = uext.i32 lt
  res = isub gt32, lt32
  return res
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply_at(&mut opt, crate::OptLevel::O3));
        let f = opt.body(opt.decls.func_by_name("cmp_sign").unwrap()).unwrap();
        let t = function_to_string(f, Some(&opt.decls));
        // `slow` (`call @memcmp`) must only be reachable from the `len > 16` check,
        // never from the `len <= 3` branch.
        let slow_block = f
            .layout_insts()
            .find(|&(_, i)| matches!(f.inst(i), InstData::Call { .. }))
            .expect("fallback memcmp call")
            .0;
        let edges = crate::util::incoming_edges(f);
        assert_eq!(edges[slow_block.index()].len(), 1, "slow memcmp must have only the len > 16 predecessor:\n{t}");

        let oid = orig.decls.func_by_name("cmp_sign").unwrap();
        let nid = opt.decls.func_by_name("cmp_sign").unwrap();
        let byte_vals: [u8; 4] = [0x00, 0x41, 0x80, 0xff];
        // Exhaustively test len = 1, 2, 3 across every byte position differing, equal, and unsigned boundary values.
        for len in [1u64, 2, 3] {
            for &b0 in &[0x00u8, 0x7f, 0x80, 0xff] {
                for &a1 in &byte_vals {
                    for &b1 in &byte_vals {
                        for &a2 in &[0x00u8, 0x7f, 0xff] {
                            for &b2 in &[0x00u8, 0x7f, 0xff] {
                                let a = u64::from_le_bytes([b0, a1, a2, 0xaa, 0, 0, 0, 0]);
                                let b = u64::from_le_bytes([b0, b1, b2, 0x55, 0, 0, 0, 0]);
                                let args = [Val::u64(a), Val::u64(b), Val::u64(len), Val::u64(len)];
                                let before = run_outcome(&orig, oid, &args, 1_000_000);
                                let after = run_outcome(&opt, nid, &args, 1_000_000);
                                check_refines(&before, &after).unwrap_or_else(|e| {
                                    panic!("len={len} a=[{b0:#x},{a1:#x},{a2:#x}] b=[{b0:#x},{b1:#x},{b2:#x}]: {e}\n{t}")
                                });
                            }
                        }
                    }
                }
            }
            // Also test byte 0 differing for len = 1, 2, 3.
            for (a0, b0) in [(0x00u8, 0xff), (0xff, 0x00), (0x7f, 0x80), (0x80, 0x7f)] {
                let a = u64::from_le_bytes([a0, 0x11, 0x22, 0, 0, 0, 0, 0]);
                let b = u64::from_le_bytes([b0, 0x11, 0x22, 0, 0, 0, 0, 0]);
                let args = [Val::u64(a), Val::u64(b), Val::u64(len), Val::u64(len)];
                check_refines(
                    &run_outcome(&orig, oid, &args, 1_000_000),
                    &run_outcome(&opt, nid, &args, 1_000_000),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn short_compare_len_1_2_3_never_overreads_exact_slots() {
        // Exact-size stack slots (1, 2, 3 bytes, align 1) ensure any out-of-bounds
        // or over-wide load immediately traps in the interpreter.
        let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @eq1(i8, i8, i64, i64) -> i8 export {
  ss0 = slot 1 align 1
  ss1 = slot 1 align 1
block0(a0: i8, b0: i8, n: i64, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store a0, p0
  store b0, p1
  len = umin n, k
  raw = call @memcmp(p0, p1, len)
  z = iconst.i32 0
  eq = icmp eq raw, z
  return eq
}
func @ord2(i8, i8, i8, i8, i64, i64) -> i64 export {
  ss0 = slot 2 align 1
  ss1 = slot 2 align 1
block0(a0: i8, a1: i8, b0: i8, b1: i8, n: i64, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store a0, p0
  store a1, p0+1
  store b0, p1
  store b1, p1+1
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(p0, p1, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  z = iconst.i64 0
  gt = icmp sgt order, z
  lt = icmp slt order, z
  gt64 = uext.i64 gt
  lt64 = uext.i64 lt
  res = isub gt64, lt64
  return res
}
func @ord3(i8, i8, i8, i8, i8, i8, i64, i64) -> i64 export {
  ss0 = slot 3 align 1
  ss1 = slot 3 align 1
block0(a0: i8, a1: i8, a2: i8, b0: i8, b1: i8, b2: i8, n: i64, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store a0, p0
  store a1, p0+1
  store a2, p0+2
  store b0, p1
  store b1, p1+1
  store b2, p1+2
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(p0, p1, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  z = iconst.i64 0
  gt = icmp sgt order, z
  lt = icmp slt order, z
  gt64 = uext.i64 gt
  lt64 = uext.i64 lt
  res = isub gt64, lt64
  return res
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply_at(&mut opt, crate::OptLevel::O3));

        // 1-byte exact slot
        let (o1, n1) = (orig.decls.func_by_name("eq1").unwrap(), opt.decls.func_by_name("eq1").unwrap());
        for (a0, b0) in [(0u8, 0), (0x41, 0x41), (0x41, 0x42), (0xff, 0x00)] {
            for (n, k) in [(0u64, 0), (0, 1), (1, 0), (1, 1)] {
                let args = [Val::i8(a0 as i8), Val::i8(b0 as i8), Val::u64(n), Val::u64(k)];
                let a = run_outcome(&orig, o1, &args, 1_000_000);
                let b = run_outcome(&opt, n1, &args, 1_000_000);
                assert!(b.result.is_ok(), "eq1 trapped: {:?}", b.result);
                check_refines(&a, &b).unwrap();
            }
        }

        // 2-byte exact slot (including tie-break with len=1 vs len=2)
        let (o2, n2) = (orig.decls.func_by_name("ord2").unwrap(), opt.decls.func_by_name("ord2").unwrap());
        for (a0, a1, b0, b1) in [
            (0x50u8, 0x10, 0x50, 0x10),
            (0x50, 0x00, 0x50, 0xff),
            (0x50, 0x80, 0x50, 0x7f),
            (0x50, 0x7f, 0x50, 0x80),
            (0x50, 0x10, 0x51, 0x00),
        ] {
            for (n, k) in [(0u64, 0), (1, 1), (1, 2), (2, 1), (2, 2)] {
                let args = [
                    Val::i8(a0 as i8),
                    Val::i8(a1 as i8),
                    Val::i8(b0 as i8),
                    Val::i8(b1 as i8),
                    Val::u64(n),
                    Val::u64(k),
                ];
                let a = run_outcome(&orig, o2, &args, 1_000_000);
                let b = run_outcome(&opt, n2, &args, 1_000_000);
                assert!(b.result.is_ok(), "ord2 trapped: {:?}", b.result);
                check_refines(&a, &b).unwrap();
            }
        }

        // 3-byte exact slot (every byte position differing + tie-breaks)
        let (o3, n3) = (orig.decls.func_by_name("ord3").unwrap(), opt.decls.func_by_name("ord3").unwrap());
        for (a0, a1, a2, b0, b1, b2) in [
            (0x61u8, 0x62, 0x63, 0x61, 0x62, 0x63), // equal
            (0x60, 0x62, 0x63, 0x61, 0x62, 0x63),   // byte 0 <
            (0x62, 0x62, 0x63, 0x61, 0x62, 0x63),   // byte 0 >
            (0x61, 0x00, 0xff, 0x61, 0x01, 0x00),   // byte 1 < (byte 2 opposite)
            (0x61, 0xff, 0x00, 0x61, 0x80, 0xff),   // byte 1 > (unsigned, byte 2 opposite)
            (0x61, 0x62, 0x7f, 0x61, 0x62, 0x80),   // byte 2 < (unsigned)
            (0x61, 0x62, 0x80, 0x61, 0x62, 0x7f),   // byte 2 > (unsigned)
        ] {
            for (n, k) in [(0u64, 0), (1, 3), (3, 1), (2, 3), (3, 2), (3, 3)] {
                let args = [
                    Val::i8(a0 as i8),
                    Val::i8(a1 as i8),
                    Val::i8(a2 as i8),
                    Val::i8(b0 as i8),
                    Val::i8(b1 as i8),
                    Val::i8(b2 as i8),
                    Val::u64(n),
                    Val::u64(k),
                ];
                let a = run_outcome(&orig, o3, &args, 1_000_000);
                let b = run_outcome(&opt, n3, &args, 1_000_000);
                assert!(b.result.is_ok(), "ord3 trapped: {:?}", b.result);
                check_refines(&a, &b).unwrap();
            }
        }
    }

    #[test]
    fn cap_above_16_sites_still_expands_loop_sites_at_o3() {
        // 17 non-loop sites + 1 loop site in the same function: at O3, the loop site
        // must still get the inline short-prefix ladder (emitting `bswap`), while
        // non-loop sites stay compact (only 1 site expands to `bswap`, not 18).
        let mut ir = String::from(
            "decl @memcmp(i64, i64, i64) -> i32 import nounwind\n\
             func @many(i64, i64, i64, i64) -> i32 export {\n\
             block0(a: i64, b: i64, n: i64, m: i64):\n\
               k = umin n, m\n\
               z32 = iconst.i32 0\n\
               acc0 = iconst.i32 0\n",
        );
        for idx in 0..17 {
            ir.push_str(&format!(
                "  c{idx} = call @memcmp(a, b, k)\n  e{idx} = icmp eq c{idx}, z32\n  u{idx} = uext.i32 e{idx}\n  acc{} = iadd acc{idx}, u{idx}\n",
                idx + 1
            ));
        }
        ir.push_str(
            "  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, acc17)\n\
             block1(i: i64, acc: i32):\n\
               cl = call @memcmp(a, b, k)\n\
               el = icmp eq cl, z32\n\
               ul = uext.i32 el\n\
               accn = iadd acc, ul\n\
               inext = iadd i, one\n\
               cond = icmp ult inext, n\n\
               brif cond, block1(inext, accn), block2(accn)\n\
             block2(res: i32):\n\
               return res\n}\n",
        );
        let mut m = parse::parse_module(&ir).unwrap();
        assert!(apply_at(&mut m, crate::OptLevel::O3));
        let (_, f) = m.defined_funcs().next().unwrap();
        let bswaps = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bswap, .. }))
            .count();
        // Each short_compare emits 8 bswaps (w8: 4x i64 + w4: 4x i32); exactly 1 loop site => 8 bswaps (vs 144 uncapped).
        assert_eq!(bswaps, 8, "expected only the 1 loop site to expand short_compare (got {bswaps} bswaps)");
    }
}
