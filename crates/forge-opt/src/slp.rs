//! Superword-level parallelism (`slp`): packs isomorphic scalar operations
//! of one block into 128-bit vector operations.
//!
//! Seeds (each a bundle of `L = 128 / W` scalars of `W`-bit lanes, W = 32
//! or 64; on AArch64 also a complete contiguous 16-byte run of `16 x i8`
//! or `8 x i16` stores of native integer lane ops):
//! * consecutive stores of one block (same base, offsets `off + k*W/8`);
//! * loop-carried values: consecutive header params of a two-block loop
//!   (`H: brif c, B, E`, `B: ...; jump H(..)`) become one `v128` param when
//!   their back-edge values pack (e.g. the `(x, y)` / `(vx, vy)` pairs of
//!   an n-body step whose bodies live in registers);
//! * horizontal reductions of 2-lane 64-bit (`f64`/`i64`) and 4-lane 32-bit
//!   (`f32`/`i32`) trees, or minimum of eight contiguous unsigned words
//!   on x86 AVX2, whose operands pack into one vector: `vreduce` in
//!   lane order (`f32` matches strictly left-linear order with no float
//!   reassociation).
//!
//! From each seed the operand bundles are grown bottom-up: same opcode in
//! every lane (operands are never swapped: float NaN propagation depends on
//! order), `select` lanes packed into `vselect` (with `icmp`/`fcmp` compares,
//! strictly 0/1 compound boolean masks `band`/`bor`/`bxor`/`vbnot`, uniform
//! `SplatMask`, or per-lane constant masks), consecutive loads, a param
//! bundle, one scalar (splat), constants, or a gather of scalars
//! (insertlane). `bitcast` between same-width ints and floats is free on
//! vectors. Each scalar belongs to at most one bundle. Scalars still needed
//! outside the packed code get an `extractlane`. A block's (or loop's)
//! packing is done all-or-nothing when the instruction count drops (cost
//! model below); dead scalars are left to DCE (including the scalar
//! loop-carried cycles).
//!
//! Scheduling: a vector operation is placed as early as its operands allow
//! (a vector store after the last scalar store of its bundle, a vector load
//! at the first scalar load). Each load lane checks crossed writes, and each
//! store lane checks crossed accesses, against only the scalar byte range of
//! that lane; disjoint accesses to other lanes need not forbid packing. A
//! scalar use of a packed value placed before the vector value exists still
//! forbids packing.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose};
use crate::util::*;
use crate::vectorize::wasm_simd_ok;

/// Node budget per block graph.
const MAX_NODES: usize = 1024;
/// Bundle recursion depth.
const MAX_DEPTH: u32 = 32;
/// Horizontal-operation seeds tried per block.
const MAX_HSEEDS: usize = 128;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    // Narrow 8/16-bit store packing relies on native NEON lane operations.
    // Keep it AArch64-only, including when a module has no target flags set.
    let aarch64 = cx.decls.aarch64 && !cx.decls.x86_64 && !f.ptr_32;
    let mut touched = SmallVec::<[Block; 4]>::new();
    let has_avx2 = avx2(cx, f);
    let reduce_at_root = cx.level == crate::OptLevel::O3 && f.opt_size == OptSize::None;
    let mut changed = has_avx2 && pack_strict_dots(f, reduce_at_root);
    let packed = slp_inner(f, cx.decls.x86_64, aarch64, has_avx2, Some(&mut touched));
    changed |= packed;
    if packed {
        changed |= crate::vecload::run(f);
        if !touched.is_empty() {
            changed |= hoist_invariant_vec_builds(f, &touched);
        }
    }
    changed |= has_avx2 && wide_pairs(f);
    changed
}

/// Hoists loop-invariant pure vector-construction instructions (`vconst`,
/// `splat`, `insertlane`, `bitcast.v128`) out of natural loops into their
/// preheader for blocks recently rewritten by `slp_stores`, so packed
/// loop-invariant vectors stay in vector registers across iterations instead
/// of being rebuilt every trip.
fn hoist_invariant_vec_builds(f: &mut Function, touched: &[Block]) -> bool {
    if f.layout.len() < 2 || !may_have_loops(f) {
        return false;
    }
    let is_vec_build = |d: &InstData| {
        matches!(
            *d,
            InstData::Vconst { .. }
                | InstData::Splat { .. }
                | InstData::InsertLane { .. }
                | InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, .. }
        )
    };
    let mut active = BitSet::new(f.blocks.len());
    let mut any_cand = false;
    for &b in touched {
        if b.index() < f.blocks.len() && !f.blocks[b.index()].cold {
            active.insert(b.index());
            any_cand |= f.block_insts(b).iter().any(|&i| is_vec_build(f.inst(i)));
        }
    }
    if !any_cand {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    if li.loops.is_empty() {
        return false;
    }
    let uses = use_counts(f);
    let mut iblock = inst_blocks(f);
    let mut changed = false;
    // Process innermost loops first so chains invariant across nested loops can
    // climb outward to the outermost invariant preheader.
    for lp in li.loops.iter().rev() {
        if !lp.blocks.iter().any(|b| active.contains(b.index())) {
            continue;
        }
        let mut in_lp = BitSet::new(f.blocks.len());
        for &b in &lp.blocks {
            in_lp.insert(b.index());
        }
        let mut preheader = None;
        let mut outside_count = 0usize;
        for &p in ana.cfg.preds(lp.header) {
            if !in_lp.contains(p.index()) {
                outside_count += 1;
                preheader = Some(p);
            }
        }
        let Some(ph) = preheader.filter(|&p| outside_count == 1 && ana.dt().is_reachable(p)) else {
            continue;
        };
        if !f.terminator(ph).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. }))
            || f.invoking_call(ph).is_some()
        {
            continue;
        }
        let mut blocks = lp.blocks.clone();
        blocks.sort_unstable_by_key(|&b| ana.dt().rpo_index[b.index()]);
        let mut hoisted: Vec<Inst> = Vec::new();
        for b in blocks {
            if !active.contains(b.index()) {
                continue;
            }
            let mut moved_any = false;
            let mut keep = Vec::new();
            for (idx, &i) in f.block_insts(b).iter().enumerate() {
                if is_vec_build(f.inst(i)) && uses[f.first_result(i).index()] > 0 {
                    let mut inv = true;
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        let def_blk = match f.value_def(v) {
                            ValueDef::Param(pb, _) => pb,
                            ValueDef::Result(di, _) => iblock[di.index()],
                            ValueDef::Alias(_) => unreachable!(),
                        };
                        if !def_blk.is_valid()
                            || !ana.dt().is_reachable(def_blk)
                            || in_lp.contains(def_blk.index())
                        {
                            inv = false;
                        }
                    });
                    if inv {
                        if !moved_any {
                            keep.extend_from_slice(&f.block_insts(b)[..idx]);
                            moved_any = true;
                        }
                        hoisted.push(i);
                        iblock[i.index()] = ph;
                        continue;
                    }
                }
                if moved_any {
                    keep.push(i);
                }
            }
            if moved_any {
                f.blocks[b.index()].insts = keep;
            }
        }
        if !hoisted.is_empty() {
            let ph_insts = &mut f.blocks[ph.index()].insts;
            let term = ph_insts.pop().unwrap();
            ph_insts.extend(hoisted);
            ph_insts.push(term);
            if !f.blocks[ph.index()].cold {
                active.insert(ph.index());
            }
            changed = true;
        }
    }
    changed
}

/// Whether `f` may use 256-bit integer operations: an x86-64 function
/// whose target features include AVX2 (or imply it).
fn avx2(cx: &PassCtx, f: &Function) -> bool {
    cx.decls.x86_64
        && cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| {
                matches!(t.as_str(), "avx2" | "vaes" | "avx512f" | "avx512vl" | "avx512bw" | "avx512dq" | "avx512ifma")
            })
        })
}

// Four independent strict sums of products are already parallel: carry
// them in one YMM, without changing the order within or between lanes.
fn pack_strict_dots(f: &mut Function, reduce_at_root: bool) -> bool {
    if !f.layout.iter().any(|&b| f.block_params(b).windows(4).any(|p| p.iter().all(|&v| f.value_type(v) == Type::F64))) {
        return false;
    }
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        // One or two four-lane groups normally fit across the tail without
        // spilling. Keep the packed accumulators live through the epilogue
        // only for high-pressure loops such as a fused three-way dot.
        let many_accumulators = f.block_params(h).iter().filter(|&&p| f.value_type(p) == Type::F64).count() >= 12;
        changed |= pack_strict_dot_loop(f, h, b, reduce_at_root && many_accumulators);
    }
    changed
}

/// Canonicalize the affine address shape made by indexed slice accesses,
/// e.g. `base + (index * 32 + 8)`. Other producers remain opaque.
fn strict_dot_addr(f: &Function, body: &FxHashSet<Inst>, addr: Value, off: i32) -> Option<(SmallVec<[Value; 2]>, i64)> {
    fn walk(f: &Function, body: &FxHashSet<Inst>, v: Value, depth: u32, terms: &mut SmallVec<[Value; 2]>, off: &mut i64) -> Option<()> {
        if depth == 8 || terms.len() > 2 { return None; }
        let v = f.resolve(v);
        if let Some((_, c)) = iconst_of(f, v) {
            *off = off.checked_add(c as u64 as i64)?;
        } else if let Some(i) = f.value_inst(v)
            && body.contains(&i)
            && let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(i)
        {
            walk(f, body, a, depth + 1, terms, off)?;
            walk(f, body, b, depth + 1, terms, off)?;
        } else {
            terms.push(v);
        }
        Some(())
    }
    let mut terms = SmallVec::new();
    let mut off = i64::from(off);
    walk(f, body, addr, 0, &mut terms, &mut off)?;
    if terms.is_empty() || terms.len() > 2 { return None; }
    terms.sort_unstable_by_key(|v| v.index());
    Some((terms, off))
}

fn pack_strict_dot_loop(f: &mut Function, h: Block, b: Block, reduce_at_root: bool) -> bool {
    if !f.block_params(b).is_empty() || f.block_params(h).len() < 4 {
        return false;
    }
    let (Some(ht), Some(bt)) = (f.terminator(h), f.terminator(b)) else { return false };
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { return false };
    let exit = if then_dest.block == b { else_dest } else { then_dest };
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return false };
    if !exit.args.is_empty() {
        return false;
    }
    let body: FxHashSet<Inst> = f.block_insts(b).iter().copied().collect();
    if body.iter().any(|&i| !match f.inst(i) {
        InstData::Load { flags, .. } => flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE),
        InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Imul
            | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor
            | BinaryOp::Fadd | BinaryOp::Fmul, .. }
        | InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. }
        | InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } => true,
        _ => false,
    }) {
        return false;
    }
    let params = f.block_params(h).to_vec();
    let next = f.list(latch.args).to_vec();
    let lane = |k: usize| {
        let (p, n) = (params[k], f.resolve(next[k]));
        if f.value_type(p) != Type::F64 { return None; }
        let add = f.value_inst(n)?;
        if !body.contains(&add) { return None; }
        let InstData::Binary { op: BinaryOp::Fadd, args: [x, y] } = *f.inst(add) else { return None };
        let (mul, lhs) = if f.resolve(x) == p { (f.resolve(y), true) } else if f.resolve(y) == p { (f.resolve(x), false) } else { return None };
        let m = f.value_inst(mul)?;
        if !body.contains(&m) { return None; }
        let InstData::Binary { op: BinaryOp::Fmul, args } = *f.inst(m) else { return None };
        let load = |v| {
            let i = f.value_inst(f.resolve(v))?;
            if !body.contains(&i) { return None; }
            let InstData::Load { ty: Type::F64, flags, addr, offset } = *f.inst(i) else { return None };
            Some((addr, offset, flags))
        };
        Some((add, lhs, [load(args[0])?, load(args[1])?]))
    };
    let mut groups = Vec::new();
    let mut k = 0;
    while k + 4 <= params.len() {
        let m = (|| {
            let lanes = [lane(k)?, lane(k + 1)?, lane(k + 2)?, lane(k + 3)?];
            for (j, &(_, lhs, loads)) in lanes.iter().enumerate() {
                if lhs != lanes[0].1 { return None; }
                for (t, &(addr, offset, flags)) in loads.iter().enumerate() {
                    let (a, o, fl) = lanes[0].2[t];
                    let (base, start) = strict_dot_addr(f, &body, a, o)?;
                    let (other, off) = strict_dot_addr(f, &body, addr, offset)?;
                    if base != other || start.checked_add(8 * j as i64) != Some(off) || flags != fl {
                        return None;
                    }
                }
            }
            Some((k, lanes[0].1, lanes[0].2, lanes.map(|l| l.0)))
        })();
        if let Some(group) = m { groups.push(group); k += 4; } else { k += 1; }
    }
    if groups.is_empty() { return false; }
    let cfg = forge_ir::analysis::Cfg::compute(f);
    if cfg.preds(exit.block) != [h] { return false; }
    let dom = forge_ir::analysis::DomTree::compute(f, &cfg);
    let block_of = inst_blocks(f);
    let mut users: FxHashMap<Value, SmallVec<[Inst; 2]>> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        f.for_each_arg(i, |v| users.entry(f.resolve(v)).or_default().push(i));
    }
    groups.retain(|&(k, _, _, adds)| {
        adds.iter().enumerate().all(|(j, &add)| {
            users.get(&f.resolve(next[k + j])).is_some_and(|us| us.as_slice() == [bt])
                && users.get(&params[k + j]).is_some_and(|is| {
                    is.iter().all(|&i| i == add || dom.dominates(exit.block, block_of[i.index()]))
                })
        })
    });
    if groups.is_empty() { return false; }
    let mut edges = Vec::new();
    for &p in cfg.preds(h) {
        let Some(term) = f.terminator(p) else { return false };
        // Do not insert ahead of a terminator that itself computes operands.
        if p != b && !matches!(f.inst(term), InstData::Jump { .. } | InstData::Brif { .. }) { return false; }
        for e in 0..num_edges(f, term) {
            if edge(f, term, e).block == h {
                edges.push((p, term, e));
            }
        }
    }
    let mut packed_loads = FxHashMap::default();
    for (k, lhs, loads, adds) in groups {
        // The usual four-accumulator dot ends with (p0+p1)+(p2+p3).
        // Match exclusive lane uses and retain the same parenthesization
        // at the original horizontal sum, carrying the packed accumulator
        // through the scalar epilogue instead of four extracted lanes.
        let pair_sum = |a: usize, b: usize| {
            let outside = |j: usize| {
                let mut it = users.get(&params[k + j])?.iter().copied().filter(|&i| i != adds[j]);
                let i = it.next()?;
                it.next().is_none().then_some(i)
            };
            let i = outside(a)?;
            if outside(b)? != i { return None; }
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Fadd, args } if args.map(|v| f.resolve(v)) == [params[k + a], params[k + b]] => Some(f.first_result(i)),
                _ => None,
            }
        };
        let horizontal = (|| {
            if !reduce_at_root { return None; }
            let a = pair_sum(0, 1)?;
            let b = pair_sum(2, 3)?;
            let [i] = users.get(&a)?.as_slice() else { return None };
            if users.get(&b)?.as_slice() != [*i] { return None; }
            if !dom.dominates(exit.block, block_of[i.index()]) { return None; }
            match *f.inst(*i) {
                InstData::Binary { op: BinaryOp::Fadd, args } if args.map(|v| f.resolve(v)) == [a, b] => Some(*i),
                _ => None,
            }
        })();
        let acc = f.append_block_param(h, Type::V256);
        let mut code = Vec::new();
        let mut push = |f: &mut Function, d, ty| { let (i, v) = make1(f, d, ty); code.push(i); v };
        let [x, y] = loads.map(|(addr, offset, flags)| {
            *packed_loads.entry((addr, offset)).or_insert_with(|| push(f, InstData::Load {
                ty: Type::V256, flags: flags.widened(), addr, offset,
            }, Type::V256))
        });
        let shape = VecShape::F64x4;
        let mul = push(f, InstData::VBinary { op: BinaryOp::Fmul, shape, args: [x, y] }, Type::V256);
        let sum = push(f, InstData::VBinary { op: BinaryOp::Fadd, shape, args: if lhs { [acc, mul] } else { [mul, acc] } }, Type::V256);
        let end = f.end_insert_pos(b);
        f.blocks[b.index()].insts.splice(end..end, code);
        for &(p, t, e) in &edges {
            if p == b { append_edge_args(f, t, e, &[sum]); continue; }
            let args: [Value; 4] = f.list(edge(f, t, e).args)[k..k + 4].try_into().unwrap();
            let mut is = Vec::new();
            let [lo, hi] = [0, 2].map(|off| {
                let shape = VecShape::F64x2;
                let a = f.resolve(args[off]);
                let b = f.resolve(args[off + 1]);
                // Build constant halves directly. This pass runs after the
                // final instcombine, so splat/insert chains would otherwise
                // survive into lowering. Preserve each scalar's exact bits,
                // including the sign of zero and NaN payloads.
                if let (Some((Type::F64, lo)), Some((Type::F64, hi))) = (const_of(f, a), const_of(f, b)) {
                    let (i, v) = make1(f, InstData::Vconst { bits: [lo as u64, hi as u64] }, Type::V128);
                    is.push(i);
                    return v;
                }
                let (i, v) = make1(f, InstData::Splat { shape, arg: a }, Type::V128);
                is.push(i);
                if a == b {
                    return v;
                }
                let (j, r) = make1(f, InstData::InsertLane { shape, lane: 1, args: [v, b] }, Type::V128);
                is.push(j);
                r
            });
            let (i, v) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V256);
            is.push(i);
            let end = f.end_insert_pos(p);
            f.blocks[p.index()].insts.splice(end..end, is);
            append_edge_args(f, t, e, &[v]);
        }
        if let Some(root_inst) = horizontal {
            let root = f.first_result(root_inst);
            let root_block = block_of[root_inst.index()];
            let root_pos = f.block_insts(root_block).iter().position(|&i| i == root_inst).expect("matched root is in layout");
            let mut reduce = Vec::new();
            let sums = [false, true].map(|hi| {
                let (i, half) = make1(f, InstData::VHalf { hi, arg: acc }, Type::V128);
                reduce.push(i);
                let (i, sum) = make1(f, InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg: half }, Type::F64);
                reduce.push(i);
                sum
            });
            let (i, sum) = make1(f, InstData::Binary { op: BinaryOp::Fadd, args: sums }, Type::F64);
            reduce.push(i);
            for &i in users.get(&root).into_iter().flatten() {
                let mut old = SmallVec::<[Value; 2]>::new();
                f.for_each_arg(i, |v| {
                    if f.resolve(v) == root {
                        old.push(v);
                    }
                });
                f.map_args(i, |v| if old.contains(&v) { sum } else { v });
            }
            f.blocks[root_block.index()].insts.splice(root_pos..root_pos, reduce);
            continue;
        }
        let mut extract = Vec::new();
        let mut replacement = FxHashMap::default();
        for (j, &p) in params[k..k + 4].iter().enumerate() {
            let (i, v) = make1(f, InstData::ExtractLane { shape, lane: j as u8, arg: acc }, Type::F64);
            extract.push(i);
            replacement.insert(p, v);
        }
        for i in f.layout_insts().map(|(_, i)| i).collect::<Vec<_>>() {
            if !body.contains(&i) {
                let mut args = FxHashMap::default();
                f.for_each_arg(i, |v| {
                    if let Some(&new) = replacement.get(&f.resolve(v)) {
                        args.insert(v, new);
                    }
                });
                if !args.is_empty() {
                    f.map_args(i, |v| args.get(&v).copied().unwrap_or(v));
                }
            }
        }
        f.blocks[exit.block.index()].insts.splice(0..0, extract);
    }
    crate::dce::dce(f);
    true
}

/// A node of two 128-bit trees paired into one 256-bit tree.
#[derive(Copy, Clone)]
enum Wide {
    /// Loads of `lo`'s address and 16 bytes after it.
    Load { lo: Inst, hi: Inst },
    /// The same lane-wise operation on both sides, on the pairs `args`.
    Op { lo: Inst, hi: Inst, args: [usize; 2] },
    /// Any other two values side by side.
    Concat { lo: Value, hi: Value },
}

/// Paired nodes below a pair of stores.
const WIDE_DEPTH: u32 = 4;

/// Lane-wise operations whose 256-bit form AVX2 has.
fn wide_op(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor)
}

/// With AVX2, two 16-byte stores side by side, `store op(x0, load p), q`
/// and `store op(x1, load p+16), q+16`, are one 32-byte store of one
/// 256-bit operation, `store op(vconcat(x0, x1), load.v256 p), q`. A
/// cipher's 256-bit rounds produce two keystream blocks per register,
/// which the data is xored with 16 bytes at a time: chacha20's AVX2 path
/// takes 16 loads, xors and stores and 8 `vextracti128` for 256 bytes,
/// where LLVM pairs the halves (8 `vinserti128` or `vperm2i128`) and takes
/// 8 of each.
///
/// The trees under the two stores pair node by node: the same lane-wise
/// operation of one shape, loads of one base 16 bytes apart, and any other
/// two values joined by a `vconcat`. Each node but the stores has its one
/// use in its tree, in the stores' block. The later load is read with the
/// earlier one, the operations run where the later of each pair ran, and
/// the earlier store is written with the later one: nothing in between may
/// write what the loads read, nor touch what the stores write. Pairs that
/// save fewer than two instructions are left alone.
fn wide_pairs(f: &mut Function) -> bool {
    let uses = f.use_counts();
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b).to_vec();
        let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        // 16-byte stores by base and offset.
        let mut stores: Vec<(Base, i64, usize)> = Vec::new();
        for (k, &i) in insts.iter().enumerate() {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i)
                && !flags.contains(MemFlags::VOLATILE)
                && f.value_type(value) == Type::V128
            {
                let (base, off) = decompose(f, addr, i64::from(offset));
                if base != Base::Unknown {
                    stores.push((base, off, k));
                }
            }
        }
        if stores.len() < 2 {
            continue;
        }
        // By base (in order of first store), then offset.
        let mut group: FxHashMap<Base, usize> = FxHashMap::default();
        for &(base, _, _) in &stores {
            let n = group.len();
            group.entry(base).or_insert(n);
        }
        stores.sort_by_key(|&(base, off, k)| (group[&base], off, k));
        // What each pair replaces: instructions dropped, and those put
        // before the instruction at a position.
        let mut drop: FxHashSet<Inst> = FxHashSet::default();
        let mut before: FxHashMap<usize, Vec<Inst>> = FxHashMap::default();
        let mut taken = vec![false; insts.len()];
        for w in 0..stores.len() - 1 {
            let ((base, off, k0), (base1, off1, k1)) = (stores[w], stores[w + 1]);
            if base != base1 || off1 != off + 16 || taken[k0] || taken[k1] {
                continue;
            }
            let (first, last) = (k0.min(k1), k0.max(k1));
            // Nothing between the stores touches memory, but stores beside them.
            let clear = insts[first + 1..last].iter().all(|&i| match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    let (b2, o2) = decompose(f, addr, i64::from(offset));
                    !flags.contains(MemFlags::VOLATILE)
                        && b2 == base
                        && (o2 + i64::from(f.value_type(value).bytes()) <= off || o2 >= off + 32)
                }
                ref d => !d.reads_memory() && !d.writes_memory() && !d.is_sync_barrier(),
            });
            if !clear {
                continue;
            }
            let (InstData::Store { flags: fl, value: vl, addr, offset }, InstData::Store { flags: fh, value: vh, .. }) =
                (*f.inst(insts[k0]), *f.inst(insts[k1]))
            else {
                unreachable!()
            };
            let mut nodes: Vec<Wide> = Vec::new();
            let in_block = |i: Inst| pos.get(&i).copied();
            let Some(root) = pair_wide(f, &uses, &insts, &in_block, vl, vh, 0, &mut nodes) else { continue };
            let merged = nodes.iter().filter(|n| !matches!(n, Wide::Concat { .. })).count() + 1;
            let joins = nodes.iter().filter(|n| matches!(n, Wide::Concat { .. })).count();
            if merged < joins + 2 {
                continue;
            }
            if nodes.iter().any(|n| match *n {
                Wide::Load { lo, hi } | Wide::Op { lo, hi, .. } => taken[pos[&lo]] || taken[pos[&hi]],
                Wide::Concat { .. } => false,
            }) {
                continue;
            }
            // Build the 256-bit tree: loads where the earlier load was, the
            // operations where the later of the paired ones was (next to the
            // loads they read, which may then fold into them), and the store
            // where the later store was.
            let ops_at = nodes
                .iter()
                .filter_map(|n| match *n {
                    Wide::Op { lo, hi, .. } => Some(pos[&lo].max(pos[&hi]) + 1),
                    _ => None,
                })
                .max()
                .unwrap_or(last);
            let mut vals: Vec<Value> = Vec::with_capacity(nodes.len());
            let mut tail: Vec<Inst> = Vec::new();
            for n in &nodes {
                let v = match *n {
                    Wide::Load { lo, hi } => {
                        let (InstData::Load { flags: f0, addr, offset, .. }, InstData::Load { flags: f1, .. }) =
                            (*f.inst(lo), *f.inst(hi))
                        else {
                            unreachable!()
                        };
                        let flags = f0.common(f1).widened();
                        let (i, v) = make1(f, InstData::Load { ty: Type::V256, flags, addr, offset }, Type::V256);
                        before.entry(pos[&lo].min(pos[&hi])).or_default().push(i);
                        for x in [lo, hi] {
                            drop.insert(x);
                            taken[pos[&x]] = true;
                        }
                        v
                    }
                    Wide::Op { lo, hi, args: [a0, a1] } => {
                        let InstData::VBinary { op, shape, .. } = *f.inst(lo) else { unreachable!() };
                        let shape = shape.wider().unwrap();
                        let (i, v) = make1(f, InstData::VBinary { op, shape, args: [vals[a0], vals[a1]] }, Type::V256);
                        tail.push(i);
                        for x in [lo, hi] {
                            drop.insert(x);
                            taken[pos[&x]] = true;
                        }
                        v
                    }
                    Wide::Concat { lo, hi } => {
                        let (i, v) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V256);
                        tail.push(i);
                        v
                    }
                };
                vals.push(v);
            }
            let st = f.make_inst(
                InstData::Store { flags: fl.common(fh).widened(), value: vals[root], addr, offset },
                &[],
            );
            before.entry(ops_at).or_default().extend(tail);
            before.entry(last).or_default().push(st);
            for k in [k0, k1] {
                drop.insert(insts[k]);
                taken[k] = true;
            }
            changed = true;
        }
        if drop.is_empty() {
            continue;
        }
        let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
        for (k, &i) in insts.iter().enumerate() {
            if let Some(new) = before.remove(&k) {
                out.extend(new);
            }
            if !drop.contains(&i) {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

/// Pairs the 128-bit values `a` (low) and `b` (high) into `nodes` (children
/// first); returns the index of their node.
#[allow(clippy::too_many_arguments)]
fn pair_wide(
    f: &Function,
    uses: &[u32],
    insts: &[Inst],
    in_block: &dyn Fn(Inst) -> Option<usize>,
    a: Value,
    b: Value,
    depth: u32,
    nodes: &mut Vec<Wide>,
) -> Option<usize> {
    let (a, b) = (f.resolve(a), f.resolve(b));
    let push = |n: Wide, nodes: &mut Vec<Wide>| {
        nodes.push(n);
        Some(nodes.len() - 1)
    };
    let concat = Wide::Concat { lo: a, hi: b };
    if depth == WIDE_DEPTH || a == b || uses[a.index()] != 1 || uses[b.index()] != 1 {
        return push(concat, nodes);
    }
    let (Some(ia), Some(ib)) = (f.value_inst(a), f.value_inst(b)) else { return push(concat, nodes) };
    let (Some(ka), Some(kb)) = (in_block(ia), in_block(ib)) else { return push(concat, nodes) };
    match (*f.inst(ia), *f.inst(ib)) {
        (InstData::VBinary { op, shape, args: [a0, a1] }, InstData::VBinary { op: op1, shape: shape1, args: [b0, b1] })
            if op == op1 && shape == shape1 && shape.bits() == 128 && wide_op(op) =>
        {
            let l = pair_wide(f, uses, insts, in_block, a0, b0, depth + 1, nodes)?;
            let r = pair_wide(f, uses, insts, in_block, a1, b1, depth + 1, nodes)?;
            push(Wide::Op { lo: ia, hi: ib, args: [l, r] }, nodes)
        }
        (
            InstData::Load { ty: Type::V128, flags: fa, addr: pa, offset: oa },
            InstData::Load { ty: Type::V128, flags: fb, addr: pb, offset: ob },
        ) if !fa.contains(MemFlags::VOLATILE) && !fb.contains(MemFlags::VOLATILE) => {
            let (ba, xa) = decompose(f, pa, i64::from(oa));
            let (bb, xb) = decompose(f, pb, i64::from(ob));
            // Read both where the earlier load is: nothing in between writes.
            let (first, last) = (ka.min(kb), ka.max(kb));
            let still = insts[first + 1..last].iter().all(|&i| !f.inst(i).writes_memory() && !f.inst(i).is_sync_barrier());
            if ba == bb && ba != Base::Unknown && xb == xa + 16 && still {
                push(Wide::Load { lo: ia, hi: ib }, nodes)
            } else {
                push(concat, nodes)
            }
        }
        _ => push(concat, nodes),
    }
}

pub fn run_pairs(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    slp_pairs_inner(f, cx.decls.x86_64)
}

pub fn slp(f: &mut Function) -> bool {
    slp_inner(f, false, false, false, None)
}

fn slp_inner(f: &mut Function, x86_64: bool, aarch64: bool, minpos: bool, touched: Option<&mut SmallVec<[Block; 4]>>) -> bool {
    if f.layout.is_empty() {
        return false;
    }
    let mut changed = false;
    if may_have_loops(f) {
        changed |= slp_loops(f, x86_64);
    }
    changed |= slp_stores(f, x86_64, aarch64, minpos, touched);
    if changed {
        fold_vbin_shuffles(f);
    }
    changed
}

/// Pulls identical bijective 128-bit single-operand shuffles out of lane-wise
/// `VBinary` instructions produced by SLP:
/// `vbin(shuffle(a, a, idx), shuffle(b, b, idx)) -> shuffle(vbin(a, b), ..., idx)`.
fn fold_vbin_shuffles(f: &mut Function) {
    let uses = f.use_counts();
    let mut changed = false;
    let blks: SmallVec<[Block; 8]> = f.layout.iter().copied().collect();
    for b in blks {
        let insts: SmallVec<[Inst; 32]> = f.block_insts(b).iter().copied().collect();
        let mut replacements: Vec<(Inst, Inst, Inst)> = Vec::new();
        for i in insts {
            let InstData::VBinary { op, shape, args: [x, y] } = *f.inst(i) else { continue };
            if f.value_type(f.first_result(i)) != Type::V128 {
                continue;
            }
            if !matches!(
                op,
                BinaryOp::Fadd
                    | BinaryOp::Fsub
                    | BinaryOp::Fmul
                    | BinaryOp::Iadd
                    | BinaryOp::Isub
                    | BinaryOp::Band
                    | BinaryOp::Bor
                    | BinaryOp::Bxor
            ) {
                continue;
            }
            let (rx, ry) = (f.resolve(x), f.resolve(y));
            if rx == ry || uses.get(rx.index()).copied() != Some(1) || uses.get(ry.index()).copied() != Some(1) {
                continue;
            }
            let (Some(ix), Some(iy)) = (f.value_inst(rx), f.value_inst(ry)) else { continue };
            let (
                InstData::Shuffle { args: [ax0, ax1], idx: idxx },
                InstData::Shuffle { args: [ay0, ay1], idx: idxy },
            ) = (*f.inst(ix), *f.inst(iy)) else { continue };
            if f.resolve(ax0) != f.resolve(ax1) || f.resolve(ay0) != f.resolve(ay1) {
                continue;
            }
            if idxx != idxy {
                continue;
            }
            let w = (shape.lane_bits() / 8) as usize;
            let nl = 16 / w;
            let mut seen = 0u32;
            let mut bijective = true;
            for l in 0..nl {
                let base = usize::from(idxx[l * w]);
                if base >= 16 || !base.is_multiple_of(w) || !(0..w).all(|k| usize::from(idxx[l * w + k]) == base + k) {
                    bijective = false;
                    break;
                }
                let bit = 1u32 << (base / w);
                if seen & bit != 0 {
                    bijective = false;
                    break;
                }
                seen |= bit;
            }
            if !bijective {
                continue;
            }
            let orig_res = f.first_result(i);
            let a = f.resolve(ax0);
            let b_val = f.resolve(ay0);
            let (vb_i, vb_v) = make1(f, InstData::VBinary { op, shape, args: [a, b_val] }, Type::V128);
            let (sh_i, sh_v) = make1(f, InstData::Shuffle { args: [vb_v, vb_v], idx: idxx }, Type::V128);
            f.replace_uses(orig_res, sh_v);
            replacements.push((i, vb_i, sh_i));
            changed = true;
        }
        if !replacements.is_empty() {
            let old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut out = Vec::with_capacity(old.len() + replacements.len());
            for inst in old {
                if let Some(&(_, vb_i, sh_i)) = replacements.iter().find(|&&(orig, _, _)| orig == inst) {
                    out.push(vb_i);
                    out.push(sh_i);
                } else {
                    out.push(inst);
                }
            }
            f.blocks[b.index()].insts = out;
        }
    }
    if changed {
        resolve_aliases(f);
        crate::dce::dce(f);
    }
}

type Lanes = SmallVec<[Value; 4]>;
type MaskKey = (Lanes, u32);

#[derive(Clone, Debug)]
enum NK {
    /// Lane-wise op with the opcode of lane 0.
    Op(InstData),
    /// Consecutive loads: lane 0's address and offset, and the scalar load insts.
    Load { flags: MemFlags, addr: Value, offset: i32, loads: SmallVec<[Inst; 4]> },
    /// Reinterpret a scalar `i128` as a `v128` (little-endian).
    BitcastI128(Value),
    /// An existing `v128` value whose lanes were extracted in order `0..L`.
    Existing(Value),
    /// A vector loop param (bundle index).
    Param(usize),
    Splat(Value),
    /// Broadcast a scalar `i8` condition (`!= 0`) into an all-0s / all-1s lane mask.
    SplatMask(Value),
    Const(u128),
    Gather,
    /// `[a0 + a1, b0 + b1]` of two f64x2 vectors: the lanes are the
    /// `vreduce_fadd` of `a` and of `b` (one pairwise add).
    PairAdd(Value, Value),
    /// Lane permutation (or broadcast) of an already-packed node in the graph.
    Shuffle { src: u32, mask: [u8; 4] },
}

#[derive(Clone, Debug)]
struct Node {
    nk: NK,
    lanes: Lanes,
    /// Scalar lane type.
    ty: Type,
    ops: SmallVec<[u32; 3]>,
    /// Insertion point in the block: before original instruction `at`.
    at: u32,
    /// Computed before the loop (preheader).
    hoist: bool,
}

/// Loop context of a graph built in a loop body.
struct LoopCx {
    h: Block,
    exit: Block,
    /// Single outside predecessor ending in a jump (hoisting target).
    preheader: Option<Block>,
    /// Bundles of header params: param indices.
    bundles: Vec<SmallVec<[usize; 4]>>,
    /// Header param -> (bundle, lane).
    param_lane: FxHashMap<Value, (usize, u8)>,
    in_loop: FxHashSet<Inst>,
}

#[derive(Copy, Clone, Debug)]
enum RetKind {
    /// Direct return of the node's 2 or 4 scalar lanes.
    Direct,
    /// Two 64-bit return values (each `i64` or `f64`) packed from 4x32-bit lanes.
    Packed64 { tys: [Type; 2] },
    /// One `i128` return value packed from the node's lanes.
    Packed128,
}

enum Root {
    /// Scalar stores (lane order) of a value bundle.
    Store { stores: SmallVec<[Inst; 4]>, node: u32, at: u32, stlf_match: bool },
    /// Scalar reduction tree (root first, followed by single-use intermediates)
    /// replaced by `vreduce op.<shape> node`, where `shape` is derived from the
    /// reduction's scalar lane type rather than `node`'s element type (lanes
    /// may have been bitcast or unpacked from 64/128-bit values).
    Horizontal { inst: Inst, chain: SmallVec<[Inst; 3]>, op: BinaryOp, shape: VecShape, node: u32 },
    /// Back-edge value of a param bundle.
    Latch { bundle: usize, node: u32 },
    /// Block `return` whose values come from a packed vector node.
    Return { term: Inst, node: u32, kind: RetKind },
    /// Full-vector `InsertLane` chain replaced directly by a packed vector node.
    InsertChain { inst: Inst, node: u32 },
}

struct Graph<'a> {
    f: &'a Function,
    blk: Block,
    pos: FxHashMap<Inst, u32>,
    lp: Option<&'a LoopCx>,
    x86_64: bool,
    /// AArch64-only narrow (8/16-bit lane) computed-store graph.
    narrow: bool,
    nodes: Vec<Node>,
    memo: FxHashMap<Lanes, u32>,
    /// Memo table for `V128` lane-mask nodes: `(cond_lanes, lane_bits) -> (node_id, bool_01)`,
    /// where `bool_01` is true iff every scalar lane is provably strictly `0` or `1`.
    mask_memo: FxHashMap<MaskKey, (u32, bool)>,
    /// Scalar instructions replaced by a node lane (ops and bitcasts).
    owner: FxHashMap<Inst, u32>,
    /// Scalar compare / boolean instructions owned by a `V128` mask node
    /// (their `i8` results are never registered in `lane_of`).
    mask_owner: FxHashSet<Inst>,
    /// Scalar values available as a node lane.
    lane_of: FxHashMap<Value, (u32, u8)>,
    /// Undo log: memo keys, owned insts, lane_of values.
    log: Vec<(Option<Lanes>, Option<Inst>, Option<Value>)>,
    /// Undo log for `mask_memo` and `mask_owner`.
    mask_log: Vec<(Option<MaskKey>, Option<Inst>)>,
    /// Auxiliary pack/unpack instructions (`bitcast`, `uext`, `sext`, `ishl`,
    /// `bor`, `bxor`, `iadd`, `ushr`, `sshr`, `load.i128`) that become dead
    /// when all of their users are covered by the packed graph.
    aux: Vec<Inst>,
    roots: Vec<Root>,
    /// Instructions replaced by horizontal roots (never packed as lanes).
    hroots: FxHashSet<Inst>,
    /// Scalars kept scalar (gathered when a bundle needs them).
    no_pack: FxHashSet<Value>,
}

/// What emission needs from an analyzed graph (no borrow of the function).
struct Parts {
    pos: FxHashMap<Inst, u32>,
    narrow: bool,
    nodes: Vec<Node>,
    lane_of: FxHashMap<Value, (u32, u8)>,
    owner: FxHashMap<Inst, u32>,
    mask_owner: FxHashSet<Inst>,
    memo: FxHashMap<Lanes, u32>,
    mask_memo: FxHashMap<MaskKey, (u32, bool)>,
    aux: Vec<Inst>,
    roots: Vec<Root>,
    hroots: FxHashSet<Inst>,
}

impl<'a> Graph<'a> {
    fn new(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>, x86_64: bool, narrow: bool) -> Self {
        let pos = f.block_insts(blk).iter().enumerate().map(|(k, &i)| (i, k as u32)).collect();
        Graph {
            f,
            blk,
            pos,
            lp,
            x86_64,
            narrow,
            nodes: Vec::new(),
            memo: FxHashMap::default(),
            mask_memo: FxHashMap::default(),
            owner: FxHashMap::default(),
            mask_owner: FxHashSet::default(),
            lane_of: FxHashMap::default(),
            log: Vec::new(),
            mask_log: Vec::new(),
            aux: Vec::new(),
            roots: Vec::new(),
            hroots: FxHashSet::default(),
            no_pack: FxHashSet::default(),
        }
    }

    fn into_parts(self) -> Parts {
        Parts {
            pos: self.pos,
            narrow: self.narrow,
            nodes: self.nodes,
            lane_of: self.lane_of,
            owner: self.owner,
            mask_owner: self.mask_owner,
            memo: self.memo,
            mask_memo: self.mask_memo,
            aux: self.aux,
            roots: self.roots,
            hroots: self.hroots,
        }
    }

    fn from_parts(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>, x86_64: bool, p: Parts) -> Self {
        Graph {
            f,
            blk,
            pos: p.pos,
            lp,
            x86_64,
            narrow: p.narrow,
            nodes: p.nodes,
            memo: p.memo,
            mask_memo: p.mask_memo,
            owner: p.owner,
            mask_owner: p.mask_owner,
            lane_of: p.lane_of,
            log: Vec::new(),
            mask_log: Vec::new(),
            aux: p.aux,
            roots: p.roots,
            hroots: p.hroots,
            no_pack: FxHashSet::default(),
        }
    }

    fn checkpoint(&self) -> (usize, usize, usize, usize) {
        (self.nodes.len(), self.log.len(), self.mask_log.len(), self.aux.len())
    }

    fn rollback(&mut self, cp: (usize, usize, usize, usize)) {
        while self.log.len() > cp.1 {
            let (k, i, v) = self.log.pop().unwrap();
            if let Some(k) = k {
                self.memo.remove(&k);
            }
            if let Some(i) = i {
                self.owner.remove(&i);
            }
            if let Some(v) = v {
                self.lane_of.remove(&v);
            }
        }
        while self.mask_log.len() > cp.2 {
            let (k, i) = self.mask_log.pop().unwrap();
            if let Some(k) = k {
                self.mask_memo.remove(&k);
            }
            if let Some(i) = i {
                self.mask_owner.remove(&i);
            }
        }
        self.aux.truncate(cp.3);
        self.nodes.truncate(cp.0);
    }

    fn add_aux(&mut self, i: Inst) {
        self.aux.push(i);
    }

    fn add(&mut self, key: Lanes, n: Node) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.memo.insert(key.clone(), id);
        self.log.push((Some(key), None, None));
        id
    }

    fn add_mask(&mut self, key: MaskKey, n: Node, bool_01: bool) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.mask_memo.insert(key.clone(), (id, bool_01));
        self.mask_log.push((Some(key), None));
        id
    }

    fn own(&mut self, i: Inst, v: Value, id: u32, lane: u8) {
        self.owner.insert(i, id);
        self.lane_of.insert(v, (id, lane));
        self.log.push((None, Some(i), Some(v)));
    }

    fn own_mask(&mut self, i: Inst) {
        if self.mask_owner.insert(i) {
            self.mask_log.push((None, Some(i)));
        }
    }

    /// Defining instruction of `v` if it is in the graph's block.
    fn local(&self, v: Value) -> Option<Inst> {
        let i = self.f.value_inst(v)?;
        self.pos.contains_key(&i).then_some(i)
    }

    /// An unrolled inclusive scan: all but the first result take the
    /// preceding lane's result as an operand.
    fn is_i32_add_chain(&self, lanes: &[Value]) -> bool {
        lanes.len() == 4 && self.f.value_type(lanes[0]) == Type::I32
            && lanes.iter().enumerate().all(|(lane, &v)| {
                let Some(i) = self.local(v) else { return false };
                let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(i) else { return false };
                lane == 0 || args.iter().any(|&arg| self.f.resolve(arg) == lanes[lane - 1])
            })
    }

    fn outside_loop(&self, v: Value) -> bool {
        let Some(lp) = self.lp else { return false };
        match self.f.value_def(v) {
            ValueDef::Param(b, _) => b != lp.h && b != self.blk,
            ValueDef::Result(i, _) => !lp.in_loop.contains(&i),
            ValueDef::Alias(_) => unreachable!(),
        }
    }

    fn leaf(&mut self, key: Lanes, nk: NK, ty: Type) -> u32 {
        let lanes = key.clone();
        self.add(key, Node { nk, lanes, ty, ops: SmallVec::new(), at: 0, hoist: false })
    }

    /// Builds (or finds) the node producing `lanes`; `None` if impossible.
    fn build(&mut self, lanes: Lanes, depth: u32) -> Option<u32> {
        let f = self.f;
        if let Some(&id) = self.memo.get(&lanes) {
            return Some(id);
        }
        if depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            return None;
        }
        // Param bundle (in order; lanes may mix ints and floats of one width).
        if let Some(lp) = self.lp
            && let Some(&(b, 0)) = lp.param_lane.get(&lanes[0]) {
                let ok = lanes.iter().enumerate().all(|(k, v)| lp.param_lane.get(v) == Some(&(b, k as u8)));
                if ok && lp.bundles[b].len() == lanes.len() {
                    return self.memo.get(&lanes).copied();
                }
            }
        let ty = f.value_type(lanes[0]);
        if !(ty.is_int() || ty.is_float()) || ty.bits() * lanes.len() as u32 != 128 || lanes.iter().any(|&v| f.value_type(v) != ty) {
            return None;
        }
        // Narrow lanes only exist in the AArch64 computed-store graph.
        if ty.bits() < 32 && !self.narrow {
            return None;
        }
        let shape = VecShape::from_lane(ty)?;
        // All lanes already live in one packed node of the same lane count and
        // width: reuse it directly (identity) or via one intra-vector shuffle
        // (broadcast of one lane or lane permutation). The shuffle mask holds
        // four lanes; the narrow shapes never take this path.
        if let Some(&(src, lane0)) = self.lane_of.get(&lanes[0]) {
            let src_nd = &self.nodes[src as usize];
            if lanes.len() <= 4 && src_nd.lanes.len() == lanes.len() && src_nd.ty.bits() == ty.bits() {
                let mut mask = [0u8; 4];
                mask[0] = lane0;
                let mut ok = true;
                for (k, &v) in lanes.iter().enumerate().skip(1) {
                    if let Some(&(s, ln)) = self.lane_of.get(&v)
                        && s == src
                    {
                        mask[k] = ln;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if (0..lanes.len()).all(|k| mask[k] == k as u8) {
                        return Some(src);
                    }
                    return Some(self.add(
                        lanes.clone(),
                        Node {
                            nk: NK::Shuffle { src, mask },
                            lanes,
                            ty,
                            ops: SmallVec::from_slice(&[src]),
                            at: 0,
                            hoist: false,
                        },
                    ));
                }
            }
        }
        // One scalar: splat (or a constant).
        if lanes.iter().all(|&v| v == lanes[0]) {
            let v = lanes[0];
            if self.lane_of.contains_key(&v) {
                return None;
            }
            if let Some((_, bits)) = const_of(f, v) {
                return Some(self.leaf(lanes, NK::Const(crate::fold::vsplat(shape, bits)), ty));
            }
            if let Some(id) = self.try_splat_load_group(v, ty, lanes.clone()) {
                return Some(id);
            }
            return Some(self.leaf(lanes, NK::Splat(v), ty));
        }
        if lanes.iter().all(|&v| const_of(f, v).is_some()) {
            let bits = lanes.iter().enumerate().fold(0u128, |acc, (k, &v)| crate::fold::set_lane(shape, acc, k as u32, const_of(f, v).unwrap().1));
            return Some(self.leaf(lanes, NK::Const(bits), ty));
        }
        // Identity lane extraction `[extractlane v, 0, ..., extractlane v, L-1]` is `v` itself.
        if !lanes.iter().any(|v| self.lane_of.contains_key(v))
            && let Some(&InstData::ExtractLane { shape: es, lane: 0, arg }) = f.value_inst_data(lanes[0])
            && es.lane_bits() == ty.bits()
            && es.lanes() as usize == lanes.len()
        {
            let vec = f.resolve(arg);
            if lanes.iter().enumerate().skip(1).all(|(k, &v)| {
                matches!(
                    f.value_inst_data(v),
                    Some(&InstData::ExtractLane { shape: s, lane, arg: a })
                        if s.lane_bits() == ty.bits() && lane == k as u8 && f.resolve(a) == vec
                )
            }) {
                return Some(self.leaf(lanes, NK::Existing(vec), ty));
            }
        }
        if let Some(id) = self.build_op(&lanes, ty, shape, depth) {
            return Some(id);
        }
        // Gather of available scalars. Narrow computed stores only pack
        // contiguous lanes/leaves, never an arbitrary 16/8-scalar gather.
        if lanes.iter().any(|v| self.lane_of.contains_key(v)) {
            return None;
        }
        if ty.bits() < 32 {
            return None;
        }
        Some(self.leaf(lanes, NK::Gather, ty))
    }

    /// If a splatted 32-bit scalar load is one of 4 consecutive same-base
    /// loads in this block whose results are each reused multiple times (e.g.
    /// loading a `vec4` whose 4 components are each broadcast across 4-lane
    /// `fmul`s in `vec4 * mat4`), packs all 4 loads into one `load.v128` node
    /// and returns a lane-broadcast `Shuffle`. Subsequent splats of the other
    /// 3 lanes automatically reuse that node via `lane_of`.
    fn try_splat_load_group(&mut self, v: Value, ty: Type, lanes: Lanes) -> Option<u32> {
        if !matches!(ty, Type::F32 | Type::I32) || !self.no_pack.is_empty() && self.no_pack.contains(&v) {
            return None;
        }
        let f = self.f;
        let li = self.local(v)?;
        if self.owner.contains_key(&li) || self.hroots.contains(&li) {
            return None;
        }
        let InstData::Load { ty: lt, flags, addr, offset } = *f.inst(li) else { return None };
        if lt != ty || flags.contains(MemFlags::VOLATILE) {
            return None;
        }
        let (b0, o0) = decompose(f, addr, offset as i64);
        if b0 == Base::Unknown {
            return None;
        }
        let binsts = f.block_insts(self.blk);
        if binsts.len() > 256 {
            return None;
        }
        type SplatLoadCand = (i64, Inst, Value, MemFlags, Value, i32);
        type SplatLoadLane = (Inst, Value, MemFlags, Value, i32);
        // Collect candidate unowned loads of `ty` from `b0` in this block.
        let mut cands: SmallVec<[SplatLoadCand; 8]> = SmallVec::new();
        for &bi in binsts {
            if self.owner.contains_key(&bi) || self.hroots.contains(&bi) {
                continue;
            }
            let InstData::Load { ty: t, flags: fl, addr: a, offset: o } = *f.inst(bi) else { continue };
            if t != ty || fl.contains(MemFlags::VOLATILE) {
                continue;
            }
            let bv = f.first_result(bi);
            if self.lane_of.contains_key(&bv) || (!self.no_pack.is_empty() && self.no_pack.contains(&bv)) {
                continue;
            }
            let (bk, ok) = decompose(f, a, o as i64);
            if bk == b0 && (ok - o0).abs() <= 12 && (ok - o0) % 4 == 0 {
                cands.push((ok, bi, bv, fl, a, o));
            }
        }
        // Prefer lane placement where lane 0 has ALIGN16.
        let mut best: Option<(usize, [SplatLoadLane; 4])> = None;
        for lane in 0..4usize {
            let base_off = o0 - lane as i64 * 4;
            let mut found = [(Inst::INVALID, Value::INVALID, MemFlags::default(), Value::INVALID, 0i32); 4];
            let mut ok = true;
            for (k, slot) in found.iter_mut().enumerate() {
                let want = base_off + k as i64 * 4;
                if let Some(&(_, bi, bv, fl, a, o)) = cands.iter().find(|&&(off, _, _, _, _, _)| off == want) {
                    *slot = (bi, bv, fl, a, o);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || found[lane].0 != li {
                continue;
            }
            let aligned0 = found[0].2.contains(MemFlags::ALIGN16);
            if aligned0 || best.is_none() {
                best = Some((lane, found));
                if aligned0 {
                    break;
                }
            }
        }
        let (lane, found) = best?;
        if self.lane_of.contains_key(&f.resolve(found[0].3)) {
            return None;
        }
        // Require every one of the 4 loaded values to be used >= 2 times in this
        // block so we only pack vectors whose lanes are broadcast/vectorized.
        let mut ucnt = [0u32; 4];
        for &bi in binsts {
            f.for_each_arg(bi, |arg| {
                let r = f.resolve(arg);
                for k in 0..4 {
                    if r == found[k].1 {
                        ucnt[k] += 1;
                    }
                }
            });
        }
        if ucnt.iter().any(|&c| c < 2) {
            return None;
        }
        let align16 = found[0].2.contains(MemFlags::ALIGN16);
        let mut common = found[0].2;
        for item in found.iter().skip(1) {
            common = common.common(item.2);
        }
        let mut vflags = common.widened();
        if align16 {
            vflags = vflags.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
        }
        let load_lanes: Lanes = found.iter().map(|x| x.1).collect();
        let loads: SmallVec<[Inst; 4]> = found.iter().map(|x| x.0).collect();
        let load_id = self.leaf(
            load_lanes.clone(),
            NK::Load { flags: vflags, addr: f.resolve(found[0].3), offset: found[0].4, loads: loads.clone() },
            ty,
        );
        for (k, item) in found.iter().enumerate() {
            self.own(item.0, item.1, load_id, k as u8);
        }
        Some(self.add(
            lanes.clone(),
            Node {
                nk: NK::Shuffle { src: load_id, mask: [lane as u8; 4] },
                lanes,
                ty,
                ops: SmallVec::from_slice(&[load_id]),
                at: 0,
                hoist: false,
            },
        ))
    }

    fn build_op(&mut self, lanes: &Lanes, ty: Type, shape: VecShape, depth: u32) -> Option<u32> {
        let f = self.f;
        let insts: SmallVec<[Inst; 4]> = lanes.iter().map(|&v| self.local(v)).collect::<Option<_>>()?;
        if insts.iter().any(|i| self.owner.contains_key(i) || self.hroots.contains(i) || f.num_results(*i) != 1) {
            return None;
        }
        if !self.no_pack.is_empty() && lanes.iter().any(|v| self.no_pack.contains(v)) {
            return None;
        }
        // Distinct instructions.
        for (k, i) in insts.iter().enumerate() {
            if insts[..k].contains(i) {
                return None;
            }
        }
        let d0 = *f.inst(insts[0]);
        if ty.bits() < 32 && !matches!(d0, InstData::Load { .. }) && !is_narrow_slp_op(&d0) {
            return None;
        }
        let cp = self.checkpoint();
        let res = (|| -> Option<u32> {
            match d0 {
                InstData::Unary { op: op @ (UnaryOp::Bitcast | UnaryOp::NonNull), arg, .. } => {
                    let from = f.value_type(arg);
                    if from.bits() != ty.bits() {
                        return None;
                    }
                    let mut args = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => args.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    // Same bits: the operand bundle's node. Reject only when
                    // the operand bundle fell back to a raw gather/splat of
                    // `args` itself (not a narrower 64-bit pair gather from
                    // unpacking `i64`/`f64` halves).
                    let inner = self.build(args.clone(), depth + 1)?;
                    if matches!(self.nodes[inner as usize].nk, NK::Gather | NK::Splat(_))
                        && self.nodes[inner as usize].lanes == args
                    {
                        return None;
                    }
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, inner, k as u8);
                    }
                    self.memo.insert(lanes.clone(), inner);
                    self.log.push((Some(lanes.clone()), None, None));
                    Some(inner)
                }
                // Little-endian lane unpacking from two 64-bit values (`i64` or
                // `f64` via `bitcast.i64`) or one `i128` value via `trunc` and
                // `ushr`/`sshr`.
                InstData::Unary { op: UnaryOp::Trunc, ty: rt, arg: arg0 }
                    if matches!(rt, Type::I32 | Type::I64) && rt == ty =>
                {
                    let src_ty = f.value_type(arg0);
                    if rt == Type::I32 && src_ty == Type::I64 && insts.len() == 4 {
                        // Lanes: [trunc(w0), trunc(w0 >> 32), trunc(w1), trunc(w1 >> 32)].
                        let match_hi = |i: Inst, expected: Value| -> Option<Inst> {
                            let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg } = *f.inst(i) else { return None };
                            let shi = self.local(f.resolve(arg))?;
                            let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, k] } = *f.inst(shi) else {
                                return None;
                            };
                            (f.resolve(x) == expected && iconst_of(f, k) == Some((Type::I64, 32))).then_some(shi)
                        };
                        let w0 = f.resolve(arg0);
                        let sh0 = match_hi(insts[1], w0)?;
                        let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: arg2 } = *f.inst(insts[2]) else {
                            return None;
                        };
                        if f.value_type(arg2) != Type::I64 {
                            return None;
                        }
                        let w1 = f.resolve(arg2);
                        let sh1 = match_hi(insts[3], w1)?;
                        // If both `i64`s are `bitcast.i64` of `f64` (e.g. SysV ABI
                        // passing a 4xf32 struct in two xmm/f64 registers), build the
                        // `f64x2` bundle directly to avoid int<->FP domain crossings.
                        let mut extra_aux: SmallVec<[Inst; 2]> = SmallVec::new();
                        let words: Lanes = if let (Some(i0), Some(i1)) = (self.local(w0), self.local(w1))
                            && !self.owner.contains_key(&i0)
                            && !self.owner.contains_key(&i1)
                            && let (
                                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f0 },
                                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f1 },
                            ) = (*f.inst(i0), *f.inst(i1))
                            && f.value_type(f0) == Type::F64
                            && f.value_type(f1) == Type::F64
                        {
                            extra_aux.push(i0);
                            if i1 != i0 {
                                extra_aux.push(i1);
                            }
                            SmallVec::from_slice(&[f.resolve(f0), f.resolve(f1)])
                        } else {
                            SmallVec::from_slice(&[w0, w1])
                        };
                        let inner = self.build(words, depth + 1)?;
                        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                            self.own(i, v, inner, k as u8);
                        }
                        self.add_aux(sh0);
                        if sh1 != sh0 {
                            self.add_aux(sh1);
                        }
                        for ai in extra_aux {
                            self.add_aux(ai);
                        }
                        self.memo.insert(lanes.clone(), inner);
                        self.log.push((Some(lanes.clone()), None, None));
                        return Some(inner);
                    }
                    if src_ty == Type::I128 {
                        let w = f.resolve(arg0);
                        let width = u128::from(rt.bits());
                        let mut shifts: SmallVec<[Inst; 3]> = SmallVec::new();
                        for (k, &i) in insts.iter().enumerate().skip(1) {
                            let InstData::Unary { op: UnaryOp::Trunc, ty: t, arg } = *f.inst(i) else { return None };
                            if t != rt {
                                return None;
                            }
                            let shi = self.local(f.resolve(arg))?;
                            let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, sh] } = *f.inst(shi) else {
                                return None;
                            };
                            if f.resolve(x) != w || iconst_of(f, sh) != Some((Type::I128, k as u128 * width)) {
                                return None;
                            }
                            shifts.push(shi);
                        }
                        let id = if let Some(ld) = self.local(w)
                            && !self.owner.contains_key(&ld)
                            && let InstData::Load { ty: Type::I128, flags, addr, offset } = *f.inst(ld)
                            && !flags.contains(MemFlags::VOLATILE)
                            && decompose(f, addr, offset as i64).0 != Base::Unknown
                            && !self.lane_of.contains_key(&f.resolve(addr))
                        {
                            self.add_aux(ld);
                            self.leaf(
                                lanes.clone(),
                                NK::Load {
                                    flags: flags.widened(),
                                    addr: f.resolve(addr),
                                    offset,
                                    loads: SmallVec::from_slice(&[ld]),
                                },
                                ty,
                            )
                        } else if !self.lane_of.contains_key(&w) {
                            self.leaf(lanes.clone(), NK::BitcastI128(w), ty)
                        } else {
                            return None;
                        };
                        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                            self.own(i, v, id, k as u8);
                        }
                        for shi in shifts {
                            self.add_aux(shi);
                        }
                        return Some(id);
                    }
                    None
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape, self.x86_64)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VBinary { op, shape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Binary { op: o, args: [x, y] } if o == op => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na, nb]))
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let from = f.value_type(arg);
                    let vshape = crate::vectorize::vunary_shape(op, from, rt)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VUnary { op, shape: vshape, arg: Value::INVALID }) {
                        return None;
                    }
                    let mut a = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => a.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na]))
                }
                // Two horizontal sums: one pairwise add of their vectors.
                InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg } if insts.len() == 2 => {
                    let &InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg: arg1 } = f.inst(insts[1]) else {
                        return None;
                    };
                    let (va, vb) = (f.resolve(arg), f.resolve(arg1));
                    let id = self.leaf(lanes.clone(), NK::PairAdd(va, vb), ty);
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, id, k as u8);
                    }
                    Some(id)
                }
                InstData::Load { ty: lt, flags, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) || lt != ty {
                        return None;
                    }
                    let (b0, o0) = decompose(f, addr, offset as i64);
                    if b0 == Base::Unknown || self.lane_of.contains_key(&f.resolve(addr)) {
                        return None;
                    }
                    let mut common = flags;
                    for (k, &i) in insts.iter().enumerate() {
                        let &InstData::Load { ty: t, flags: fl, addr: a, offset: o } = f.inst(i) else { return None };
                        if t != lt || fl.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let (bk, ok) = decompose(f, a, o as i64);
                        if bk != b0 || Some(ok) != o0.checked_add(k as i64 * lt.bytes() as i64) {
                            return None;
                        }
                        common = common.common(fl);
                    }
                    let align16 = flags.contains(MemFlags::ALIGN16);
                    let mut flags = common.widened();
                    if align16 {
                        flags = flags.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
                    }
                    let id = self.leaf(
                        lanes.clone(),
                        NK::Load { flags, addr: f.resolve(addr), offset, loads: insts.clone() },
                        ty,
                    );
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.own(i, v, id, k as u8);
                    }
                    Some(id)
                }
                InstData::Select { .. } => {
                    let (mut c, mut a, mut b) = (Lanes::new(), Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Select { cond, args: [x, y] } => {
                                c.push(f.resolve(cond));
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let nc = self.build_mask(c, ty.bits(), depth + 1, false)?;
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[nc, na, nb]))
                }
                _ => None,
            }
        })();
        if res.is_none() {
            self.rollback(cp);
        }
        res
    }

    /// Builds a `V128` all-0s/all-1s lane-mask node of `lane_bits`-wide lanes
    /// (32 or 64) for `Select` condition lanes `lanes`.
    ///
    /// When `require_bool01` is true, every scalar lane must be provably
    /// strictly `0` or `1` (`i8`). Scalar `Select` tests `cond != 0`, so
    /// arbitrary nonzero `i8` values are valid only at the root of a `Select`
    /// and must never feed bitwise mask combinators (`Band`/`Bor`/`Bxor`, or
    /// `bxor m, 1` -> `vbnot`), where non-0/1 bits change truthiness.
    fn build_mask(&mut self, lanes: Lanes, lane_bits: u32, depth: u32, require_bool01: bool) -> Option<u32> {
        let f = self.f;
        let key = (lanes.clone(), lane_bits);
        if let Some(&(id, bool_01)) = self.mask_memo.get(&key) {
            return (!require_bool01 || bool_01).then_some(id);
        }
        if depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            return None;
        }
        let int_ty = match lane_bits {
            32 => Type::I32,
            64 => Type::I64,
            _ => return None,
        };
        let int_shape = VecShape::from_lane(int_ty)?;
        // Uniform scalar condition across all lanes (e.g. `if flag { vec_a } else { vec_b }`).
        if lanes.iter().all(|&v| v == lanes[0]) {
            let v = lanes[0];
            if f.value_type(v) != Type::I8 || self.lane_of.contains_key(&v) {
                return None;
            }
            if let Some((_, k)) = iconst_of(f, v) {
                let bool_01 = k <= 1;
                if require_bool01 && !bool_01 {
                    return None;
                }
                let bits = if k != 0 { u128::MAX } else { 0 };
                return Some(self.add_mask(
                    key,
                    Node { nk: NK::Const(bits), lanes, ty: int_ty, ops: SmallVec::new(), at: 0, hoist: false },
                    bool_01,
                ));
            }
            let bool_01 = crate::instcombine::possible_bits(f, v, 0) <= 1;
            if require_bool01 && !bool_01 {
                return None;
            }
            return Some(self.add_mask(
                key,
                Node { nk: NK::SplatMask(v), lanes, ty: int_ty, ops: SmallVec::new(), at: 0, hoist: false },
                bool_01,
            ));
        }
        // Per-lane constant masks.
        if lanes.iter().all(|&v| iconst_of(f, v).is_some()) {
            let bool_01 = lanes.iter().all(|&v| iconst_of(f, v).is_some_and(|(t, k)| t == Type::I8 && k <= 1));
            if require_bool01 && !bool_01 {
                return None;
            }
            let mask_lane = if lane_bits == 32 { u32::MAX as u128 } else { u64::MAX as u128 };
            let bits = lanes.iter().enumerate().fold(0u128, |acc, (k, &v)| {
                let b = if iconst_of(f, v).unwrap().1 != 0 { mask_lane } else { 0 };
                crate::fold::set_lane(int_shape, acc, k as u32, b)
            });
            return Some(self.add_mask(
                key,
                Node { nk: NK::Const(bits), lanes, ty: int_ty, ops: SmallVec::new(), at: 0, hoist: false },
                bool_01,
            ));
        }
        let insts: SmallVec<[Inst; 4]> = lanes.iter().map(|&v| self.local(v)).collect::<Option<_>>()?;
        if insts
            .iter()
            .any(|i| self.owner.contains_key(i) || self.mask_owner.contains(i) || self.hroots.contains(i) || f.num_results(*i) != 1)
        {
            return None;
        }
        for (k, i) in insts.iter().enumerate() {
            if insts[..k].contains(i) {
                return None;
            }
        }
        let d0 = *f.inst(insts[0]);
        let cp = self.checkpoint();
        let res = (|| -> Option<u32> {
            match d0 {
                InstData::Icmp { cc, args: [x0, _] } => {
                    let cty = f.value_type(x0);
                    if !cty.is_int() || cty.bits() != lane_bits {
                        return None;
                    }
                    let cshape = VecShape::from_lane(cty)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VIcmp { cc, shape: cshape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Icmp { cc: c, args: [x, y] } if c == cc && f.value_type(x) == cty => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    let id = self.add_mask(
                        key.clone(),
                        Node { nk: NK::Op(d0), lanes: lanes.clone(), ty: cty, ops: SmallVec::from_slice(&[na, nb]), at: 0, hoist: false },
                        true,
                    );
                    for &i in &insts {
                        self.own_mask(i);
                    }
                    Some(id)
                }
                InstData::Fcmp { cc, args: [x0, _] } => {
                    let cty = f.value_type(x0);
                    if !cty.is_float() || cty.bits() != lane_bits {
                        return None;
                    }
                    let cshape = VecShape::from_lane(cty)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VFcmp { cc, shape: cshape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Fcmp { cc: c, args: [x, y] } if c == cc && f.value_type(x) == cty => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    let id = self.add_mask(
                        key.clone(),
                        Node { nk: NK::Op(d0), lanes: lanes.clone(), ty: cty, ops: SmallVec::from_slice(&[na, nb]), at: 0, hoist: false },
                        true,
                    );
                    for &i in &insts {
                        self.own_mask(i);
                    }
                    Some(id)
                }
                InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args: [x0, _] }
                    if f.value_type(x0) == Type::I8 =>
                {
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Binary { op: o, args: [x, y] } if o == op && f.value_type(x) == Type::I8 => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    // `bxor mask, 1` (or `bxor 1, mask`) is bitwise mask inversion
                    // only when `mask` is strictly 0/1 in every lane.
                    if op == BinaryOp::Bxor {
                        let a_one = a.iter().all(|&v| iconst_of(f, v).is_some_and(|(_, k)| k == 1));
                        let b_one = b.iter().all(|&v| iconst_of(f, v).is_some_and(|(_, k)| k == 1));
                        if a_one || b_one {
                            let inner = if a_one { b } else { a };
                            let nm = self.build_mask(inner, lane_bits, depth + 1, true)?;
                            let id = self.add_mask(
                                key.clone(),
                                Node {
                                    nk: NK::Op(InstData::Unary { op: UnaryOp::Bnot, ty: int_ty, arg: Value::INVALID }),
                                    lanes: lanes.clone(),
                                    ty: int_ty,
                                    ops: SmallVec::from_slice(&[nm]),
                                    at: 0,
                                    hoist: false,
                                },
                                true,
                            );
                            for &i in &insts {
                                self.own_mask(i);
                            }
                            return Some(id);
                        }
                    }
                    let na = self.build_mask(a, lane_bits, depth + 1, true)?;
                    let nb = self.build_mask(b, lane_bits, depth + 1, true)?;
                    let id = self.add_mask(
                        key.clone(),
                        Node { nk: NK::Op(d0), lanes: lanes.clone(), ty: int_ty, ops: SmallVec::from_slice(&[na, nb]), at: 0, hoist: false },
                        true,
                    );
                    for &i in &insts {
                        self.own_mask(i);
                    }
                    Some(id)
                }
                _ => None,
            }
        })();
        if res.is_none() {
            self.rollback(cp);
        }
        res
    }

    fn op_node(&mut self, lanes: &Lanes, insts: &[Inst], d0: InstData, ty: Type, ops: &[u32]) -> u32 {
        let id = self.add(
            lanes.clone(),
            Node { nk: NK::Op(d0), lanes: lanes.clone(), ty, ops: ops.iter().copied().collect(), at: 0, hoist: false },
        );
        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
            self.own(i, v, id, k as u8);
        }
        id
    }

    /// Whether `id` represents genuine vector work for a `seed_len`-lane root
    /// (an op/load/param/i128 bitcast, or a narrower 64-bit node unpacked from
    /// 4x32-bit lanes).
    fn is_packed_root(&self, id: u32, seed_len: usize) -> bool {
        match self.nodes[id as usize].nk {
            NK::Op(_) | NK::Load { .. } | NK::Param(_) | NK::BitcastI128(_) | NK::Existing(_) | NK::Shuffle { .. } => true,
            NK::Gather | NK::Splat(_) | NK::Const(_) => self.nodes[id as usize].lanes.len() < seed_len,
            _ => false,
        }
    }

    /// Tries a seed transactionally: `None` (and no trace) unless the root
    /// bundle packs into a real vector computation.
    fn try_root(&mut self, lanes: Lanes) -> Option<u32> {
        let cp = self.checkpoint();
        let seed_len = lanes.len();
        match self.build(lanes, 0) {
            Some(id) if self.is_packed_root(id, seed_len) => Some(id),
            Some(id) if self.lp.is_some() && id as usize >= cp.0 => Some(id),
            Some(id) if (id as usize) < cp.0 => Some(id),
            _ => {
                self.rollback(cp);
                None
            }
        }
    }

    /// Like [`try_root`], but also accepts gather/splat/const roots (used when
    /// combining partial stores that feed a 16-byte `load.v128` to prevent STLF
    /// stalls).
    fn try_root_any(&mut self, lanes: Lanes) -> Option<u32> {
        let cp = self.checkpoint();
        match self.build(lanes, 0) {
            Some(id) => Some(id),
            None => {
                self.rollback(cp);
                None
            }
        }
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape, x86_64: bool) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            Imul => shape != VecShape::I64x2,
            // x86-64 lowers 64-bit lane min/max scalarized through the stack;
            // AArch64 NEON lowers them in registers with cmgt/cmhi + bsl.
            Smin | Smax | Umin | Umax => !(x86_64 && shape == VecShape::I64x2),
            Iadd | Isub | Band | Bor | Bxor => true,
            _ => false,
        }
    };
    ok.then_some(())
}

// ------------------------------------------------------------ scheduling

/// A memory effect of the block, for reordering checks.
struct MemOp {
    pos: u32,
    inst: Inst,
    loc: Option<Loc>,
    writes: bool,
    reads: bool,
    /// A synchronizing access (a fence, or an atomic other than a relaxed
    /// load) or a non-call opaque memory op (such as a relaxed atomic load or
    /// `memcpy`): plain accesses must not move across it.
    barrier: bool,
}

fn mem_ops(f: &Function, blk: Block) -> Vec<MemOp> {
    let mut v = Vec::new();
    for (k, &i) in f.block_insts(blk).iter().enumerate() {
        let d = f.inst(i);
        let (loc, reads, writes) = match *d {
            InstData::Load { ty, addr, offset, .. } => (Some(crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64)), true, false),
            InstData::Store { value, addr, offset, .. } => {
                (Some(crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)), false, true)
            }
            _ if d.reads_memory() || d.writes_memory() => (None, d.reads_memory(), d.writes_memory()),
            _ => continue,
        };
        let barrier = d.is_sync_barrier() || (loc.is_none() && !d.is_call());
        v.push(MemOp { pos: k as u32, inst: i, loc, writes, reads, barrier });
    }
    v
}

/// No memory operation strictly between `lo` and `hi` (other than `own`)
/// conflicts with moving an access of `loc` (`write`: a store) across it.
fn no_conflict(mops: &[MemOp], alias: &AliasInfo, lo: u32, hi: u32, loc: &Loc, write: bool, own: &[Inst]) -> bool {
    mops.iter().filter(|m| m.pos > lo && m.pos < hi && !own.contains(&m.inst)).all(|m| {
        // Synchronizing accesses and non-call opaque memory ops cannot be
        // checked with `call_may_touch`: a relaxed atomic or `memcpy` can
        // touch a private stack slot, and a sync barrier orders everything.
        if m.barrier {
            return false;
        }
        if !(m.writes || (write && m.reads)) {
            return true;
        }
        match &m.loc {
            Some(l) => !alias.may_alias(l, loc),
            None => !alias.call_may_touch(loc),
        }
    })
}

/// Cross-checks packed load and store groups after each has an assigned
/// position. Per-lane checks above cannot see that a different group moves
/// its own scalar lanes to one wide access: two overlapping groups must keep
/// every aliasing scalar pair on the same side after both moves. Per-lane
/// checks already protect movement against unowned scalar accesses.
fn packed_memory_groups_ordered(g: &Graph, alias: &AliasInfo) -> bool {
    struct Group {
        at: u32,
        write: bool,
        wide: Loc,
        lanes: Vec<(u32, Loc)>,
    }
    let f = g.f;
    let mut groups: Vec<Group> = Vec::new();
    for n in &g.nodes {
        let NK::Load { addr, offset, loads, .. } = &n.nk else { continue };
        if loads.len() < 2 {
            continue;
        }
        let mut lanes = Vec::with_capacity(loads.len());
        for &i in loads {
            let &InstData::Load { ty, addr: a, offset: o, .. } = f.inst(i) else { unreachable!() };
            lanes.push((g.pos[&i], crate::alias::loc(f, a, o as i64, ty.bytes() as u64)));
        }
        groups.push(Group {
            at: n.at,
            write: false,
            wide: crate::alias::loc(f, *addr, i64::from(*offset), 16),
            lanes,
        });
    }
    for r in &g.roots {
        let Root::Store { stores, at, .. } = r else { continue };
        if stores.len() < 2 {
            continue;
        }
        let mut lanes = Vec::with_capacity(stores.len());
        for &i in stores {
            let &InstData::Store { value, addr: a, offset: o, .. } = f.inst(i) else { unreachable!() };
            let sz = f.value_type(value).bytes() as u64;
            lanes.push((g.pos[&i], crate::alias::loc(f, a, o as i64, sz)));
        }
        let &InstData::Store { addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
        groups.push(Group {
            at: *at,
            write: true,
            wide: crate::alias::loc(f, addr, i64::from(offset), 16),
            lanes,
        });
    }
    for (k, a) in groups.iter().enumerate() {
        for b in &groups[k + 1..] {
            if !(a.write || b.write) || !alias.may_alias(&a.wide, &b.wide) {
                continue;
            }
            // At equal positions emission places nodes (loads) before roots
            // (stores).
            let a_before_b = a.at < b.at || (a.at == b.at && !a.write && b.write);
            for &(pa, ref la) in &a.lanes {
                for &(pb, ref lb) in &b.lanes {
                    if alias.may_alias(la, lb) && ((pa < pb) != a_before_b) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Placement and cost check; returns false if the graph cannot be emitted.
fn schedule(g: &mut Graph, alias: &AliasInfo, ext: &[(Value, ExtractAt, SmallVec<[Inst; 2]>)]) -> bool {
    let f = g.f;
    let mops = mem_ops(f, g.blk);
    let lp = g.lp;
    for id in 0..g.nodes.len() {
        let n = g.nodes[id].clone();
        let (at, hoist) = match &n.nk {
            NK::Param(_) => (0, false),
            NK::Const(_) => (0, lp.is_some_and(|l| l.preheader.is_some())),
            NK::Splat(_) | NK::SplatMask(_) | NK::Gather => {
                let mut at = 0;
                let mut all_out = true;
                for &v in &n.lanes {
                    if let Some(i) = g.local(v) {
                        at = at.max(g.pos[&i] + 1);
                    }
                    all_out &= g.outside_loop(v);
                }
                let hoist = all_out && lp.is_some_and(|l| l.preheader.is_some());
                (if hoist { 0 } else { at }, hoist)
            }
            NK::BitcastI128(v) => {
                let at = g.local(*v).map(|i| g.pos[&i] + 1).unwrap_or(0);
                let hoist = g.outside_loop(*v) && lp.is_some_and(|l| l.preheader.is_some());
                (if hoist { 0 } else { at }, hoist)
            }
            NK::Existing(v) => (g.local(*v).map(|i| g.pos[&i] + 1).unwrap_or(0), false),
            NK::PairAdd(a, b) => {
                let at = [*a, *b].iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i] + 1).max().unwrap_or(0);
                (at, false)
            }
            NK::Op(_) => (n.ops.iter().map(|&o| g.nodes[o as usize].at).max().unwrap_or(0), false),
            NK::Shuffle { src, .. } => {
                let s = &g.nodes[*src as usize];
                (s.at, s.hoist)
            }
            NK::Load { addr, offset, loads, .. } => {
                let ps: SmallVec<[u32; 4]> = loads.iter().map(|i| g.pos[i]).collect();
                let lo = *ps.iter().min().unwrap();
                if let Some(ai) = g.local(*addr)
                    && g.pos[&ai] >= lo
                {
                    return false;
                }
                let esz = 16 / loads.len() as i64;
                // Each lane moves up from `ps[k]` to `lo`; check only the
                // writes it actually crosses against its own scalar lane range
                // (so interleaved read-modify-writes `a[0]+=s[0]; a[1]+=s[1]`
                // pass cleanly).
                for (k, &pk) in ps.iter().enumerate() {
                    if pk > lo {
                        let lk = crate::alias::loc(f, *addr, *offset as i64 + k as i64 * esz, esz as u64);
                        if !no_conflict(&mops, alias, lo, pk, &lk, false, loads) {
                            return false;
                        }
                    }
                }
                (lo, false)
            }
        };
        g.nodes[id].at = at;
        g.nodes[id].hoist = hoist;
    }
    // Replace the last scalar store in place. Nodes are emitted before roots
    // at a shared position, so using hi + 1 would let a packed load starting
    // at the next instruction read the old bytes before this store.
    for r in &mut g.roots {
        if let Root::Store { stores, node, at, .. } = r {
            let ps: SmallVec<[u32; 4]> = stores.iter().map(|i| g.pos[i]).collect();
            let hi = *ps.iter().max().unwrap();
            let &InstData::Store { value, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
            let esz = f.value_type(value).bytes() as i64;
            // Each scalar store moves down from `ps[k]` to `hi`; check
            // only accesses strictly in `(ps[k], hi]` against that lane.
            for (k, &pk) in ps.iter().enumerate() {
                if pk < hi {
                    let lk = crate::alias::loc(f, addr, offset as i64 + k as i64 * esz, esz as u64);
                    if !no_conflict(&mops, alias, pk, hi, &lk, true, stores) {
                        return false;
                    }
                }
            }
            if g.nodes[*node as usize].at > hi {
                return false;
            }
            *at = hi;
        }
    }
    if !packed_memory_groups_ordered(g, alias) {
        return false;
    }
    // Horizontal and return roots: node must be ready before the root inst.
    for r in &g.roots {
        if let Root::Horizontal { inst, node, .. } | Root::Return { term: inst, node, .. } | Root::InsertChain { inst, node } = r
            && g.nodes[*node as usize].at > g.pos[inst]
        {
            return false;
        }
    }
    // Late placement (keeps vector live ranges short, like the scalar code):
    // an operation goes where the last scalar of its bundle was, but not
    // after a consumer, a root, or a scalar use served by an extract.
    let n = g.nodes.len();
    let mut limit = vec![u32::MAX; n];
    let term = g.pos.len() as u32 - 1;
    for r in &g.roots {
        let (node, lim) = match *r {
            Root::Store { node, at, .. } => (node, at),
            Root::Horizontal { inst, node, .. } => (node, g.pos[&inst]),
            Root::Return { term, node, .. } => (node, g.pos[&term]),
            Root::InsertChain { inst, node } => (node, g.pos[&inst]),
            Root::Latch { node, .. } => (node, term),
        };
        limit[node as usize] = limit[node as usize].min(lim);
    }
    for (v, place, users) in ext {
        if *place != ExtractAt::Node {
            continue;
        }
        let id = g.lane_of[v].0 as usize;
        for u in users {
            if let Some(&p) = g.pos.get(u) {
                limit[id] = limit[id].min(p);
            }
        }
    }
    for id in (0..n).rev() {
        let nd = &g.nodes[id];
        let movable = match nd.nk {
            NK::Op(_) | NK::PairAdd(..) => true,
            NK::Splat(_) | NK::SplatMask(_) | NK::Gather | NK::BitcastI128(_) | NK::Shuffle { .. } => !nd.hoist,
            _ => false,
        };
        if movable {
            let desired = match nd.nk {
                NK::Op(_) => nd.lanes.iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i]).max().unwrap_or(0),
                _ => u32::MAX,
            };
            let late = desired.min(limit[id]).min(term);
            if late > nd.at {
                g.nodes[id].at = late;
            }
        }
        let at = g.nodes[id].at;
        for k in 0..g.nodes[id].ops.len() {
            let o = g.nodes[id].ops[k] as usize;
            limit[o] = limit[o].min(at);
        }
    }
    true
}

/// Users of the given values (all values if `None`).
fn users_of(f: &Function, of: Option<&FxHashMap<Value, (u32, u8)>>) -> FxHashMap<Value, SmallVec<[Inst; 2]>> {
    let mut m: FxHashMap<Value, SmallVec<[Inst; 2]>> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        f.for_each_arg(i, |v| {
            if of.is_none_or(|o| o.contains_key(&v)) {
                let e = m.entry(v).or_default();
                if e.last() != Some(&i) {
                    e.push(i);
                }
            }
        });
    }
    m
}

/// Where scalar uses of a packed value need an extract.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum ExtractAt {
    /// In the graph's block, right after the node.
    Node,
    Header,
    Exit,
}

struct Plan {
    /// (value, block of placement, users to rewrite)
    extracts: Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>,
}

type Ext = Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>;

/// Finds the scalar uses of packed values that survive and where their
/// extract goes, along with the count of auxiliary pack/unpack instructions
/// that become dead.
fn external_uses(g: &Graph, users: &FxHashMap<Value, SmallVec<[Inst; 2]>>, inst_block: &dyn Fn(Inst) -> Block) -> Option<(Ext, usize)> {
    let f = g.f;
    let mut covered: FxHashSet<Inst> = g.owner.keys().copied().collect();
    covered.extend(g.mask_owner.iter().copied());
    let mut latch_term = None;
    for r in &g.roots {
        match r {
            Root::Store { stores, .. } => covered.extend(stores.iter().copied()),
            Root::Horizontal { chain, .. } => {
                covered.extend(chain.iter().copied());
            }
            Root::Latch { .. } => latch_term = f.terminator(g.blk),
            Root::Return { term, .. } => {
                covered.insert(*term);
            }
            Root::InsertChain { inst, .. } => {
                covered.insert(*inst);
            }
        }
    }
    // An auxiliary pack/unpack instruction is covered (and will be DCE'd)
    // iff every user of its result is already covered.
    let mut aux_dead = 0usize;
    if !g.aux.is_empty() {
        loop {
            let mut progress = false;
            for &ai in &g.aux {
                if covered.contains(&ai) {
                    continue;
                }
                let av = f.first_result(ai);
                if users.get(&av).is_none_or(|us| us.iter().all(|u| covered.contains(u))) {
                    covered.insert(ai);
                    aux_dead += 1;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
    }
    // Mask instructions produce scalar `i8` flags that cannot be extracted from
    // `V128` lane masks: require every user of a packed mask to be covered.
    for &mi in &g.mask_owner {
        let mv = f.first_result(mi);
        if users.get(&mv).is_some_and(|us| us.iter().any(|u| !covered.contains(u))) {
            return None;
        }
    }
    let mut extracts = Vec::new();
    let mut vals: Vec<(&Value, &(u32, u8))> = g.lane_of.iter().collect();
    vals.sort_by_key(|(v, _)| v.index());
    for (&v, &(id, _)) in vals {
        let n = &g.nodes[id as usize];
        let mut ext: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut place: Option<ExtractAt> = None;
        for &u in users.get(&v).map(|x| x.as_slice()).unwrap_or(&[]) {
            if covered.contains(&u) {
                continue;
            }
            if Some(u) == latch_term {
                // Covered if `v` only appears at packed latch positions.
                let lp = g.lp.unwrap();
                let InstData::Jump { dest } = *f.inst(u) else { return None };
                let packed: FxHashSet<usize> = lp.bundles.iter().flatten().copied().collect();
                if f.list(dest.args).iter().enumerate().all(|(k, &a)| f.resolve(a) != v || packed.contains(&k)) {
                    continue;
                }
            }
            let ub = inst_block(u);
            let at = if ub == g.blk {
                ExtractAt::Node
            } else if let Some(lp) = g.lp {
                if !matches!(n.nk, NK::Param(_)) {
                    return None;
                }
                if ub == lp.h { ExtractAt::Header } else { ExtractAt::Exit }
            } else {
                ExtractAt::Node
            };
            // One placement per value: the header dominates the body and the exit.
            place = Some(match (place, at) {
                (None, a) => a,
                (Some(a), b) if a == b => a,
                _ => ExtractAt::Header,
            });
            if place == Some(ExtractAt::Header) && !matches!(n.nk, NK::Param(_)) {
                return None;
            }
            ext.push(u);
        }
        if let Some(p) = place {
            extracts.push((v, p, ext));
        }
    }
    Some((extracts, aux_dead))
}

fn vreduce_cost(op: BinaryOp, ty: Type) -> usize {
    match (op, ty) {
        // Strict in-order `((l0 + l1) + l2) + l3` lowers to three scalar adds.
        (BinaryOp::Fadd, Type::F32) => 3,
        (_, Type::F32 | Type::I32) => 2,
        _ => 1,
    }
}

/// Checks that every extract precedes its users and evaluates the cost
/// model.
fn plan_extracts(g: &Graph, extracts: Ext, aux_dead: usize) -> Option<Plan> {
    let mut cost_extract = 0usize;
    for (v, p, users) in &extracts {
        let n = &g.nodes[g.lane_of[v].0 as usize];
        if *p == ExtractAt::Node {
            for u in users {
                if g.pos.get(u).is_some_and(|&q| q < n.at) {
                    return None;
                }
            }
        }
        if *p != ExtractAt::Exit {
            cost_extract += 1;
        }
    }
    // Cost model: instructions in the block (or loop) before and after.
    let saved = g.owner.len()
        + g.mask_owner.len()
        + aux_dead
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, stlf_match, .. } => stores.len() + if *stlf_match { 4 } else { 0 },
                Root::Horizontal { chain, .. } => chain.len(),
                Root::InsertChain { .. } => 1,
                Root::Latch { .. } | Root::Return { .. } => 0,
            })
            .sum::<usize>();
    let mut added = cost_extract;
    for n in &g.nodes {
        if n.hoist {
            continue;
        }
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::Splat(_) | NK::PairAdd(..) | NK::BitcastI128(_) | NK::Shuffle { .. } => 1,
            NK::SplatMask(_) => 3,
            NK::Param(_) | NK::Existing(_) => 0,
            NK::Const(_) => usize::from(g.lp.is_some()),
            NK::Gather => n.lanes.len(),
        };
    }
    added += g
        .roots
        .iter()
        .map(|r| match *r {
            Root::Store { .. } => 1,
            Root::Horizontal { op, shape, .. } => vreduce_cost(op, shape.lane_ty()),
            Root::Return { node, kind, .. } => match kind {
                RetKind::Direct => g.nodes[node as usize].lanes.len(),
                RetKind::Packed64 { .. } => 2,
                RetKind::Packed128 => 1,
            },
            Root::Latch { .. } | Root::InsertChain { .. } => 0,
        })
        .sum::<usize>();
    (saved > added).then_some(Plan { extracts })
}

/// Optimistic cost check before the expensive analyses (use lists, alias
/// info): extracts cost nothing and hoistable leaves are free here.
fn rough_profit(g: &Graph) -> bool {
    let mut aux_est = 0usize;
    if !g.aux.is_empty() {
        let mut seen: FxHashSet<Inst> = FxHashSet::default();
        for &ai in &g.aux {
            if !g.owner.contains_key(&ai) && !g.mask_owner.contains(&ai) && seen.insert(ai) {
                aux_est += 1;
            }
        }
    }
    let saved = g.owner.len()
        + g.mask_owner.len()
        + aux_est
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, stlf_match, .. } => stores.len() + if *stlf_match { 4 } else { 0 },
                Root::Horizontal { chain, .. } => chain.len(),
                Root::InsertChain { .. } => 1,
                Root::Latch { .. } | Root::Return { .. } => 0,
            })
            .sum::<usize>();
    let mut added = g
        .roots
        .iter()
        .map(|r| match *r {
            Root::Store { .. } => 1,
            Root::Horizontal { op, shape, .. } => vreduce_cost(op, shape.lane_ty()),
            Root::Return { node, kind, .. } => match kind {
                RetKind::Direct => g.nodes[node as usize].lanes.len(),
                RetKind::Packed64 { .. } => 2,
                RetKind::Packed128 => 1,
            },
            Root::Latch { .. } | Root::InsertChain { .. } => 0,
        })
        .sum::<usize>();
    for n in &g.nodes {
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::PairAdd(..) | NK::Shuffle { .. } => 1,
            NK::Splat(_) | NK::SplatMask(_) | NK::Gather if n.lanes.iter().all(|&v| g.outside_loop(v)) => 0,
            NK::BitcastI128(v) if g.outside_loop(v) => 0,
            NK::Splat(_) | NK::BitcastI128(_) => 1,
            NK::SplatMask(_) => 3,
            NK::Gather => n.lanes.len(),
            NK::Param(_) | NK::Const(_) | NK::Existing(_) => 0,
        };
    }
    saved > added
}

// ---------------------------------------------------------------- emission

/// Emits the vector code of a scheduled graph.
fn emit(f: &mut Function, blk: Block, lp: Option<&LoopCx>, g: Parts, plan: &Plan, vparams: &[Value]) {
    // (at, seq, inst) insertions into the block; hoisted ones.
    let mut ins: Vec<(u32, u32, Inst)> = Vec::new();
    let mut hoisted: Vec<Inst> = Vec::new();
    let mut seq = 0u32;
    let mut put = |ins: &mut Vec<(u32, u32, Inst)>, hoisted: &mut Vec<Inst>, at: u32, hoist: bool, i: Inst| {
        if hoist {
            hoisted.push(i);
        } else {
            ins.push((at, seq, i));
            seq += 1;
        }
    };
    let nodes = g.nodes;
    let mut vecs: Vec<Value> = Vec::with_capacity(nodes.len());
    for n in &nodes {
        let shape = VecShape::from_lane(n.ty).unwrap();
        let v = match &n.nk {
            NK::Param(b) => vparams[*b],
            NK::Const(bits) => {
                let (i, v) = make_vconst(f, *bits);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Splat(x) => {
                let (i, v) = make1(f, InstData::Splat { shape, arg: *x }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::SplatMask(x) => {
                let (iz, vz) = make1(f, InstData::Iconst { ty: Type::I8, imm: 0 }, Type::I8);
                let (ic, vc) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [*x, vz] }, Type::I8);
                let (ie, ve) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: n.ty, arg: vc }, n.ty);
                let (in_, vn) = make1(f, InstData::Unary { op: UnaryOp::Ineg, ty: n.ty, arg: ve }, n.ty);
                let (is, vs) = make1(f, InstData::Splat { shape, arg: vn }, Type::V128);
                for i in [iz, ic, ie, in_, is] {
                    put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                }
                vs
            }
            NK::Gather => {
                let (i, mut v) = make1(f, InstData::Splat { shape, arg: n.lanes[0] }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                for (k, &x) in n.lanes.iter().enumerate().skip(1) {
                    if x == n.lanes[0] {
                        continue;
                    }
                    let (i, nv) = make1(f, InstData::InsertLane { shape, lane: k as u8, args: [v, x] }, Type::V128);
                    put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                    v = nv;
                }
                v
            }
            NK::Load { flags, addr, offset, .. } => {
                let (i, v) = make1(f, InstData::Load { ty: Type::V128, flags: *flags, addr: *addr, offset: *offset }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
            NK::BitcastI128(x) => {
                let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg: *x }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Existing(v) => *v,
            NK::Shuffle { src, mask } => {
                let v = vecs[*src as usize];
                let lb = (n.ty.bits() / 8) as usize;
                let mut idx = [0u8; 16];
                for k in 0..n.lanes.len() {
                    let base = mask[k] as usize * lb;
                    for b in 0..lb {
                        idx[k * lb + b] = (base + b) as u8;
                    }
                }
                let (i, r) = make1(f, InstData::Shuffle { args: [v, v], idx }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                r
            }
            NK::PairAdd(a, b) => {
                // zip1 = [a0, b0], zip2 = [a1, b1]; the backends fold the
                // three into one pairwise add where they have one.
                let lo: [u8; 16] = std::array::from_fn(|k| if k < 8 { k as u8 } else { 8 + k as u8 });
                let hi: [u8; 16] = std::array::from_fn(|k| if k < 8 { 8 + k as u8 } else { 16 + k as u8 });
                let (i0, z1) = make1(f, InstData::Shuffle { args: [*a, *b], idx: lo }, Type::V128);
                let (i1, z2) = make1(f, InstData::Shuffle { args: [*a, *b], idx: hi }, Type::V128);
                let (i2, v) = make1(f, InstData::VBinary { op: BinaryOp::Fadd, shape, args: [z1, z2] }, Type::V128);
                for i in [i0, i1, i2] {
                    put(&mut ins, &mut hoisted, n.at, false, i);
                }
                v
            }
            NK::Op(d) => {
                let a = |k: usize| vecs[n.ops[k] as usize];
                let d = match *d {
                    InstData::Binary { op, .. } => InstData::VBinary { op, shape, args: [a(0), a(1)] },
                    InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: VecShape::from_lane(rt).unwrap(), arg: a(0) },
                    InstData::Icmp { cc, .. } => InstData::VIcmp { cc, shape, args: [a(0), a(1)] },
                    InstData::Fcmp { cc, .. } => InstData::VFcmp { cc, shape, args: [a(0), a(1)] },
                    InstData::Select { .. } => InstData::VSelect { args: [a(0), a(1), a(2)] },
                    _ => unreachable!(),
                };
                let (i, v) = make1(f, d, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
        };
        vecs.push(v);
    }
    // Roots.
    let mut dead: FxHashSet<Inst> = FxHashSet::default();
    let mut latch_vals: Vec<(usize, Value)> = Vec::new();
    for r in &g.roots {
        match *r {
            Root::Store { ref stores, node, at, .. } => {
                let &InstData::Store { flags, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
                let flags = if stores.len() > 1 {
                    let align16 = flags.contains(MemFlags::ALIGN16);
                    let mut wf = stores[1..]
                        .iter()
                        .fold(flags, |common, &i| {
                            let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
                            common.common(flags)
                        })
                        .widened();
                    if align16 {
                        wf = wf.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
                    }
                    wf
                } else {
                    flags
                };
                let si = f.make_inst(InstData::Store { flags, value: vecs[node as usize], addr, offset }, &[]);
                put(&mut ins, &mut hoisted, at, false, si);
                dead.extend(stores.iter().copied());
            }
            Root::Horizontal { inst, op, shape, node, .. } => {
                let (ri, rv) = make1(f, InstData::VReduce { op, shape, arg: vecs[node as usize] }, shape.lane_ty());
                let at = g.pos[&inst];
                put(&mut ins, &mut hoisted, at, false, ri);
                let r = f.first_result(inst);
                f.replace_uses(r, rv);
            }
            Root::Latch { bundle, node } => latch_vals.push((bundle, vecs[node as usize])),
            Root::Return { term, node, kind } => {
                let v = vecs[node as usize];
                let at = g.pos[&term];
                let mut new_args: SmallVec<[Value; 4]> = SmallVec::new();
                match kind {
                    RetKind::Direct => {
                        let old_args: SmallVec<[Value; 4]> = match *f.inst(term) {
                            InstData::Return { args } => SmallVec::from_slice(f.list(args)),
                            _ => unreachable!(),
                        };
                        for (k, &r) in old_args.iter().enumerate() {
                            let ty = f.value_type(r);
                            let shape = VecShape::from_lane(ty).unwrap();
                            let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane: k as u8, arg: v }, ty);
                            put(&mut ins, &mut hoisted, at, false, ei);
                            new_args.push(ev);
                        }
                    }
                    RetKind::Packed64 { tys } => {
                        for (k, ty) in tys.into_iter().enumerate() {
                            let shape = VecShape::from_lane(ty).unwrap();
                            let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane: k as u8, arg: v }, ty);
                            put(&mut ins, &mut hoisted, at, false, ei);
                            new_args.push(ev);
                        }
                    }
                    RetKind::Packed128 => {
                        let (bi, bv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I128, arg: v }, Type::I128);
                        put(&mut ins, &mut hoisted, at, false, bi);
                        new_args.push(bv);
                    }
                }
                let l = f.make_list(&new_args);
                if let InstData::Return { args } = f.inst_mut(term) {
                    *args = l;
                }
            }
            Root::InsertChain { inst, node } => {
                let r = f.first_result(inst);
                f.replace_uses(r, vecs[node as usize]);
            }
        }
    }
    // Extracts.
    let mut head_ins: Vec<Inst> = Vec::new();
    let mut exit_ins: Vec<Inst> = Vec::new();
    for (v, place, users) in &plan.extracts {
        let (id, lane) = g.lane_of[v];
        let ty = f.value_type(*v);
        let shape = VecShape::from_lane(ty).unwrap();
        let (ei, ev) = make1(f, InstData::ExtractLane { shape, lane, arg: vecs[id as usize] }, ty);
        match place {
            ExtractAt::Node => put(&mut ins, &mut hoisted, nodes[id as usize].at, false, ei),
            ExtractAt::Header => head_ins.push(ei),
            ExtractAt::Exit => exit_ins.push(ei),
        }
        for &u in users {
            let v = *v;
            f.map_args(u, |x| if x == v { ev } else { x });
        }
    }
    // Rebuild the block.
    ins.sort_by_key(|&(at, s, _)| (at, s));
    let old = std::mem::take(&mut f.blocks[blk.index()].insts);
    let mut out = Vec::with_capacity(old.len() + ins.len());
    let mut k = 0;
    for (p, &i) in old.iter().enumerate() {
        while k < ins.len() && ins[k].0 as usize <= p {
            out.push(ins[k].2);
            k += 1;
        }
        if !dead.contains(&i) {
            out.push(i);
        }
    }
    // Insertions at the very end must precede the terminator; there are none
    // past the last instruction (`at` <= terminator position).
    while k < ins.len() {
        let t = out.pop().unwrap();
        out.push(ins[k].2);
        out.push(t);
        k += 1;
    }
    f.blocks[blk.index()].insts = out;
    let any_h = g.roots.iter().any(|r| matches!(r, Root::Horizontal { .. } | Root::InsertChain { .. }));
    if let Some(lp) = lp {
        if !head_ins.is_empty() {
            let b = &mut f.blocks[lp.h.index()].insts;
            b.splice(0..0, head_ins);
        }
        if !exit_ins.is_empty() {
            let b = &mut f.blocks[lp.exit.index()].insts;
            b.splice(0..0, exit_ins);
        }
        if !hoisted.is_empty() {
            let ph = lp.preheader.unwrap();
            let b = &mut f.blocks[ph.index()].insts;
            let t = b.pop().unwrap();
            b.extend(hoisted);
            b.push(t);
        }
        // Back edge: append the packed values.
        let t = f.terminator(blk).unwrap();
        latch_vals.sort_by_key(|x| x.0);
        let vals: SmallVec<[Value; 8]> = latch_vals.iter().map(|x| x.1).collect();
        let idx = (0..num_edges(f, t)).find(|&e| edge(f, t, e).block == lp.h).unwrap();
        append_edge_args(f, t, idx, &vals);
    } else {
        debug_assert!(hoisted.is_empty());
    }
    if any_h {
        // `replace_uses` left aliases behind.
        resolve_aliases(f);
    }
}

// ------------------------------------------------------------- store & horizontal seeds

/// Packs runs of consecutive stores, packed-struct returns, and straight-line
/// horizontal reductions, block by block.
#[inline]
fn slp_val_op(f: &Function, value: Value) -> Option<(u8, u8)> {
    match f.value_inst_data(f.resolve(value)) {
        Some(InstData::Binary { op, .. }) => Some((0, *op as u8)),
        Some(InstData::Unary { op, .. }) if !matches!(op, UnaryOp::Bitcast | UnaryOp::NonNull) => Some((1, *op as u8)),
        Some(InstData::Select { .. }) => Some((2, 0)),
        _ => None,
    }
}

#[inline]
fn is_slp_store_val(f: &Function, value: Value) -> bool {
    let v = f.resolve(value);
    if slp_val_op(f, v).is_some() {
        return true;
    }
    // Also allow `bitcast.f64(bor/bxor/iadd ...)` for packed 64-bit stores.
    matches!(
        f.value_inst_data(v),
        Some(InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F64, arg })
            if matches!(f.value_inst_data(f.resolve(*arg)), Some(InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, .. }))
    )
}

#[inline]
fn is_narrow_slp_op(d: &InstData) -> bool {
    matches!(
        *d,
        InstData::Binary {
            op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Imul
                | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor
                | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax,
            ..
        } | InstData::Unary { op: UnaryOp::Ineg | UnaryOp::Bnot, .. }
    )
}

#[inline]
fn is_narrow_slp_store_val(f: &Function, value: Value) -> bool {
    f.value_inst_data(f.resolve(value)).is_some_and(is_narrow_slp_op)
}

/// Cheap syntactic prefilter for the AArch64 narrow store packer: a block
/// has a complete contiguous 16-byte (`16 x i8` or `8 x i16`) run of stores
/// whose values are the same simple lane op. Keeps the graph/alias work off
/// unrelated functions with byte/short stores.
fn has_narrow_store_group(f: &Function, b: Block) -> bool {
    let mut groups: FxHashMap<(Base, Type), Vec<(i64, Value)>> = FxHashMap::default();
    for &i in f.block_insts(b) {
        let InstData::Store { flags, value, addr, offset } = *f.inst(i) else { continue };
        if flags.contains(MemFlags::VOLATILE) {
            continue;
        }
        let ty = f.value_type(value);
        if !matches!(ty, Type::I8 | Type::I16) || !is_narrow_slp_store_val(f, value) {
            continue;
        }
        let (base, off) = decompose(f, addr, i64::from(offset));
        if base == Base::Unknown {
            continue;
        }
        groups.entry((base, ty)).or_default().push((off, f.resolve(value)));
    }
    for ((_, ty), mut v) in groups {
        let esz = i64::from(ty.bytes());
        let l = (16 / esz) as usize;
        if v.len() < l {
            continue;
        }
        v.sort_by_key(|&(o, _)| o);
        v.dedup_by_key(|x| x.0);
        for group in v.windows(l) {
            if group.windows(2).all(|w| w[0].0.checked_add(esz) == Some(w[1].0)) {
                let lanes: Lanes = group.iter().map(|x| x.1).collect();
                if lanes_same_slp_op(f, &lanes) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn lanes_same_slp_op(f: &Function, lanes: &[Value]) -> bool {
    let Some(&v0) = lanes.first() else { return false };
    let ty0 = f.value_type(v0);
    let Some(o0) = slp_val_op(f, v0) else { return false };
    lanes[1..].iter().all(|&v| f.value_type(v) == ty0 && slp_val_op(f, v) == Some(o0))
}

/// Unpacks a little-endian 64-bit integer (or `bitcast.f64` of one) formed by
/// combining two 32-bit halves `lo | (hi << 32)` (via `bor`, `bxor`, or `iadd`,
/// in either operand order). Returns the two `i32` lane values and all local
/// packing instructions.
fn unpack_i64_pair(f: &Function, pos: &FxHashMap<Inst, u32>, val: Value) -> Option<([Value; 2], SmallVec<[Inst; 8]>)> {
    let mut aux: SmallVec<[Inst; 8]> = SmallVec::new();
    let mut v64 = f.resolve(val);
    let ty = f.value_type(v64);
    if ty == Type::F64 {
        let bci = f.value_inst(v64).filter(|i| pos.contains_key(i))?;
        let InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F64, arg } = *f.inst(bci) else { return None };
        if f.value_type(arg) != Type::I64 {
            return None;
        }
        aux.push(bci);
        v64 = f.resolve(arg);
    } else if ty != Type::I64 {
        return None;
    }
    let bi = f.value_inst(v64).filter(|i| pos.contains_key(i))?;
    let InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } = *f.inst(bi) else {
        return None;
    };
    aux.push(bi);

    let match_lo32 = |v: Value| -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let vr = f.resolve(v);
        let i = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg } if f.value_type(arg) == Type::I32 => {
                Some((f.resolve(arg), SmallVec::from_slice(&[i])))
            }
            InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
                let inner = if iconst_of(f, y) == Some((Type::I64, 0xffff_ffff)) {
                    f.resolve(x)
                } else if iconst_of(f, x) == Some((Type::I64, 0xffff_ffff)) {
                    f.resolve(y)
                } else {
                    return None;
                };
                let ei = f.value_inst(inner).filter(|ei| pos.contains_key(ei))?;
                match *f.inst(ei) {
                    InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I64, arg } if f.value_type(arg) == Type::I32 => {
                        Some((f.resolve(arg), SmallVec::from_slice(&[i, ei])))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };
    let match_hi32 = |v: Value| -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let vr = f.resolve(v);
        let shi = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } = *f.inst(shi) else { return None };
        if iconst_of(f, k) != Some((Type::I64, 32)) {
            return None;
        }
        let ei = f.value_inst(f.resolve(x)).filter(|i| pos.contains_key(i))?;
        match *f.inst(ei) {
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I64, arg } if f.value_type(arg) == Type::I32 => {
                Some((f.resolve(arg), SmallVec::from_slice(&[shi, ei])))
            }
            _ => None,
        }
    };

    for (lo_cand, hi_cand) in [(a, b), (b, a)] {
        if let Some((lo, lo_aux)) = match_lo32(lo_cand)
            && let Some((hi, hi_aux)) = match_hi32(hi_cand)
        {
            aux.extend(lo_aux);
            aux.extend(hi_aux);
            return Some(([lo, hi], aux));
        }
    }
    None
}

/// If every `i32` lane in `lanes` is a local `bitcast.i32` of an `f32`, or
/// every `i64` lane is a local `bitcast.i64` of an `f64`, unwraps all of them
/// to the float type and appends the `bitcast` insts to `aux`.
fn unwrap_bitcast_float_lanes(f: &Function, pos: &FxHashMap<Inst, u32>, lanes: &mut Lanes, aux: &mut SmallVec<[Inst; 16]>) {
    let Some(&first) = lanes.first() else { return };
    let (int_ty, float_ty) = match f.value_type(first) {
        Type::I32 => (Type::I32, Type::F32),
        Type::I64 => (Type::I64, Type::F64),
        _ => return,
    };
    let mut unwrapped: SmallVec<[(Value, Inst); 4]> = SmallVec::new();
    for &v in lanes.iter() {
        let Some(i) = f.value_inst(v).filter(|i| pos.contains_key(i)) else { return };
        let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *f.inst(i) else { return };
        if ty != int_ty || f.value_type(arg) != float_ty {
            return;
        }
        unwrapped.push((f.resolve(arg), i));
    }
    for (k, (fv, bci)) in unwrapped.into_iter().enumerate() {
        lanes[k] = fv;
        aux.push(bci);
    }
}

/// Unpacks a little-endian `i128` formed by combining two 64-bit halves
/// `lo64 | (hi64 << 64)` into either 4x32-bit lanes (when both halves pack
/// 32-bit pairs) or 2x64-bit lanes (unwrapping `bitcast.i64(f64)` if both match).
fn unpack_i128_seed(f: &Function, pos: &FxHashMap<Inst, u32>, val: Value) -> Option<(Lanes, SmallVec<[Inst; 16]>)> {
    let v128 = f.resolve(val);
    if f.value_type(v128) != Type::I128 {
        return None;
    }
    let bi = f.value_inst(v128).filter(|i| pos.contains_key(i))?;
    let InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } = *f.inst(bi) else {
        return None;
    };
    let match_lo64 = |v: Value| -> Option<(Value, Inst)> {
        let vr = f.resolve(v);
        let i = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg } if f.value_type(arg) == Type::I64 => {
                Some((f.resolve(arg), i))
            }
            _ => None,
        }
    };
    let match_hi64 = |v: Value| -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let vr = f.resolve(v);
        let shi = f.value_inst(vr).filter(|i| pos.contains_key(i))?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } = *f.inst(shi) else { return None };
        if iconst_of(f, k) != Some((Type::I128, 64)) {
            return None;
        }
        let ei = f.value_inst(f.resolve(x)).filter(|i| pos.contains_key(i))?;
        match *f.inst(ei) {
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I128, arg } if f.value_type(arg) == Type::I64 => {
                Some((f.resolve(arg), SmallVec::from_slice(&[shi, ei])))
            }
            _ => None,
        }
    };
    for (lo_cand, hi_cand) in [(a, b), (b, a)] {
        if let Some((lo64, lo_aux)) = match_lo64(lo_cand)
            && let Some((hi64, hi_aux)) = match_hi64(hi_cand)
        {
            let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
            aux.push(bi);
            aux.push(lo_aux);
            aux.extend(hi_aux);
            if let Some(([l0, l1], a0)) = unpack_i64_pair(f, pos, lo64)
                && let Some(([l2, l3], a1)) = unpack_i64_pair(f, pos, hi64)
            {
                let mut lanes = SmallVec::from_slice(&[l0, l1, l2, l3]);
                aux.extend(a0);
                aux.extend(a1);
                unwrap_bitcast_float_lanes(f, pos, &mut lanes, &mut aux);
                return Some((lanes, aux));
            }
            if let (Some(i0), Some(i1)) = (
                f.value_inst(lo64).filter(|i| pos.contains_key(i)),
                f.value_inst(hi64).filter(|i| pos.contains_key(i)),
            ) && let (
                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f0 },
                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I64, arg: f1 },
            ) = (*f.inst(i0), *f.inst(i1))
                && f.value_type(f0) == Type::F64
                && f.value_type(f1) == Type::F64
            {
                aux.push(i0);
                aux.push(i1);
                return Some((SmallVec::from_slice(&[f.resolve(f0), f.resolve(f1)]), aux));
            }
            return Some((SmallVec::from_slice(&[lo64, hi64]), aux));
        }
    }
    None
}

/// Unpacks a `Type::V128` value built in the current block by a full chain of
/// `InsertLane` (optionally rooted at `Splat`) covering all lanes of one
/// 32- or 64-bit vector shape. Returns the lane values in order `0..L` and the
/// earlier chain instructions (`aux`, excluding `root_inst` itself).
fn unpack_v128_seed(
    f: &Function,
    pos: &FxHashMap<Inst, u32>,
    root_inst: Inst,
) -> Option<(Lanes, SmallVec<[Inst; 16]>)> {
    let InstData::InsertLane { shape, lane, args: [base, elem] } = *f.inst(root_inst) else {
        return None;
    };
    if !matches!(shape, VecShape::F32x4 | VecShape::I32x4 | VecShape::F64x2 | VecShape::I64x2) {
        return None;
    }
    let n = shape.lanes() as usize;
    if lane as usize >= n {
        return None;
    }
    let mut lanes: [Option<Value>; 4] = [None; 4];
    lanes[lane as usize] = Some(f.resolve(elem));
    let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
    let mut cur = f.resolve(base);
    let mut steps = 0usize;
    while let Some(i) = f.value_inst(cur).filter(|i| pos.contains_key(i)) {
        steps += 1;
        if steps > 8 {
            return None;
        }
        match *f.inst(i) {
            InstData::InsertLane { shape: sh, lane, args: [b, e] } if sh == shape => {
                let l = lane as usize;
                if l >= n {
                    return None;
                }
                if lanes[l].is_none() {
                    lanes[l] = Some(f.resolve(e));
                }
                aux.push(i);
                cur = f.resolve(b);
                if (0..n).all(|k| lanes[k].is_some()) {
                    let out: Lanes = (0..n).map(|k| lanes[k].unwrap()).collect();
                    return Some((out, aux));
                }
            }
            InstData::Splat { shape: sh, arg } if sh == shape => {
                let a = f.resolve(arg);
                for slot in lanes.iter_mut().take(n) {
                    if slot.is_none() {
                        *slot = Some(a);
                    }
                }
                aux.push(i);
                let out: Lanes = (0..n).map(|k| lanes[k].unwrap()).collect();
                return Some((out, aux));
            }
            _ => return None,
        }
    }
    None
}

struct StoreSeed {
    stores: SmallVec<[Inst; 4]>,
    lanes: Lanes,
    aux: SmallVec<[Inst; 16]>,
    /// True when these stores cover a 16-byte range read by a later `load.v128`
    /// in the same block (combining them avoids a store-to-load forwarding miss).
    stlf_match: bool,
}

#[inline]
fn is_hreduce_op(f: &Function, op: BinaryOp, ty: Type, x86_64: bool, minpos: bool) -> bool {
    let ok = match ty {
        Type::I16 => minpos && op == BinaryOp::Umin,
        Type::F32 | Type::F64 => matches!(op, BinaryOp::Fadd | BinaryOp::Fmin | BinaryOp::Fmax),
        Type::I32 => matches!(op, BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax),
        Type::I64 => {
            op == BinaryOp::Iadd
                || (!x86_64 && matches!(op, BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax))
        }
        _ => false,
    };
    ok && (!f.ptr_32 || VecShape::from_lane(ty).is_some_and(|shape| wasm_simd_ok(&InstData::VReduce { op, shape, arg: Value::INVALID })))
}

/// Matches a 2-lane, 4-lane, or eight-word straight-line
/// horizontal reduction rooted at `root` in the current block.
/// Floating-point `f32` reductions only match strict left-linear order
/// `(((l0 op l1) op l2) op l3)` so `vreduce` is bit-exact without reassociation.
fn match_hreduce(
    f: &Function,
    pos: &FxHashMap<Inst, u32>,
    uses: &[u32],
    root: Inst,
    x86_64: bool,
    minpos: bool,
) -> Option<(BinaryOp, Lanes, SmallVec<[Inst; 3]>)> {
    let InstData::Binary { op, args: [x, y] } = *f.inst(root) else { return None };
    let ty = f.value_type(x);
    if !is_hreduce_op(f, op, ty, x86_64, minpos) {
        return None;
    }
    let (x, y) = (f.resolve(x), f.resolve(y));
    let local_op = |v: Value| -> Option<(Inst, Value, Value)> {
        let i = f.value_inst(v)?;
        if !pos.contains_key(&i) || uses[v.index()] != 1 {
            return None;
        }
        match *f.inst(i) {
            InstData::Binary { op: o, args: [a, b] } if o == op => Some((i, f.resolve(a), f.resolve(b))),
            _ => None,
        }
    };
    let good_leaves = |lanes: &[Value]| -> bool {
        let t0 = top_op(f, lanes[0]);
        t0.is_some()
            && lanes.iter().enumerate().all(|(k, &v)| {
                f.value_inst(v).is_some_and(|i| pos.contains_key(&i))
                    && top_op(f, v) == t0
                    && !lanes[..k].contains(&v)
            })
    };
    match ty {
        Type::I16 => {
            // PHMINPOSUW admits a bounded eight-leaf unsigned minimum.
            // The SLP graph still proves the loads form a legal full tile.
            let mut lanes = Lanes::new();
            let mut chain = SmallVec::<[Inst; 3]>::from_slice(&[root]);
            let mut todo = SmallVec::<[Value; 8]>::from_slice(&[y, x]);
            while let Some(v) = todo.pop() {
                if let Some((i, a, b)) = local_op(v) {
                    if chain.len() == 7 {
                        return None;
                    }
                    chain.push(i);
                    todo.extend([b, a]);
                } else {
                    if lanes.len() == 8 || !matches!(f.value_inst_data(v), Some(InstData::Load { ty: Type::I16, .. })) {
                        return None;
                    }
                    lanes.push(v);
                }
            }
            (lanes.len() == 8 && good_leaves(&lanes)).then_some((op, lanes, chain))
        }
        Type::F64 | Type::I64 => {
            let lanes = [x, y];
            good_leaves(&lanes).then(|| (op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root])))
        }
        Type::F32 | Type::I32 => {
            // 1. Strict left-linear chain `(((l0 op l1) op l2) op l3)`: valid for both f32 and i32.
            if let Some((i2, x2, l2)) = local_op(x)
                && let Some((i1, l0, l1)) = local_op(x2)
            {
                let lanes = [l0, l1, l2, y];
                if good_leaves(&lanes) {
                    return Some((op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root, i2, i1])));
                }
            }
            if ty == Type::I32 {
                // 2. Balanced tree `(l0 op l1) op (l2 op l3)` (associative integer ops only).
                if let Some((i1, l0, l1)) = local_op(x)
                    && let Some((i2, l2, l3)) = local_op(y)
                {
                    let lanes = [l0, l1, l2, l3];
                    if good_leaves(&lanes) {
                        return Some((op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root, i1, i2])));
                    }
                }
                // 3. Right-linear chain `l0 op (l1 op (l2 op l3))` (associative integer ops only).
                if let Some((i1, l1, y2)) = local_op(y)
                    && let Some((i2, l2, l3)) = local_op(y2)
                {
                    let lanes = [x, l1, l2, l3];
                    if good_leaves(&lanes) {
                        return Some((op, SmallVec::from_slice(&lanes), SmallVec::from_slice(&[root, i1, i2])));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn slp_stores(f: &mut Function, x86_64: bool, aarch64: bool, minpos: bool, mut touched: Option<&mut SmallVec<[Block; 4]>>) -> bool {
    let is_pack_bin = |v: Value| {
        let v = f.resolve(v);
        let v = match f.value_inst_data(v) {
            Some(InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F64, arg }) => f.resolve(*arg),
            _ => v,
        };
        matches!(f.value_inst_data(v), Some(InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, .. }))
    };
    type CandBlock = (Block, bool /* has_stores */, bool /* has_insert */, bool /* has_hreduce */, bool /* has_ret */);
    let mut cand_blocks: SmallVec<[CandBlock; 8]> = SmallVec::new();
    for &b in &f.layout {
        let mut nstores = 0usize;
        let mut nstores_any = 0usize;
        let mut narrow_i8 = 0usize;
        let mut narrow_i16 = 0usize;
        let mut has_v128_load = false;
        let mut has_store128 = false;
        let mut has_insert = false;
        let mut has_h = false;
        let (ret_direct_fp, ret_packed_cand) = f.terminator(b).map_or((false, false), |t| match *f.inst(t) {
            InstData::Return { args } => {
                let r = f.list(args);
                match r.len() {
                    1 => (false, f.value_type(r[0]) == Type::I128 && is_pack_bin(r[0])),
                    2 => {
                        let direct = f.value_type(r[0]) == Type::F64 && lanes_same_slp_op(f, r);
                        let packed = !direct
                            && matches!(f.value_type(r[0]), Type::I64 | Type::F64)
                            && matches!(f.value_type(r[1]), Type::I64 | Type::F64)
                            && is_pack_bin(r[0])
                            && is_pack_bin(r[1]);
                        (direct, packed)
                    }
                    4 => (f.value_type(r[0]) == Type::F32 && lanes_same_slp_op(f, r), false),
                    _ => (false, false),
                }
            }
            _ => (false, false),
        });
        let mut has_fp_pack_bitcast = false;
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) => {
                    let ty = f.value_type(value);
                    let bits = ty.bits();
                    if matches!(bits, 32 | 64) {
                        nstores_any += 1;
                        if is_slp_store_val(f, value) {
                            nstores += 1;
                        }
                    } else if bits == 128 && ty == Type::I128 && is_slp_store_val(f, value) {
                        has_store128 = true;
                    } else if aarch64 && matches!(ty, Type::I8 | Type::I16) && is_narrow_slp_store_val(f, value) {
                        if ty == Type::I8 {
                            narrow_i8 += 1;
                        } else if ty == Type::I16 {
                            narrow_i16 += 1;
                        }
                    }
                }
                InstData::Load { ty: Type::V128, .. } => {
                    has_v128_load = true;
                }
                InstData::InsertLane { shape: VecShape::F32x4 | VecShape::I32x4 | VecShape::F64x2 | VecShape::I64x2, .. } =>
                {
                    has_insert = true;
                }
                InstData::Binary { op, args: [x, _] } if !has_h && is_hreduce_op(f, op, f.value_type(x), x86_64, minpos) => {
                    has_h = true;
                }
                InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I32 | Type::I64, arg }
                    if ret_packed_cand && !has_fp_pack_bitcast && f.value_type(arg).is_float() =>
                {
                    has_fp_pack_bitcast = true;
                }
                _ => {}
            }
            if (nstores >= 2 || has_store128 || (has_v128_load && nstores_any >= 2))
                && has_insert
                && has_h
                && (!ret_packed_cand || has_fp_pack_bitcast)
            {
                break;
            }
        }
        // Only pay for address decomposition when a block could hold a full
        // 16-byte narrow run.
        let has_narrow = aarch64
            && (narrow_i8 >= 16 || narrow_i16 >= 8)
            && has_narrow_store_group(f, b);
        let has_stores = nstores >= 2 || has_store128 || (has_v128_load && nstores_any >= 2) || has_narrow;
        let has_ret = ret_direct_fp || (ret_packed_cand && has_fp_pack_bitcast);
        if has_stores || has_insert || has_h || has_ret {
            cand_blocks.push((b, has_stores, has_insert, has_h, has_ret));
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }
    let mut alias: Option<AliasInfo> = None;
    let mut changed = false;
    let mut users: Option<FxHashMap<Value, SmallVec<[Inst; 2]>>> = None;
    let mut ucounts: Option<Vec<u32>> = None;
    let mut iblocks: Option<Vec<Block>> = None;
    for (b, has_stores, has_insert, has_h, has_ret) in cand_blocks {
        let mut run_stlf_only = false;
        loop {
            let fr: &Function = f;
            let mut g = Graph::new(fr, b, None, x86_64, aarch64);
            let mut seeds: Vec<StoreSeed> = Vec::new();
            let mut deferred_stlf = false;
            if has_stores {
                // Collect 16-byte `load.v128` locations in this block so narrower
                // stores covering the exact same 16 bytes immediately feeding the
                // load (with no intervening clobber) can pack into one `store v128`
                // and avoid a store-to-load forwarding miss.
                let mut v128_loads: FxHashMap<(Base, i64), SmallVec<[u32; 2]>> = FxHashMap::default();
                for &i in fr.block_insts(b) {
                    if let InstData::Load { ty: Type::V128, addr, offset, .. } = *fr.inst(i) {
                        let (base, off) = decompose(fr, addr, offset as i64);
                        if base != Base::Unknown {
                            v128_loads.entry((base, off)).or_default().push(g.pos[&i]);
                        }
                    }
                }
                let binsts = fr.block_insts(b);
                let feeds_v128_load = |base: Base, base_off: i64, st: &[Inst]| -> bool {
                    let Some(lps) = v128_loads.get(&(base, base_off)) else { return false };
                    let hi = st.iter().map(|s| g.pos[s]).max().unwrap();
                    let Some(&lp) = lps.iter().find(|&&lp| lp > hi) else { return false };
                    for &mid in &binsts[(hi as usize + 1)..(lp as usize)] {
                        match *fr.inst(mid) {
                            InstData::Store { value, addr, offset, .. } => {
                                let (mb, mo) = decompose(fr, addr, offset as i64);
                                let mlen = i64::from(fr.value_type(value).bytes());
                                let disjoint = match (base, mb) {
                                    (Base::Slot(a), Base::Slot(c)) if a != c => true,
                                    (a, c) if a == c && a != Base::Unknown => mo + mlen <= base_off || base_off + 16 <= mo,
                                    _ => false,
                                };
                                if !disjoint {
                                    return false;
                                }
                            }
                            InstData::Call { .. }
                            | InstData::CallIndirect { .. }
                            | InstData::MemOp { .. }
                            | InstData::AtomicStore { .. }
                            | InstData::AtomicRmw { .. }
                            | InstData::AtomicCas { .. }
                            | InstData::Fence { .. } => return false,
                            _ => {}
                        }
                    }
                    true
                };
                // Group 32/64-bit stores by (base, int lane type) and collect `i128` stores.
                let mut gidx: FxHashMap<(Base, Type), usize> = FxHashMap::default();
                let mut groups = Vec::new();
                let mut stores128: Vec<Inst> = Vec::new();
                for &i in fr.block_insts(b) {
                    if let InstData::Store { flags, value, addr, offset } = *fr.inst(i) {
                        let ty = fr.value_type(value);
                        if flags.contains(MemFlags::VOLATILE) {
                            continue;
                        }
                        let (base, off) = decompose(fr, addr, offset as i64);
                        if base == Base::Unknown {
                            continue;
                        }
                        if ty == Type::I128 {
                            if !run_stlf_only && is_slp_store_val(fr, value) {
                                stores128.push(i);
                            }
                            continue;
                        }
                        let narrow_ty = matches!(ty, Type::I8 | Type::I16);
                        if narrow_ty {
                            if !aarch64 || run_stlf_only || !is_narrow_slp_store_val(fr, value) {
                                continue;
                            }
                        } else if !(ty.is_int() || ty.is_float()) || !matches!(ty.bits(), 32 | 64) {
                            continue;
                        }
                        let in_v128_load = !narrow_ty
                            && !v128_loads.is_empty()
                            && v128_loads.iter().any(|(&(lb, lo), lps)| {
                                lb == base && off >= lo && off < lo + 16 && lps.iter().any(|&lp| g.pos[&i] < lp)
                            });
                        if run_stlf_only {
                            if !in_v128_load {
                                continue;
                            }
                        } else if !narrow_ty && !in_v128_load && !is_slp_store_val(fr, value) {
                            continue;
                        }
                        let key = (base, VecShape::from_lane(ty).unwrap().as_int().lane_ty());
                        let k = *gidx.entry(key).or_insert_with(|| {
                            groups.push((key, Vec::new()));
                            groups.len() - 1
                        });
                        groups[k].1.push((off, i));
                    }
                }
                for (key, mut v) in groups {
                    if v.len() < 2 {
                        continue;
                    }
                    let esz = key.1.bytes() as i64;
                    let l = (16 / esz) as usize;
                    let narrow_ty = matches!(key.1, Type::I8 | Type::I16);
                    v.sort_by_key(|&(o, _)| o);
                    v.dedup_by_key(|x| x.0);
                    let mut k = 0;
                    while k + l <= v.len() {
                        if !(0..l).all(|j| Some(v[k + j].0) == v[k].0.checked_add(j as i64 * esz)) {
                            k += 1;
                            continue;
                        }
                        let st: SmallVec<[Inst; 4]> = v[k..k + l].iter().map(|x| x.1).collect();
                        let raw: Lanes = st
                            .iter()
                            .map(|&i| match *fr.inst(i) {
                                InstData::Store { value, .. } => fr.resolve(value),
                                _ => unreachable!(),
                            })
                            .collect();
                        let stlf_match = !narrow_ty && feeds_v128_load(key.0, v[k].0, &st);
                        if run_stlf_only && !stlf_match {
                            k += 1;
                            continue;
                        }
                        // Packing a serial scan still computes the scalar
                        // prefix to gather the operands into NEON. It adds
                        // lane inserts, and a scalar carry needs an extract.
                        // A matching wide reload still gets the forwarding retry.
                        if aarch64 && !run_stlf_only && g.is_i32_add_chain(&raw) {
                            deferred_stlf |= stlf_match;
                            k += l;
                            continue;
                        }
                        // Two consecutive 64-bit stores packing 32-bit pairs
                        // (e.g. SROA'd 4-field f32/i32 structs) become a 4-lane
                        // 32-bit seed when all four unpacked lanes share an op,
                        // or on the isolated STLF pass when feeding a load.v128.
                        if l == 2
                            && let Some(([l0, l1], a0)) = unpack_i64_pair(fr, &g.pos, raw[0])
                            && let Some(([l2, l3], a1)) = unpack_i64_pair(fr, &g.pos, raw[1])
                        {
                            let mut lanes = SmallVec::from_slice(&[l0, l1, l2, l3]);
                            let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
                            aux.extend(a0);
                            aux.extend(a1);
                            unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                            if lanes_same_slp_op(fr, &lanes) {
                                if !run_stlf_only && stlf_match {
                                    deferred_stlf = true;
                                }
                                seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: run_stlf_only });
                                k += l;
                                continue;
                            }
                            if stlf_match {
                                if run_stlf_only {
                                    seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: true });
                                    k += l;
                                    continue;
                                }
                                deferred_stlf = true;
                            }
                        }
                        // Standard 16-byte computed-value store seed
                        // (without STLF bonus on pass 1 so normal vertical store
                        // trees still beat horizontal reductions and never receive
                        // cross-subsidy), or a 16-byte group feeding a `load.v128`
                        // on the isolated STLF pass.
                        let mut lanes = raw;
                        let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
                        unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                        if lanes_same_slp_op(fr, &lanes) {
                            if !run_stlf_only && stlf_match {
                                deferred_stlf = true;
                            }
                            seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: run_stlf_only });
                            k += l;
                        } else if stlf_match && lanes.iter().all(|&x| fr.value_type(x) == fr.value_type(lanes[0])) {
                            if run_stlf_only {
                                seeds.push(StoreSeed { stores: st, lanes, aux, stlf_match: true });
                                k += l;
                            } else {
                                deferred_stlf = true;
                                k += 1;
                            }
                        } else {
                            k += 1;
                        }
                    }
                }
                for si in stores128 {
                    let InstData::Store { value, .. } = *fr.inst(si) else { unreachable!() };
                    if let Some((lanes, aux)) = unpack_i128_seed(fr, &g.pos, value)
                        && lanes_same_slp_op(fr, &lanes)
                    {
                        seeds.push(StoreSeed { stores: SmallVec::from_slice(&[si]), lanes, aux, stlf_match: false });
                    }
                }
                if !seeds.is_empty() {
                    let handed = handed_to_calls(fr, b);
                    if !handed.is_empty() {
                        let pos: FxHashMap<Inst, usize> = fr.block_insts(b).iter().enumerate().map(|(k, &i)| (i, k)).collect();
                        seeds.retain(|s| !passed_to_call(fr, &handed, &pos, &s.stores));
                    }
                }
            }
            let try_insert = has_insert && !run_stlf_only;
            let try_h = has_h && !run_stlf_only;
            let try_ret = has_ret && !run_stlf_only;
            if seeds.is_empty() && !try_insert && !try_h && !try_ret {
                if deferred_stlf {
                    run_stlf_only = true;
                    continue;
                }
                break;
            }
            for s in seeds {
                let seed_len = s.lanes.len();
                let cp = g.checkpoint();
                let built = if s.stlf_match { g.try_root_any(s.lanes) } else { g.try_root(s.lanes) };
                match built {
                    Some(node) if s.stlf_match || g.is_packed_root(node, seed_len) => {
                        for ai in s.aux {
                            g.add_aux(ai);
                        }
                        g.roots.push(Root::Store { stores: s.stores, node, at: 0, stlf_match: s.stlf_match });
                    }
                    _ => g.rollback(cp),
                }
            }
            if try_insert {
                let mut seen_aux: FxHashSet<Inst> = FxHashSet::default();
                for &i in fr.block_insts(b).iter().rev() {
                    if seen_aux.contains(&i) || g.owner.contains_key(&i) {
                        continue;
                    }
                    let Some((mut lanes, mut aux)) = unpack_v128_seed(fr, &g.pos, i) else { continue };
                    unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                    if !lanes_same_slp_op(fr, &lanes) {
                        continue;
                    }
                    let seed_len = lanes.len();
                    let cp = g.checkpoint();
                    match g.try_root(lanes) {
                        Some(node) if g.is_packed_root(node, seed_len) && !g.owner.contains_key(&i) => {
                            for &ai in &aux {
                                seen_aux.insert(ai);
                                g.add_aux(ai);
                            }
                            g.roots.push(Root::InsertChain { inst: i, node });
                        }
                        _ => g.rollback(cp),
                    }
                }
            }
            if try_h {
            let uc = ucounts.get_or_insert_with(|| fr.use_counts());
            let mut tried = 0usize;
            for &i in fr.block_insts(b).iter().rev() {
                if tried >= MAX_HSEEDS {
                    break;
                }
                if g.owner.contains_key(&i) || g.mask_owner.contains(&i) || g.hroots.contains(&i) {
                    continue;
                }
                let Some((op, lanes, chain)) = match_hreduce(fr, &g.pos, uc, i, x86_64, minpos) else { continue };
                if chain.iter().any(|c| g.owner.contains_key(c) || g.hroots.contains(c)) {
                    continue;
                }
                let seed_len = lanes.len();
                let Some(shape) = VecShape::from_lane(fr.value_type(lanes[0])) else { continue };
                tried += 1;
                let cp = g.checkpoint();
                // Only this bounded root was proven to have eight i16 load
                // leaves. Do not enable x86 narrow computed stores/gathers.
                let prior_narrow = g.narrow;
                g.narrow |= shape == VecShape::I16x8;
                let node = g.try_root(lanes);
                g.narrow = prior_narrow;
                match node {
                    Some(node)
                        if g.is_packed_root(node, seed_len)
                            && chain.iter().all(|c| !g.owner.contains_key(c)) =>
                    {
                        g.hroots.extend(chain.iter().copied());
                        g.roots.push(Root::Horizontal { inst: i, chain, op, shape, node });
                    }
                    _ => g.rollback(cp),
                }
            }
        }
            if try_ret
                && let Some(term) = fr.terminator(b)
                && let InstData::Return { args } = *fr.inst(term)
            {
                let rargs: SmallVec<[Value; 4]> = fr.list(args).iter().map(|&v| fr.resolve(v)).collect();
                let mut ret_seed: Option<(Lanes, RetKind, SmallVec<[Inst; 16]>)> = None;
                if rargs.len() == 2
                    && let Some(([l0, l1], a0)) = unpack_i64_pair(fr, &g.pos, rargs[0])
                    && let Some(([l2, l3], a1)) = unpack_i64_pair(fr, &g.pos, rargs[1])
                {
                    let mut lanes = SmallVec::from_slice(&[l0, l1, l2, l3]);
                    let mut aux: SmallVec<[Inst; 16]> = SmallVec::new();
                    aux.extend(a0);
                    aux.extend(a1);
                    unwrap_bitcast_float_lanes(fr, &g.pos, &mut lanes, &mut aux);
                if lanes_same_slp_op(fr, &lanes) {
                    let tys = [fr.value_type(rargs[0]), fr.value_type(rargs[1])];
                    ret_seed = Some((lanes, RetKind::Packed64 { tys }, aux));
                }
            } else if rargs.len() == 1
                && fr.value_type(rargs[0]) == Type::I128
                && let Some((lanes, aux)) = unpack_i128_seed(fr, &g.pos, rargs[0])
                && lanes_same_slp_op(fr, &lanes)
            {
                ret_seed = Some((lanes, RetKind::Packed128, aux));
            }
            if ret_seed.is_none()
                && ((rargs.len() == 2 && matches!(fr.value_type(rargs[0]), Type::I64 | Type::F64))
                    || (rargs.len() == 4 && matches!(fr.value_type(rargs[0]), Type::I32 | Type::F32)))
                && lanes_same_slp_op(fr, &rargs)
            {
                ret_seed = Some((rargs, RetKind::Direct, SmallVec::new()));
            }
            if let Some((lanes, kind, aux)) = ret_seed
                // Pure integer GPR-to-GPR returns pay cross-domain transfer
                // latency both entering and leaving SIMD; only seed return
                // roots whose lanes are floating-point (already in FP/SIMD).
                && fr.value_type(lanes[0]).is_float()
            {
                let cp = g.checkpoint();
                match g.try_root(lanes) {
                    Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) => {
                        for ai in aux {
                            g.add_aux(ai);
                        }
                        g.roots.push(Root::Return { term, node, kind });
                    }
                    _ => g.rollback(cp),
                }
            }
        }
            if !g.roots.is_empty() && rough_profit(&g) {
                // Use lists and instruction blocks are computed once per function:
                // emission elsewhere only adds users (affecting the cost estimate,
                // never correctness: packed scalars are left in place for DCE).
                let us = users.get_or_insert_with(|| users_of(fr, None));
                let ib_map = iblocks.get_or_insert_with(|| inst_blocks(fr));
                let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
                if let Some((ext, aux_dead)) = external_uses(&g, us, &ib) {
                    let alias_info = alias.get_or_insert_with(|| AliasInfo::compute(fr));
                    if schedule(&mut g, alias_info, &ext)
                        && let Some(plan) = plan_extracts(&g, ext, aux_dead)
                    {
                        let has_hroot = g.roots.iter().any(|r| matches!(r, Root::Horizontal { .. } | Root::InsertChain { .. }));
                        let parts = g.into_parts();
                        emit(f, b, None, parts, &plan, &[]);
                        if has_hroot || deferred_stlf {
                            // Recompute use/block/alias maps when a second pass
                            // runs on this block or when horizontal roots updated
                            // value aliases.
                            users = None;
                            ucounts = None;
                            iblocks = None;
                            alias = None;
                        }
                        if let Some(t) = touched.as_deref_mut()
                            && !t.contains(&b)
                        {
                            t.push(b);
                        }
                        changed = true;
                    }
                }
            }
            if deferred_stlf {
                run_stlf_only = true;
                continue;
            }
            break;
        }
    }
    changed
}

/// Whether the object the stores `seed` write to is handed to a call after
/// them in their block. Callees read a struct they are given field by
/// field, and x86-64 cores forward a scalar store to a scalar load of the
/// same address almost for free (Zen 4: a dependency chain through an
/// 8-byte store and load takes 0.2 ns a trip), while a word loaded from a
/// 16-byte store waits for the vector to be forwarded (0.9 ns a trip more
/// than the same chain in registers, from either half). A `SipHash` state
/// built for `Hasher::write` (`v0 = k0 ^ c0`, `v2 = k0 ^ c2`, ...: one
/// splat and one `xor` per pair of words) paid that wait on the four words
/// the callee starts with, for every hashed key.
fn passed_to_call(f: &Function, handed: &FxHashMap<Base, usize>, pos: &FxHashMap<Inst, usize>, seed: &[Inst]) -> bool {
    let InstData::Store { addr, offset, .. } = *f.inst(seed[0]) else { unreachable!() };
    let base = decompose(f, addr, i64::from(offset)).0;
    let Some(&call) = handed.get(&base) else { return false };
    seed.iter().all(|&i| pos[&i] < call)
}

/// For each object handed to a call in `b`, the position of the last such call.
fn handed_to_calls(f: &Function, b: Block) -> FxHashMap<Base, usize> {
    let mut out = FxHashMap::default();
    for (k, &i) in f.block_insts(b).iter().enumerate() {
        if f.inst(i).is_call() {
            for a in f.inst_args(i) {
                if f.value_type(a).is_int() {
                    out.insert(decompose(f, a, 0).0, k);
                }
            }
        }
    }
    out
}

// -------------------------------------------------- division / root seeds

/// Seeds of [`slp_pairs`]: f64 divisions (`sqrt` when `roots`).
fn pair_seed(f: &Function, i: Inst, roots: bool) -> bool {
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Fdiv, args: [x, _] } => !roots && f.value_type(x) == Type::F64,
        InstData::Unary { op: UnaryOp::Sqrt, arg, .. } => roots && f.value_type(arg) == Type::F64,
        _ => false,
    }
}

/// Packs pairs of independent f64 divisions (or square roots) of one block
/// with the isomorphic code that feeds them: a divider serves both lanes
/// of a `fdiv.2d` / `fsqrt.2d` in the time of one scalar operation (10%
/// more throughput on Apple cores, where an unrolled n-body step is bound
/// by the divider). The results are extracted for their scalar users.
///
/// The computation of the second lane is first moved up to the first
/// lane's (it is pure and does not depend on it), so that the vector code
/// precedes every user of the first result.
pub fn slp_pairs(f: &mut Function) -> bool {
    slp_pairs_inner(f, false)
}

fn slp_pairs_inner(f: &mut Function, x86_64: bool) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        // One scan per block: most have neither.
        let (mut divs, mut roots) = (0u32, 0u32);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Fdiv, .. } => divs += 1,
                InstData::Unary { op: UnaryOp::Sqrt, .. } => roots += 1,
                _ => {}
            }
        }
        if (divs < 2 && roots < 2) || f.block_insts(b).len() > 4096 {
            continue;
        }
        if divs >= 2 {
            changed |= pack_block(f, b, false, x86_64);
        }
        if roots >= 2 {
            changed |= pack_block(f, b, true, x86_64);
        }
    }
    changed
}

/// [`slp_pairs_block`] that keeps the block as it was when nothing packs:
/// pairing hoists the second lane's computation before the cost model
/// decides, and a pass that reports no change must leave the function as it
/// was (`run_pass_indices` skips it later assuming exactly that).
fn pack_block(f: &mut Function, b: Block, roots: bool, x86_64: bool) -> bool {
    let before: Vec<Inst> = f.block_insts(b).to_vec();
    if slp_pairs_block(f, b, roots, x86_64) {
        return true;
    }
    f.blocks[b.index()].insts = before;
    false
}

/// Moves the part of `c`'s computation that follows `a` in the block to
/// right after `a`. False (nothing moved) if `c` depends on `a` or on an
/// instruction that cannot be moved: only pure instructions move, and
/// loads that no effect (store, call, trap) separates from `a`.
fn hoist_slice(f: &mut Function, b: Block, a: Inst, c: Inst) -> bool {
    let insts = f.block_insts(b);
    let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let pa = pos[&a];
    let plain_load = |i: Inst| matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE));
    let barrier = (pa + 1..insts.len()).find(|&p| !f.inst(insts[p]).is_pure() && !plain_load(insts[p])).unwrap_or(insts.len());
    let mut seen: FxHashSet<Inst> = FxHashSet::default();
    let mut work = vec![c];
    let mut moved: Vec<usize> = Vec::new();
    while let Some(i) = work.pop() {
        if !seen.insert(i) {
            continue;
        }
        if i == a || seen.len() > 256 {
            return false;
        }
        let p = pos[&i];
        if p > pa {
            if !(f.inst(i).is_pure() || (plain_load(i) && p < barrier)) || f.inst(i).is_terminator() {
                return false;
            }
            moved.push(p);
        }
        f.for_each_arg(i, |v| {
            if let Some(d) = f.value_inst(f.resolve(v))
                && pos.contains_key(&d)
            {
                work.push(d);
            }
        });
    }
    moved.sort_unstable();
    if moved.iter().enumerate().all(|(k, &p)| p == pa + 1 + k) {
        return true;
    }
    let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
    out.extend_from_slice(&insts[..=pa]);
    out.extend(moved.iter().map(|&p| insts[p]));
    let is_moved: FxHashSet<usize> = moved.iter().copied().collect();
    out.extend(insts.iter().enumerate().skip(pa + 1).filter(|(p, _)| !is_moved.contains(p)).map(|(_, &i)| i));
    f.blocks[b.index()].insts = out;
    true
}

fn slp_pairs_block(f: &mut Function, b: Block, roots: bool, x86_64: bool) -> bool {
    // Pair the seeds in block order: neighbours of the same shape.
    let seeds: Vec<Inst> = f.block_insts(b).iter().copied().filter(|&i| pair_seed(f, i, roots)).collect();
    let similar = |f: &Function, a: Inst, c: Inst| {
        let (mut x, mut y): (SmallVec<[Value; 2]>, SmallVec<[Value; 2]>) = (SmallVec::new(), SmallVec::new());
        f.for_each_arg(a, |v| x.push(f.resolve(v)));
        f.for_each_arg(c, |v| y.push(f.resolve(v)));
        x.len() == y.len()
            && x.iter().zip(&y).all(|(&p, &q)| {
                p == q || (const_of(f, p).is_some() && const_of(f, q).is_some()) || (f.value_inst(p).is_some() && top_op(f, p) == top_op(f, q))
            })
    };
    let mut pairs: Vec<(Inst, Inst)> = Vec::new();
    let mut k = 0;
    while k + 1 < seeds.len() && pairs.len() < 64 {
        let (a, c) = (seeds[k], seeds[k + 1]);
        if similar(f, a, c) && hoist_slice(f, b, a, c) {
            pairs.push((a, c));
            k += 2;
        } else {
            k += 1;
        }
    }
    let dbg = std::env::var_os("FORGE_SLP_DEBUG").is_some();
    if dbg {
        eprintln!("slp_pairs {} {b}: {} seeds, {} pairs", f.name, seeds.len(), pairs.len());
    }
    if pairs.is_empty() {
        return false;
    }
    let fr: &Function = f;
    // Operations whose scalars are needed elsewhere stay scalar (their
    // bundle is gathered): rebuild until none is left.
    let mut no_pack: FxHashSet<Value> = FxHashSet::default();
    let mut round = 0;
    let (mut g, users) = loop {
        let mut g = Graph::new(fr, b, None, x86_64, false);
        g.no_pack = no_pack.clone();
        let mut tops: FxHashSet<u32> = FxHashSet::default();
        for &(a, c) in &pairs {
            if g.owner.contains_key(&a) || g.owner.contains_key(&c) {
                continue;
            }
            let lanes: Lanes = SmallVec::from_slice(&[fr.first_result(a), fr.first_result(c)]);
            let cp = g.checkpoint();
            match g.try_root(lanes) {
                Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_)) => {
                    tops.insert(node);
                }
                _ => g.rollback(cp),
            }
        }
        if tops.is_empty() || !rough_profit(&g) {
            if dbg {
                eprintln!("  {} tops, {} nodes: no profit", tops.len(), g.nodes.len());
            }
            return false;
        }
        let users = users_of(fr, Some(&g.lane_of));
        let mut grew = false;
        for (v, &(id, _)) in &g.lane_of {
            if tops.contains(&id) || !matches!(g.nodes[id as usize].nk, NK::Op(_)) {
                continue;
            }
            if users.get(v).is_some_and(|us| us.iter().any(|u| !g.owner.contains_key(u))) {
                for &l in &g.nodes[id as usize].lanes {
                    grew |= no_pack.insert(l);
                }
            }
        }
        round += 1;
        if !grew {
            break (g, users);
        }
        if round > 4 {
            return false;
        }
    };
    let ib_map = inst_blocks(fr);
    let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
    let Some((ext, aux_dead)) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        if dbg {
            eprintln!("  not schedulable");
        }
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext, aux_dead) else {
        if dbg {
            eprintln!("  {} nodes: extracts cost too much", g.nodes.len());
        }
        return false;
    };
    if dbg {
        eprintln!("  packed, {} nodes", g.nodes.len());
    }
    let parts = g.into_parts();
    emit(f, b, None, parts, &plan, &[]);
    true
}

// -------------------------------------------------------------- loop seeds

fn slp_loops(f: &mut Function, x86_64: bool) -> bool {
    let loops = crate::vectorize::two_block_loops(f);
    if loops.is_empty() {
        return false;
    }
    let has_fp_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty, .. } if matches!(ty, Type::F32 | Type::F64))
    });
    let mut changed = has_fp_bitcast && retype_float_params(f, &loops);
    let has_vector_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } if f.value_type(arg) == Type::I128)
    });
    changed |= has_vector_bitcast && retype_vector_params(f, &loops);
    for (h, b) in loops {
        if f.block_params(h).len() >= 2 && slp_loop(f, h, b, x86_64) {
            changed = true;
            crate::dce::dce(f);
        }
    }
    changed
}

/// [`carry_lanes`] over every two-block loop: a pass of its own, after
/// `dce`. The scalar operations SLP leaves dead are gone by then and no
/// longer count as uses of the carried lanes; a lane with any other use
/// stays scalar.
pub fn run_carry_lanes(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        changed |= carry_lanes(f, h, b);
    }
    changed
}

/// Splats of lanes the loop carries as scalars become vector parameters.
///
/// ```text
///   x1 = extractlane v, 1                  x1' = shuffle v, v, [1, 1, 1, 1]
///   jump h(.., x1, v)               =>     jump h(.., x1', v)
/// h(.., x1: f32, v: v128):                h(.., x1: v128, v: v128):
///   a = splat.f32x4 x1                       a = x1
/// ```
///
/// A sliding window (taps `x[n-1]`, `x[n-2]`, ...: lanes of the previous
/// trip's packed input) extracts each lane to a general register, carries it
/// as a scalar and broadcasts it again: a move between the register files
/// each way, every trip. The broadcast is carried instead. A trip usually
/// broadcasts the same lane of the current input for its own tap: that value
/// is the next trip's parameter. Without one, the vector is carried and each
/// lane is broadcast from it.
///
/// A parameter another live instruction reads stays scalar, so this runs
/// after `dce` ([`run_carry_lanes`]): SLP leaves the scalar operations it
/// replaced in the function until then, and they read the carried lanes.
fn carry_lanes(f: &mut Function, h: Block, b: Block) -> bool {
    if f.block_params(h).len() < 2 || f.entry_block() == Some(h) {
        return false;
    }
    let Some(latch) = f.terminator(b) else { return false };
    if !matches!(f.inst(latch), InstData::Jump { dest } if dest.block == h) {
        return false;
    }
    let back: Vec<Value> = f.list(edge(f, latch, 0).args).to_vec();
    // The integer bits of a float (`bitcast`), or `v` itself.
    let bits = |f: &Function, v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => f.resolve(arg),
        _ => v,
    };
    let in_loop = |f: &Function, v: Value| {
        matches!(f.value_inst(v), Some(i) if [h, b].iter().any(|&x| f.block_insts(x).contains(&i)))
    };
    // A splat in `b` of header parameter `k`, which the back edge feeds with
    // lane `lane` of `src`: (splat, parameter, k, src, lane, shape). Cheap
    // structural filter before counting uses over the whole function.
    let mut raw: Vec<(Inst, Value, usize, Value, u8, VecShape)> = Vec::new();
    for &i in f.block_insts(b) {
        let InstData::Splat { shape, arg } = *f.inst(i) else { continue };
        let v = f.resolve(arg);
        // A bitcast shares the parameter's bits; it may also have other uses.
        let p = match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) => f.resolve(arg),
            _ => v,
        };
        let ValueDef::Param(block, k) = f.value_def(p) else { continue };
        if block != h || k as usize >= back.len() {
            continue;
        }
        let Some(&InstData::ExtractLane { shape: es, lane, arg: src }) = f.value_inst_data(bits(f, f.resolve(back[k as usize])))
        else {
            continue;
        };
        let src = f.resolve(src);
        if es == shape && shape.bits() == 128 && in_loop(f, src) {
            raw.push((i, p, k as usize, src, lane, shape));
        }
    }
    if raw.len() < 2 {
        return false;
    }
    // The parameter feeds this splat and nothing else.
    let uses = use_counts(f);
    let mut cands: Vec<(Inst, usize, Value, u8, VecShape)> = Vec::new();
    for (i, p, k, src, lane, shape) in raw {
        if uses[p.index()] == 1 {
            cands.push((i, k, src, lane, shape));
        }
    }
    if cands.len() < 2 {
        return false;
    }
    // Each candidate adds a vector parameter; a loop with many carried
    // scalars should not spill them all into vector registers.
    const MAX_CARRIED_LANES: usize = 8;
    cands.truncate(MAX_CARRIED_LANES);
    let preds: Vec<Block> = analyses(f).cfg.preds(h).to_vec();
    let mut entry: SmallVec<[(Block, Inst, usize); 2]> = SmallVec::new();
    for p in preds {
        if p == b {
            continue;
        }
        let Some(t) = f.terminator(p) else { return false };
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if !matches!(f.inst(t), InstData::Jump { .. }) || f.invoking_call(p).is_some() {
                    return false;
                }
                entry.push((p, t, e));
            }
        }
    }
    if entry.is_empty() {
        return false;
    }
    // Byte indices of a broadcast of `lane`.
    let broadcast = |lane: u8, shape: VecShape| -> [u8; 16] {
        let n = (shape.lane_bits() / 8) as u8;
        std::array::from_fn(|j| lane * n + (j as u8 % n))
    };
    /// A new vector parameter.
    struct Feed {
        /// What the back edge feeds it: a broadcast the trip computes, or
        /// the vector whose lanes are broadcast from the parameter.
        back: Value,
        /// The shape its entry value is packed with, and the (lane,
        /// parameter) of each entry value it packs.
        shape: VecShape,
        parts: Vec<(u8, usize)>,
        /// Whether a carried lane of `back` may join this parameter. A
        /// parameter that replaces a splat with an existing broadcast is the
        /// broadcast itself, so it cannot carry another lane.
        joinable: bool,
    }
    let mut feeds: Vec<Feed> = Vec::new();
    // (splat, parameter, `None` for the parameter itself or the indices of
    // its broadcast of the lane).
    let mut puts: Vec<(Inst, usize, Option<[u8; 16]>)> = Vec::new();
    for &(i, k, src, lane, shape) in &cands {
        let idx = broadcast(lane, shape);
        let existing = [h, b].iter().flat_map(|&x| f.block_insts(x)).find_map(|&s| match *f.inst(s) {
            InstData::Shuffle { args: [x, _], idx: m } if m == idx && f.resolve(x) == src => Some(f.first_result(s)),
            _ => None,
        });
        let (g, bc) = match existing {
            Some(v) => {
                feeds.push(Feed { back: v, shape, parts: vec![(lane, k)], joinable: false });
                (feeds.len() - 1, None)
            }
            None => {
                // Lanes of one width pack side by side, be they float or
                // integer; each lane at most once.
                let g = match feeds.iter().position(|e| {
                    e.joinable
                        && e.back == src
                        && e.shape.lane_bits() == shape.lane_bits()
                        && !e.parts.iter().any(|&(l, _)| l == lane)
                }) {
                    Some(g) => {
                        feeds[g].parts.push((lane, k));
                        g
                    }
                    None => {
                        feeds.push(Feed { back: src, shape, parts: vec![(lane, k)], joinable: true });
                        feeds.len() - 1
                    }
                };
                (g, Some(idx))
            }
        };
        puts.push((i, g, bc));
    }
    let qs: Vec<Value> = feeds.iter().map(|_| f.append_block_param(h, Type::V128)).collect();
    for (p, t, e) in entry {
        let init: Vec<Value> = f.list(edge(f, t, e).args).to_vec();
        let mut ins: Vec<Inst> = Vec::new();
        let vals: Vec<Value> = feeds
            .iter()
            .map(|e| {
                let (shape, parts) = (e.shape, &e.parts);
                let ty = shape.lane_ty();
                let x = as_type(f, &mut ins, f.resolve(init[parts[0].1]), ty);
                let (i0, mut v) = make1(f, InstData::Splat { shape, arg: x }, Type::V128);
                ins.push(i0);
                for &(lane, k) in &parts[1..] {
                    let x = as_type(f, &mut ins, f.resolve(init[k]), ty);
                    let (i1, v1) = make1(f, InstData::InsertLane { shape, lane, args: [v, x] }, Type::V128);
                    ins.push(i1);
                    v = v1;
                }
                v
            })
            .collect();
        let at = f.end_insert_pos(p);
        f.blocks[p.index()].insts.splice(at..at, ins);
        append_edge_args(f, t, e, &vals);
    }
    let backs: Vec<Value> = feeds.iter().map(|e| e.back).collect();
    append_edge_args(f, latch, 0, &backs);
    let mut removed: Vec<Inst> = Vec::new();
    for (i, g, bc) in puts {
        match bc {
            None => {
                f.replace_uses(f.first_result(i), qs[g]);
                removed.push(i);
            }
            Some(idx) => *f.inst_mut(i) = InstData::Shuffle { args: [qs[g], qs[g]], idx },
        }
    }
    f.blocks[b.index()].insts.retain(|i| !removed.contains(i));
    resolve_aliases(f);
    true
}

/// Loop-carried values kept as integer bits but only used as floats (SROA
/// types memcpy'd fields as integers): a header param of int type whose
/// every use is a `bitcast` to one float type, and whose incoming values
/// are `bitcast`s from that float type, integer constants or the param
/// itself, becomes a float param. Saves two register-file moves per
/// iteration and lets such values pack with float neighbours.
fn retype_float_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    // Candidate params -> float type they are bitcast to (None: no use yet).
    let mut cand: FxHashMap<Value, Option<Type>> = FxHashMap::default();
    for &(h, _) in loops {
        for &p in f.block_params(h) {
            if matches!(f.value_type(p), Type::I32 | Type::I64) {
                cand.insert(p, None);
            }
        }
    }
    if cand.is_empty() {
        return false;
    }
    let float_of = |t: Type| if t == Type::I32 { Type::F32 } else { Type::F64 };
    let mut bad: FxHashSet<Value> = FxHashSet::default();
    let mut casts: Vec<(Value, Value)> = Vec::new();
    for (_, i) in f.layout_insts() {
        let d = f.inst(i);
        if let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *d
            && let Some(e) = cand.get_mut(&arg)
            && ty == float_of(f.value_type(arg))
        {
            *e = Some(ty);
            casts.push((arg, f.first_result(i)));
            continue;
        }
        if d.is_terminator() {
            // Branch args are checked per edge below; other operands
            // (conditions, switch selectors, returned values) disqualify.
            let mut other: SmallVec<[Value; 4]> = SmallVec::new();
            match *d {
                InstData::Brif { cond, .. } => other.push(cond),
                InstData::Switch { arg, .. } => other.push(arg),
                InstData::Return { args } => other.extend(f.list(args).iter().copied()),
                _ => {}
            }
            for v in other {
                if cand.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        f.for_each_arg(i, |v| {
            if cand.contains_key(&v) {
                bad.insert(v);
            }
        });
    }
    // Incoming values, edge by edge.
    let mut edges: FxHashMap<Block, Vec<(Inst, usize)>> = FxHashMap::default();
    let headers: FxHashSet<Block> = loops.iter().map(|x| x.0).collect();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if headers.contains(&bc.block) {
                    edges.entry(bc.block).or_default().push((t, e));
                }
                for (pos, &a) in f.list(bc.args).iter().enumerate() {
                    // A candidate passed to anything but its own position.
                    if cand.contains_key(&a) && f.block_params(bc.block).get(pos) != Some(&a) {
                        bad.insert(a);
                    }
                }
            }
        }
    }
    let mut changed = false;
    let mut dead_casts: FxHashSet<Inst> = FxHashSet::default();
    for &(h, _) in loops {
        let params: Vec<Value> = f.block_params(h).to_vec();
        for (k, &p) in params.iter().enumerate() {
            let Some(&Some(fty)) = cand.get(&p) else { continue };
            if bad.contains(&p) {
                continue;
            }
            let Some(es) = edges.get(&h) else { continue };
            let ok = es.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                a == p
                    || iconst_of(f, a).is_some()
                    || matches!(f.value_inst_data(a), Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == fty)
            });
            if !ok {
                continue;
            }
            // A new float param in the same position (bundles of neighbouring
            // params still line up). `p` keeps its integer type: aliases that
            // earlier rewrites left in the body name it, and an alias has the
            // type of the value it names.
            let np = f.make_value(fty, ValueDef::Param(h, k as u16));
            f.blocks[h.index()].params[k] = np;
            let es = es.clone();
            for (t, e) in es {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                let na = if a == p {
                    np
                } else if let Some((_, bits)) = iconst_of(f, a) {
                    let pb = f.layout.iter().copied().find(|&b| f.terminator(b) == Some(t)).unwrap();
                    let (ci, cv) = make_const(f, fty, bits).unwrap();
                    let at = f.end_insert_pos(pb);
                    f.blocks[pb.index()].insts.insert(at, ci);
                    cv
                } else {
                    let &InstData::Unary { arg, .. } = f.value_inst_data(a).unwrap() else { unreachable!() };
                    f.resolve(arg)
                };
                let bc = edge(f, t, e);
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            for &(src, r) in &casts {
                if src == p {
                    dead_casts.insert(f.value_inst(r).unwrap());
                    f.replace_uses(r, np);
                }
            }
            changed = true;
        }
    }
    if !dead_casts.is_empty() {
        // The casts read the old integer param: drop them (their results
        // are aliased to the float one).
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            f.blocks[b.index()].insts.retain(|i| !dead_casts.contains(i));
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// A loop-carried `i128` that the loop uses as a vector and that comes
/// around the loop as one (`u128` state updated with vector intrinsics)
/// becomes a `v128` param: the value stays in a vector register instead of
/// moving to two general registers and back on every iteration. Whatever
/// else reads it gets a `bitcast` back, in the block that reads it.
fn retype_vector_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    let vector_of = |f: &Function, v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == Type::V128 => Some(f.resolve(arg)),
        _ => None,
    };
    let mut changed = false;
    for &(h, b) in loops {
        for k in 0..f.block_params(h).len() {
            let p = f.block_params(h)[k];
            if f.value_type(p) != Type::I128 {
                continue;
            }
            let cast_of_p = |f: &Function, i: Inst| matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg } if f.resolve(arg) == p);
            if ![h, b].iter().any(|&x| f.block_insts(x).iter().any(|&i| cast_of_p(f, i))) {
                continue;
            }
            // Every edge into the header: (source block, terminator, edge).
            let mut edges: Vec<(Block, Inst, usize)> = Vec::new();
            for &src in &f.layout {
                if let Some(t) = f.terminator(src) {
                    for e in 0..num_edges(f, t) {
                        if edge(f, t, e).block == h {
                            edges.push((src, t, e));
                        }
                    }
                }
            }
            let incoming = |f: &Function, t: Inst, e: usize| f.resolve(f.list(edge(f, t, e).args)[k]);
            if !edges.iter().all(|&(src, t, e)| {
                let a = incoming(f, t, e);
                (src != b && src != h) || a == p || vector_of(f, a).is_some()
            }) {
                continue;
            }
            resolve_aliases(f);
            let np = f.make_value(Type::V128, ValueDef::Param(h, k as u16));
            f.blocks[h.index()].params[k] = np;
            for (src, t, e) in edges {
                let a = incoming(f, t, e);
                let na = if a == p {
                    np
                } else if let Some(x) = vector_of(f, a) {
                    x
                } else {
                    let (ci, cv) = match iconst_of(f, a) {
                        Some((_, bits)) => make_vconst(f, bits),
                        None => make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::V128, arg: a }, Type::V128),
                    };
                    let at = f.end_insert_pos(src);
                    f.blocks[src.index()].insts.insert(at, ci);
                    cv
                };
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(edge(f, t, e).args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            for bi in 0..f.layout.len() {
                let x = f.layout[bi];
                let mut insts = std::mem::take(&mut f.blocks[x.index()].insts);
                // The vector uses read the param itself.
                insts.retain(|&i| {
                    let cast = cast_of_p(f, i);
                    if cast {
                        f.replace_uses(f.first_result(i), np);
                    }
                    !cast
                });
                // The others read it as an integer again, from the first one on.
                let reads = |f: &Function, i: Inst| {
                    let mut found = false;
                    f.for_each_arg(i, |v| found |= v == p);
                    found
                };
                if let Some(first) = insts.iter().position(|&i| reads(f, i)) {
                    let (ci, cv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty: Type::I128, arg: np }, Type::I128);
                    for &i in &insts[first..] {
                        f.map_args(i, |v| if v == p { cv } else { v });
                    }
                    insts.insert(first, ci);
                }
                f.blocks[x.index()].insts = insts;
            }
            changed = true;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Lane width and kind of a param for bundling.
fn lane_bits(ty: Type) -> Option<u32> {
    ((ty.is_int() || ty.is_float()) && matches!(ty.bits(), 32 | 64)).then(|| ty.bits())
}

/// Opcode of `v` with `bitcast`/`nonnull` looked through.
fn top_op(f: &Function, mut v: Value) -> Option<(std::mem::Discriminant<InstData>, Option<BinaryOp>, Option<UnaryOp>)> {
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. } => v = arg,
            ref d => {
                let (b, u) = match *d {
                    InstData::Binary { op, .. } => (Some(op), None),
                    InstData::Unary { op, .. } => (None, Some(op)),
                    _ => (None, None),
                };
                return Some((std::mem::discriminant(d), b, u));
            }
        }
    }
    None
}

fn slp_loop(f: &mut Function, h: Block, b: Block, x86_64: bool) -> bool {
    if !f.block_params(b).is_empty() {
        return false;
    }
    let Some(bt) = f.terminator(b) else { return false };
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return false };
    if latch.block != h {
        return false;
    }
    let Some(ht) = f.terminator(h) else { return false };
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { return false };
    let exit = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => else_dest,
        (false, true) => then_dest,
        _ => return false,
    };
    if exit.block == h || !exit.args.is_empty() {
        return false;
    }
    // Candidate bundles: consecutive params of one lane width whose back-edge
    // values have the same top opcode.
    let params: Vec<Value> = f.block_params(h).to_vec();
    let largs: Vec<Value> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut cands: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let mut k = 0;
    while k < params.len() {
        let Some(w) = lane_bits(f.value_type(params[k])) else {
            k += 1;
            continue;
        };
        let l = (128 / w) as usize;
        if k + l > params.len() {
            break;
        }
        // `p + c` in every lane (counters, pointer inductions): their
        // scalar uses (compares, addresses) would all need extracts.
        let induction = |j: usize| match f.value_inst_data(largs[k + j]) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                let p = params[k + j];
                (f.resolve(x) == p && const_of(f, y).is_some()) || (f.resolve(y) == p && const_of(f, x).is_some())
            }
            _ => false,
        };
        let ok = (0..l).all(|j| {
            let p = params[k + j];
            lane_bits(f.value_type(p)) == Some(w) && largs[k + j] != p
        }) && !(0..l).all(induction) && {
            let t0 = top_op(f, largs[k]);
            t0.is_some() && (1..l).all(|j| top_op(f, largs[k + j]) == t0)
        };
        if ok {
            cands.push((k..k + l).collect());
            k += l;
        } else {
            k += 1;
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    if cfg.preds(exit.block) != [h] {
        return false;
    }
    let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|&p| p != b).collect();
    let preheader = (outside.len() == 1)
        .then(|| outside[0])
        .filter(|&p| f.terminator(p).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })));
    let mut in_loop: FxHashSet<Inst> = FxHashSet::default();
    for blk in [h, b] {
        in_loop.extend(f.block_insts(blk).iter().copied());
    }
    let fr: &Function = f;
    // Shrink the set of bundles until every back-edge value packs.
    let mut bundles = cands;
    let mut tried: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let (parts, lp) = loop {
        if bundles.is_empty() {
            return false;
        }
        let mut param_lane = FxHashMap::default();
        for (bi, bd) in bundles.iter().enumerate() {
            for (j, &pi) in bd.iter().enumerate() {
                param_lane.insert(params[pi], (bi, j as u8));
            }
        }
        let lp = LoopCx { h, exit: exit.block, preheader, bundles: bundles.clone(), param_lane, in_loop: in_loop.clone() };
        let mut g = Graph::new(fr, b, Some(&lp), x86_64, false);
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| params[pi]).collect();
            let ty = fr.value_type(lanes[0]);
            // Lanes may mix ints and floats of one width: use lane 0's type.
            let id = g.leaf(lanes.clone(), NK::Param(bi), ty);
            for (j, &v) in lanes.iter().enumerate() {
                g.lane_of.insert(v, (id, j as u8));
            }
        }
        let mut failed = None;
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| largs[pi]).collect();
            if lanes.iter().any(|&v| fr.value_type(v) != fr.value_type(lanes[0])) {
                failed = Some(bi);
                break;
            }
            match g.try_root(lanes) {
                Some(node) => g.roots.push(Root::Latch { bundle: bi, node }),
                None => {
                    failed = Some(bi);
                    break;
                }
            }
        }
        match failed {
            Some(bi) => {
                let bd = bundles.remove(bi);
                tried.push(bd);
            }
            None => {
                // Params left out (a greedy scan can pair `[z, vx]` and
                // `[vy, vz]`, both failing, and never try `[vx, vy]`): try
                // new consecutive bundles among them.
                let mut fresh: Vec<SmallVec<[usize; 4]>> = Vec::new();
                let mut k = 0;
                while k < params.len() {
                    let free = |p: usize| !bundles.iter().any(|b| b.contains(&p)) && !fresh.iter().any(|b| b.contains(&p));
                    let Some(w) = lane_bits(fr.value_type(params[k])) else {
                        k += 1;
                        continue;
                    };
                    let l = (128 / w) as usize;
                    let cand: SmallVec<[usize; 4]> = (k..k + l).collect();
                    let ok = k + l <= params.len()
                        && cand.iter().all(|&p| free(p) && lane_bits(fr.value_type(params[p])) == Some(w) && largs[p] != params[p])
                        && !tried.contains(&cand)
                        && {
                            let t0 = top_op(fr, largs[k]);
                            t0.is_some() && cand.iter().all(|&p| top_op(fr, largs[p]) == t0)
                        };
                    if ok {
                        fresh.push(cand);
                        k += l;
                    } else {
                        k += 1;
                    }
                }
                if !fresh.is_empty() {
                    tried.extend(fresh.iter().cloned());
                    bundles.extend(fresh);
                    continue;
                }
                if std::env::var_os("FORGE_SLP_DEBUG").is_some() {
                    eprintln!("slp_loop {} bundles {:?} (of {} params)", fr.name, bundles, params.len());
                }
                let parts = g.into_parts();
                break (parts, lp);
            }
        }
    };
    let mut g = Graph::from_parts(fr, b, Some(&lp), x86_64, parts);
    // Param bundles whose lanes have mixed types: the node type is lane 0's;
    // extracts use each value's own type (same width).
    // Horizontal seeds: op(a, b) with [a, b] packing.
    let mut tried = 0;
    let binsts: Vec<Inst> = fr.block_insts(b).to_vec();
    for &i in &binsts {
        if tried >= MAX_HSEEDS {
            break;
        }
        let InstData::Binary { op, args: [x, y] } = *fr.inst(i) else { continue };
        let ty = fr.value_type(x);
        let ok = match ty {
            Type::F64 => matches!(op, BinaryOp::Fadd | BinaryOp::Fmin | BinaryOp::Fmax),
            Type::I64 => {
                op == BinaryOp::Iadd
                    || (!x86_64 && matches!(op, BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax))
            }
            _ => false,
        };
        let ok = ok
            && (!fr.ptr_32
                || VecShape::from_lane(ty).is_some_and(|shape| {
                    wasm_simd_ok(&InstData::VReduce { op, shape, arg: Value::INVALID })
                }));
        if !ok || g.owner.contains_key(&i) {
            continue;
        }
        let (x, y) = (fr.resolve(x), fr.resolve(y));
        if x == y || top_op(fr, x).is_none() || top_op(fr, x) != top_op(fr, y) {
            continue;
        }
        let Some(shape) = VecShape::from_lane(ty) else { continue };
        tried += 1;
        let cp = g.checkpoint();
        match g.try_root(SmallVec::from_slice(&[x, y])) {
            Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) && !g.owner.contains_key(&i) => {
                g.hroots.insert(i);
                g.roots.push(Root::Horizontal { inst: i, chain: SmallVec::from_slice(&[i]), op, shape, node })
            }
            _ => g.rollback(cp),
        }
    }
    if !rough_profit(&g) {
        return false;
    }
    let users = users_of(fr, Some(&g.lane_of));
    let ib = |i: Inst| {
        if in_loop.contains(&i) {
            if fr.block_insts(b).contains(&i) { b } else { h }
        } else {
            exit.block
        }
    };
    let Some((ext, aux_dead)) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext, aux_dead) else { return false };
    // Exit extracts need the exit block to dominate the outside uses: the
    // exit's only predecessor is the header, and outside uses of header
    // params are dominated by the header, hence by the exit.
    let nb = lp.bundles.len();
    let parts = g.into_parts();
    // New vector params, fed on every entry edge with the packed init values.
    let vparams: Vec<Value> = (0..nb).map(|_| f.append_block_param(h, Type::V128)).collect();
    let mut entry_edges: Vec<(Block, Inst, usize)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p).unwrap();
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entry_edges.push((p, t, e));
            }
        }
    }
    for (pb, t, e) in entry_edges {
        let init: Vec<Value> = f.list(edge(f, t, e).args).to_vec();
        let mut new_insts: Vec<Inst> = Vec::new();
        let mut vals: Vec<Value> = Vec::new();
        for bd in &lp.bundles {
            let ty = f.value_type(params[bd[0]]);
            let shape = VecShape::from_lane(ty).unwrap();
            let x0 = f.resolve(init[bd[0]]);
            let x0 = as_type(f, &mut new_insts, x0, ty);
            let (i0, mut v) = make1(f, InstData::Splat { shape, arg: x0 }, Type::V128);
            new_insts.push(i0);
            for (j, &pi) in bd.iter().enumerate().skip(1) {
                let x = f.resolve(init[pi]);
                let x = as_type(f, &mut new_insts, x, ty);
                let (ii, nv) = make1(f, InstData::InsertLane { shape, lane: j as u8, args: [v, x] }, Type::V128);
                new_insts.push(ii);
                v = nv;
            }
            vals.push(v);
        }
        let end = f.end_insert_pos(pb);
        let tail = &f.blocks[pb.index()].insts[end..];
        let after_call = f.invoking_call(pb).is_some()
            && lp.bundles.iter().flatten().any(|&pi| {
                matches!(f.values[f.resolve(init[pi]).index()].def, ValueDef::Result(x, _) if tail.contains(&x))
            });
        let at = if after_call { f.blocks[pb.index()].insts.len() - 1 } else { end };
        f.blocks[pb.index()].insts.splice(at..at, new_insts);
        append_edge_args(f, t, e, &vals);
    }
    emit(f, b, Some(&lp), parts, &plan, &vparams);
    true
}

/// `v` reinterpreted as `ty` (same width).
fn as_type(f: &mut Function, out: &mut Vec<Inst>, v: Value, ty: Type) -> Value {
    if f.value_type(v) == ty {
        return v;
    }
    let (i, r) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
    out.push(i);
    r
}

#[cfg(test)]
mod tests {
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{
        BinaryOp, Block, Function, InstData, MemFlags, Type, VecShape, parse::parse_module, verify::verify_module,
    };

    fn strict_dot_loop() -> String {
        let mut src = String::from(r#"block1(i: i64, p0: f64, p1: f64, p2: f64, p3: f64):
  keep = icmp ult i, n
  brif keep, block2, block3
block2:
  a0 = iadd aa, i
  b0 = iadd bb, i
"#);
        for lane in 0..4 {
            let off = if lane == 0 { String::new() } else { format!("+{}", lane * 8) };
            src.push_str(&format!("  x{lane} = load.f64 notrap a0{off}\n  y{lane} = load.f64 notrap b0{off}\n  m{lane} = fmul x{lane}, y{lane}\n  r{lane} = fadd p{lane}, m{lane}\n"));
        }
        src.push_str(r#"  step = iconst.i64 32
  j = iadd i, step
  jump block1(j, r0, r1, r2, r3)
block3:
  s01 = fadd p0, p1
  s23 = fadd p2, p3
  sum = fadd s01, s23
"#);
        src
    }

    #[test]
    fn packs_four_strict_float_accumulators_at_avx2() {
        let src = format!(r#"func @dot(i64, i64, i64) -> f64 export target_features "avx2" {{
block0(a: i64, b: i64, n: i64):
  z = fconst.f64 0x0000000000000000
  off = iconst.i64 0
  aa = iadd a, n
  bb = iadd b, n
  jump block1(off, z, z, z, z)
{}  return sum
}}
"#, strict_dot_loop());
        for enabled in [false, true] {
            let source = if enabled { src.clone() } else { src.replace(" target_features \"avx2\"", "") };
            let (_, m, _) = run_slp_target(&source, true, false);
            let f = m.bodies.iter().flatten().next().unwrap();
            for op in [BinaryOp::Fadd, BinaryOp::Fmul] {
                assert_eq!(f.layout_insts().any(|(_, i)| matches!(f.inst(i),
                    InstData::VBinary { op: actual, shape: VecShape::F64x4, .. } if *actual == op)), enabled, "{f}");
            }
            if enabled {
                assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Splat { .. } | InstData::InsertLane { .. })), "{f}");
                assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Vconst { bits: [0, 0] })), "{f}");
            }
        }
    }


    #[test]
    fn strict_dot_horizontal_reduction_stays_after_scalar_tail() {
        let src = format!(r#"func @dot(i64, i64, i64) -> f64 export target_features "avx2" {{
block0(aa: i64, bb: i64, n: i64):
  z = fconst.f64 0x0000000000000000
  off = iconst.i64 0
  jump block1(off, z, z, z, z)
{}  return sum
}}
"#, strict_dot_loop().replace("block3:\n  s01", r#"block3:
  jump block4(off)
block4(t: i64):
  tail_more = icmp ult t, n
  brif tail_more, block5, block6
block5:
  one = iconst.i64 1
  next = iadd t, one
  jump block4(next)
block6:
  s01"#));
        let pack = |src: &str, reduce_at_root: bool| {
            let mut m = parse_module(src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            assert!(super::pack_strict_dot_loop(f, Block::new(1), Block::new(2), reduce_at_root), "{f}");
            verify_module(&m).unwrap();
            m
        };
        let m = pack(&src, true);
        let f = m.bodies.iter().flatten().next().unwrap();
        let reduces: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, .. })).map(|(b, _)| b).collect();
        assert_eq!(reduces, [Block::new(6), Block::new(6)], "{f}");
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::ExtractLane { shape: VecShape::F64x4, .. })), "{f}");
        let fallback = pack(&src, false);
        let f = fallback.bodies.iter().flatten().next().unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::ExtractLane { shape: VecShape::F64x4, .. })), "{f}");
        // A single four-lane group does not meet the production pressure gate.
        let mut low_pressure = parse_module(&src).unwrap();
        let f = low_pressure.bodies.iter_mut().flatten().next().unwrap();
        assert!(super::pack_strict_dots(f, true));
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::ExtractLane { shape: VecShape::F64x4, .. })), "{f}");
        // Three independent groups using separate recurrence and result trees.
        let mut high = src.replace("off, z, z, z, z)", &format!("off, z, z, z, z{})", ", z".repeat(8)));
        let extra_params = (4..12).map(|j| format!(", p{j}: f64")).collect::<String>();
        high = high.replace("p3: f64)", &format!("p3: f64{extra_params})"));
        let updates = (4..12).map(|j| format!("  r{j} = fadd p{j}, m{}\n", j % 4)).collect::<String>();
        high = high.replace("  step =", &format!("{updates}  step ="));
        let extra_args = (4..12).map(|j| format!(", r{j}")).collect::<String>();
        high = high.replace("j, r0, r1, r2, r3)", &format!("j, r0, r1, r2, r3{extra_args})"));
        high = high.replace("  return sum", r#"  s45 = fadd p4, p5
  s67 = fadd p6, p7
  sum2 = fadd s45, s67
  s89 = fadd p8, p9
  s1011 = fadd p10, p11
  sum3 = fadd s89, s1011
  t01 = fadd sum, sum2
  t012 = fadd t01, sum3
  return t012"#);
        let mut high_pressure = parse_module(&high).unwrap();
        let f = high_pressure.bodies.iter_mut().flatten().next().unwrap();
        assert!(super::pack_strict_dots(f, true), "{f}");
        let reduces: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, .. })).map(|(b, _)| b).collect();
        assert_eq!(reduces, [Block::new(6); 6], "{f}");
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::ExtractLane { shape: VecShape::F64x4, .. })), "{f}");
        verify_module(&high_pressure).unwrap();
        for changed in [
            src.replace("fadd p0, p1", "fadd p1, p0"),
            // Crossed pairs round differently.
            src.replace("fadd p0, p1", "fadd p0, p2").replace("fadd p2, p3", "fadd p1, p3"),
            src.replace("return sum", "extra = fadd sum, p1\n  return extra"),
            src.replace("return sum", "extra = fadd sum, s01\n  return extra"),
        ] {
            let m = pack(&changed, true);
            let f = m.bodies.iter().flatten().next().unwrap();
            assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::ExtractLane { shape: VecShape::F64x4, .. })), "{f}");
        }
    }

    #[test]
    fn strict_dots_across_the_scalar_tail_keep_every_value() {
        // Three fused dots of 0 to 13 elements, two trips of an outer loop
        // that starts lane 0 of each at the sum before. `direct`: the outer
        // latch enters the inner header itself.
        let source = |direct: bool| {
            let join = |n: usize, item: &dyn Fn(usize) -> String| (0..n).map(item).collect::<Vec<_>>().join(", ");
            let mut s = String::from(r#"func @dot3(i64, i64, i64, i64) -> f64, f64, f64 export target_features "avx2" {
block0(a: i64, b: i64, c: i64, n: i64):
  off = iconst.i64 0
  z = fconst.f64 0x8000000000000000
  mask = iconst.i64 -32
  m = band n, mask
  jump block1(off, z, z, z)
block1(first: i64, u0: f64, u1: f64, u2: f64):
  jump block2(off, first, u0, z, z, z, u1, z, z, z, u2, z, z, z)
"#);
            s += &format!("block2(i: i64, row: i64, {}):\n", join(12, &|k| format!("p{k}: f64")));
            s += "  keep = icmp ult i, m\n  brif keep, block3, block4\nblock3:\n  a0 = iadd a, i\n  b0 = iadd b, i\n  c0 = iadd c, i\n";
            for l in 0..4 {
                for (x, base) in [("x", "a0"), ("y", "b0"), ("w", "c0")] {
                    s += &format!("  {x}{l} = load.f64 notrap {base}+{}\n", 8 * l);
                }
            }
            for k in 0..12 {
                let (x, y) = [("x", "y"), ("x", "w"), ("y", "w")][k / 4];
                s += &format!("  m{k} = fmul {x}{l}, {y}{l}\n  s{k} = fadd p{k}, m{k}\n", l = k % 4);
            }
            s += &format!("  step = iconst.i64 32\n  j = iadd i, step\n  jump block2(j, row, {})\n", join(12, &|k| format!("s{k}")));
            s += r#"block4:
  jump block5(m, z, z, z)
block5(t: i64, q0: f64, q1: f64, q2: f64):
  more = icmp ult t, n
  brif more, block6, block7
block6:
  at = iadd a, t
  bt = iadd b, t
  ct = iadd c, t
  xt = load.f64 notrap at
  yt = load.f64 notrap bt
  wt = load.f64 notrap ct
  h0 = fmul xt, yt
  h1 = fmul xt, wt
  h2 = fmul yt, wt
  o0 = fadd q0, h0
  o1 = fadd q1, h1
  o2 = fadd q2, h2
  eight = iconst.i64 8
  tn = iadd t, eight
  jump block5(tn, o0, o1, o2)
block7:
"#;
            for g in 0..3 {
                let k = 4 * g;
                s += &format!("  lo{g} = fadd p{k}, p{}\n  hi{g} = fadd p{}, p{}\n", k + 1, k + 2, k + 3);
                s += &format!("  d{g} = fadd lo{g}, hi{g}\n  r{g} = fadd d{g}, q{g}\n");
            }
            let latch = if direct { "block2(off, next, r0, z, z, z, r1, z, z, z, r2, z, z, z)" } else { "block1(next, r0, r1, r2)" };
            s += "  one = iconst.i64 1\n  next = iadd row, one\n  two = iconst.i64 2\n  again = icmp ult next, two\n";
            s + &format!("  brif again, {latch}, block8\nblock8:\n  return r0, r1, r2\n}}\n")
        };
        // Rounding tells every other order of the lanes apart.
        const INPUT: [f64; 7] = [0.1, -0.7, 1.3, 1e3 / 7.0, -1.9, 0.3, 11.7];
        let mut cases: Vec<[Vec<f64>; 3]> = Vec::new();
        for len in 0..=13 {
            let finite = [0, 3, 5].map(|s| (0..len).map(|k| INPUT[(k + s) % 7]).collect::<Vec<_>>());
            for pos in 0..len {
                for (arg, x) in [(0, f64::NAN), (1, f64::INFINITY)] {
                    let mut case = finite.clone();
                    case[arg][pos] = x;
                    cases.push(case);
                }
            }
            cases.push(finite);
            cases.push([-0.0, 1.0, 1.0].map(|x| vec![x; len]));
        }
        let run = |m: &forge_ir::Module, case: &[Vec<f64>; 3]| {
            let mut it = forge_interp::Interpreter::new(m);
            let mut args = Vec::new();
            for xs in case {
                // Allocations of the exact size: a load past the end traps.
                let p = it.mem.malloc(8 * xs.len() as u64).unwrap();
                for (k, x) in xs.iter().enumerate() {
                    it.mem.write_uint(p + 8 * k as u64, 8, x.to_bits().into()).unwrap();
                }
                args.push(Val::ptr(p));
            }
            args.push(Val::u64(8 * case[0].len() as u64));
            let sums = it.call("dot3", &args).unwrap();
            // Not the payload of a NaN, which Rust leaves open.
            sums.iter().map(|v| Some(v.as_u64()).filter(|&x| !f64::from_bits(x).is_nan())).collect::<Vec<_>>()
        };
        for direct in [false, true] {
            let orig = parse_module(&source(direct)).unwrap();
            verify_module(&orig).unwrap();
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = orig.clone();
                m.decls.x86_64 = true;
                let decls = m.decls.clone();
                let cx = crate::PassCtx { decls: &decls, level, attrs: None };
                let f = m.bodies.iter_mut().flatten().next().unwrap();
                assert!(crate::run_pass("slp", f, &cx), "{f}");
                crate::run_pass("dce", f, &cx);
                // Three packed accumulators replace the twelve scalar ones.
                let head: Vec<_> = f.block_params(Block::new(2)).iter().map(|&p| f.value_type(p)).collect();
                assert_eq!(head, [Type::I64, Type::I64, Type::V256, Type::V256, Type::V256], "{f}");
                // Only O3 keeps them packed up to the sums after the tail.
                let halves: Vec<_> =
                    f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::VHalf { .. })).map(|(b, _)| b).collect();
                assert_eq!(!halves.is_empty(), level == crate::OptLevel::O3, "{f}");
                assert!(halves.iter().all(|&b| b == Block::new(7)), "{f}");
                verify_module(&m).unwrap();
                for case in &cases {
                    assert_eq!(run(&orig, case), run(&m, case), "{level:?}, direct {direct}, {case:?}");
                }
            }
        }
    }

    #[test]
    fn strict_dot_constant_initializers_keep_lane_bits() {
        // The zero-trip path observes the initial values, and the -0.0 /
        // payload bits of the packed halves must survive exactly.
        let src = format!(r#"func @dot(i64, i64, i64) -> f64 export target_features "avx2" {{
block0(a: i64, b: i64, n: i64):
  off = iconst.i64 0
  z = fconst.f64 0x0000000000000000
  nz = fconst.f64 0x8000000000000000
  q = fconst.f64 0x7ff8000000001234
  one = fconst.f64 0x3ff0000000000000
  aa = iadd a, n
  bb = iadd b, n
  jump block1(off, z, nz, q, one)
{}  return sum
}}
"#, strict_dot_loop());
        let (orig, m, _) = run_slp_target(&src, true, false);
        let id = m.decls.func_by_name("dot").unwrap();
        let f = m.body(id).unwrap();
        let consts: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Vconst { bits } => Some(bits),
            _ => None,
        }).collect();
        assert!(consts.contains(&[0, 0x8000_0000_0000_0000]), "{f}");
        assert!(consts.contains(&[0x7ff8_0000_0000_1234, 0x3ff0_0000_0000_0000]), "{f}");
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Splat { .. } | InstData::InsertLane { .. })), "{f}");
        let args = [Val::i64(0), Val::i64(0), Val::i64(0)];
        check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
    }

    #[test]
    fn nested_strict_dots_preserve_nan_and_signed_zero() {
        let mut src = String::from(r#"func @dot(f64, f64, f64, f64) -> f64 export target_features "avx2" {
  ss0 = slot 128 align 8
block0(a: f64, b: f64, c: f64, d: f64):
  aa = stack_addr ss0
  bb = stack_addr ss0+64
  unit = fconst.f64 0x3ff0000000000000
  z = fconst.f64 0x8000000000000000
  off = iconst.i64 0
  n = iconst.i64 64
  one = iconst.i64 1
  two = iconst.i64 2
"#);
        for k in 0..8 {
            let v = ["a", "b", "c", "d"][k % 4];
            let off = if k == 0 { String::new() } else { format!("+{}", k * 8) };
            src.push_str(&format!("  store {v}, aa{off}\n  store unit, bb{off}\n"));
        }
        src.push_str(r#"  jump block4(off, z)
block4(row: i64, total: f64):
  jump block1(off, z, z, z, z)
"#);
        src += &strict_dot_loop();
        src.push_str(r#"  result = fadd total, sum
  next = iadd row, one
  more = icmp ult next, two
  brif more, block4(next, result), block5
block5:
  return result
}
"#);
        let (orig, m, _) = run_slp_target(&src, true, false);
        let id = m.decls.func_by_name("dot").unwrap();
        let f = m.body(id).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i),
            InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x4, .. })), "{f}");
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        for input in [[-0.0; 4], [1.0, nan, 2.0, -0.0], [1e30, -1e30, 2.0, 3.0]] {
            let args = input.map(Val::f64);
            let before = run_outcome(&orig, id, &args, 1000);
            assert!(before.result.is_ok(), "{:?}", before.result);
            check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap();
        }
    }

    fn run_slp_target(src: &str, x86_64: bool, aarch64: bool) -> (forge_ir::Module, forge_ir::Module, bool) {
        let orig = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&orig).unwrap_or_else(|e| panic!("input: {e}\n{src}"));
        let mut m = orig.clone();
        m.decls.x86_64 = x86_64;
        m.decls.aarch64 = aarch64;
        let decls = m.decls.clone();
        let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let mut changed = false;
        for f in m.bodies.iter_mut().flatten() {
            changed |= crate::run_pass("slp", f, &cx);
            crate::run_pass("dce", f, &cx);
            forge_ir::verify::verify_function(f, Some(&decls)).unwrap_or_else(|e| panic!("after slp: {e}\n{f}"));
        }
        (orig, m, changed)
    }

    const PREFIX_SUM_STORES: &str = r#"
decl @observe(i32, i32, i32, i32, i32, i32, i32, i32) import
func @scan(i64, i32) -> i32 local {
block0(p: i64, sum: i32):
  a = load.i32 notrap p
  s0 = iadd sum, a
  store notrap s0, p
  b = load.i32 notrap p+4
  s1 = iadd s0, b
  store notrap s1, p+4
  c = load.i32 notrap p+8
  s2 = iadd s1, c
  store notrap s2, p+8
  d = load.i32 notrap p+12
  s3 = iadd s2, d
  store notrap s3, p+12

  e = load.i32 notrap p+16
  f = load.i32 notrap p+20
  g = load.i32 notrap p+24
  h = load.i32 notrap p+28
  t0 = iadd sum, e
  t1 = iadd sum, f
  t2 = iadd sum, g
  t3 = iadd sum, h
  store notrap t0, p+16
  store notrap t1, p+20
  store notrap t2, p+24
  store notrap t3, p+28
  return s3
}
func @drive(i32, i32, i32, i32, i32) -> i32 export {
  ss0 = slot 32 align 16
block0(sum: i32, a: i32, b: i32, c: i32, d: i32):
  p = stack_addr ss0
  store a, p
  store b, p+4
  store c, p+8
  store d, p+12
  store d, p+16
  store c, p+20
  store b, p+24
  store a, p+28
  r = call @scan(p, sum)
  x0 = load.i32 p
  x1 = load.i32 p+4
  x2 = load.i32 p+8
  x3 = load.i32 p+12
  x4 = load.i32 p+16
  x5 = load.i32 p+20
  x6 = load.i32 p+24
  x7 = load.i32 p+28
  call @observe(x0, x1, x2, x3, x4, x5, x6, x7)
  return r
}
"#;

    fn check_prefix_sum_stores(src: &str, x86_64: bool, aarch64: bool, packed_offsets: &[i32]) {
        let (orig, optimized, _) = run_slp_target(src, x86_64, aarch64);
        let scan = optimized.body(optimized.decls.func_by_name("scan").unwrap()).unwrap();
        let base = scan.block_params(scan.entry_block().unwrap())[0];
        let mut actual_offsets = Vec::new();
        for (_, i) in scan.layout_insts() {
            if let InstData::Store { value, addr, offset, .. } = *scan.inst(i)
                && scan.value_type(value) == Type::V128
            {
                assert_eq!(scan.resolve(addr), base, "{scan}");
                actual_offsets.push(offset);
            }
        }
        actual_offsets.sort_unstable();
        assert_eq!(actual_offsets, packed_offsets, "{scan}");
        if packed_offsets == [16] {
            let text = scan.to_string();
            assert!(!text.contains("extractlane"), "the final sum should stay scalar:\n{text}");
            assert_eq!(text.matches("store notrap").count(), 5, "four scalar stores and one packed store:\n{text}");
        }
        let drive = orig.decls.func_by_name("drive").unwrap();
        for vals in [[0, 1, 2, 3, 4], [u32::MAX, 1, u32::MAX, 9, 17], [0x8000_0000; 5]] {
            let args = vals.map(|val| Val::new(Type::I32, u128::from(val)));
            let before = run_outcome(&orig, drive, &args, 500);
            assert!(before.result.is_ok(), "{before:?}");
            check_refines(&before, &run_outcome(&optimized, drive, &args, 500)).unwrap();
        }
    }

    #[test]
    fn aarch64_slp_keeps_serial_prefix_sum_stores_scalar() {
        let commuted = PREFIX_SUM_STORES
            .replace("iadd sum, a", "iadd a, sum")
            .replace("iadd s0, b", "iadd b, s0")
            .replace("iadd s1, c", "iadd c, s1")
            .replace("iadd s2, d", "iadd d, s2");
        check_prefix_sum_stores(PREFIX_SUM_STORES, false, true, &[16]);
        check_prefix_sum_stores(&commuted, false, true, &[16]);
    }

    #[test]
    fn slp_keeps_packable_prefix_sum_store_variants() {
        let broken_chain = PREFIX_SUM_STORES.replace("iadd s1, c", "iadd sum, c");
        let wide_reload = PREFIX_SUM_STORES.replace(
            "return s3",
            "v = load.v128 volatile p\n  r = extractlane.i32x4 v, 3\n  return r",
        );
        check_prefix_sum_stores(&broken_chain, false, true, &[0, 16]);
        check_prefix_sum_stores(&wide_reload, false, true, &[0, 16]);
        check_prefix_sum_stores(PREFIX_SUM_STORES, true, false, &[0, 16]);
        check_prefix_sum_stores(PREFIX_SUM_STORES, false, false, &[0, 16]);
    }

    #[test]
    fn x86_avx2_slp_packs_eight_contiguous_unsigned_word_minima() {
        let src = r#"func @words(i64) -> i16 export target_features "avx2" {
block0(p: i64):
  a = load.i16 p
  b = load.i16 p+2
  c = load.i16 p+4
  d = load.i16 p+6
  e = load.i16 p+8
  f = load.i16 p+10
  g = load.i16 p+12
  h = load.i16 p+14
  ab = umin a, b
  cd = umin c, d
  ef = umin e, f
  gh = umin g, h
  lo = umin ab, cd
  hi = umin ef, gh
  m = umin lo, hi
  return m
}
"#;
        let (_, m, _) = run_slp_target(src, true, false);
        let ir = m.defined_funcs().next().unwrap().1.to_string();
        assert!(ir.contains("load.v128") && ir.contains("vreduce_umin.i16x8"), "{ir}");
        for reject in [
            src.replace(" target_features \"avx2\"", ""),
            src.replace("p+14", "p+16"),
            src.replace("load.i16 p+6", "load.i16 volatile p+6"),
            src.replace("m = umin lo, hi", "m = smin lo, hi"),
        ] {
            let (_, m, _) = run_slp_target(&reject, true, false);
            let ir = m.defined_funcs().next().unwrap().1.to_string();
            assert!(!ir.contains("vreduce_umin.i16x8"), "{ir}");
        }
    }

    fn narrow_stores_fn(
        name: &str,
        ty: &str,
        op: &str,
        load_step: i64,
        store_offsets: &[i64],
        flags: (&str, &str),
        noalias: bool,
    ) -> String {
        let suffix = |off: i64| match off {
            0 => String::new(),
            o if o > 0 => format!("+{o}"),
            o => format!("{o}"),
        };
        let mut s = format!("func @{name}(i64, i64, i64) local {{\n");
        if noalias {
            s.push_str("  noalias_args 0 1 2\n");
        }
        s.push_str("block0(a: i64, b: i64, d: i64):\n");
        for (k, &so) in store_offsets.iter().enumerate() {
            let lo = k as i64 * load_step;
            let fl = if k == 0 { flags.0 } else { flags.1 };
            s.push_str(&format!("  l{k} = load.{ty} {fl}a{}\n", suffix(lo)));
            s.push_str(&format!("  r{k} = load.{ty} {fl}b{}\n", suffix(lo)));
            s.push_str(&format!("  s{k} = {op} l{k}, r{k}\n"));
            s.push_str(&format!("  store {fl}s{k}, d{}\n", suffix(so)));
        }
        s.push_str("  return\n}\n");
        s
    }

    const NOTRAP: (&str, &str) = ("notrap ", "notrap ");

    fn narrow_offsets(lanes: usize, esz: i64) -> Vec<i64> {
        (0..lanes).map(|k| k as i64 * esz).collect()
    }

    #[test]
    fn slp_rejects_interleaved_aliasing_memory_groups() {
        for (ty, step) in [("i32", 4i64), ("i64", 8)] {
            let lanes = (16 / step) as usize;
            let mut src = String::from("func @f(i64, i64) local {\n  noalias_args 0 1\nblock0(p: i64, out: i64):\n");
            for k in 0..lanes {
                src.push_str(&format!("  sa{k} = iconst.{ty} {}\n  sb{k} = iconst.{ty} {}\n", k + 1, k + 7));
                src.push_str(&format!("  sv{k} = iadd sa{k}, sb{k}\n  rc{k} = iconst.{ty} {}\n", k + 11));
            }
            src.push_str("  store notrap sv0, p\n");
            src.push_str(&format!("  ll1 = load.{ty} notrap p+{step}\n  store notrap sv1, p+{step}\n"));
            for k in 2..lanes {
                let off = k as i64 * step;
                src.push_str(&format!("  ll{k} = load.{ty} notrap p+{off}\n  store notrap sv{k}, p+{off}\n"));
            }
            src.push_str(&format!("  ll0 = load.{ty} notrap p\n"));
            for k in 0..lanes {
                let off = k as i64 * step;
                src.push_str(&format!("  lv{k} = iadd ll{k}, rc{k}\n  store notrap lv{k}, out+{off}\n"));
            }
            src.push_str("  return\n}\n");
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let f = m.bodies[0].as_mut().unwrap();
            assert!(!super::slp(f), "{ty}: crossed packed groups must remain scalar:\n{f}");
        }
    }

    #[test]
    fn aarch64_narrow_slp_rejects_interleaved_aliasing_memory_groups() {
        for (ty, step) in [("i8", 1i64), ("i16", 2)] {
            let lanes = (16 / step) as usize;
            let mut src = String::from("func @f(i64, i64) local {\n  noalias_args 0 1\nblock0(p: i64, out: i64):\n");
            for k in 0..lanes {
                src.push_str(&format!("  sa{k} = iconst.{ty} {}\n  sb{k} = iconst.{ty} {}\n", k + 1, k + 7));
                src.push_str(&format!("  sv{k} = iadd sa{k}, sb{k}\n  rc{k} = iconst.{ty} {}\n", k + 11));
            }
            src.push_str("  store notrap sv0, p\n");
            src.push_str(&format!("  ll1 = load.{ty} notrap p+{step}\n  store notrap sv1, p+{step}\n"));
            for k in 2..lanes {
                let off = k as i64 * step;
                src.push_str(&format!("  ll{k} = load.{ty} notrap p+{off}\n  store notrap sv{k}, p+{off}\n"));
            }
            src.push_str(&format!("  ll0 = load.{ty} notrap p\n"));
            for k in 0..lanes {
                let off = k as i64 * step;
                src.push_str(&format!("  lv{k} = iadd ll{k}, rc{k}\n  store notrap lv{k}, out+{off}\n"));
            }
            src.push_str("  return\n}\n");
            let (_, m, changed) = run_slp_target(&src, false, true);
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            assert!(!changed, "{ty}: crossed packed groups must remain scalar:\n{f}");
        }
    }

    #[test]
    fn slp_stores_precede_the_next_packed_load() {
        // The first load in group 2 reads the destination of group 1
        // immediately after its final store. Both groups must pack in order.
        for (ty, step) in [("i32", 4), ("i64", 8), ("i8", 1), ("i16", 2)] {
            let mut src = String::from("func @f(i64, i64, i64, i64) local {\n  noalias_args 0 1 2 3\nblock0(a: i64, b: i64, d: i64, out: i64):\n");
            for (prefix, input, dest) in [("x", "a", "d"), ("y", "d", "out")] {
                for i in (0..16).step_by(step) {
                    src.push_str(&format!(
                        "  {prefix}l{i} = load.{ty} notrap {input}+{i}\n  {prefix}r{i} = load.{ty} notrap b+{i}\n  {prefix}s{i} = iadd {prefix}l{i}, {prefix}r{i}\n  store notrap {prefix}s{i}, {dest}+{i}\n"
                    ));
                }
            }
            src.push_str(r#"  return
}
func @drive(i64, i64) -> i64, i64 export {
  ss0 = slot 64 align 16
block0(x: i64, y: i64):
  a = stack_addr ss0
  b = stack_addr ss0+16
  d = stack_addr ss0+32
  out = stack_addr ss0+48
  store x, a
  store y, a+8
  store y, b
  store x, b+8
  store x, d
  store y, d+8
  call @f(a, b, d, out)
  lo = load.i64 out
  hi = load.i64 out+8
  return lo, hi
}
"#);
            let (orig, m, changed) = run_slp_target(&src, false, true);
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            assert!(changed, "{f}");
            let packed = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128));
            assert_eq!(packed.count(), 2, "{f}");
            verify_module(&m).unwrap();
            let drive = m.decls.func_by_name("drive").unwrap();
            let args = [Val::i64(0x1234_5678), Val::i64(-3)];
            let before = run_outcome(&orig, drive, &args, 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&m, drive, &args, 1000)).unwrap();
        }
    }

    /// `dst[0..32] = key ^ src[0..32]` with the 256-bit key xored in two
    /// halves (a cipher's keystream): with AVX2 on x86-64, one 32-byte load,
    /// xor and store, the halves joined again.
    const HALVES: &str = r#"
decl @g() import nounwind
func @f(i64, i64, i64) export target_features "avx2" {
  noalias_args 0 1 2
block0(dst: i64, src: i64, key: i64):
  a = load.v256 notrap key
  alo = vhalf.lo a
  ahi = vhalf.hi a
  x0 = load.v128 notrap src
  x1 = load.v128 notrap src+16
  y0 = vbxor.i8x16 alo, x0
  y1 = vbxor.i8x16 ahi, x1
  store notrap y0, dst
  store notrap y1, dst+16
  return
}
func @main(i64) -> i64 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(n: i64):
  d = stack_addr ss0
  s = stack_addr ss1
  k = stack_addr ss2
  m = iconst.i64 0x9e3779b97f4a7c15
  s0 = imul n, m
  s1 = iadd s0, m
  s2 = imul s1, m
  s3 = bxor s2, n
  store s0, s
  store s1, s+8
  store s2, s+16
  store s3, s+24
  store s3, k
  store s1, k+8
  store s0, k+16
  store s2, k+24
  call @f(d, s, k)
  r0 = load.i64 d
  r1 = load.i64 d+8
  r2 = load.i64 d+16
  r3 = load.i64 d+24
  t0 = imul r0, m
  t1 = iadd t0, r1
  t2 = imul t1, m
  t3 = iadd t2, r2
  t4 = imul t3, m
  t5 = iadd t4, r3
  return t5
}
"#;

    /// A `SipHash` state built in a slot: `v0 = k0 ^ c0` and `v2 = k0 ^ c2`
    /// side by side (one splat and one xor as a vector), then `v1`, `v3`.
    const SIP_STATE: &str = r#"
decl @write(i64) import nounwind
func @f(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 8 align 8
block0(k0: i64, k1: i64):
  s = stack_addr ss0
  c0 = iconst.i64 0x736f6d6570736575
  c1 = iconst.i64 0x646f72616e646f6d
  c2 = iconst.i64 0x6c7967656e657261
  c3 = iconst.i64 0x7465646279746573
  v0 = bxor k0, c0
  v2 = bxor k0, c2
  v1 = bxor k1, c1
  v3 = bxor k1, c3
  store v0, s
  store v2, s+8
  store v1, s+16
  store v3, s+24
TAIL
}
"#;

    #[test]
    fn stores_handed_to_a_call_stay_scalar() {
        for (tail, packed) in [
            // Handed to a callee, which reads the words one by one.
            ("  call @write(s)\n  r = load.i64 s\n  return r", 0),
            // Another object handed to the callee.
            ("  t = stack_addr ss1\n  call @write(t)\n  r = load.v128 s+16\n  x = extractlane.i64x2 r, 1\n  return x", 2),
            // Read back as vectors: the vector stores forward to them.
            ("  r = load.v128 s+16\n  x = extractlane.i64x2 r, 1\n  return x", 2),
        ] {
            let orig = parse_module(&SIP_STATE.replace("TAIL", tail)).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let decls = m.decls.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let vstores = f
                .layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
                .count();
            assert_eq!(vstores, packed, "{tail}\n{f}");
            if !tail.contains("call") {
                for (a, b) in [(0, 0), (1, -1), (0x0123_4567_89ab_cdef, 42)] {
                    check_refines(&run_outcome(&orig, id, &[Val::i64(a), Val::i64(b)], 100), &run_outcome(&m, id, &[Val::i64(a), Val::i64(b)], 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn halves_stored_side_by_side_pair_into_one_avx2_operation() {
        let run = |src: &str, x86: bool| {
            let orig = parse_module(src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            m.decls.x86_64 = x86;
            let decls = m.decls.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
            crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let main = orig.decls.func_by_name("main").unwrap();
            for n in [0, 1, 7, -3] {
                check_refines(&run_outcome(&orig, main, &[Val::i64(n)], 1000), &run_outcome(&m, main, &[Val::i64(n)], 1000)).unwrap();
            }
            let f = m.body(id).unwrap();
            let count = |ty: Type, store: bool| {
                f.layout_insts()
                    .filter(|&(_, i)| match *f.inst(i) {
                        InstData::Load { ty: t, .. } => !store && t == ty,
                        InstData::Store { value, .. } => store && f.value_type(value) == ty,
                        _ => false,
                    })
                    .count()
            };
            (count(Type::V256, false), count(Type::V256, true), count(Type::V128, true), format!("{f}"))
        };
        let (loads, stores, halves, t) = run(HALVES, true);
        assert_eq!((loads, stores, halves), (2, 1, 0), "{t}");
        assert!(t.contains("vbxor.i8x32") && t.contains("vconcat"), "{t}");
        // Not on another target, nor without AVX2, nor across a call that
        // may read what the first store wrote.
        let no_avx2 = HALVES.replace(" target_features \"avx2\"", "");
        let call = HALVES.replace("  store notrap y0, dst\n", "  store notrap y0, dst\n  call @g()\n");
        for (src, x86) in [(HALVES, false), (no_avx2.as_str(), true), (call.as_str(), true)] {
            let (loads, stores, halves, t) = run(src, x86);
            assert_eq!((loads, stores, halves), (1, 0, 2), "{t}");
        }
    }

    #[test]
    fn slp_vectorizes_interleaved_rmw_f32x4_on_disjoint_slots() {
        let src = r#"
func @f(f32, f32, f32, f32, f32, f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(a0: f32, a1: f32, a2: f32, a3: f32, s0: f32, s1: f32, s2: f32, s3: f32):
  p = stack_addr ss0
  q = stack_addr ss1
  store a0, p
  store a1, p+4
  store a2, p+8
  store a3, p+12
  store s0, q
  store s1, q+4
  store s2, q+8
  store s3, q+12
  jump block1
block1:
  x0 = load.f32 notrap p
  y0 = load.f32 notrap q
  z0 = fadd x0, y0
  store notrap z0, p
  x1 = load.f32 notrap p+4
  y1 = load.f32 notrap q+4
  z1 = fadd x1, y1
  store notrap z1, p+4
  x2 = load.f32 notrap p+8
  y2 = load.f32 notrap q+8
  z2 = fadd x2, y2
  store notrap z2, p+8
  x3 = load.f32 notrap p+12
  y3 = load.f32 notrap q+12
  z3 = fadd x3, y3
  store notrap z3, p+12
  r0 = load.f32 notrap p
  r1 = load.f32 notrap p+4
  r2 = load.f32 notrap p+8
  r3 = load.f32 notrap p+12
  t0 = fadd r0, r1
  t1 = fadd r2, r3
  res = fadd t0, t1
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "interleaved RMW on disjoint stack slots should SLP-vectorize:\n{f}");
        assert!(
            f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
            "expected v128 load:\n{f}"
        );
        let args = [1.0f32, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5].map(|x| Val::new(Type::F32, x.to_bits() as u128));
        check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
    }

    #[test]
    fn slp_does_not_reorder_aliasing_interleaved_rmw() {
        let src = r#"
func @kernel(i64, i64) local {
block0(p: i64, q: i64):
  x0 = load.f32 p
  y0 = load.f32 q
  z0 = fadd x0, y0
  store z0, p
  x1 = load.f32 p+4
  y1 = load.f32 q+4
  z1 = fadd x1, y1
  store z1, p+4
  x2 = load.f32 p+8
  y2 = load.f32 q+8
  z2 = fadd x2, y2
  store z2, p+8
  x3 = load.f32 p+12
  y3 = load.f32 q+12
  z3 = fadd x3, y3
  store z3, p+12
  return
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        assert!(!changed, "unknown aliasing pointers in interleaved RMW must not SLP-reorder");
    }

    /// A loop-carried integer only read as a float becomes a float param
    /// while an alias of the integer param is still in the body (the
    /// parser leaves one for the exit's forward use, as other passes do
    /// with `replace_uses`): the alias must keep the type of what it names.
    #[test]
    fn float_param_retype_keeps_stale_aliases_well_typed() {
        for (int, float, init, step) in [("i32", "f32", "1", "-1082130432"), ("i64", "f64", "-1", "4607182418800017408")] {
            let src = format!(
                r#"
func @f(i64) -> {float} export {{
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.{int} {init}
  jump block1(zero, a)
block2:
  r = bitcast.{float} x
  return r
block1(i: i64, x: {int}):
  more = icmp ult i, n
  brif more, block3, block2
block3:
  b = iconst.{int} {step}
  i2 = iadd i, one
  jump block1(i2, b)
}}
"#
            );
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let id = orig.decls.func_by_name("f").unwrap();
            assert!(orig.body(id).unwrap().has_aliases(), "{int}: the forward use must leave an alias");
            let mut m = orig.clone();
            let decls = m.decls.clone();
            let cx = crate::PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
            assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx), "{int}");
            verify_module(&m).unwrap_or_else(|e| panic!("{int}: {e}\n{m}"));
            let f = m.body(id).unwrap();
            let h = f.layout[2];
            assert_eq!(f.value_type(f.block_params(h)[1]).to_string(), float, "{int}: not retyped\n{f}");
            for n in 0..3 {
                let (before, after) = (run_outcome(&orig, id, &[Val::i64(n)], 100), run_outcome(&m, id, &[Val::i64(n)], 100));
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{int} n={n}: {e}\n{m}"));
            }
        }
    }

    fn window(defs: &str, taps: [&str; 2], exit: &str) -> String {
        format!(
            r#"
func @f(i64) -> i32 export {{
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i32 0x80000000
  b = iconst.i32 0x7fc01234
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i32, y: i32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
{defs}
  xf = bitcast.f32 x
  sx = splat.f32x4 xf
  sy = splat.i32x4 y
  u = vbxor.i32x4 acc, sx
  w = viadd.i32x4 u, sy
  t = vbxor.i32x4 w, {}
  s = viadd.i32x4 t, {}
  v2 = extractlane.f32x4 v, 2
  x2 = bitcast.i32 v2
  y2 = extractlane.i32x4 v, 1
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
{exit}
}}
"#,
            taps[0], taps[1]
        )
    }

    const BROADCASTS: &str = "  c1 = shuffle v, v, [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7]\n  c2 = shuffle v, v, [8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11]";
    const EXIT: &str = "  r = extractlane.i32x4 acc, 0\n  return r";

    /// Runs `passes` on `@f`, checking the result against the original for
    /// every number of `trips`.
    fn carried(src: &str, passes: &[&str], trips: &[i64]) -> Function {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        for pass in passes {
            crate::run_pass(pass, m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        }
        for &n in trips {
            let args = [Val::i64(n)];
            let (before, after) = (run_outcome(&orig, id, &args, 1000), run_outcome(&m, id, &args, 1000));
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{m}"));
        }
        m.bodies[id.index()].take().unwrap()
    }

    /// (splats, lane extracts, shuffles) of block `b`.
    fn kinds(f: &Function, b: Block) -> (usize, usize, usize) {
        let mut n = (0, 0, 0);
        for &i in f.block_insts(b) {
            match f.inst(i) {
                InstData::Splat { .. } => n.0 += 1,
                InstData::ExtractLane { .. } => n.1 += 1,
                InstData::Shuffle { .. } => n.2 += 1,
                _ => {}
            }
        }
        n
    }

    #[test]
    fn sliding_window_splats_become_the_trips_broadcasts() {
        let f = carried(&window(BROADCASTS, ["c1", "c2"], EXIT), &["slp", "dce", "carry_lanes", "dce"], &[0, 1, 2, 7, 40]);
        let (h, b) = (f.layout[1], f.layout[2]);
        assert_eq!(kinds(&f, b), (0, 0, 2), "{f}");
        let tys: Vec<_> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        assert_eq!(tys, [Type::I64, Type::V128, Type::V128, Type::V128], "{f}");
    }

    #[test]
    fn sliding_window_splats_broadcast_from_a_carried_vector() {
        let f = carried(&window("", ["v", "v"], EXIT), &["slp", "dce", "carry_lanes", "dce"], &[0, 1, 2, 7, 40]);
        let (h, b) = (f.layout[1], f.layout[2]);
        assert_eq!(kinds(&f, b), (0, 0, 2), "{f}");
        let tys: Vec<_> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        assert_eq!(tys, [Type::I64, Type::V128, Type::V128], "{f}");
    }

    #[test]
    fn sliding_window_splats_of_64_bit_lanes_are_carried() {
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i64 0x3ff0000000000000
  b = iconst.i64 0x8000000000000000
  k = vconst 0x3ff8000000000000, 0xbff8000000000000
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i64, y: i64, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i64x2 acc, k
  xf = bitcast.f64 x
  sx = splat.f64x2 xf
  yf = bitcast.f64 y
  sy = splat.f64x2 yf
  u = vbxor.i64x2 acc, sx
  w = viadd.i64x2 u, sy
  s = vfadd.f64x2 w, v
  v2 = extractlane.f64x2 s, 1
  x2 = bitcast.i64 v2
  v3 = extractlane.f64x2 s, 0
  y2 = bitcast.i64 v3
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i64x2 acc, 1
  return r
}
"#;
        let f = carried(src, &["slp", "dce", "carry_lanes", "dce"], &[0, 1, 2, 7, 40]);
        let (h, b) = (f.layout[1], f.layout[2]);
        assert_eq!(kinds(&f, b), (0, 0, 2), "{f}");
        let tys: Vec<_> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        assert_eq!(tys, [Type::I64, Type::V128, Type::V128], "{f}");
    }

    #[test]
    fn lane_parameters_read_elsewhere_stay_scalars() {
        let exit = "  r = extractlane.i32x4 acc, 0\n  r2 = iadd r, x\n  r3 = iadd r2, y\n  return r3";
        let f = carried(&window(BROADCASTS, ["c1", "c2"], exit), &["slp", "dce", "carry_lanes", "dce"], &[0, 1, 2, 7, 40]);
        assert_eq!(kinds(&f, f.layout[2]).0, 2, "{f}");
    }

    /// Two parameters fed by the same lane of one vector keep their own
    /// start values: packing both into one vector lane would overwrite the
    /// first start with the second.
    #[test]
    fn duplicate_extracted_lanes_keep_distinct_start_values() {
        let src = r#"
func @f(i64) -> i32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i32 5
  b = iconst.i32 1000
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i32, y: i32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  sx = splat.i32x4 x
  sy = splat.i32x4 y
  u = viadd.i32x4 sx, sy
  s = vbxor.i32x4 v, u
  x2 = extractlane.i32x4 v, 1
  y2 = extractlane.i32x4 v, 1
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 0
  return r
}
"#;
        let f = carried(src, &["slp", "dce", "carry_lanes", "dce"], &[1, 2, 7, 40]);
        let h = f.layout[1];
        let tys: Vec<_> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        assert_eq!(tys, [Type::I64, Type::V128, Type::V128, Type::V128], "{f}");
    }

    /// A carried lane whose source is a broadcast the loop already computes
    /// must not be packed into that broadcast's parameter: the reuse
    /// parameter replaces the splat with the whole uniform vector.
    #[test]
    fn carried_lane_is_not_packed_into_a_reused_broadcast() {
        let src = r#"
func @f(i64) -> i32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.i32 0x11223344
  b = iconst.i32 0x55667788
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: i32, y: i32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  c1 = shuffle v, v, [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7]
  sx = splat.i32x4 x
  sy = splat.i32x4 y
  u = vbxor.i32x4 acc, c1
  w = viadd.i32x4 u, sx
  s = viadd.i32x4 w, sy
  x2 = extractlane.i32x4 v, 1
  y2 = extractlane.i32x4 c1, 2
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 2
  return r
}
"#;
        let f = carried(src, &["slp", "dce", "carry_lanes", "dce"], &[1, 2, 7, 40]);
        let (h, b) = (f.layout[1], f.layout[2]);
        assert_eq!(kinds(&f, b), (0, 0, 2), "{f}");
        let tys: Vec<_> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        assert_eq!(tys, [Type::I64, Type::V128, Type::V128, Type::V128], "{f}");
    }

    /// SLP leaves the scalar operations it replaced in the function until
    /// `dce`; while they are there they read the carried lane. The pass
    /// runs after `dce`, so it still sees a lane that feeds one splat.
    #[test]
    fn carried_lane_is_found_after_the_scalar_operations_slp_replaced_die() {
        let src = r#"
func @f(i64) -> f32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = fconst.f32 0x40a00000
  b = fconst.f32 0x447a0000
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: f32, y: f32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  sx = splat.f32x4 x
  sy = splat.f32x4 y
  d0 = fmul x, y
  d1 = fadd d0, x
  u = vbxor.i32x4 acc, sx
  w = viadd.i32x4 u, sy
  s = viadd.i32x4 v, w
  x2 = extractlane.f32x4 v, 2
  y2 = extractlane.f32x4 v, 1
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 0
  r2 = bitcast.f32 r
  return r2
}
"#;
        // Before `dce`, `x` has three uses and stays scalar.
        let early = carried(src, &["slp", "carry_lanes", "dce"], &[1, 2, 7, 40]);
        assert_eq!(kinds(&early, early.layout[2]), (2, 2, 0), "{early}");
        let f = carried(src, &["slp", "dce", "carry_lanes", "dce"], &[1, 2, 7, 40]);
        let (h, b) = (f.layout[1], f.layout[2]);
        assert_eq!(kinds(&f, b), (0, 0, 2), "{f}");
        let tys: Vec<_> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        assert_eq!(tys, [Type::I64, Type::V128, Type::V128], "{f}");
    }

    /// A bitcast result may also feed scalar operations (some go dead only
    /// after DCE); only the splat is rewritten, so it stays carried.
    #[test]
    fn carried_lane_keeps_other_uses_of_its_bitcast() {
        let src = r#"
func @f(i64) -> i32 export {
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = fconst.f32 0x40a00000
  b = fconst.f32 0x447a0000
  k = vconst 0x1122334455667788, 0x99aabbccddeeff00
  init = vconst 0, 0
  jump block1(zero, a, b, init)
block1(i: i64, x: f32, y: f32, acc: v128):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  v = vbxor.i32x4 acc, k
  xi = bitcast.i32 x
  yi = bitcast.i32 y
  sx = splat.i32x4 xi
  sy = splat.i32x4 yi
  isum = iadd xi, yi
  sumf = bitcast.f32 isum
  fv = splat.f32x4 sumf
  u = vbxor.i32x4 acc, sx
  w = viadd.i32x4 u, sy
  t = viadd.i32x4 w, fv
  s = viadd.i32x4 v, t
  v2 = extractlane.i32x4 v, 2
  x2 = bitcast.f32 v2
  v3 = extractlane.i32x4 v, 1
  y2 = bitcast.f32 v3
  next = iadd i, one
  jump block1(next, x2, y2, s)
block3:
  r = extractlane.i32x4 acc, 0
  return r
}
"#;
        let f = carried(src, &["slp", "dce", "carry_lanes", "dce"], &[1, 2, 7, 40]);
        let b = f.layout[2];
        // The shared-bitcast scalar splat stays; the two lane splats become
        // broadcasts of carried parameters. Their scalar uses keep the old
        // scalar parameters and lane extracts alive.
        assert_eq!(kinds(&f, b), (1, 2, 2), "{f}");
    }

    #[test]
    fn slp_packs_f32x4_clamp_and_i32x4_compound_mask_select() {
        let src = r#"
func @clamp4(i64, i64, f32, f32) local {
  noalias_args 0 1
block0(dst: i64, src: i64, lo: f32, hi: f32):
  x0 = load.f32 notrap src
  lt0 = fcmp lt x0, lo
  gt0 = fcmp gt x0, hi
  s0 = select gt0, hi, x0
  r0 = select lt0, lo, s0
  store notrap r0, dst
  x1 = load.f32 notrap src+4
  lt1 = fcmp lt x1, lo
  gt1 = fcmp gt x1, hi
  s1 = select gt1, hi, x1
  r1 = select lt1, lo, s1
  store notrap r1, dst+4
  x2 = load.f32 notrap src+8
  lt2 = fcmp lt x2, lo
  gt2 = fcmp gt x2, hi
  s2 = select gt2, hi, x2
  r2 = select lt2, lo, s2
  store notrap r2, dst+8
  x3 = load.f32 notrap src+12
  lt3 = fcmp lt x3, lo
  gt3 = fcmp gt x3, hi
  s3 = select gt3, hi, x3
  r3 = select lt3, lo, s3
  store notrap r3, dst+12
  return
}
func @drive(f32, f32, f32, f32, f32, f32) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(a0: f32, a1: f32, a2: f32, a3: f32, lo: f32, hi: f32):
  d = stack_addr ss0
  s = stack_addr ss1
  store a0, s
  store a1, s+4
  store a2, s+8
  store a3, s+12
  call @clamp4(d, s, lo, hi)
  w0 = load.i64 d
  w1 = load.i64 d+8
  res = bxor w0, w1
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("clamp4").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let text = format!("{f}");
        assert!(text.contains("vfcmp.f32x4") && text.contains("vselect"), "{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        let cases = [
            [-5.0f32, 0.0, 0.5, 10.0, 0.0, 1.0],
            [-0.0, 0.0, f32::NAN, f32::INFINITY, -0.0, 1.0],
            [f32::NEG_INFINITY, f32::NAN, 1.0, -1.0, 0.0, 0.0],
        ];
        for c in cases {
            let args: Vec<Val> = c.iter().map(|x| Val::new(Type::F32, x.to_bits() as u128)).collect();
            check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&m, drive, &args, 500)).unwrap();
        }
    }

    #[test]
    fn slp_packs_straight_line_dot_and_preserves_float_associativity() {
        // Left-linear f32 dot `(((p0 + p1) + p2) + p3)` packs bit-exact to `vreduce_fadd.f32x4`,
        // while balanced `(p0 + p1) + (p2 + p3)` must NOT be reassociated.
        let left_linear = r#"
func @dot4(i64, i64) -> f32 local {
  noalias_args 0 1
block0(a: i64, b: i64):
  a0 = load.f32 notrap a
  b0 = load.f32 notrap b
  p0 = fmul a0, b0
  a1 = load.f32 notrap a+4
  b1 = load.f32 notrap b+4
  p1 = fmul a1, b1
  s1 = fadd p0, p1
  a2 = load.f32 notrap a+8
  b2 = load.f32 notrap b+8
  p2 = fmul a2, b2
  s2 = fadd s1, p2
  a3 = load.f32 notrap a+12
  b3 = load.f32 notrap b+12
  p3 = fmul a3, b3
  s3 = fadd s2, p3
  return s3
}
func @drive(f32, f32, f32, f32, f32, f32, f32, f32) -> i32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(a0: f32, a1: f32, a2: f32, a3: f32, b0: f32, b1: f32, b2: f32, b3: f32):
  pa = stack_addr ss0
  pb = stack_addr ss1
  store a0, pa
  store a1, pa+4
  store a2, pa+8
  store a3, pa+12
  store b0, pb
  store b1, pb+4
  store b2, pb+8
  store b3, pb+12
  r = call @dot4(pa, pb)
  bits = bitcast.i32 r
  return bits
}
"#;
        let orig = parse_module(left_linear).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("dot4").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(crate::pipeline_late(crate::OptLevel::O2), m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = format!("{}", m.body(id).unwrap());
        assert!(text.contains("vfmul.f32x4") && text.contains("vreduce_fadd.f32x4"), "{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        // Catastrophic cancellation: `((1e20 + -1e20) + 1.0) + 2.0 == 3.0` (reassociation would lose 1.0!).
        for vals in [
            [1e20f32, -1e20, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1e20, -1e20, 2.0, 1.0, 1.0, 1.0, 1.0],
            [-0.0, -0.0, -0.0, -0.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, f32::NAN, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0],
        ] {
            let args: Vec<Val> = vals.iter().map(|x| Val::new(Type::F32, x.to_bits() as u128)).collect();
            check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&m, drive, &args, 500)).unwrap();
        }

        // Balanced float tree `(p0 + p1) + (p2 + p3)` must NOT be reassociated into `vreduce_fadd.f32x4`.
        let balanced = left_linear.replace("  s2 = fadd s1, p2\n", "").replace("  s3 = fadd s2, p3\n", "  s2 = fadd p2, p3\n  s3 = fadd s1, s2\n");
        let mut mb = parse_module(&balanced).unwrap();
        verify_module(&mb).unwrap();
        let idb = mb.decls.func_by_name("dot4").unwrap();
        let cxb = crate::PassCtx { decls: &mb.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!crate::run_pass("slp", mb.bodies[idb.index()].as_mut().unwrap(), &cxb));
    }

    #[test]
    fn slp_packs_i32x4_balanced_dot_and_uniform_mask_select() {
        let src = r#"
func @dot_i32(i64, i64) -> i32 local {
  noalias_args 0 1
block0(a: i64, b: i64):
  a0 = load.i32 notrap a
  b0 = load.i32 notrap b
  p0 = imul a0, b0
  a1 = load.i32 notrap a+4
  b1 = load.i32 notrap b+4
  p1 = imul a1, b1
  a2 = load.i32 notrap a+8
  b2 = load.i32 notrap b+8
  p2 = imul a2, b2
  a3 = load.i32 notrap a+12
  b3 = load.i32 notrap b+12
  p3 = imul a3, b3
  s01 = iadd p0, p1
  s23 = iadd p2, p3
  sum = iadd s01, s23
  return sum
}
func @sel_uniform(i64, i64, i64, i8) local {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64, flag: i8):
  a0 = load.i32 notrap a
  b0 = load.i32 notrap b
  r0 = select flag, a0, b0
  store notrap r0, dst
  a1 = load.i32 notrap a+4
  b1 = load.i32 notrap b+4
  r1 = select flag, a1, b1
  store notrap r1, dst+4
  a2 = load.i32 notrap a+8
  b2 = load.i32 notrap b+8
  r2 = select flag, a2, b2
  store notrap r2, dst+8
  a3 = load.i32 notrap a+12
  b3 = load.i32 notrap b+12
  r3 = select flag, a3, b3
  store notrap r3, dst+12
  return
}
func @drive(i8) -> i32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(flag: i8):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  c1 = iconst.i32 3
  c2 = iconst.i32 -5
  c3 = iconst.i32 7
  c4 = iconst.i32 11
  d1 = iconst.i32 2
  d2 = iconst.i32 4
  d3 = iconst.i32 -6
  d4 = iconst.i32 8
  store c1, a
  store c2, a+4
  store c3, a+8
  store c4, a+12
  store d1, b
  store d2, b+4
  store d3, b+8
  store d4, b+12
  call @sel_uniform(d, a, b, flag)
  r = call @dot_i32(d, b)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for name in ["dot_i32", "sel_uniform"] {
            let id = m.decls.func_by_name(name).unwrap();
            assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx), "{name} should SLP-pack");
        }
        verify_module(&m).unwrap();
        let dot_txt = format!("{}", m.body(m.decls.func_by_name("dot_i32").unwrap()).unwrap());
        assert!(dot_txt.contains("vimul.i32x4") && dot_txt.contains("vreduce_iadd.i32x4"), "{dot_txt}");
        let sel_txt = format!("{}", m.body(m.decls.func_by_name("sel_uniform").unwrap()).unwrap());
        assert!(sel_txt.contains("vselect"), "{sel_txt}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for flag in [0i8, 1, 2, -1] {
            check_refines(&run_outcome(&orig, drive, &[Val::i8(flag)], 500), &run_outcome(&m, drive, &[Val::i8(flag)], 500)).unwrap();
        }
    }

    /// Regression tests for strict 0/1 boolean provenance in `build_mask`.
    /// Scalar `select` tests `cond != 0`, so bitwise mask combinators
    /// (`band`/`bor`/`bxor` and `bxor m, 1` -> `vbnot`) are only sound when
    /// every operand is provably strictly `0` or `1`, and scalar `bnot` on a
    /// `0`/`1` `i8` is never logical negation (`~1 == 0xFE != 0`).
    #[test]
    fn slp_mask_bool01_provenance_regression() {
        const KERNEL: &str = r#"
func @k(i64, i64, i64, i64, i8) local {
  noalias_args 0 1 2 3
block0(dst: i64, a: i64, b: i64, c: i64, flags: i8):
  z = iconst.i32 0
  c0 = load.i32 notrap c
  k0 = icmp ne c0, z
  MASK0
  a0 = load.i32 notrap a
  b0 = load.i32 notrap b
  r0 = select m0, a0, b0
  store notrap r0, dst
  c1 = load.i32 notrap c+4
  k1 = icmp ne c1, z
  MASK1
  a1 = load.i32 notrap a+4
  b1 = load.i32 notrap b+4
  r1 = select m1, a1, b1
  store notrap r1, dst+4
  c2 = load.i32 notrap c+8
  k2 = icmp ne c2, z
  MASK2
  a2 = load.i32 notrap a+8
  b2 = load.i32 notrap b+8
  r2 = select m2, a2, b2
  store notrap r2, dst+8
  c3 = load.i32 notrap c+12
  k3 = icmp ne c3, z
  MASK3
  a3 = load.i32 notrap a+12
  b3 = load.i32 notrap b+12
  r3 = select m3, a3, b3
  store notrap r3, dst+12
  return
}
func @drive(i8) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
  ss3 = slot 16 align 16
block0(flags: i8):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  c = stack_addr ss3
  one = iconst.i32 1
  zero = iconst.i32 0
  ten = iconst.i32 10
  twenty = iconst.i32 20
  store ten, a
  store ten, a+4
  store ten, a+8
  store ten, a+12
  store twenty, b
  store twenty, b+4
  store twenty, b+8
  store twenty, b+12
  store one, c
  store zero, c+4
  store one, c+8
  store one, c+12
  call @k(d, a, b, c, flags)
  w0 = load.i64 d
  w1 = load.i64 d+8
  three = iconst.i64 3
  t = imul w0, three
  res = iadd t, w1
  return res
}
"#;

        let check_case = |label: &str, masks: [&str; 4], pipeline: bool, expect_vselect: bool| {
            let mut src = KERNEL.to_string();
            for (j, m) in masks.iter().enumerate() {
                src = src.replace(&format!("MASK{j}\n"), &format!("{m}\n"));
            }
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("k").unwrap();
            let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            if pipeline {
                crate::run_passes(crate::pipeline_late(crate::OptLevel::O2), m.bodies[id.index()].as_mut().unwrap(), &cx);
            } else {
                crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            }
            verify_module(&m).unwrap();
            let text = format!("{}", m.body(id).unwrap());
            if expect_vselect {
                assert!(text.contains("vselect"), "{label}: expected vselect:\n{text}");
            } else {
                assert!(!text.contains("vselect"), "{label}: must not pack non-0/1 mask:\n{text}");
            }
            let drive = orig.decls.func_by_name("drive").unwrap();
            for flags in [0i8, 1, 2, 3, -1] {
                let before = run_outcome(&orig, drive, &[Val::i8(flags)], 5000);
                let after = run_outcome(&m, drive, &[Val::i8(flags)], 5000);
                check_refines(&before, &after)
                    .unwrap_or_else(|e| panic!("{label} flags={flags}: {e}\n{text}"));
            }
        };

        // 1. `band` with non-boolean constant `2` (`(k & 2) != 0` is always false).
        check_case(
            "band_const_2",
            ["  two = iconst.i8 2\n  m0 = band k0, two", "  m1 = band k1, two", "  m2 = band k2, two", "  m3 = band k3, two"],
            false,
            false,
        );
        // 2. `band` with arbitrary runtime `i8` param `flags` (direct `slp`).
        check_case(
            "band_param_slp",
            ["  m0 = band k0, flags", "  m1 = band k1, flags", "  m2 = band k2, flags", "  m3 = band k3, flags"],
            false,
            false,
        );
        // 3. `band` with arbitrary runtime `i8` param `flags` through `pipeline_late(O2)`.
        check_case(
            "band_param_pipeline_late",
            ["  m0 = band k0, flags", "  m1 = band k1, flags", "  m2 = band k2, flags", "  m3 = band k3, flags"],
            true,
            false,
        );
        // 4. `icmp ne (band k_j, flags), 0` form through `pipeline_late(O2)`.
        check_case(
            "icmp_ne_band_param_pipeline_late",
            [
                "  zb = iconst.i8 0\n  t0 = band k0, flags\n  m0 = icmp ne t0, zb",
                "  t1 = band k1, flags\n  m1 = icmp ne t1, zb",
                "  t2 = band k2, flags\n  m2 = icmp ne t2, zb",
                "  t3 = band k3, flags\n  m3 = icmp ne t3, zb",
            ],
            true,
            false,
        );
        // 5. `bxor flags, 1` on non-boolean uniform `flags` (`2 ^ 1 = 3 != 0`).
        check_case(
            "bxor_one_nonbool_param",
            [
                "  one8 = iconst.i8 1\n  m0 = bxor flags, one8",
                "  m1 = bxor flags, one8",
                "  m2 = bxor flags, one8",
                "  m3 = bxor flags, one8",
            ],
            false,
            false,
        );
        // 6a. `bnot` on `0`/`1` boolean (`bnot(0) == 0xFF != 0`, `bnot(1) == 0xFE != 0`).
        check_case(
            "bnot_bool01",
            ["  m0 = bnot.i8 k0", "  m1 = bnot.i8 k1", "  m2 = bnot.i8 k2", "  m3 = bnot.i8 k3"],
            false,
            false,
        );
        // 6b. Positive controls: strictly `0`/`1` masks (cmp, bxor 1, uniform `flags & 1`) still pack cleanly.
        check_case(
            "pos_band_cmp",
            ["  m0 = band k0, k0", "  m1 = band k1, k1", "  m2 = band k2, k2", "  m3 = band k3, k3"],
            false,
            true,
        );
        check_case(
            "pos_bxor_one_rhs_cmp",
            [
                "  one8 = iconst.i8 1\n  m0 = bxor k0, one8",
                "  m1 = bxor k1, one8",
                "  m2 = bxor k2, one8",
                "  m3 = bxor k3, one8",
            ],
            false,
            true,
        );
        check_case(
            "pos_bxor_one_lhs_cmp",
            [
                "  one8 = iconst.i8 1\n  m0 = bxor one8, k0",
                "  m1 = bxor one8, k1",
                "  m2 = bxor one8, k2",
                "  m3 = bxor one8, k3",
            ],
            false,
            true,
        );
        check_case(
            "pos_band_uniform_masked_bool01",
            [
                "  one8 = iconst.i8 1\n  f1 = band flags, one8\n  m0 = band k0, f1",
                "  m1 = band k1, f1",
                "  m2 = band k2, f1",
                "  m3 = band k3, f1",
            ],
            false,
            true,
        );
    }

    /// Ensures a non-0/1 uniform `SplatMask(flags)` cached in `mask_memo` by a
    /// direct `select flags, ...` is never reused inside a bitwise `band` mask.
    #[test]
    fn slp_mask_memo_does_not_reuse_nonbool_splat_in_band() {
        let src = r#"
func @k(i64, i64, i64, i64, i64, i8) local {
  noalias_args 0 1 2 3 4
block0(dst1: i64, dst2: i64, a: i64, b: i64, c: i64, flags: i8):
  z = iconst.i32 0
  a0 = load.i32 notrap a
  b0 = load.i32 notrap b
  a1 = load.i32 notrap a+4
  b1 = load.i32 notrap b+4
  a2 = load.i32 notrap a+8
  b2 = load.i32 notrap b+8
  a3 = load.i32 notrap a+12
  b3 = load.i32 notrap b+12
  s0 = select flags, a0, b0
  store notrap s0, dst1
  s1 = select flags, a1, b1
  store notrap s1, dst1+4
  s2 = select flags, a2, b2
  store notrap s2, dst1+8
  s3 = select flags, a3, b3
  store notrap s3, dst1+12
  c0 = load.i32 notrap c
  k0 = icmp ne c0, z
  m0 = band k0, flags
  r0 = select m0, a0, b0
  store notrap r0, dst2
  c1 = load.i32 notrap c+4
  k1 = icmp ne c1, z
  m1 = band k1, flags
  r1 = select m1, a1, b1
  store notrap r1, dst2+4
  c2 = load.i32 notrap c+8
  k2 = icmp ne c2, z
  m2 = band k2, flags
  r2 = select m2, a2, b2
  store notrap r2, dst2+8
  c3 = load.i32 notrap c+12
  k3 = icmp ne c3, z
  m3 = band k3, flags
  r3 = select m3, a3, b3
  store notrap r3, dst2+12
  return
}
func @drive(i8) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
  ss3 = slot 16 align 16
  ss4 = slot 16 align 16
block0(flags: i8):
  d1 = stack_addr ss0
  d2 = stack_addr ss1
  a = stack_addr ss2
  b = stack_addr ss3
  c = stack_addr ss4
  one = iconst.i32 1
  zero = iconst.i32 0
  ten = iconst.i32 10
  twenty = iconst.i32 20
  store ten, a
  store ten, a+4
  store ten, a+8
  store ten, a+12
  store twenty, b
  store twenty, b+4
  store twenty, b+8
  store twenty, b+12
  store one, c
  store zero, c+4
  store one, c+8
  store one, c+12
  call @k(d1, d2, a, b, c, flags)
  x0 = load.i64 d1
  x1 = load.i64 d1+8
  y0 = load.i64 d2
  y1 = load.i64 d2+8
  p0 = iadd x0, x1
  p1 = iadd y0, y1
  three = iconst.i64 3
  t = imul p0, three
  res = iadd t, p1
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("k").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = format!("{}", m.body(id).unwrap());
        assert_eq!(text.matches("vselect").count(), 1, "only direct uniform select should pack:\n{text}");
        let drive = orig.decls.func_by_name("drive").unwrap();
        for flags in [0i8, 1, 2, 3, -1] {
            check_refines(&run_outcome(&orig, drive, &[Val::i8(flags)], 5000), &run_outcome(&m, drive, &[Val::i8(flags)], 5000))
                .unwrap_or_else(|e| panic!("flags={flags}: {e}\n{text}"));
        }
    }

    #[test]
    fn slp_packs_vec4_f32_clamp_through_i64_packed_stores() {
        let src = r#"
func @clamp_vec4(i64, i64, f32, f32) local {
  ro_args 1 16
  noalias_args 0 1
block0(dst: i64, src: i64, lo: f32, hi: f32):
  x0 = load.f32 notrap src
  x1 = load.f32 notrap src+4
  x2 = load.f32 notrap src+8
  x3 = load.f32 notrap src+12
  lt0 = fcmp lt x0, lo
  gt0 = fcmp gt x0, hi
  h0 = select gt0, hi, x0
  r0 = select lt0, lo, h0
  lt1 = fcmp lt x1, lo
  gt1 = fcmp gt x1, hi
  h1 = select gt1, hi, x1
  r1 = select lt1, lo, h1
  lt2 = fcmp lt x2, lo
  gt2 = fcmp gt x2, hi
  h2 = select gt2, hi, x2
  r2 = select lt2, lo, h2
  lt3 = fcmp lt x3, lo
  gt3 = fcmp gt x3, hi
  h3 = select gt3, hi, x3
  r3 = select lt3, lo, h3
  s32 = iconst.i64 32
  b0 = bitcast.i32 r0
  e0 = uext.i64 b0
  b1 = bitcast.i32 r1
  e1 = uext.i64 b1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  b2 = bitcast.i32 r2
  e2 = uext.i64 b2
  b3 = bitcast.i32 r3
  e3 = uext.i64 b3
  sh3 = ishl e3, s32
  p1 = bor sh3, e2
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
func @drive(f32, f32, f32, f32, f32, f32) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(a0: f32, a1: f32, a2: f32, a3: f32, lo: f32, hi: f32):
  d = stack_addr ss0
  s = stack_addr ss1
  store a0, s
  store a1, s+4
  store a2, s+8
  store a3, s+12
  call @clamp_vec4(d, s, lo, hi)
  w0 = load.i64 d
  w1 = load.i64 d+8
  k = iconst.i64 131
  t = imul w0, k
  res = bxor t, w1
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("clamp_vec4").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "packed i64 Vec4 clamp should SLP-vectorize:\n{f}");
        assert_eq!(
            f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })).count(),
            1,
            "expected 1 v128 load:\n{f}"
        );
        assert_eq!(
            f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)).count(),
            1,
            "expected 1 v128 store:\n{f}"
        );
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Fcmp { .. } | InstData::Select { .. })), "expected 0 scalar FP ops:\n{f}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for case in [
            [-1.0f32, 0.5, 2.0, 0.25, 0.0, 1.0],
            [-0.0, 0.0, f32::NAN, f32::INFINITY, -0.0, 1.0],
            [f32::NEG_INFINITY, f32::NAN, -0.0, 0.0, 0.0, 1.0],
        ] {
            let args: Vec<Val> = case.iter().map(|&x| Val::new(Type::F32, x.to_bits() as u128)).collect();
            check_refines(&run_outcome(&orig, drive, &args, 1000), &run_outcome(&m, drive, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn slp_packs_vec4_i32_from_i64_packed_loads_and_stores() {
        let src = r#"
func @add_vec4i(i64, i64, i64) local {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  s32 = iconst.i64 32
  a01 = load.i64 notrap a
  a23 = load.i64 notrap a+8
  b01 = load.i64 notrap b
  b23 = load.i64 notrap b+8
  a0 = trunc.i32 a01
  a1s = ushr a01, s32
  a1 = trunc.i32 a1s
  a2 = trunc.i32 a23
  a3s = sshr a23, s32
  a3 = trunc.i32 a3s
  b0 = trunc.i32 b01
  b1s = ushr b01, s32
  b1 = trunc.i32 b1s
  b2 = trunc.i32 b23
  b3s = ushr b23, s32
  b3 = trunc.i32 b3s
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = sext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  mask32 = iconst.i64 4294967295
  s2 = sext.i64 r2
  e2 = band s2, mask32
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = iadd sh3, e2
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
func @drive(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(a01: i64, a23: i64, b01: i64, b23: i64):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  store a01, a
  store a23, a+8
  store b01, b
  store b23, b+8
  call @add_vec4i(d, a, b)
  w0 = load.i64 d
  w1 = load.i64 d+8
  k = iconst.i64 17
  t = imul w0, k
  res = bxor t, w1
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("add_vec4i").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "packed i64 Vec4i loads+stores should vectorize:\n{f}");
        assert_eq!(
            f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })).count(),
            2,
            "expected 2 v128 loads:\n{f}"
        );
        assert_eq!(
            f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)).count(),
            1,
            "expected 1 v128 store:\n{f}"
        );
        assert!(format!("{f}").contains("viadd.i32x4"), "{f}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for args in [
            [0x0000_0002_0000_0001u64, 0x0000_0004_0000_0003, 0x0000_0006_0000_0005, 0x0000_0008_0000_0007],
            [0xffff_ffff_8000_0000u64, 0x7fff_ffff_ffff_fffe, 0x0000_0001_ffff_ffff, 0x8000_0000_0000_0002],
        ] {
            let vals: Vec<Val> = args.iter().map(|&x| Val::i64(x as i64)).collect();
            check_refines(&run_outcome(&orig, drive, &vals, 1000), &run_outcome(&m, drive, &vals, 1000)).unwrap();
        }
    }

    #[test]
    fn slp_packs_i128_load_and_store_unpack() {
        let flat = r#"
func @add_i128(i64, i64, i64) local {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  c32 = iconst.i128 32
  c64 = iconst.i128 64
  c96 = iconst.i128 96
  s32 = iconst.i64 32
  wa = load.i128 notrap a
  wb = load.i128 notrap b
  a0 = trunc.i32 wa
  a1s = ushr wa, c32
  a1 = trunc.i32 a1s
  a2s = ushr wa, c64
  a2 = trunc.i32 a2s
  a3s = ushr wa, c96
  a3 = trunc.i32 a3s
  b0 = trunc.i32 wb
  b1s = ushr wb, c32
  b1 = trunc.i32 b1s
  b2s = ushr wb, c64
  b2 = trunc.i32 b2s
  b3s = ushr wb, c96
  b3 = trunc.i32 b3s
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  lo = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  hi = bor e2, sh3
  lo128 = uext.i128 lo
  hi128 = uext.i128 hi
  hish = ishl hi128, c64
  out = bor lo128, hish
  store notrap out, dst
  return
}
func @drive(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(a01: i64, a23: i64, b01: i64, b23: i64):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  store a01, a
  store a23, a+8
  store b01, b
  store b23, b+8
  call @add_i128(d, a, b)
  w0 = load.i64 d
  w1 = load.i64 d+8
  res = bxor w0, w1
  return res
}
"#;
        let orig = parse_module(flat).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("add_i128").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "packed i128 load+store should vectorize:\n{f}");
        assert_eq!(
            f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })).count(),
            2,
            "expected 2 v128 loads:\n{f}"
        );
        assert_eq!(
            f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)).count(),
            1,
            "expected 1 v128 store:\n{f}"
        );
        let drive = orig.decls.func_by_name("drive").unwrap();
        let vals = [0x0000_0002_ffff_ffffu64, 0x8000_0000_0000_0003, 0x0000_0006_0000_0005, 0x7fff_ffff_0000_0007]
            .map(|x| Val::i64(x as i64));
        check_refines(&run_outcome(&orig, drive, &vals, 1000), &run_outcome(&m, drive, &vals, 1000)).unwrap();
    }

    #[test]
    fn slp_packs_return_of_packed_i64_and_f64_pairs() {
        let src = r#"
func @add_vec4i_val(i64, i64, i64, i64) -> i64, i64 export {
block0(a01: i64, a23: i64, b01: i64, b23: i64):
  s32 = iconst.i64 32
  a0 = trunc.i32 a01
  b0 = trunc.i32 b01
  r0 = iadd a0, b0
  a1s = ushr a01, s32
  a1 = trunc.i32 a1s
  b1s = ushr b01, s32
  b1 = trunc.i32 b1s
  r1 = iadd a1, b1
  a2 = trunc.i32 a23
  b2 = trunc.i32 b23
  r2 = iadd a2, b2
  a3s = ushr a23, s32
  a3 = trunc.i32 a3s
  b3s = ushr b23, s32
  b3 = trunc.i32 b3s
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  return p0, p1
}
func @add_vec4f_ret_i64(i64, i64, i64, i64) -> i64, i64 export {
block0(a01: i64, a23: i64, b01: i64, b23: i64):
  s32 = iconst.i64 32
  at0 = trunc.i32 a01
  a0 = bitcast.f32 at0
  bt0 = trunc.i32 b01
  b0 = bitcast.f32 bt0
  r0 = fadd a0, b0
  a1s = ushr a01, s32
  at1 = trunc.i32 a1s
  a1 = bitcast.f32 at1
  b1s = ushr b01, s32
  bt1 = trunc.i32 b1s
  b1 = bitcast.f32 bt1
  r1 = fadd a1, b1
  at2 = trunc.i32 a23
  a2 = bitcast.f32 at2
  bt2 = trunc.i32 b23
  b2 = bitcast.f32 bt2
  r2 = fadd a2, b2
  a3s = ushr a23, s32
  at3 = trunc.i32 a3s
  a3 = bitcast.f32 at3
  b3s = ushr b23, s32
  bt3 = trunc.i32 b3s
  b3 = bitcast.f32 bt3
  r3 = fadd a3, b3
  rb0 = bitcast.i32 r0
  e0 = uext.i64 rb0
  rb1 = bitcast.i32 r1
  e1 = uext.i64 rb1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  rb2 = bitcast.i32 r2
  e2 = uext.i64 rb2
  rb3 = bitcast.i32 r3
  e3 = uext.i64 rb3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  return p0, p1
}
func @clamp_vec4_sysv(f64, f64, f32, f32) -> f64, f64 export {
block0(v0: f64, v1: f64, lo: f32, hi: f32):
  s32 = iconst.i64 32
  w0 = bitcast.i64 v0
  w1 = bitcast.i64 v1
  t0 = trunc.i32 w0
  x0 = bitcast.f32 t0
  lt0 = fcmp lt x0, lo
  gt0 = fcmp gt x0, hi
  h0 = select gt0, hi, x0
  r0 = select lt0, lo, h0
  s1 = ushr w0, s32
  t1 = trunc.i32 s1
  x1 = bitcast.f32 t1
  lt1 = fcmp lt x1, lo
  gt1 = fcmp gt x1, hi
  h1 = select gt1, hi, x1
  r1 = select lt1, lo, h1
  t2 = trunc.i32 w1
  x2 = bitcast.f32 t2
  lt2 = fcmp lt x2, lo
  gt2 = fcmp gt x2, hi
  h2 = select gt2, hi, x2
  r2 = select lt2, lo, h2
  s3 = ushr w1, s32
  t3 = trunc.i32 s3
  x3 = bitcast.f32 t3
  lt3 = fcmp lt x3, lo
  gt3 = fcmp gt x3, hi
  h3 = select gt3, hi, x3
  r3 = select lt3, lo, h3
  b0 = bitcast.i32 r0
  e0 = uext.i64 b0
  b1 = bitcast.i32 r1
  e1 = uext.i64 b1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  b2 = bitcast.i32 r2
  e2 = uext.i64 b2
  b3 = bitcast.i32 r3
  e3 = uext.i64 b3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  out0 = bitcast.f64 p0
  out1 = bitcast.f64 p1
  return out0, out1
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        // Pure integer GPR-to-GPR return stays scalar to avoid GPR<->SIMD round-trip latency.
        let id_i = m.decls.func_by_name("add_vec4i_val").unwrap();
        let changed_i = crate::run_pass("slp", m.bodies[id_i.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        assert!(!changed_i, "pure integer GPR-to-GPR return should stay scalar:\n{}", m.body(id_i).unwrap());

        for name in ["add_vec4f_ret_i64", "clamp_vec4_sysv"] {
            let id = m.decls.func_by_name(name).unwrap();
            let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            assert!(changed, "{name} should SLP-vectorize:\n{f}");
            let text = format!("{f}");
            assert!(text.contains("extractlane"), "{name} expected extractlane:\n{text}");
            assert!(!text.contains("trunc.i32") && !text.contains("bor "), "{name} should eliminate pack/unpack:\n{text}");
        }
        let id_fi = orig.decls.func_by_name("add_vec4f_ret_i64").unwrap();
        let pack_i64 = |a: f32, b: f32| Val::i64(((a.to_bits() as u64) | ((b.to_bits() as u64) << 32)) as i64);
        let fiargs = [pack_i64(1.5, -2.25), pack_i64(3.0, 0.5), pack_i64(-0.5, 4.25), pack_i64(1.0, -0.5)];
        check_refines(&run_outcome(&orig, id_fi, &fiargs, 500), &run_outcome(&m, id_fi, &fiargs, 500)).unwrap();

        let id_f = orig.decls.func_by_name("clamp_vec4_sysv").unwrap();
        let pack_f64 = |a: f32, b: f32| Val::new(Type::F64, (a.to_bits() as u128) | ((b.to_bits() as u128) << 32));
        for (a, b, c, d, lo, hi) in [
            (-1.0f32, 0.5, 2.0, 0.25, 0.0f32, 1.0f32),
            (-0.0, f32::NAN, f32::INFINITY, 0.0, -0.0, 1.0),
        ] {
            let fargs = [
                pack_f64(a, b),
                pack_f64(c, d),
                Val::new(Type::F32, lo.to_bits() as u128),
                Val::new(Type::F32, hi.to_bits() as u128),
            ];
            check_refines(&run_outcome(&orig, id_f, &fargs, 500), &run_outcome(&m, id_f, &fargs, 500)).unwrap();
        }
    }

    #[test]
    fn slp_packed_i64_negative_soundness_cases() {
        // 1. Bare `sext.i64` in low half corrupts high 32 bits for negative values: must NOT pack.
        let sext_lo = r#"
func @bad_sext(i64, i64, i64) local {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  s32 = iconst.i64 32
  a0 = load.i32 notrap a
  a1 = load.i32 notrap a+4
  a2 = load.i32 notrap a+8
  a3 = load.i32 notrap a+12
  b0 = load.i32 notrap b
  b1 = load.i32 notrap b+4
  b2 = load.i32 notrap b+8
  b3 = load.i32 notrap b+12
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = sext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = sext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
func @drive(i32, i32) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(x: i32, y: i32):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  store x, a
  store y, a+4
  store x, a+8
  store y, a+12
  store y, b
  store x, b+4
  store y, b+8
  store x, b+12
  call @bad_sext(d, a, b)
  w0 = load.i64 d
  w1 = load.i64 d+8
  res = iadd w0, w1
  return res
}
"#;
        // 2. Wrong shift amount (16 instead of 32): must NOT pack.
        let wrong_shift = sext_lo.replace("iconst.i64 32", "iconst.i64 16").replace("sext.i64", "uext.i64");
        // 3. Overlapping store offsets (`dst+0` and `dst+4`): must NOT pack.
        let overlap_store = sext_lo.replace("sext.i64", "uext.i64").replace("dst+8", "dst+4");
        // 4. Volatile store: must NOT pack.
        let volatile_store = sext_lo.replace("sext.i64", "uext.i64").replace("store notrap p0, dst", "store volatile p0, dst");
        // 5. Aliasing load between the two `store.i64`s: must NOT pack.
        let alias_between_stores = r#"
func @bad_sext(i64, i64, i64) local {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  s32 = iconst.i64 32
  a0 = load.i32 notrap a
  a1 = load.i32 notrap a+4
  a2 = load.i32 notrap a+8
  a3 = load.i32 notrap a+12
  b0 = load.i32 notrap b
  b1 = load.i32 notrap b+4
  b2 = load.i32 notrap b+8
  b3 = load.i32 notrap b+12
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  store notrap p0, dst
  mid = load.i32 notrap dst+4
  r2m = iadd r2, mid
  e2 = uext.i64 r2m
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  store notrap p1, dst+8
  return
}
func @drive(i32, i32) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(x: i32, y: i32):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  store x, a
  store y, a+4
  store x, a+8
  store y, a+12
  store y, b
  store x, b+4
  store y, b+8
  store x, b+12
  call @bad_sext(d, a, b)
  w0 = load.i64 d
  w1 = load.i64 d+8
  res = iadd w0, w1
  return res
}
"#;
        for (label, src) in [
            ("sext_lo", sext_lo),
            ("wrong_shift", wrong_shift.as_str()),
            ("overlap_store", overlap_store.as_str()),
            ("volatile_store", volatile_store.as_str()),
            ("alias_between_stores", alias_between_stores),
        ] {
            let orig = parse_module(src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("bad_sext").unwrap();
            let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            assert!(
                !f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)),
                "{label}: must not emit v128 store:\n{f}"
            );
            let drive = orig.decls.func_by_name("drive").unwrap();
            for (x, y) in [(-5i32, 3i32), (1, -2), (i32::MIN, 7)] {
                check_refines(
                    &run_outcome(&orig, drive, &[Val::i32(x), Val::i32(y)], 1000),
                    &run_outcome(&m, drive, &[Val::i32(x), Val::i32(y)], 1000),
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            }
        }

        // 6. Aliasing store between two unpacked `load.i64`s: must NOT merge loads.
        let alias_between_loads = r#"
func @alias_ld(i64, i64, i32) local {
  noalias_args 0 1
block0(dst: i64, src: i64, k: i32):
  s32 = iconst.i64 32
  w0 = load.i64 notrap src
  store notrap k, src+12
  w1 = load.i64 notrap src+8
  a0 = trunc.i32 w0
  a1s = ushr w0, s32
  a1 = trunc.i32 a1s
  a2 = trunc.i32 w1
  a3s = ushr w1, s32
  a3 = trunc.i32 a3s
  r0 = iadd a0, k
  r1 = iadd a1, k
  r2 = iadd a2, k
  r3 = iadd a3, k
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  store notrap p0, dst
  store notrap p1, dst+8
  return
}
func @drive(i32) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(k: i32):
  d = stack_addr ss0
  s = stack_addr ss1
  c0 = iconst.i64 0x0000000200000001
  c1 = iconst.i64 0x0000000400000003
  store c0, s
  store c1, s+8
  call @alias_ld(d, s, k)
  w0 = load.i64 d
  w1 = load.i64 d+8
  res = bxor w0, w1
  return res
}
"#;
        let orig = parse_module(alias_between_loads).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("alias_ld").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
            "alias_between_loads must not merge loads across intervening store:\n{f}"
        );
        let drive = orig.decls.func_by_name("drive").unwrap();
        for k in [0i32, 9, -7] {
            check_refines(&run_outcome(&orig, drive, &[Val::i32(k)], 1000), &run_outcome(&m, drive, &[Val::i32(k)], 1000)).unwrap();
        }

        // 7. Packed `i64` store value also has an external use (returned): must stay sound.
        let shared_pack = r#"
func @shared_pack(i64, i64, i64) -> i64 local {
  noalias_args 0 1 2
block0(dst: i64, a: i64, b: i64):
  s32 = iconst.i64 32
  a0 = load.i32 notrap a
  a1 = load.i32 notrap a+4
  a2 = load.i32 notrap a+8
  a3 = load.i32 notrap a+12
  b0 = load.i32 notrap b
  b1 = load.i32 notrap b+4
  b2 = load.i32 notrap b+8
  b3 = load.i32 notrap b+12
  r0 = iadd a0, b0
  r1 = iadd a1, b1
  r2 = iadd a2, b2
  r3 = iadd a3, b3
  e0 = uext.i64 r0
  e1 = uext.i64 r1
  sh1 = ishl e1, s32
  p0 = bor e0, sh1
  e2 = uext.i64 r2
  e3 = uext.i64 r3
  sh3 = ishl e3, s32
  p1 = bor e2, sh3
  store notrap p0, dst
  store notrap p1, dst+8
  return p0
}
func @drive(i32, i32) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(x: i32, y: i32):
  d = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  store x, a
  store y, a+4
  store x, a+8
  store y, a+12
  store y, b
  store x, b+4
  store y, b+8
  store x, b+12
  ret = call @shared_pack(d, a, b)
  w0 = load.i64 d
  w1 = load.i64 d+8
  t = bxor w0, w1
  res = iadd t, ret
  return res
}
"#;
        let orig = parse_module(shared_pack).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("shared_pack").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let drive = orig.decls.func_by_name("drive").unwrap();
        for (x, y) in [(1i32, 2i32), (-10, 42)] {
            check_refines(
                &run_outcome(&orig, drive, &[Val::i32(x), Val::i32(y)], 1000),
                &run_outcome(&m, drive, &[Val::i32(x), Val::i32(y)], 1000),
            )
            .unwrap();
        }
    }

    #[test]
    fn slp_horizontal_reduce_preserves_lane_shape_across_unpack_and_bitcast() {
        // Regression tests for Root::Horizontal when the child node's element
        // type differs from the horizontal reduction's lane type:
        // - P1: iadd/smax/umin over 4x i32 halves unpacked from two load.i64
        // - P2: fadd/fmax over 4x f32 halves unpacked via bitcast.f32 from two load.i64
        // - P16: iadd over bitcast.i32 of four load.f32 (f32x4 -> i32x4)
        // - P18: iadd and fadd over 4x 32-bit halves unpacked from two f64 args (f64x2 -> i32x4 / f32x4)
        // - i32x4 -> f32x4 (fadd over bitcast.f32 of four load.i32)
        // - i128 -> i32x4 and i128 -> f32x4 (load.i128 and i128 arg)
        let src = r#"
func @p1_sum_halves_i64_loads(i64) -> i32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  a0 = trunc.i32 w0
  h0 = ushr w0, s32
  a1 = trunc.i32 h0
  a2 = trunc.i32 w1
  h1 = ushr w1, s32
  a3 = trunc.i32 h1
  t0 = iadd a0, a1
  t1 = iadd t0, a2
  res = iadd t1, a3
  return res
}
func @p1_smax_halves_i64_loads(i64) -> i32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  a0 = trunc.i32 w0
  h0 = ushr w0, s32
  a1 = trunc.i32 h0
  a2 = trunc.i32 w1
  h1 = ushr w1, s32
  a3 = trunc.i32 h1
  t0 = smax a0, a1
  t1 = smax a2, a3
  res = smax t0, t1
  return res
}
func @p1_smin_halves_i64_loads(i64) -> i32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  a0 = trunc.i32 w0
  h0 = ushr w0, s32
  a1 = trunc.i32 h0
  a2 = trunc.i32 w1
  h1 = ushr w1, s32
  a3 = trunc.i32 h1
  t0 = smin a0, a1
  t1 = smin a2, a3
  res = smin t0, t1
  return res
}
func @p1_umin_halves_i64_loads(i64) -> i32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  a0 = trunc.i32 w0
  h0 = ushr w0, s32
  a1 = trunc.i32 h0
  a2 = trunc.i32 w1
  h1 = ushr w1, s32
  a3 = trunc.i32 h1
  t0 = umin a0, a1
  t1 = umin a2, a3
  res = umin t0, t1
  return res
}
func @p1_umax_halves_i64_loads(i64) -> i32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  a0 = trunc.i32 w0
  h0 = ushr w0, s32
  a1 = trunc.i32 h0
  a2 = trunc.i32 w1
  h1 = ushr w1, s32
  a3 = trunc.i32 h1
  t0 = umax a0, a1
  t1 = umax a2, a3
  res = umax t0, t1
  return res
}
func @p2_fadd_halves_i64_loads(i64) -> f32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  t0 = trunc.i32 w0
  a0 = bitcast.f32 t0
  h0 = ushr w0, s32
  t1 = trunc.i32 h0
  a1 = bitcast.f32 t1
  t2 = trunc.i32 w1
  a2 = bitcast.f32 t2
  h1 = ushr w1, s32
  t3 = trunc.i32 h1
  a3 = bitcast.f32 t3
  s0 = fadd a0, a1
  s1 = fadd s0, a2
  res = fadd s1, a3
  return res
}
func @p2_fmin_halves_i64_loads(i64) -> f32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  t0 = trunc.i32 w0
  a0 = bitcast.f32 t0
  h0 = ushr w0, s32
  t1 = trunc.i32 h0
  a1 = bitcast.f32 t1
  t2 = trunc.i32 w1
  a2 = bitcast.f32 t2
  h1 = ushr w1, s32
  t3 = trunc.i32 h1
  a3 = bitcast.f32 t3
  s0 = fmin a0, a1
  s1 = fmin s0, a2
  res = fmin s1, a3
  return res
}
func @p2_fmax_halves_i64_loads(i64) -> f32 export {
block0(p: i64):
  s32 = iconst.i64 32
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  t0 = trunc.i32 w0
  a0 = bitcast.f32 t0
  h0 = ushr w0, s32
  t1 = trunc.i32 h0
  a1 = bitcast.f32 t1
  t2 = trunc.i32 w1
  a2 = bitcast.f32 t2
  h1 = ushr w1, s32
  t3 = trunc.i32 h1
  a3 = bitcast.f32 t3
  s0 = fmax a0, a1
  s1 = fmax s0, a2
  res = fmax s1, a3
  return res
}
func @p16_iadd_bitcast_f32_loads(i64) -> i32 export {
block0(p: i64):
  x0 = load.f32 notrap p
  x1 = load.f32 notrap p+4
  x2 = load.f32 notrap p+8
  x3 = load.f32 notrap p+12
  a0 = bitcast.i32 x0
  a1 = bitcast.i32 x1
  a2 = bitcast.i32 x2
  a3 = bitcast.i32 x3
  t0 = iadd a0, a1
  t1 = iadd t0, a2
  res = iadd t1, a3
  return res
}
func @fadd_bitcast_i32_loads(i64) -> f32 export {
block0(p: i64):
  x0 = load.i32 notrap p
  x1 = load.i32 notrap p+4
  x2 = load.i32 notrap p+8
  x3 = load.i32 notrap p+12
  a0 = bitcast.f32 x0
  a1 = bitcast.f32 x1
  a2 = bitcast.f32 x2
  a3 = bitcast.f32 x3
  s0 = fadd a0, a1
  s1 = fadd s0, a2
  res = fadd s1, a3
  return res
}
func @p18_iadd_f64_args(f64, f64) -> i32 export {
block0(v0: f64, v1: f64):
  s32 = iconst.i64 32
  w0 = bitcast.i64 v0
  w1 = bitcast.i64 v1
  a0 = trunc.i32 w0
  h0 = ushr w0, s32
  a1 = trunc.i32 h0
  a2 = trunc.i32 w1
  h1 = ushr w1, s32
  a3 = trunc.i32 h1
  t0 = iadd a0, a1
  t1 = iadd t0, a2
  res = iadd t1, a3
  return res
}
func @p18_fadd_f64_args(f64, f64) -> f32 export {
block0(v0: f64, v1: f64):
  s32 = iconst.i64 32
  w0 = bitcast.i64 v0
  w1 = bitcast.i64 v1
  t0 = trunc.i32 w0
  a0 = bitcast.f32 t0
  h0 = ushr w0, s32
  t1 = trunc.i32 h0
  a1 = bitcast.f32 t1
  t2 = trunc.i32 w1
  a2 = bitcast.f32 t2
  h1 = ushr w1, s32
  t3 = trunc.i32 h1
  a3 = bitcast.f32 t3
  s0 = fadd a0, a1
  s1 = fadd s0, a2
  res = fadd s1, a3
  return res
}
func @i128_arg_iadd_i32x4(i128) -> i32 export {
block0(w: i128):
  c32 = iconst.i128 32
  c64 = iconst.i128 64
  c96 = iconst.i128 96
  a0 = trunc.i32 w
  s1 = ushr w, c32
  a1 = trunc.i32 s1
  s2 = ushr w, c64
  a2 = trunc.i32 s2
  s3 = ushr w, c96
  a3 = trunc.i32 s3
  t0 = iadd a0, a1
  t1 = iadd t0, a2
  res = iadd t1, a3
  return res
}
func @i128_load_fadd_f32x4(i64) -> f32 export {
block0(p: i64):
  c32 = iconst.i128 32
  c64 = iconst.i128 64
  c96 = iconst.i128 96
  w = load.i128 notrap p
  t0 = trunc.i32 w
  a0 = bitcast.f32 t0
  s1 = ushr w, c32
  t1 = trunc.i32 s1
  a1 = bitcast.f32 t1
  s2 = ushr w, c64
  t2 = trunc.i32 s2
  a2 = bitcast.f32 t2
  s3 = ushr w, c96
  t3 = trunc.i32 s3
  a3 = bitcast.f32 t3
  r0 = fadd a0, a1
  r1 = fadd r0, a2
  res = fadd r1, a3
  return res
}
func @drive_mem_i32(i64, i64, i32) -> i32 export {
  ss0 = slot 16 align 16
block0(w0: i64, w1: i64, which: i32):
  p = stack_addr ss0
  store w0, p
  store w1, p+8
  c0 = iconst.i32 0
  k0 = icmp eq which, c0
  brif k0, block1, block2
block1:
  r0 = call @p1_sum_halves_i64_loads(p)
  return r0
block2:
  c1 = iconst.i32 1
  k1 = icmp eq which, c1
  brif k1, block3, block4
block3:
  r1 = call @p1_smax_halves_i64_loads(p)
  return r1
block4:
  c2 = iconst.i32 2
  k2 = icmp eq which, c2
  brif k2, block5, block6
block5:
  r2 = call @p16_iadd_bitcast_f32_loads(p)
  return r2
block6:
  c3 = iconst.i32 3
  k3 = icmp eq which, c3
  brif k3, block7, block8
block7:
  r3 = call @p1_smin_halves_i64_loads(p)
  return r3
block8:
  c4 = iconst.i32 4
  k4 = icmp eq which, c4
  brif k4, block9, block10
block9:
  r4 = call @p1_umin_halves_i64_loads(p)
  return r4
block10:
  r5 = call @p1_umax_halves_i64_loads(p)
  return r5
}
func @drive_mem_f32(i64, i64, i32) -> f32 export {
  ss0 = slot 16 align 16
block0(w0: i64, w1: i64, which: i32):
  p = stack_addr ss0
  store w0, p
  store w1, p+8
  c0 = iconst.i32 0
  k0 = icmp eq which, c0
  brif k0, block1, block2
block1:
  r0 = call @p2_fadd_halves_i64_loads(p)
  return r0
block2:
  c1 = iconst.i32 1
  k1 = icmp eq which, c1
  brif k1, block3, block4
block3:
  r1 = call @p2_fmin_halves_i64_loads(p)
  return r1
block4:
  c2 = iconst.i32 2
  k2 = icmp eq which, c2
  brif k2, block5, block6
block5:
  r2 = call @fadd_bitcast_i32_loads(p)
  return r2
block6:
  c3 = iconst.i32 3
  k3 = icmp eq which, c3
  brif k3, block7, block8
block7:
  r3 = call @i128_load_fadd_f32x4(p)
  return r3
block8:
  r4 = call @p2_fmax_halves_i64_loads(p)
  return r4
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let expected = [
            ("p1_sum_halves_i64_loads", "vreduce_iadd.i32x4"),
            ("p1_smax_halves_i64_loads", "vreduce_smax.i32x4"),
            ("p1_smin_halves_i64_loads", "vreduce_smin.i32x4"),
            ("p1_umin_halves_i64_loads", "vreduce_umin.i32x4"),
            ("p1_umax_halves_i64_loads", "vreduce_umax.i32x4"),
            ("p2_fadd_halves_i64_loads", "vreduce_fadd.f32x4"),
            ("p2_fmin_halves_i64_loads", "vreduce_fmin.f32x4"),
            ("p2_fmax_halves_i64_loads", "vreduce_fmax.f32x4"),
            ("p16_iadd_bitcast_f32_loads", "vreduce_iadd.i32x4"),
            ("fadd_bitcast_i32_loads", "vreduce_fadd.f32x4"),
            ("p18_iadd_f64_args", "vreduce_iadd.i32x4"),
            ("p18_fadd_f64_args", "vreduce_fadd.f32x4"),
            ("i128_arg_iadd_i32x4", "vreduce_iadd.i32x4"),
            ("i128_load_fadd_f32x4", "vreduce_fadd.f32x4"),
        ];
        for (name, pat) in expected {
            let id = m.decls.func_by_name(name).unwrap();
            let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
            crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap_or_else(|e| panic!("{name} failed verifier: {e}\n{}", m.body(id).unwrap()));
            let text = format!("{}", m.body(id).unwrap());
            assert!(changed && text.contains(pat), "{name}: expected {pat}:\n{text}");
        }

        let pack_u32 = |a: u32, b: u32| (a as u64) | ((b as u64) << 32);
        let pack_f32 = |a: f32, b: f32| pack_u32(a.to_bits(), b.to_bits());

        let drive_i32 = orig.decls.func_by_name("drive_mem_i32").unwrap();
        for (w0, w1) in [
            (pack_u32(1, 2), pack_u32(3, 4)),
            (pack_u32(0xffff_ffff, 0x8000_0000), pack_u32(0x7fff_ffff, 0x1234_5678)),
            (pack_f32(-1.5, 2.25), pack_f32(3.5, -0.125)),
        ] {
            for which in 0..6 {
                let args = [Val::i64(w0 as i64), Val::i64(w1 as i64), Val::i32(which)];
                check_refines(&run_outcome(&orig, drive_i32, &args, 1000), &run_outcome(&m, drive_i32, &args, 1000))
                    .unwrap_or_else(|e| panic!("drive_mem_i32 which={which}: {e}"));
            }
        }

        let drive_f32 = orig.decls.func_by_name("drive_mem_f32").unwrap();
        for (w0, w1) in [
            (pack_f32(1.0, 2.5), pack_f32(-0.75, 4.125)),
            (pack_f32(1e20, 1.0), pack_f32(-1e20, 3.0)), // tests non-reassociating strict left-linear fadd!
            (pack_f32(-0.0, f32::NAN), pack_f32(2.0, -3.5)),
        ] {
            for which in 0..5 {
                let args = [Val::i64(w0 as i64), Val::i64(w1 as i64), Val::i32(which)];
                check_refines(&run_outcome(&orig, drive_f32, &args, 1000), &run_outcome(&m, drive_f32, &args, 1000))
                    .unwrap_or_else(|e| panic!("drive_mem_f32 which={which}: {e}"));
            }
        }

        let p18_i = orig.decls.func_by_name("p18_iadd_f64_args").unwrap();
        let p18_f = orig.decls.func_by_name("p18_fadd_f64_args").unwrap();
        let i128_fn = orig.decls.func_by_name("i128_arg_iadd_i32x4").unwrap();
        for (w0, w1) in [
            (pack_u32(10, 20), pack_u32(30, 40)),
            (pack_u32(0xdead_beef, 0x8000_0001), pack_u32(0x7fff_ffff, 0xcafe_babe)),
            (pack_f32(1e20, 1.0), pack_f32(-1e20, 2.5)),
            (pack_f32(-0.25, 3.5), pack_f32(1.75, -4.0)),
        ] {
            let fargs = [Val::new(Type::F64, w0 as u128), Val::new(Type::F64, w1 as u128)];
            check_refines(&run_outcome(&orig, p18_i, &fargs, 500), &run_outcome(&m, p18_i, &fargs, 500)).unwrap();
            check_refines(&run_outcome(&orig, p18_f, &fargs, 500), &run_outcome(&m, p18_f, &fargs, 500)).unwrap();
            let w128 = Val::new(Type::I128, (w0 as u128) | ((w1 as u128) << 64));
            check_refines(&run_outcome(&orig, i128_fn, &[w128], 500), &run_outcome(&m, i128_fn, &[w128], 500)).unwrap();
        }
    }

    #[test]
    fn packs_scalar_stores_feeding_volatile_v128_load() {
        let src = r#"
func @f(f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 16
block0(x: f32, y: f32, z: f32):
  p = stack_addr ss0
  one = fconst.f32 0x3f800000
  store notrap stack x, p
  store notrap stack y, p+4
  store notrap stack z, p+8
  store notrap stack one, p+12
  v = load.v128 volatile p
  r = extractlane.f32x4 v, 0
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "expected slp to combine scalar stores before volatile v128 load:\n{f}");
        let v128_stores = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
            .count();
        let f32_stores = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::F32))
            .count();
        assert_eq!(v128_stores, 1, "expected one v128 store:\n{f}");
        assert_eq!(f32_stores, 0, "expected scalar f32 stores to be replaced:\n{f}");
        let args = [Val::f32(1.25), Val::f32(-2.5), Val::f32(3.75)];
        check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
    }

    #[test]
    fn does_not_pack_unrelated_stores_when_v128_load_targets_other_slot() {
        let src = r#"
func @f(f32, f32, f32, f32, i64) -> f32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(x: f32, y: f32, z: f32, w: f32, out: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  a = fadd x, y
  b = fmul x, y
  c = fsub z, w
  store notrap stack a, p0
  store notrap stack b, p0+4
  store notrap stack c, p0+8
  store notrap stack w, p0+12
  v = load.v128 volatile p1
  r0 = extractlane.f32x4 v, 0
  r1 = load.f32 notrap stack p0
  store notrap a, out
  r = fadd r0, r1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(!changed, "unrelated load.v128 must not trigger STLF packing on ss0:\n{f}");
    }

    #[test]
    fn does_not_pack_stores_clobbered_before_v128_load() {
        let src = r#"
decl @clobber(i64) import nounwind
func @f(f32, f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 16
block0(x: f32, y: f32, z: f32, w: f32):
  p = stack_addr ss0
  a = fadd x, y
  b = fmul x, y
  c = fsub z, w
  store notrap stack a, p
  store notrap stack b, p+4
  store notrap stack c, p+8
  store notrap stack w, p+12
  call @clobber(p)
  v = load.v128 volatile p
  r = extractlane.f32x4 v, 0
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(!changed, "clobbered stores must not receive STLF packing bonus:\n{f}");
    }

    #[test]
    fn stlf_bonus_does_not_cross_subsidize_unrelated_stores() {
        // `ss1` stores 4 `fadd`s of 8 scalar inputs (`saved = 8`, `added = 10`,
        // unprofitable on its own) while `ss0` stores 4 mixed values feeding a
        // `load.v128` (`stlf_match = true`). The `+4` STLF bonus on `ss0` must
        // not push `ss1` into vectorizing.
        let src = r#"
func @f(f32, f32, f32, f32, f32, f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
block0(a0: f32, a1: f32, a2: f32, a3: f32, b0: f32, b1: f32, b2: f32, b3: f32):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  s0 = fadd a0, b0
  s1 = fadd a1, b1
  s2 = fadd a2, b2
  s3 = fadd a3, b3
  store notrap stack s0, p1
  store notrap stack s1, p1+4
  store notrap stack s2, p1+8
  store notrap stack s3, p1+12
  store notrap stack a0, p0
  store notrap stack b1, p0+4
  store notrap stack a2, p0+8
  store notrap stack b3, p0+12
  v = load.v128 volatile p0
  r0 = extractlane.f32x4 v, 0
  r1 = load.f32 notrap stack p1
  r = fadd r0, r1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "expected STLF store on ss0 to pack:\n{f}");
        let v128_stores = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
            .count();
        assert_eq!(v128_stores, 1, "only the STLF-matching ss0 store should vectorize:\n{f}");
    }

    #[test]
    fn unwraps_bitcast_f64_lanes_feeding_volatile_v128_load() {
        let src = r#"
func @f(f64, f64, f64, f64) -> f64 export {
  ss0 = slot 16 align 16
block0(a0: f64, a1: f64, b0: f64, b1: f64):
  p = stack_addr ss0
  lo = fsub a0, b0
  hi = fadd a1, b1
  i0 = bitcast.i64 lo
  i1 = bitcast.i64 hi
  store notrap stack i0, p
  store notrap stack i1, p+8
  v = load.v128 volatile p
  r = extractlane.f64x2 v, 0
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "expected slp to combine bitcast-f64 stores before volatile v128 load:\n{f}");
        let bitcasts = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Unary { op: forge_ir::UnaryOp::Bitcast, .. }))
            .count();
        let v128_stores = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
            .count();
        assert_eq!(v128_stores, 1, "expected one v128 store:\n{f}");
        assert_eq!(bitcasts, 0, "expected bitcast.i64(f64) round-trip to be unwrapped:\n{f}");
        let args = [Val::f64(1.5), Val::f64(-2.25), Val::f64(0.75), Val::f64(4.0)];
        check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
    }

    #[test]
    fn vertical_store_tree_feeding_v128_load_beats_horizontal_reduction() {
        // Row-broadcast 2x4 matmul slice whose 4 output lanes per row are
        // 4-way left-linear fadd sums of extractlanes feeding volatile v128
        // loads (the `mat4_single` shape). Normal store seeds must run before
        // horizontal reductions and reuse the existing RHS vectors without
        // lane gathers.
        let src = r#"
func @f(v128, v128, v128, v128, v128, v128) -> f32 export {
  ss0 = slot 32 align 16
block0(a0: v128, a1: v128, b0: v128, b1: v128, b2: v128, b3: v128):
  p = stack_addr ss0
  a00 = extractlane.f32x4 a0, 0
  a01 = extractlane.f32x4 a0, 1
  a02 = extractlane.f32x4 a0, 2
  a03 = extractlane.f32x4 a0, 3
  a10 = extractlane.f32x4 a1, 0
  a11 = extractlane.f32x4 a1, 1
  a12 = extractlane.f32x4 a1, 2
  a13 = extractlane.f32x4 a1, 3
  b00 = extractlane.f32x4 b0, 0
  b01 = extractlane.f32x4 b0, 1
  b02 = extractlane.f32x4 b0, 2
  b03 = extractlane.f32x4 b0, 3
  b10 = extractlane.f32x4 b1, 0
  b11 = extractlane.f32x4 b1, 1
  b12 = extractlane.f32x4 b1, 2
  b13 = extractlane.f32x4 b1, 3
  b20 = extractlane.f32x4 b2, 0
  b21 = extractlane.f32x4 b2, 1
  b22 = extractlane.f32x4 b2, 2
  b23 = extractlane.f32x4 b2, 3
  b30 = extractlane.f32x4 b3, 0
  b31 = extractlane.f32x4 b3, 1
  b32 = extractlane.f32x4 b3, 2
  b33 = extractlane.f32x4 b3, 3

  m000 = fmul a00, b00
  m001 = fmul a01, b10
  s001 = fadd m000, m001
  m002 = fmul a02, b20
  s002 = fadd s001, m002
  m003 = fmul a03, b30
  o00 = fadd s002, m003

  m010 = fmul a00, b01
  m011 = fmul a01, b11
  s011 = fadd m010, m011
  m012 = fmul a02, b21
  s012 = fadd s011, m012
  m013 = fmul a03, b31
  o01 = fadd s012, m013

  m020 = fmul a00, b02
  m021 = fmul a01, b12
  s021 = fadd m020, m021
  m022 = fmul a02, b22
  s022 = fadd s021, m022
  m023 = fmul a03, b32
  o02 = fadd s022, m023

  m030 = fmul a00, b03
  m031 = fmul a01, b13
  s031 = fadd m030, m031
  m032 = fmul a02, b23
  s032 = fadd s031, m032
  m033 = fmul a03, b33
  o03 = fadd s032, m033

  m100 = fmul a10, b00
  m101 = fmul a11, b10
  s101 = fadd m100, m101
  m102 = fmul a12, b20
  s102 = fadd s101, m102
  m103 = fmul a13, b30
  o10 = fadd s102, m103

  m110 = fmul a10, b01
  m111 = fmul a11, b11
  s111 = fadd m110, m111
  m112 = fmul a12, b21
  s112 = fadd s111, m112
  m113 = fmul a13, b31
  o11 = fadd s112, m113

  m120 = fmul a10, b02
  m121 = fmul a11, b12
  s121 = fadd m120, m121
  m122 = fmul a12, b22
  s122 = fadd s121, m122
  m123 = fmul a13, b32
  o12 = fadd s122, m123

  m130 = fmul a10, b03
  m131 = fmul a11, b13
  s131 = fadd m130, m131
  m132 = fmul a12, b23
  s132 = fadd s131, m132
  m133 = fmul a13, b33
  o13 = fadd s132, m133

  store notrap stack o00, p
  store notrap stack o01, p+4
  store notrap stack o02, p+8
  store notrap stack o03, p+12
  store notrap stack o10, p+16
  store notrap stack o11, p+20
  store notrap stack o12, p+24
  store notrap stack o13, p+28
  v0 = load.v128 volatile p
  v1 = load.v128 volatile p+16
  r0 = extractlane.f32x4 v0, 0
  r1 = extractlane.f32x4 v1, 3
  r = fadd r0, r1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let id = m.decls.func_by_name("f").unwrap();
        let changed = crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx);
        crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(changed, "expected slp to vectorize rows vertically:\n{f}");
        let vfadds = f
            .layout_insts()
            .filter(|&(_, i)| {
                matches!(*f.inst(i), InstData::VBinary { op: forge_ir::BinaryOp::Fadd, shape: forge_ir::VecShape::F32x4, .. })
            })
            .count();
        let vreduces = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::VReduce { .. })).count();
        let inserts = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::InsertLane { .. })).count();
        assert_eq!(vfadds, 6, "expected 6 vertical vfadd.f32x4 ops:\n{f}");
        assert_eq!(vreduces, 0, "must not fall back to horizontal vreduce:\n{f}");
        assert_eq!(inserts, 0, "existing RHS vectors must not be re-gathered via insertlane:\n{f}");
        let mk_v4 = |vals: [f32; 4]| {
            let bits = vals.iter().enumerate().fold(0u128, |acc, (k, &x)| acc | ((x.to_bits() as u128) << (32 * k)));
            Val::new(Type::V128, bits)
        };
        let args = [
            mk_v4([1.0, 2.0, -0.5, 0.25]),
            mk_v4([-1.5, 0.5, 3.0, -2.0]),
            mk_v4([0.5, -1.0, 2.0, 0.25]),
            mk_v4([1.25, 0.75, -0.5, 2.0]),
            mk_v4([-2.0, 1.5, 0.5, -1.25]),
            mk_v4([0.25, -0.75, 1.0, 3.0]),
        ];
        check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
    }

    #[test]
    fn slp_folds_preheader_i64_loads_into_v128_and_hoists_invariant_gather() {
        let src = r#"
func @byref_loop(i64, i64) -> f32 export {
  ss0 = slot 16 align 16
block0(p: i64, n: i64):
  zero = fconst.f32 0x0
  i0 = iconst.i64 0
  w0 = load.i64 notrap readonly p
  w1 = load.i64 notrap readonly p+8
  s = stack_addr ss0
  jump block1(i0, zero)
block1(i: i64, acc: f32):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  k1 = iconst.i64 1
  i2 = iadd i, k1
  store notrap stack w0, s
  store notrap stack w1, s+8
  v = load.v128 volatile s
  e0 = extractlane.f32x4 v, 0
  e1 = extractlane.f32x4 v, 1
  e2 = extractlane.f32x4 v, 2
  e3 = extractlane.f32x4 v, 3
  s01 = fadd e0, e1
  s23 = fadd e2, e3
  sum = fadd s01, s23
  acc2 = fadd acc, sum
  jump block1(i2, acc2)
block3:
  return acc
}

func @scalar_args_loop(f32, f32, f32, f32, i64) -> f32 export {
  ss0 = slot 16 align 16
block0(x: f32, y: f32, z: f32, w: f32, n: i64):
  zero = fconst.f32 0x0
  i0 = iconst.i64 0
  s = stack_addr ss0
  jump block1(i0, zero)
block1(i: i64, acc: f32):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  k1 = iconst.i64 1
  i2 = iadd i, k1
  store notrap stack x, s
  store notrap stack y, s+4
  store notrap stack z, s+8
  store notrap stack w, s+12
  v = load.v128 volatile s
  e0 = extractlane.f32x4 v, 0
  acc2 = fadd acc, e0
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };

        // 1. Preheader i64 loads fold into a single preheader load.v128 with zero in-loop rebuilds.
        let id1 = m.decls.func_by_name("byref_loop").unwrap();
        assert!(crate::run_pass("slp", m.bodies[id1.index()].as_mut().unwrap(), &cx));
        crate::run_pass("dce", m.bodies[id1.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f1 = m.body(id1).unwrap();
        let entry1 = f1.entry_block().unwrap();
        let body1 = Block::new(2);
        assert!(
            f1.block_insts(entry1).iter().any(|&i| matches!(*f1.inst(i), InstData::Load { ty: Type::V128, .. })),
            "expected load.v128 in preheader:\n{f1}"
        );
        assert!(
            !f1.block_insts(body1)
                .iter()
                .any(|&i| matches!(*f1.inst(i), InstData::Splat { .. } | InstData::InsertLane { .. })),
            "expected zero splat/insertlane inside byref_loop body:\n{f1}"
        );

        // 2. Loop-invariant scalar gather is hoisted into the preheader.
        let id2 = m.decls.func_by_name("scalar_args_loop").unwrap();
        assert!(crate::run_pass("slp", m.bodies[id2.index()].as_mut().unwrap(), &cx));
        crate::run_pass("dce", m.bodies[id2.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f2 = m.body(id2).unwrap();
        let entry2 = f2.entry_block().unwrap();
        let body2 = Block::new(2);
        assert!(
            f2.block_insts(entry2).iter().any(|&i| matches!(*f2.inst(i), InstData::InsertLane { .. })),
            "expected hoisted insertlane in preheader:\n{f2}"
        );
        assert!(
            !f2.block_insts(body2)
                .iter()
                .any(|&i| matches!(*f2.inst(i), InstData::Splat { .. } | InstData::InsertLane { .. })),
            "expected zero splat/insertlane inside scalar_args_loop body:\n{f2}"
        );
        let args = [Val::f32(1.25), Val::f32(-0.5), Val::f32(2.0), Val::f32(1.0), Val::i64(5)];
        check_refines(&run_outcome(&orig, id2, &args, 500), &run_outcome(&m, id2, &args, 500)).unwrap();
    }

    #[test]
    fn i64_minmax_slp_declined_on_x86_64_but_vectorized_on_aarch64() {
        // Two consecutive i64 clamps (`x.max(lo).min(hi)`): must not produce I64x2
        // Smin/Smax on x86-64 (where 64-bit min/max lowers scalarized through the stack),
        // while AArch64 NEON vectorizes both lanes in registers.
        let src = r#"
func @clamp_i64(ptr, ptr, i64, i64) export {
  noalias_args 0 1
block0(src: ptr, dst: ptr, lo: i64, hi: i64):
  x0 = load.i64 notrap src
  x1 = load.i64 notrap src+8
  a0 = smax x0, lo
  a1 = smax x1, lo
  b0 = smin a0, hi
  b1 = smin a1, hi
  store notrap b0, dst
  store notrap b1, dst+8
  return
}
"#;
        let has_i64_minmax = |f: &Function| {
            f.layout_insts().any(|(_, i)| {
                matches!(
                    *f.inst(i),
                    InstData::VBinary {
                        op: forge_ir::BinaryOp::Smin
                            | forge_ir::BinaryOp::Smax
                            | forge_ir::BinaryOp::Umin
                            | forge_ir::BinaryOp::Umax,
                        shape: forge_ir::VecShape::I64x2,
                        ..
                    }
                )
            })
        };

        let mut mx = parse_module(src).unwrap();
        mx.decls.x86_64 = true;
        let cx_x = crate::PassCtx { decls: &mx.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = crate::run_pass("slp", mx.bodies[0].as_mut().unwrap(), &cx_x);
        verify_module(&mx).unwrap();
        assert!(!has_i64_minmax(mx.bodies[0].as_ref().unwrap()), "x86-64 SLP must not emit I64x2 smax/smin:\n{}", mx.bodies[0].as_ref().unwrap());

        let mut ma = parse_module(src).unwrap();
        ma.decls.x86_64 = false;
        let cx_a = crate::PassCtx { decls: &ma.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(crate::run_pass("slp", ma.bodies[0].as_mut().unwrap(), &cx_a), "AArch64 SLP should vectorize i64 clamp");
        verify_module(&ma).unwrap();
        assert!(has_i64_minmax(ma.bodies[0].as_ref().unwrap()), "AArch64 SLP should emit I64x2 smax/smin:\n{}", ma.bodies[0].as_ref().unwrap());
    }

    /// A scalar lane already owned by one vector bundle must not be rebuilt in
    /// a second bundle when the operands arrive in another order. The two store
    /// groups share the scalar `fadd`s in reverse order; the second group
    /// reuses the packed `vfadd` result via an intra-vector `shuffle` instead
    /// of emitting a second `vfadd`.
    #[test]
    fn slp_does_not_rebuild_owned_lanes_for_reordered_operands() {
        let src = r#"
func @kernel(i64, f32) local {
block0(dst: i64, x: f32):
  c0 = fconst.f32 0x3f800000
  c1 = fconst.f32 0x40000000
  c2 = fconst.f32 0x40400000
  c3 = fconst.f32 0x40800000
  d0 = fconst.f32 0x3f000000
  d1 = fconst.f32 0x3e800000
  d2 = fconst.f32 0xbf000000
  d3 = fconst.f32 0xbe800000
  p0 = fadd x, c0
  p1 = fadd x, c1
  p2 = fadd x, c2
  p3 = fadd x, c3
  store notrap p0, dst
  store notrap p1, dst+4
  store notrap p2, dst+8
  store notrap p3, dst+12
  q0 = fmul p3, d0
  q1 = fmul p2, d1
  q2 = fmul p1, d2
  q3 = fmul p0, d3
  store notrap q0, dst+16
  store notrap q1, dst+20
  store notrap q2, dst+24
  store notrap q3, dst+28
  return
}
func @drive(f32) -> i64 export {
  ss0 = slot 32 align 16
block0(x: f32):
  d = stack_addr ss0
  call @kernel(d, x)
  r0 = load.i64 d
  r1 = load.i64 d+8
  r2 = load.i64 d+16
  r3 = load.i64 d+24
  a = bxor r0, r1
  b = bxor r2, r3
  r = bxor a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = format!("{}", m.body(id).unwrap());
        assert_eq!(text.matches("vfadd.f32x4").count(), 1, "owned lanes rebuilt into a second vector op:\n{text}");
        assert_eq!(text.matches("shuffle").count(), 1, "expected owned lanes reused via one shuffle:\n{text}");
        assert_eq!(text.matches("vfmul.f32x4").count(), 1, "expected second store group vectorized via shuffle reuse:\n{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for x in [0.0f32, 1.5, -2.25, f32::INFINITY, f32::NAN] {
            let args = [Val::new(Type::F32, x.to_bits() as u128)];
            check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&m, drive, &args, 500))
                .unwrap_or_else(|e| panic!("x={x}: {e}\n{text}"));
        }
    }

    /// A loaded `f64` lane reused as a splat operand reuses the already-widened
    /// `load.v128` via a single intra-vector broadcast `shuffle` instead of
    /// emitting a second wide load.
    #[test]
    fn slp_does_not_splat_an_f64_load_lane_into_a_wider_store() {
        let src = r#"
func @kernel(i64, i64) local {
  noalias_args 0 1
block0(dst: i64, src: i64):
  x = load.f64 notrap src
  y = load.f64 notrap src+8
  c1 = fconst.f64 0x3ff8000000000000
  c2 = fconst.f64 0xc002000000000000
  c3 = fconst.f64 0x400c000000000000
  c4 = fconst.f64 0xc013000000000000
  a = fadd x, c1
  b = fadd y, c2
  store notrap a, dst
  store notrap b, dst+8
  c = fmul x, c3
  d = fmul x, c4
  store notrap c, dst+16
  store notrap d, dst+24
  return
}
func @drive(f64, f64) -> i64 export {
  ss0 = slot 32 align 16
  ss1 = slot 16 align 16
block0(x: f64, y: f64):
  d = stack_addr ss0
  s = stack_addr ss1
  store x, s
  store y, s+8
  call @kernel(d, s)
  r0 = load.i64 d
  r1 = load.i64 d+8
  r2 = load.i64 d+16
  r3 = load.i64 d+24
  a = bxor r0, r1
  b = bxor r2, r3
  r = bxor a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = format!("{}", m.body(id).unwrap());
        assert_eq!(text.matches("load.v128").count(), 1, "expected single widened f64x2 load:\n{text}");
        assert_eq!(text.matches("vfadd.f64x2").count(), 1, "expected first f64 pair packed:\n{text}");
        assert_eq!(text.matches("shuffle").count(), 1, "expected owned f64 lane broadcast via one shuffle:\n{text}");
        assert_eq!(text.matches("vfmul.f64x2").count(), 1, "expected second f64 pair packed via shuffle reuse:\n{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for (x, y) in [(1.5f64, -2.0f64), (-0.0, f64::NAN), (f64::INFINITY, 4.25)] {
            let args = [
                Val::new(Type::F64, x.to_bits() as u128),
                Val::new(Type::F64, y.to_bits() as u128),
            ];
            check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&m, drive, &args, 500))
                .unwrap_or_else(|e| panic!("x={x} y={y}: {e}\n{text}"));
        }
    }

    /// Overlapping lane loads must not be rebuilt into a misaligned 16-byte
    /// load behind the first packed group: the second four-lane store group
    /// reuses `src+4..src+16`, already owned by the first bundle's load, and
    /// stays scalar instead of emitting a second `load.v128` at `src+4`.
    #[test]
    fn slp_does_not_rebuild_overlapping_lane_loads() {
        let src = r#"
func @kernel(i64, i64) local {
  noalias_args 0 1
block0(dst: i64, src: i64):
  k0 = fconst.f32 0x3f800000
  k1 = fconst.f32 0x40000000
  k2 = fconst.f32 0x40400000
  k3 = fconst.f32 0x40800000
  k4 = fconst.f32 0x3f000000
  k5 = fconst.f32 0x3e800000
  k6 = fconst.f32 0xbf000000
  k7 = fconst.f32 0xbe800000
  l0 = load.f32 notrap src
  l1 = load.f32 notrap src+4
  l2 = load.f32 notrap src+8
  l3 = load.f32 notrap src+12
  l4 = load.f32 notrap src+16
  a0 = fmul l0, k0
  a1 = fmul l1, k1
  a2 = fmul l2, k2
  a3 = fmul l3, k3
  store notrap a0, dst
  store notrap a1, dst+4
  store notrap a2, dst+8
  store notrap a3, dst+12
  b0 = fmul l1, k4
  b1 = fmul l2, k5
  b2 = fmul l3, k6
  b3 = fmul l4, k7
  store notrap b0, dst+16
  store notrap b1, dst+20
  store notrap b2, dst+24
  store notrap b3, dst+28
  return
}
func @drive(f32, f32, f32, f32, f32) -> i64 export {
  ss0 = slot 32 align 16
  ss1 = slot 32 align 16
block0(v0: f32, v1: f32, v2: f32, v3: f32, v4: f32):
  d = stack_addr ss0
  s = stack_addr ss1
  store v0, s
  store v1, s+4
  store v2, s+8
  store v3, s+12
  store v4, s+16
  call @kernel(d, s)
  r0 = load.i64 d
  r1 = load.i64 d+8
  r2 = load.i64 d+16
  r3 = load.i64 d+24
  a = bxor r0, r1
  b = bxor r2, r3
  r = bxor a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(crate::run_pass("slp", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = format!("{}", m.body(id).unwrap());
        assert_eq!(text.matches("load.v128").count(), 1, "overlapping lane loads rebuilt:\n{text}");
        assert!(!text.contains("load.v128 notrap src+4"), "misaligned overlapping load:\n{text}");
        assert_eq!(text.matches("vfmul.f32x4").count(), 1, "shared lane loads rebuilt:\n{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for vals in [
            [1.0f32, 2.0, 3.0, 4.0, 5.0],
            [-0.0, -1.5, f32::INFINITY, f32::NAN, 2.25],
        ] {
            let args: Vec<Val> = vals.iter().map(|x| Val::new(Type::F32, x.to_bits() as u128)).collect();
            check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&m, drive, &args, 500))
                .unwrap_or_else(|e| panic!("vals={vals:?}: {e}\n{text}"));
        }
    }

    /// A serial float dependency chain across loop trips stays scalar: no
    /// vector math or lane gathers/inserts are introduced on the dependency
    /// chain, and the left-linear `acc * k + x` order is bit-exact.
    #[test]
    fn slp_keeps_serial_float_chain_scalar() {
        let src = r#"
func @kernel(i64, i64) -> f32 local {
  noalias_args 0
block0(p: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  k = fconst.f32 0x3f800001
  init = fconst.f32 0x00000000
  jump block1(zero, init)
block1(i: i64, acc: f32):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  off = ishl i, two
  addr = iadd p, off
  x = load.f32 notrap addr
  m = fmul acc, k
  a = fadd m, x
  next = iadd i, one
  jump block1(next, a)
block3:
  return acc
}
func @drive(f32, f32, f32, f32, i64) -> f32 export {
  ss0 = slot 16 align 16
block0(v0: f32, v1: f32, v2: f32, v3: f32, n: i64):
  s = stack_addr ss0
  store v0, s
  store v1, s+4
  store v2, s+8
  store v3, s+12
  r = call @kernel(s, n)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("kernel").unwrap();
        let drive = orig.decls.func_by_name("drive").unwrap();
        let cx = crate::PassCtx { decls: &orig.decls, level: crate::OptLevel::O3, attrs: None };

        let mut slp_only = orig.clone();
        assert!(!crate::run_pass("slp", slp_only.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&slp_only).unwrap();
        let mut piped = orig.clone();
        crate::run_passes(crate::pipeline_late(crate::OptLevel::O3), piped.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&piped).unwrap();
        for m in [&slp_only, &piped] {
            let text = format!("{}", m.body(id).unwrap());
            for bad in ["vfmul", "vfadd", "vreduce", "insertlane", "shuffle"] {
                assert!(!text.contains(bad), "{bad} introduced on serial float chain:\n{text}");
            }
        }

        for vals in [
            [1e20f32, -1e20, 1.0, 2.0],
            [-0.0, 1.5, f32::NAN, -f32::INFINITY],
            [0.0, 2.25, -3.5, 4.75],
        ] {
            for n in 0..=4 {
                let mut args: Vec<Val> = vals.iter().map(|x| Val::new(Type::F32, x.to_bits() as u128)).collect();
                args.push(Val::i64(n));
                check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&slp_only, drive, &args, 500))
                    .unwrap_or_else(|e| panic!("slp n={n} vals={vals:?}: {e}"));
                check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&piped, drive, &args, 500))
                    .unwrap_or_else(|e| panic!("pipeline n={n} vals={vals:?}: {e}"));
            }
        }
    }

    #[test]
    fn slp_packs_splat_load_group_propagates_align16_and_reuses_shuffle() {
        let src = r#"func @matvec(i64, i64, i64) export {
block0(dst: i64, v: i64, m: i64):
  vx = load.f32 notrap aligned align16 v
  vy = load.f32 notrap aligned v+4
  vz = load.f32 notrap aligned v+8
  vw = load.f32 notrap aligned v+12
  m00 = load.f32 notrap aligned align16 m
  m01 = load.f32 notrap aligned m+4
  m02 = load.f32 notrap aligned m+8
  m03 = load.f32 notrap aligned m+12
  m10 = load.f32 notrap aligned align16 m+16
  m11 = load.f32 notrap aligned m+20
  m12 = load.f32 notrap aligned m+24
  m13 = load.f32 notrap aligned m+28
  m20 = load.f32 notrap aligned align16 m+32
  m21 = load.f32 notrap aligned m+36
  m22 = load.f32 notrap aligned m+40
  m23 = load.f32 notrap aligned m+44
  m30 = load.f32 notrap aligned align16 m+48
  m31 = load.f32 notrap aligned m+52
  m32 = load.f32 notrap aligned m+56
  m33 = load.f32 notrap aligned m+60
  a0 = fmul m00, vx
  a1 = fmul m01, vx
  a2 = fmul m02, vx
  a3 = fmul m03, vx
  b0 = fmul m10, vy
  b1 = fmul m11, vy
  b2 = fmul m12, vy
  b3 = fmul m13, vy
  c0 = fmul m20, vz
  c1 = fmul m21, vz
  c2 = fmul m22, vz
  c3 = fmul m23, vz
  d0 = fmul m30, vw
  d1 = fmul m31, vw
  d2 = fmul m32, vw
  d3 = fmul m33, vw
  s0 = fadd a0, b0
  s1 = fadd a1, b1
  s2 = fadd a2, b2
  s3 = fadd a3, b3
  t0 = fadd s0, c0
  t1 = fadd s1, c1
  t2 = fadd s2, c2
  t3 = fadd s3, c3
  r0 = fadd t0, d0
  r1 = fadd t1, d1
  r2 = fadd t2, d2
  r3 = fadd t3, d3
  store notrap aligned align16 r0, dst
  store notrap aligned r1, dst+4
  store notrap aligned r2, dst+8
  store notrap aligned r3, dst+12
  return
}
"#;
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = true;
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(crate::run_pass("slp", m.bodies[0].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let aligned_vloads = f.layout_insts().filter(|&(_, i)| {
            matches!(*f.inst(i), InstData::Load { ty: Type::V128, flags, .. } if flags.contains(forge_ir::MemFlags::ALIGNED) && flags.contains(forge_ir::MemFlags::ALIGN16))
        }).count();
        let shuffles = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Shuffle { .. })).count();
        let aligned_vstores = f.layout_insts().filter(|&(_, i)| {
            matches!(*f.inst(i), InstData::Store { flags, value, .. } if f.value_type(value) == Type::V128 && flags.contains(forge_ir::MemFlags::ALIGNED) && flags.contains(forge_ir::MemFlags::ALIGN16))
        }).count();
        assert_eq!(aligned_vloads, 5, "expected 5 aligned v128 loads (v + 4 matrix rows):\n{f}");
        assert_eq!(shuffles, 4, "expected 4 broadcast shuffles from v:\n{f}");
        assert_eq!(aligned_vstores, 1, "expected 1 aligned v128 store:\n{f}");
    }

    #[test]
    fn slp_seeds_insertlane_chain_and_folds_bijective_vbin_shuffles() {
        let src = r#"func @insert_chain(i64, i64) -> v128 export {
block0(a: i64, b: i64):
  a0 = load.f32 notrap a
  a1 = load.f32 notrap a+4
  a2 = load.f32 notrap a+8
  a3 = load.f32 notrap a+12
  b0 = load.f32 notrap b
  b1 = load.f32 notrap b+4
  b2 = load.f32 notrap b+8
  b3 = load.f32 notrap b+12
  s0 = fadd a0, b0
  s1 = fadd a1, b1
  s2 = fadd a2, b2
  s3 = fadd a3, b3
  z = vconst 0, 0
  v0 = insertlane.f32x4 z, s0, 0
  v1 = insertlane.f32x4 v0, s1, 1
  v2 = insertlane.f32x4 v1, s2, 2
  v3 = insertlane.f32x4 v2, s3, 3
  return v3
}
"#;
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = true;
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(crate::run_pass("slp", m.bodies[0].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VBinary { op: forge_ir::BinaryOp::Fadd, shape: forge_ir::VecShape::F32x4, .. })),
            "InsertLane chain should seed SLP vectorization:\n{f}"
        );

        let rev_src = r#"func @rev_add(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  sa = shuffle a, a, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  sb = shuffle b, b, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  r = vfadd.f32x4 sa, sb
  return r
}
"#;
        let mut mr = parse_module(rev_src).unwrap();
        super::fold_vbin_shuffles(mr.bodies[0].as_mut().unwrap());
        verify_module(&mr).unwrap();
        let fr = mr.bodies[0].as_ref().unwrap();
        let shufs = fr.layout_insts().filter(|&(_, i)| matches!(*fr.inst(i), InstData::Shuffle { .. })).count();
        assert_eq!(shufs, 1, "two identical bijective shuffles should fold to one:\n{fr}");
    }

    #[test]
    fn aarch64_narrow_slp_packs_simple_contiguous_stores() {
        let ops = [
            ("iadd", BinaryOp::Iadd),
            ("isub", BinaryOp::Isub),
            ("band", BinaryOp::Band),
            ("bor", BinaryOp::Bor),
            ("bxor", BinaryOp::Bxor),
        ];
        for (shape, ty, lanes, esz) in [
            (VecShape::I8x16, "i8", 16usize, 1i64),
            (VecShape::I16x8, "i16", 8usize, 2i64),
        ] {
            for (op_name, op) in ops {
                let src = narrow_stores_fn("f", ty, op_name, esz, &narrow_offsets(lanes, esz), NOTRAP, true);
                let (_, m, changed) = run_slp_target(&src, false, true);
                assert!(changed, "{shape} {op_name} should pack:\n{src}");
                let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
                let vops = f
                    .layout_insts()
                    .filter(|&(_, i)| matches!(*f.inst(i), InstData::VBinary { op: o, shape: s, .. } if o == op && s == shape))
                    .count();
                let vloads = f
                    .layout_insts()
                    .filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. }))
                    .count();
                let vstores = f
                    .layout_insts()
                    .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
                    .count();
                assert_eq!(vops, 1, "{shape} {op_name} should emit one vector op:\n{f}");
                assert_eq!((vloads, vstores), (2, 1), "{shape} {op_name} should emit 2 vector loads and 1 vector store:\n{f}");
            }
            let src = narrow_stores_fn("f", ty, "iadd", esz, &narrow_offsets(lanes, esz), NOTRAP, true);
            for (x86_64, aarch64) in [(true, false), (false, false)] {
                let (_, m, changed) = run_slp_target(&src, x86_64, aarch64);
                assert!(!changed, "{shape} must stay scalar on x86_64={x86_64} aarch64={aarch64}:\n{}", m.body(m.decls.func_by_name("f").unwrap()).unwrap());
                let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
                assert!(
                    !f.layout_insts().any(|(_, i)| {
                        matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })
                            || matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                    })
                );
            }
        }
    }

    #[test]
    fn aarch64_narrow_slp_packs_integer_filters() {
        for (ty, lane_shape, width) in [("i8", "i8x16", 1), ("i16", "i16x8", 2)] {
            let lanes = 16 / width as usize;
            for (op, unary) in [
                ("imul", false), ("smin", false), ("smax", false), ("umin", false), ("umax", false),
                ("ineg", true), ("bnot", true),
            ] {
                let mut src = narrow_stores_fn("f", ty, op, width, &narrow_offsets(lanes, width), NOTRAP, true);
                if unary {
                    for k in 0..lanes {
                        src = src.replace(&format!("  r{k} = load.{ty} notrap b{}\n", if k == 0 { String::new() } else { format!("+{}", k as i64 * width) }), "");
                        src = src.replace(&format!("{op} l{k}, r{k}"), &format!("{op}.{ty} l{k}"));
                    }
                }
                src.push_str(r#"
func @drive(i64, i64) -> i64, i64, i8 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 32 align 16
block0(x: i64, y: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pd = stack_addr ss2
  store x, pa
  store y, pa+8
  store y, pb
  store x, pb+8
  mark = iconst.i8 195
  store mark, pd+16
  call @f(pa, pb, pd)
  a = load.i64 pd
  b = load.i64 pd+8
  c = load.i8 pd+16
  return a, b, c
}
"#);
                let (original, optimized, changed) = run_slp_target(&src, false, true);
                assert!(changed, "{ty} {op}");
                let f = optimized.body(optimized.decls.func_by_name("f").unwrap()).unwrap();
                let ir = f.to_string();
                assert!(ir.contains(&format!("v{op}.{lane_shape}")), "{ir}");
                assert_eq!(ir.matches("load.v128").count(), if unary { 1 } else { 2 }, "{ir}");
                assert!(!run_slp_target(&src, true, false).2);

                let driver = original.decls.func_by_name("drive").unwrap();
                for (x, y) in [
                    (0x0080_8000_ff7f_ffffu64, 0x7fff_00ff_ffff_8080u64),
                    (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
                    (0, 0xffff_ffff_ffff_ffff),
                ] {
                    let args = [Val::i64(x as i64), Val::i64(y as i64)];
                    let before = run_outcome(&original, driver, &args, 1_000);
                    assert!(before.result.is_ok(), "{:?}", before.result);
                    check_refines(&before, &run_outcome(&optimized, driver, &args, 1_000)).unwrap();
                }
            }
        }
    }

    #[test]
    fn aarch64_narrow_slp_does_not_invent_vector_alignment() {
        let offsets = narrow_offsets(16, 1);
        let src = narrow_stores_fn("f", "i8", "iadd", 1, &offsets, ("notrap aligned ", "notrap aligned "), true);
        let (_, m, changed) = run_slp_target(&src, false, true);
        assert!(changed, "natural-aligned scalar accesses should still pack:\n{src}");
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut n = 0;
        for &(_, i) in f.layout_insts().collect::<Vec<_>>().iter() {
            match *f.inst(i) {
                InstData::Load { ty: Type::V128, flags, .. } => {
                    n += 1;
                    assert!(flags.contains(MemFlags::NOTRAP), "flags: {flags:?}\n{f}");
                    assert!(!flags.contains(MemFlags::ALIGNED), "scalar alignment must not widen to vector alignment:\n{f}");
                    assert!(!flags.contains(MemFlags::ALIGN16), "scalar alignment must not become ALIGN16:\n{f}");
                }
                InstData::Store { flags, value, .. } if f.value_type(value) == Type::V128 => {
                    n += 1;
                    assert!(flags.contains(MemFlags::NOTRAP), "flags: {flags:?}\n{f}");
                    assert!(!flags.contains(MemFlags::ALIGNED), "scalar alignment must not widen to vector alignment:\n{f}");
                    assert!(!flags.contains(MemFlags::ALIGN16), "scalar alignment must not become ALIGN16:\n{f}");
                }
                _ => {}
            }
        }
        assert_eq!(n, 3, "expected 2 vector loads and 1 vector store:\n{f}");

        let src = narrow_stores_fn("f", "i8", "iadd", 1, &offsets, ("notrap aligned align16 ", "notrap aligned "), true);
        let (_, m, changed) = run_slp_target(&src, false, true);
        assert!(changed, "align16 scalar accesses should pack:\n{src}");
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let mut n = 0;
        for &(_, i) in f.layout_insts().collect::<Vec<_>>().iter() {
            match *f.inst(i) {
                InstData::Load { ty: Type::V128, flags, .. } => {
                    n += 1;
                    assert!(flags.contains(MemFlags::ALIGNED) && flags.contains(MemFlags::ALIGN16), "flags: {flags:?}\n{f}");
                }
                InstData::Store { flags, value, .. } if f.value_type(value) == Type::V128 => {
                    n += 1;
                    assert!(flags.contains(MemFlags::ALIGNED) && flags.contains(MemFlags::ALIGN16), "flags: {flags:?}\n{f}");
                }
                _ => {}
            }
        }
        assert_eq!(n, 3, "expected 2 vector loads and 1 vector store:\n{f}");
    }

    #[test]
    fn aarch64_narrow_slp_refines_with_canary_and_words() {
        let bytes = narrow_stores_fn("bytes", "i8", "iadd", 1, &narrow_offsets(16, 1), NOTRAP, true);
        let words = narrow_stores_fn("words", "i16", "iadd", 2, &narrow_offsets(8, 2), NOTRAP, true);
        let drive = r#"
func @drive(i64, i64) -> i64, i64, i64, i64, i8 export {
  ss0 = slot 32 align 16
  ss1 = slot 16 align 16
  ss2 = slot 32 align 16
  ss3 = slot 16 align 16
  ss4 = slot 16 align 16
  ss5 = slot 16 align 16
block0(x: i64, y: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pd = stack_addr ss2
  qa = stack_addr ss3
  qb = stack_addr ss4
  qd = stack_addr ss5
  store x, pa
  store y, pa+8
  store y, pb
  store y, pb+8
  store x, qa
  store y, qa+8
  store y, qb
  store y, qb+8
  canary = iconst.i8 90
  store canary, pd+16
  call @bytes(pa, pb, pd)
  call @words(qa, qb, qd)
  r0 = load.i64 pd
  r1 = load.i64 pd+8
  b = load.i8 pd+16
  w0 = load.i64 qd
  w1 = load.i64 qd+8
  return r0, r1, w0, w1, b
}
"#;
        let src = format!("{bytes}{words}{drive}");
        let (orig, m, changed) = run_slp_target(&src, false, true);
        assert!(changed, "expected narrow bytes and words to pack:\n{src}");
        let bid = m.decls.func_by_name("bytes").unwrap();
        let wid = m.decls.func_by_name("words").unwrap();
        let bf = m.body(bid).unwrap();
        let wf = m.body(wid).unwrap();
        let vstores = |f: &Function| {
            f.layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
                .count()
        };
        let scalar_stores = |f: &Function| {
            f.layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if matches!(f.value_type(value), Type::I8 | Type::I16)))
                .count()
        };
        assert_eq!(vstores(bf), 1, "bytes:\n{bf}");
        assert_eq!(scalar_stores(bf), 0, "bytes:\n{bf}");
        assert!(format!("{bf}").contains("viadd.i8x16"), "{bf}");
        assert_eq!(vstores(wf), 1, "words:\n{wf}");
        assert_eq!(scalar_stores(wf), 0, "words:\n{wf}");
        assert!(format!("{wf}").contains("viadd.i16x8"), "{wf}");

        let drive_id = m.decls.func_by_name("drive").unwrap();
        for (x, y) in [
            (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
            (0xffff_ffff_ffff_ffffu64, 0),
            (0x7f80_7f80_7f80_7f80u64, 0x0101_0101_0101_0101u64),
        ] {
            let args = [Val::i64(x as i64), Val::i64(y as i64)];
            let before = run_outcome(&orig, drive_id, &args, 1000);
            assert!(before.result.is_ok(), "original driver trapped: {:?}", before.result);
            let after = run_outcome(&m, drive_id, &args, 1000);
            assert_eq!(after.result, before.result);
            check_refines(&before, &after).unwrap();
        }
    }

    #[test]
    fn aarch64_narrow_slp_negative_controls() {
        let offsets16 = narrow_offsets(16, 1);
        let duplicate = narrow_stores_fn("f", "i16", "iadd", 2, &[0, 2, 4, 6, 8, 10, 12, 12], NOTRAP, true);
        assert!(!run_slp_target(&duplicate, false, true).2);
        let volatile = narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, ("volatile ", "notrap "), true);
        assert!(!run_slp_target(&volatile, false, true).2);

        // Partial run: only a complete 16-byte group is a seed.
        for (ty, lanes, esz) in [("i8", 15usize, 1i64), ("i16", 7usize, 2i64)] {
            let src = narrow_stores_fn("f", ty, "iadd", esz, &narrow_offsets(lanes, esz), NOTRAP, true);
            let (_, m, changed) = run_slp_target(&src, false, true);
            assert!(!changed, "partial {ty} run must stay scalar:\n{}", m.body(m.decls.func_by_name("f").unwrap()).unwrap());
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })));
            assert!(!format!("{f}").contains("viadd."));
        }

        // Hole in the offsets.
        let hole = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let src = narrow_stores_fn("f", "i8", "iadd", 1, &hole, NOTRAP, true);
        let (_, m, changed) = run_slp_target(&src, false, true);
        assert!(!changed, "non-contiguous offsets must stay scalar:\n{}", m.body(m.decls.func_by_name("f").unwrap()).unwrap());

        // Mixed lane operations.
        let mut mixed = narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, NOTRAP, true);
        for k in (1..16).step_by(2) {
            mixed = mixed.replace(&format!("  s{k} = iadd"), &format!("  s{k} = isub"));
        }
        let (_, m, changed) = run_slp_target(&mixed, false, true);
        assert!(!changed, "mixed lane ops must stay scalar:\n{}", m.body(m.decls.func_by_name("f").unwrap()).unwrap());

        // Unsupported opcode.
        let src = narrow_stores_fn("f", "i8", "udiv", 1, &offsets16, NOTRAP, true);
        let (_, m, changed) = run_slp_target(&src, false, true);
        assert!(!changed, "udiv must stay scalar:\n{}", m.body(m.decls.func_by_name("f").unwrap()).unwrap());

        // Contiguous stores but non-contiguous source loads: no arbitrary gather.
        let src = narrow_stores_fn("f", "i8", "iadd", 2, &offsets16, NOTRAP, true);
        let (_, m, changed) = run_slp_target(&src, false, true);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert!(!changed, "non-contiguous lane loads must not gather:\n{f}");
        assert!(!format!("{f}").contains("insertlane"), "{f}");
        assert!(
            !f.layout_insts().any(|(_, i)| {
                matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })
                    || matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
            })
        );

        // Interleaved stores and loads without noalias cannot reorder safely.
        let src = narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, NOTRAP, false);
        let (_, m, changed) = run_slp_target(&src, false, true);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert!(!changed, "may-alias interleaved accesses must stay scalar:\n{f}");
        assert!(
            !f.layout_insts().any(|(_, i)| {
                matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })
                    || matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
            })
        );

        // A store to a source byte between the scalar accesses blocks the load move.
        let mut src = narrow_stores_fn("f", "i8", "iadd", 1, &offsets16, NOTRAP, true);
        src = src.replace("  store notrap s0, d\n", "  store notrap s0, d\n  store notrap s0, a+1\n");
        let (_, m, changed) = run_slp_target(&src, false, true);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert!(!changed, "a store to a loaded source byte must block packing:\n{f}");
        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })));

    }

    #[test]
    fn aarch64_narrow_slp_rolls_back_failed_group_and_refines() {
        let mut src = String::from(
            "func @rollback(i64, i64, i64, i64) local {\n  noalias_args 0 1 2 3\nblock0(a: i64, b: i64, c: i64, d: i64):\n",
        );
        // First group: contiguous stores, but its loads are non-contiguous,
        // so the graph attempt must roll back completely.
        for k in 0..16 {
            let lo = k * 2;
            src.push_str(&format!("  la{k} = load.i8 notrap a+{lo}\n"));
            src.push_str(&format!("  ra{k} = load.i8 notrap b+{lo}\n"));
            src.push_str(&format!("  sa{k} = iadd la{k}, ra{k}\n"));
            src.push_str(&format!("  store notrap sa{k}, d+{k}\n"));
        }
        // Second group: same base/type, separated by a gap; valid contiguous loads.
        for k in 0..16 {
            src.push_str(&format!("  lb{k} = load.i8 notrap b+{k}\n"));
            src.push_str(&format!("  rb{k} = load.i8 notrap c+{k}\n"));
            src.push_str(&format!("  sb{k} = iadd lb{k}, rb{k}\n"));
            src.push_str(&format!("  store notrap sb{k}, d+{}\n", 32 + k));
        }
        src.push_str("  return\n}\n");
        src.push_str(
            r#"
func @drive(i64, i64) -> i64, i64, i64, i64 export {
  ss0 = slot 32 align 16
  ss1 = slot 32 align 16
  ss2 = slot 32 align 16
  ss3 = slot 64 align 16
block0(x: i64, y: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pc = stack_addr ss2
  pd = stack_addr ss3
  store x, pa
  store y, pa+8
  store x, pa+16
  store y, pa+24
  store y, pb
  store x, pb+8
  store y, pb+16
  store x, pb+24
  store x, pc
  store y, pc+8
  store x, pc+16
  store y, pc+24
  call @rollback(pa, pb, pc, pd)
  r0 = load.i64 pd
  r1 = load.i64 pd+8
  r2 = load.i64 pd+32
  r3 = load.i64 pd+40
  return r0, r1, r2, r3
}
"#,
        );
        let (orig, m, changed) = run_slp_target(&src, false, true);
        assert!(changed, "the valid second group should still pack after the failed first attempt");
        let rid = m.decls.func_by_name("rollback").unwrap();
        let f = m.body(rid).unwrap();
        let vstores = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128))
            .count();
        let scalar_stores = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::I8))
            .count();
        assert_eq!(vstores, 1, "only the valid group should become one vector store:\n{f}");
        assert_eq!(scalar_stores, 16, "failed group stores must remain scalar:\n{f}");
        let drive = m.decls.func_by_name("drive").unwrap();
        for (x, y) in [
            (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
            (0x8080_8080_8080_8080u64, 0x7f7f_7f7f_7f7f_7f7f),
        ] {
            let args = [Val::i64(x as i64), Val::i64(y as i64)];
            let before = run_outcome(&orig, drive, &args, 1000);
            assert!(before.result.is_ok(), "original rollback driver trapped: {:?}", before.result);
            let after = run_outcome(&m, drive, &args, 1000);
            assert_eq!(after.result, before.result);
            check_refines(&before, &after).unwrap();
        }
    }

    #[test]
    fn aarch64_narrow_slp_keeps_external_lane_uses_and_refines() {
        let mut src = narrow_stores_fn("ext", "i8", "iadd", 1, &narrow_offsets(16, 1), NOTRAP, true);
        src = src
            .replace("func @ext(i64, i64, i64) local {", "func @ext(i64, i64, i64) -> i8 local {")
            .replace("  return\n}\n", "  return s7\n}\n");
        src.push_str(
            r#"
func @drive(i64, i64) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 16 align 16
  ss2 = slot 16 align 16
block0(x: i64, y: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pd = stack_addr ss2
  store x, pa
  store y, pa+8
  store y, pb
  store x, pb+8
  r8 = call @ext(pa, pb, pd)
  r64 = uext.i64 r8
  c0 = load.i64 pd
  c1 = load.i64 pd+8
  t0 = iadd c0, c1
  t1 = iadd r64, t0
  return t1
}
"#,
        );
        let (orig, m, changed) = run_slp_target(&src, false, true);
        assert!(changed, "expected narrow stores with an external lane use to pack:\n{src}");
        let f = m.body(m.decls.func_by_name("ext").unwrap()).unwrap();
        let extracts = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::ExtractLane { shape: VecShape::I8x16, .. }))
            .count();
        assert_eq!(extracts, 1, "expected one external-lane extract:\n{f}");
        assert!(format!("{f}").contains("extractlane.i8x16"), "{f}");
        let drive = m.decls.func_by_name("drive").unwrap();
        for (x, y) in [
            (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
            (0xffff_0000_ffff_0000u64, 0x1111_2222_3333_4444),
        ] {
            let args = [Val::i64(x as i64), Val::i64(y as i64)];
            let before = run_outcome(&orig, drive, &args, 1000);
            assert!(before.result.is_ok(), "original external-use driver trapped: {:?}", before.result);
            let after = run_outcome(&m, drive, &args, 1000);
            assert_eq!(after.result, before.result);
            check_refines(&before, &after).unwrap();
        }
    }

    #[test]
    fn aarch64_narrow_slp_pipeline_gate() {
        let src = narrow_stores_fn("bytes", "i8", "iadd", 1, &narrow_offsets(16, 1), NOTRAP, true)
            .replace(" local {", " export {");
        let mut arm = parse_module(&src).unwrap();
        verify_module(&arm).unwrap();
        crate::optimize_module_hooked_for_target(&mut arm, crate::OptLevel::O2, None, "aarch64-apple-darwin", crate::InlinePolicy::Default);
        verify_module(&arm).unwrap();
        let arm_f = arm.body(arm.decls.func_by_name("bytes").unwrap()).unwrap();
        assert!(format!("{arm_f}").contains("viadd.i8x16"), "AArch64 pipeline should pack narrow stores:\n{arm_f}");

        let mut x86 = parse_module(&src).unwrap();
        verify_module(&x86).unwrap();
        crate::optimize_module_hooked_for_target(&mut x86, crate::OptLevel::O2, None, "x86_64-unknown-linux-gnu", crate::InlinePolicy::Default);
        verify_module(&x86).unwrap();
        let x86_f = x86.body(x86.decls.func_by_name("bytes").unwrap()).unwrap();
        assert!(!format!("{x86_f}").contains("viadd.i8x16"), "x86-64 pipeline must not pack narrow stores:\n{x86_f}");
    }
}
