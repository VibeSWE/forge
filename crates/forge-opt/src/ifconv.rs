//! If-conversion: turns small diamonds and triangles into `select`s.
//!
//! ```text
//! h: brif c, t, e        h: ...t insts...; ...e insts...
//! t: x = ...; jump j(x)   =>   v = select c, x, y; jump j(v)
//! e: y = ...; jump j(y)
//! ```
//! Applies when the side blocks have a single predecessor, are not cold,
//! contain at most a few pure instructions, and the join receives at most a
//! few differing values. Triangles (`brif c, t, j` with `t: ...; jump j`)
//! are handled the same way. A private return arm can also be paired with
//! a shared bare return whose operands are available on the branch edge.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

const MAX_ROUNDS: usize = 6;
/// Rounds beyond `MAIN_ROUNDS` only flatten loop-internal float diamonds so
/// multi-arm float ladders (e.g. piecewise `lerp`/`smoothstep`) finish without
/// changing integer branch flattening behavior.
const MAIN_ROUNDS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Normal,
    FloatLoop,
    ReductionTrial,
}

impl Mode {
    fn round(round: usize) -> Self {
        if round < MAIN_ROUNDS { Self::Normal } else { Self::FloatLoop }
    }
}

/// A lexicographic comparison after the early pipeline. Restrict this early
/// application to a single branch and two comparison results. In particular,
/// a load's own `notrap` flag says nothing about the other edge. Check each
/// field against an entry reference, including the full width of the load
/// (Wave29Sort.guarded_comparator).
pub(crate) fn early_comparator(f: &mut Function, cx: &PassCtx) -> bool {
    let &[head, a, b] = f.layout.as_slice() else { return false };
    if f.ro_args.len() < 2 || f.block_insts(head).len() > 8 {
        return false;
    }
    let Some(InstData::Brif { then_dest, else_dest, .. }) = f.terminator(head).map(|t| f.inst(t)) else { return false };
    let dests = (then_dest.block, else_dest.block);
    if dests != (a, b) && dests != (b, a) {
        return false;
    }
    for side in [a, b] {
        let Some((&last, body)) = f.block_insts(side).split_last() else { return false };
        let InstData::Return { args } = *f.inst(last) else { return false };
        let &[v] = f.list(args) else { return false };
        // return_arms checks dereferenceable_load for every load on either
        // side. No dependence on reads or writes in a future caller.
        if !matches!(f.value_inst_data(f.resolve(v)), Some(InstData::Icmp { .. }))
            || !body.iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. } | InstData::Load { .. }))
        {
            return false;
        }
    }
    crate::run_pass("ifconv", f, cx)
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Converting an inner diamond can make the one around it convertible
    // (`if x == y { if z ^ x { c } else { b } } else { a }`).
    let mut a = cx.level == crate::OptLevel::O3
        && cx.decls.x86_64
        && f.opt_size.level() == 0
        && select_load_arms(f);
    if f.layout.len() >= 2 {
        for round in 0..MAX_ROUNDS {
            if !ifconv_where(f, None, Mode::round(round)) {
                break;
            }
            a = true;
        }
        if a {
            // Merge the blocks left behind so both loads of a swap meet.
            crate::run_pass("cfg_simplify", f, cx);
        }
    }
    let b = swap_loads(f);
    if b {
        resolve_aliases(f);
    }
    a | b
}

/// A condition that tests a single bit of an integer, including sign
/// comparisons. Returns (input, bit number, true when that bit is set).
fn tested_bit(f: &Function, cond: Value) -> Option<(Value, u32, bool)> {
    let band = |v: Value| -> Option<(Value, u32)> {
        let InstData::Binary { op: BinaryOp::Band, args: [a, b] } = *f.value_inst_data(v)? else { return None };
        let (x, mask) = if let Some((_, k)) = iconst_of(f, b) { (a, k) } else { (b, iconst_of(f, a)?.1) };
        if !f.value_type(x).is_int() || !matches!(f.value_type(x), Type::I32 | Type::I64) || !mask.is_power_of_two() {
            return None;
        }
        Some((f.resolve(x), mask.trailing_zeros()))
    };
    if let Some((x, bit)) = band(cond) { return Some((x, bit, true)); }
    let InstData::Icmp { cc, args: [a, b] } = *f.value_inst_data(cond)? else { return None };
    let (x, cc) = if iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
        (a, cc)
    } else if iconst_of(f, a).is_some_and(|(_, k)| k == 0) {
        (b, cc.swap())
    } else { return None; };
    match cc {
        IntCC::Eq | IntCC::Ne => band(x).map(|(v, bit)| (v, bit, cc == IntCC::Ne)),
        IntCC::Slt | IntCC::Sge if matches!(f.value_type(x), Type::I32 | Type::I64) => {
            Some((f.resolve(x), f.value_type(x).bits()-1, cc == IntCC::Slt))
        }
        _ => None,
    }
}

/// Late tail merging may expose a two-way constant displacement diamond
/// after ordinary if-conversion has already run. If the two offsets differ
/// by a power of two and the guard tests one input bit, move that bit directly
/// to the offset's bit position instead of comparing and branching.
/// The selected displacement is still the same constant on each original
/// edge; no load executes earlier or on an additional path.
pub fn bit_const_diamond(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64
        || f.opt_size.level() != 0 || !f.pgo_block_counts.is_empty() || f.layout.len() < 4
    {
        return false;
    }
    let Some(entry) = f.entry_block() else { return false; };
    // A literal and a jump on both sides of a branch: few functions have
    // such a diamond, and the others need none of the tables below.
    let literal = |b: Block| {
        let &[i, t] = f.block_insts(b) else { return false };
        matches!(f.inst(i), InstData::Iconst { ty: Type::I64, .. }) && matches!(f.inst(t), InstData::Jump { .. })
    };
    let diamond = |&h: &Block| match f.terminator(h).map(|t| *f.inst(t)) {
        Some(InstData::Brif { then_dest: t, else_dest: e, .. }) => t.block != e.block && literal(t.block) && literal(e.block),
        _ => false,
    };
    if !f.layout.iter().any(diamond) {
        return false;
    }
    let mut preds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| preds[d.block.index()] += 1);
        }
    }
    let uses = use_counts(f);
    // Only private literal-producing arms with no side effects, passing a
    // single literal to their common join.
    let arm = |f: &Function, dest: BlockCall, head: Block| -> Option<(Block, u64)> {
        let b = dest.block;
        if b == head || b == entry || f.blocks[b.index()].cold
            || preds[b.index()] != 1 || !f.list(dest.args).is_empty() || !f.block_params(b).is_empty()
        { return None; }
        let &[i, t] = f.block_insts(b) else { return None; };
        let InstData::Iconst { ty: Type::I64, imm } = *f.inst(i) else { return None; };
        let InstData::Jump { dest: j } = *f.inst(t) else { return None; };
        let val = f.first_result(i);
        if f.list(j.args).len() != 1 || f.resolve(f.list(j.args)[0]) != val
            || uses[val.index()] != 1 || j.block == b || j.block == entry || j.block == head
        { return None; }
        let k = u64::try_from(imm).ok()?;
        // Address displacements must be encodable as positive signed i32.
        if k > i32::MAX as u64 { return None; }
        Some((j.block, k))
    };
    let mut changed = false;
    let blocks = f.layout.clone();
    for h in blocks {
        if f.blocks[h.index()].cold { continue; }
        let Some(term) = f.terminator(h) else { continue; };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue; };
        if then_dest.block == else_dest.block { continue; }
        let Some((x, source_bit, set_true)) = tested_bit(f, cond) else { continue; };
        let (Some((j, a)), Some((k, b))) = (arm(f, then_dest, h), arm(f, else_dest, h)) else { continue; };
        if j != k || preds[j.index()] != 2 || j == then_dest.block || j == else_dest.block
            || f.block_params(j).len() != 1 || f.blocks[j.index()].cold
        { continue; }
        let p = f.block_params(j)[0];
        if f.value_type(p) != Type::I64 || uses[p.index()] != 1 { continue; }
        // This is an address-selection optimization, not a blanket policy
        // to replace arbitrary predictable branches with arithmetic.
        let address = f.block_insts(j).iter().find_map(|&i| {
            let InstData::Binary { op: BinaryOp::Iadd, args: [u,v] } = *f.inst(i) else { return None };
            let (u,v) = (f.resolve(u), f.resolve(v));
            if u == p && v != p { Some((i,v)) }
            else if v == p && u != p { Some((i,u)) }
            else { None }
        });
        let Some((address, base)) = address else { continue };
        let diff = a.abs_diff(b);
        if !diff.is_power_of_two() || diff.trailing_zeros() > source_bit { continue; }
        let common = a.min(b);
        let set_arm = if set_true { a } else { b };
        let invert = set_arm == common;
        let ty = f.value_type(x);
        let mut seq = Vec::new();
        let src = if invert {
            let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Bnot, ty, arg: x }, ty);
            seq.push(i); v
        } else { x };
        let shift = source_bit - diff.trailing_zeros();
        let src = if shift != 0 {
            let (i, v) = make_const(f, ty, u128::from(shift)).unwrap();
            seq.push(i);
            let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [src, v] }, ty);
            seq.push(i); v
        } else { src };
        let (i, mask) = make_const(f, ty, u128::from(diff)).unwrap();
        seq.push(i);
        let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [src, mask] }, ty);
        seq.push(i);
        let v = if ty != Type::I64 {
            let (i,v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: v }, Type::I64);
            seq.push(i); v
        } else { v };
        // For a new carry-containing offset pair, pass just the variable
        // delta to the private join. Reassociate its unique address user
        // to (base + delta) + common so the backend can use a single LEA
        // even when the address is kept across multiple memory accesses.
        let carry = (a ^ b) != diff;
        if carry {
            let (ki, k) = make_const(f, Type::I64, u128::from(common)).unwrap();
            let (si, sum) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base,p] }, Type::I64);
            f.copy_loc(address, ki);
            f.copy_loc(address, si);
            let at = f.block_insts(j).iter().position(|&i| i == address).unwrap();
            f.blocks[j.index()].insts.splice(at..at, [si,ki]);
            *f.inst_mut(address) = InstData::Binary { op: BinaryOp::Iadd, args: [sum,k] };
        }
        let v = if common != 0 && !carry {
            let (i,c) = make_const(f, Type::I64, u128::from(common)).unwrap();
            seq.push(i);
            let (i,v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v,c] }, Type::I64);
            seq.push(i); v
        } else { v };
        let dest = f.block_call(j, &[v]);
        seq.push(f.make_inst(InstData::Jump { dest }, &[]));
        for &i in &seq { f.copy_loc(term, i); }
        let pos = f.block_insts(h).len()-1;
        f.blocks[h.index()].insts.splice(pos..pos+1, seq);
        if std::env::var_os("FORGE_BIT_DIAMOND_STATS").is_some() {
            eprintln!("bit-const-diamond {}: bit {} -> {}, offsets {a}/{b}", f.name, source_bit, diff.trailing_zeros());
        }
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::run_pass("cfg_simplify", f, cx);
    }
    changed
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadArmEnd {
    Return,
    Jump(Block),
}

struct LoadArm {
    base: Value,
    offset: i32,
    ty: Type,
    flags: MemFlags,
    end: LoadArmEnd,
}

/// Match a private side block that does nothing except compute a constant
/// displacement, load one scalar and return or pass it to a common join.
fn load_arm(f: &Function, b: Block) -> Option<LoadArm> {
    if f.blocks[b.index()].cold || !f.block_params(b).is_empty() {
        return None;
    }
    let (&term, body) = f.block_insts(b).split_last()?;
    let (&ld, addr_insts) = body.split_last()?;
    if addr_insts.len() > 2 { return None; }
    let InstData::Load { ty, flags, addr, offset } = *f.inst(ld) else { return None };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() || f.value_type(addr) != Type::I64 {
        return None;
    }
    let r = f.first_result(ld);
    let (end, args) = match *f.inst(term) {
        InstData::Return { args } => (LoadArmEnd::Return, args),
        InstData::Jump { dest } => (LoadArmEnd::Jump(dest.block), dest.args),
        _ => return None,
    };
    if f.list(args) != [r] { return None; }
    let mut base = f.resolve(addr);
    let mut off = offset;
    let addr_def = f.value_inst(base);
    if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(base) {
        let (x, k) = match (iconst_of(f, a), iconst_of(f, b)) {
            (None, Some((_, k))) => (a, k),
            (Some((_, k)), None) => (b, k),
            _ => return None,
        };
        let delta = i32::try_from(k as u64 as i64).ok()?;
        off = off.checked_add(delta)?;
        base = f.resolve(x);
    } else if !addr_insts.is_empty() {
        return None;
    }
    for &i in addr_insts {
        if Some(i) != addr_def && !matches!(f.inst(i), InstData::Iconst { .. }) {
            return None;
        }
    }
    Some(LoadArm { base, offset: off, ty, flags, end })
}

/// Convert a private two-way load diamond to a single conditional address
/// followed by a load. Unlike speculation of both loads, this still accesses
/// exactly one original address even when the other address would trap.
/// Restrict to nearby offsets that can use an x86 SIB scale.
fn select_load_arms(f: &mut Function) -> bool {
    if f.layout.len() < 3 { return false; }
    let Some(entry) = f.entry_block() else { return false };
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| npreds[d.block.index()] += 1);
        }
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        let Some(term) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        let (tb, eb) = (then_dest.block, else_dest.block);
        if tb == eb || tb == h || eb == h || tb == entry || eb == entry
            || npreds[tb.index()] != 1 || npreds[eb.index()] != 1
            || !f.list(then_dest.args).is_empty() || !f.list(else_dest.args).is_empty()
        {
            continue;
        }
        if !f.pgo_block_counts.is_empty() {
            let t = f.pgo_block_counts.get(tb.index()).copied().unwrap_or(0);
            let e = f.pgo_block_counts.get(eb.index()).copied().unwrap_or(0);
            if u128::from(t.min(e)) * 10 < u128::from(t) + u128::from(e) { continue; }
        }
        let (Some(t), Some(e)) = (load_arm(f, tb), load_arm(f, eb)) else { continue };
        if t.base != e.base || t.ty != e.ty || t.end != e.end { continue; }
        if matches!(t.end, LoadArmEnd::Jump(j) if j == h || j == tb || j == eb) { continue; }
        // A shared input must be defined outside both arms.
        match f.value_def(t.base) {
            ValueDef::Param(b, _) if b == tb || b == eb => continue,
            ValueDef::Result(i, _) if f.block_insts(tb).contains(&i) || f.block_insts(eb).contains(&i) => continue,
            _ => {}
        }
        let delta = i64::from(t.offset).abs_diff(i64::from(e.offset));
        if !matches!(delta, 1 | 2 | 4 | 8) { continue; }
        let ty = Type::I64;
        let (zi, z) = make1(f, InstData::Iconst { ty, imm: 0 }, ty);
        let (oi, o) = make1(f, InstData::Iconst { ty, imm: 1 }, ty);
        let args = if t.offset > e.offset { [o, z] } else { [z, o] };
        let (si, index) = make1(f, InstData::Select { cond: f.resolve(cond), args }, ty);
        let mut inserted = vec![zi, oi, si];
        let scaled = if delta == 1 {
            index
        } else {
            let (ki, k) = make1(f, InstData::Iconst { ty, imm: i64::from(delta.trailing_zeros()) }, ty);
            let (mi, m) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [index, k] }, ty);
            inserted.extend([ki, mi]);
            m
        };
        let (ai, addr) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [t.base, scaled] }, ty);
        let (li, val) = make1(f, InstData::Load { ty: t.ty, flags: t.flags.common(e.flags), addr, offset: t.offset.min(e.offset) }, t.ty);
        inserted.extend([ai, li]);
        let end = match t.end {
            LoadArmEnd::Return => InstData::Return { args: f.make_list(&[val]) },
            LoadArmEnd::Jump(j) => {
                npreds[j.index()] -= 1; // two old incoming edges collapse into one
                InstData::Jump { dest: f.block_call(j, &[val]) }
            }
        };
        let insts = &mut f.blocks[h.index()].insts;
        insts.pop();
        insts.extend(inserted);
        insts.push(term);
        f.insts[term.index()] = end;
        npreds[tb.index()] -= 1;
        npreds[eb.index()] -= 1;
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

type Address = (Value, i64);

/// `addr` as `c ? p : q` with `p`, `q` as (base, constant offset): a select
/// of pointers, or a base plus a select of constants (what instcombine makes
/// of `c ? base + k1 : base + k2`).
fn select_addr(f: &Function, addr: Value) -> Option<(Value, Address, Address)> {
    match *f.value_inst_data(addr)? {
        InstData::Select { cond, args: [p, q] } => Some((f.resolve(cond), (f.resolve(p), 0), (f.resolve(q), 0))),
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            for (base, sel) in [(x, y), (y, x)] {
                if let Some(&InstData::Select { cond, args: [a, b] }) = f.value_inst_data(sel)
                    && let (Some((_, ka)), Some((_, kb))) = (iconst_of(f, a), iconst_of(f, b))
                {
                    return Some((f.resolve(cond), (base, ka as u64 as i64), (base, kb as u64 as i64)));
                }
            }
            None
        }
        _ => None,
    }
}

/// A conditional swap through pointers, `x = *(c ? q : p); y = *(c ? p : q)`
/// (sorting networks: `swap_if_less`), loads both `p` and `q` either way:
/// load them first and select the values, so the loads do not wait for the
/// compare.
fn swap_loads(f: &mut Function) -> bool {
    let mut has_select = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if matches!(f.inst(i), InstData::Select { .. }) {
                has_select = true;
                break;
            }
        }
        if has_select {
            break;
        }
    }
    if !has_select {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if f.blocks[b.index()].insts.len() < 4 {
            continue;
        }
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i1 = f.blocks[b.index()].insts[k];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i1) else {
                k += 1;
                continue;
            };
            let Some((cond, p, q)) = select_addr(f, addr) else {
                k += 1;
                continue;
            };
            // This rewrite selects loaded scalar values. V128 requires a
            // vector mask and VSelect, not the scalar Select formed below.
            if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
                k += 1;
                continue;
            }
            let op = (offset as i64).checked_add(p.1).and_then(|o| i32::try_from(o).ok());
            let oq = (offset as i64).checked_add(q.1).and_then(|o| i32::try_from(o).ok());
            let (Some(op), Some(oq)) = (op, oq) else {
                k += 1;
                continue;
            };
            // The partner load, with nothing writing memory or synchronizing
            // (an acquire load or fence) in between: the rewrite reads both
            // pointers at the first load.
            let mut partner = None;
            for (j, &i2) in f.blocks[b.index()].insts.iter().enumerate().skip(k + 1) {
                let d = *f.inst(i2);
                if let InstData::Load { ty: t2, flags: fl2, addr: a2, offset: o2 } = d
                    && t2 == ty
                    && o2 == offset
                    && !fl2.contains(MemFlags::VOLATILE)
                    && let Some((c2, p2, q2)) = select_addr(f, a2)
                    && c2 == cond
                    && p2 == q
                    && q2 == p
                {
                    partner = Some((j, i2, fl2));
                    break;
                }
                if d.writes_memory() || d.is_sync_barrier() || d.is_call() || d.is_terminator() {
                    break;
                }
            }
            let Some((_, i2, fl2)) = partner else {
                k += 1;
                continue;
            };
            // Each pointer is read by one of the two loads whatever `c` is:
            // keep only the guarantees both loads had.
            let flags = flags.common(fl2);
            let (li_p, vp) = make1(f, InstData::Load { ty, flags, addr: p.0, offset: op }, ty);
            let (li_q, vq) = make1(f, InstData::Load { ty, flags, addr: q.0, offset: oq }, ty);
            let (s1, v1) = make1(f, InstData::Select { cond, args: [vq, vp] }, ty);
            let (s2, v2) = make1(f, InstData::Select { cond, args: [vp, vq] }, ty);
            // x = *(c ? p : q) = c ? *p : *q ; y = *(c ? q : p)
            f.insts[s1.index()] = InstData::Select { cond, args: [vp, vq] };
            f.insts[s2.index()] = InstData::Select { cond, args: [vq, vp] };
            let r1 = f.first_result(i1);
            let r2 = f.first_result(i2);
            let insts = &mut f.blocks[b.index()].insts;
            insts.retain(|&x| x != i1 && x != i2);
            for (n, ins) in [li_p, li_q, s1, s2].into_iter().enumerate() {
                insts.insert(k + n, ins);
            }
            f.replace_uses(r1, v1);
            f.replace_uses(r2, v2);
            changed = true;
            k += 4;
        }
    }
    changed
}

const MAX_SIDE_INSTS: usize = 3;
/// Pure-only private side blocks may hold one extra instruction (e.g. an inner
/// `ifconv` result `icmp + bxor + select` feeding an enclosing range check).
const MAX_PURE_SIDE_INSTS: usize = 4;
/// Inside a loop, pure float diamonds/triangles that flatten into `select`
/// chains (e.g. piecewise `lerp` / `smoothstep` / multi-arm clamps) unblock
/// the loop vectorizer, which requires a single block chain. Cheap integer
/// loop arms without heavy multiply/divide/overflow ops may use up to
/// `MAX_LOOP_INT_PURE_SIDE_INSTS`, while heavier integer arms keep the
/// standard `MAX_PURE_SIDE_INSTS` budget.
const MAX_LOOP_PURE_SIDE_INSTS: usize = 10;
const MAX_LOOP_INT_PURE_SIDE_INSTS: usize = 6;
const MAX_LOOP_SHARED_PURE_INSTS: usize = 5;
const MAX_LOOP_DIAMOND_COST: usize = 14;
const MAX_SELECTS: usize = 3;
const MAX_LOOP_SELECTS: usize = 4;
/// Instructions and blocks that one round may walk to answer the questions
/// [`try_cond_store_ifconv`] asks about the function; all [`MAX_ROUNDS`]
/// together take some 0.2 s. A round converts thousands of conditional stores
/// in a function of 1000 instructions, and some twenty in one of 100000.
const MAX_COND_STORE_WORK: usize = 1 << 22;

/// The budget a side block needed. `FloatLoop` is for float diamonds, and for
/// the integer arm of [`trial_reduction`].
#[derive(Copy, Clone, PartialEq, Eq)]
enum SideBudget {
    Standard,
    IntLoop,
    FloatLoop,
}

impl SideBudget {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::FloatLoop, _) | (_, Self::FloatLoop) => Self::FloatLoop,
            (Self::IntLoop, _) | (_, Self::IntLoop) => Self::IntLoop,
            (Self::Standard, Self::Standard) => Self::Standard,
        }
    }
}

/// Heavy integer ops that must not use the widened integer loop side budget.
fn has_heavy_int_op(f: &Function, body: &[Inst]) -> bool {
    body.iter().any(|&i| {
        matches!(
            f.inst(i),
            InstData::Binary {
                op: BinaryOp::Imul | BinaryOp::Udiv | BinaryOp::Sdiv | BinaryOp::Urem | BinaryOp::Srem,
                ..
            } | InstData::Overflow { .. }
        )
    })
}

/// Whether a branch is a float diamond/triangle: its condition is a floating-point
/// compare (`fcmp`) or at least one differing selected result is `f32`/`f64`.
fn is_float_diamond(f: &Function, cond: Value, a: &[Value], b: &[Value]) -> bool {
    matches!(f.value_inst_data(f.resolve(cond)), Some(InstData::Fcmp { .. }))
        || a.iter().zip(b).any(|(&x, &y)| x != y && f.value_type(x).is_float())
}

/// Pure and safe to speculate unconditionally (`NonNull` is UB on zero and
/// must never be speculated across a guard).
fn speculatable_pure(d: &InstData) -> bool {
    d.is_pure()
        && !matches!(
            d,
            InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::TlsAddr { .. }
        )
}

/// Weighted cost of a pure instruction when deciding whether to speculate a
/// loop-internal branch arm.
fn pure_weight(d: &InstData) -> usize {
    match d {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::Vconst { .. }
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. } => 0,
        InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. } => 4,
        _ => 1,
    }
}

/// Lazily computed set of blocks that belong to at least one natural loop.
fn is_in_loop(f: &Function, b: Block, cache: &mut Option<Option<BitSet>>) -> bool {
    let set = cache.get_or_insert_with(|| {
        if !may_have_loops(f) {
            return None;
        }
        let ana = analyses_loops(f);
        let mut bits = BitSet::new(f.blocks.len());
        for l in &ana.li().loops {
            for &lb in &l.blocks {
                bits.insert(lb.index());
            }
        }
        Some(bits)
    });
    set.as_ref().is_some_and(|s| s.contains(b.index()))
}

/// If `b` is a candidate side block, returns its jump target, whether it is
/// shared with other predecessors (`npreds[b] > 1`, meaning it must be cloned
/// rather than moved into `h`), its weighted pure instruction cost, and
/// whether it relied on the widened loop-float pure budget.
#[allow(clippy::too_many_arguments)]
fn side_block(
    f: &Function,
    b: Block,
    npreds: &[u32],
    h: Block,
    entry: Block,
    an: &mut Option<Analyses>,
    uses_cache: &mut Option<Vec<u32>>,
    loop_blocks: &mut Option<Option<BitSet>>,
    mode: Mode,
) -> Option<(BlockCall, bool, usize, SideBudget)> {
    let np = npreds[b.index()];
    if np == 0 || f.blocks[b.index()].cold || b == h || b == entry {
        return None;
    }
    let shared = np > 1;
    let insts = f.block_insts(b);
    let (&last, body) = insts.split_last()?;
    let InstData::Jump { dest } = *f.inst(last) else { return None };
    if dest.block == b || dest.block == h {
        return None;
    }
    // Constants cost nothing to compute on the path that does not need them.
    let non_const = body.iter().filter(|&&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Fconst { .. })).count();
    let all_pure = body.iter().all(|&i| speculatable_pure(f.inst(i)));
    let weight = if all_pure { body.iter().map(|&i| pure_weight(f.inst(i))).sum() } else { non_const };
    if shared {
        // Cloning a shared side block duplicates its instructions into `h`,
        // so keep it tiny and free of dominance-dependent loads. Also verify
        // that none of `b`'s parameters or defined values escape `b` (e.g.
        // when `b` is a loop header dominating `h` and `dest.block`): bypassing
        // `b` on one edge would leave those dominating values stale.
        let budget = if non_const <= MAX_SIDE_INSTS && body.len() <= MAX_SIDE_INSTS + 3 {
            SideBudget::Standard
        } else if all_pure
            && weight <= MAX_LOOP_SHARED_PURE_INSTS
            && body.len() <= MAX_LOOP_SHARED_PURE_INSTS + 3
            && is_in_loop(f, h, loop_blocks)
        {
            SideBudget::FloatLoop
        } else {
            return None;
        };
        if !all_pure && !body.iter().all(|&i| speculatable_pure(f.inst(i)) || dereferenceable_load(f, i)) {
            return None;
        }
        let mut defs: SmallVec<[Value; 8]> = SmallVec::new();
        for &p in f.block_params(b) {
            let r = f.resolve(p);
            if !defs.contains(&r) {
                defs.push(r);
            }
        }
        for &i in body {
            for r in f.inst_results(i) {
                let r = f.resolve(r);
                if !defs.contains(&r) {
                    defs.push(r);
                }
            }
        }
        if !defs.is_empty() {
            let uses = uses_cache.get_or_insert_with(|| use_counts(f));
            let mut internal: SmallVec<[u32; 8]> = smallvec::smallvec![0; defs.len()];
            for &i in insts {
                f.for_each_arg(i, |v| {
                    let r = f.resolve(v);
                    if let Some(pos) = defs.iter().position(|&d| d == r) {
                        internal[pos] += 1;
                    }
                });
            }
            if defs.iter().enumerate().any(|(idx, &d)| uses[d.index()] > internal[idx]) {
                return None;
            }
        }
        return Some((dest, true, weight, budget));
    }
    let limit = if all_pure { MAX_PURE_SIDE_INSTS } else { MAX_SIDE_INSTS };
    let loop_limit = if mode == Mode::ReductionTrial { MAX_LOOP_DIAMOND_COST } else { MAX_LOOP_PURE_SIDE_INSTS };
    let budget = if non_const <= limit {
        SideBudget::Standard
    } else if all_pure && weight <= loop_limit && is_in_loop(f, h, loop_blocks) {
        if weight <= MAX_LOOP_INT_PURE_SIDE_INSTS && !has_heavy_int_op(f, body) {
            SideBudget::IntLoop
        } else {
            SideBudget::FloatLoop
        }
    } else {
        return None;
    };
    if !all_pure
        && !body
            .iter()
            .all(|&i| speculatable_pure(f.inst(i)) || dereferenceable_load(f, i) || covered_load(f, i, dest.block, &mut 0) || loaded_before_cached(f, i, h, an))
    {
        return None;
    }
    Some((dest, false, weight, budget))
}

/// Reference argument guarantees hold throughout this function, including
/// paths on which the original conditional load was not executed. Check the
/// whole nonvolatile field as in Wave29Sort.guarded_comparator.
fn dereferenceable_load(f: &Function, i: Inst) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (Base::Val(base), off) = decompose(f, addr, offset as i64) else { return false };
    let Some(entry) = f.entry_block() else { return false };
    let params = f.block_params(entry);
    off >= 0 && f.deref_args.iter().chain(&f.ro_args).any(|&(arg, size)| {
        params.get(arg as usize).is_some_and(|&p| f.resolve(p) == base)
            && off <= i64::from(size) - ty.bytes() as i64
    })
}

/// Whether `[off, off + size)` stays inside `[base, base + len)` without
/// wrapping the offset arithmetic: a wrapped end must not look in range.
fn within(off: i64, size: i64, base: i64, len: i64) -> bool {
    base <= off && off.checked_add(size).zip(base.checked_add(len)).is_some_and(|(end, limit)| end <= limit)
}

/// A load that may run early: the join block loads a range covering it
/// before any side effect, so if it could fault the program faults anyway
/// (e.g. `(a.0, a.1) < (b.0, b.1)` on slice elements that are then copied
/// as a whole). `work`: as in [`covered_access_at_join`].
fn covered_load(f: &Function, i: Inst, join: Block, work: &mut usize) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (base, off) = decompose(f, addr, offset as i64);
    let size = ty.bytes() as i64;
    // In-bounds loads from this function's stack slots cannot fault.
    if let Base::Slot(s) = base {
        return within(off, size, 0, f.slots[s.index()].size as i64);
    }
    covered_access_at_join(f, base, off, size, join, work)
}

/// Whether the code from `join` on reads `size` bytes at `base + off` before
/// any side effect. The jumps may lead back to a loop header: once a block
/// defines the base again, its load is the next trip's and proves nothing here
/// (Lean `Wave29CoveredLoad.covered_sound`, `old_check_counterexample`).
/// Gives up once `work` is past [`MAX_COND_STORE_WORK`] ([`walk_within`]).
fn covered_access_at_join(f: &Function, base: crate::alias::Base, off: i64, size: i64, join: Block, work: &mut usize) -> bool {
    use crate::alias::{Base, decompose};
    if matches!(base, Base::Unknown) {
        return false;
    }
    // Follow unconditional jumps from the join (inlined comparators end in
    // a block that jumps on to the code using the result).
    let mut blk = join;
    for _ in 0..4 {
        let insts = f.block_insts(blk);
        let Some((&last, body)) = insts.split_last() else { return false };
        if !walk_within(work, insts.len()) {
            return false;
        }
        if let Base::Val(b) = base
            && (f.block_params(blk).contains(&b) || insts.iter().any(|&j| f.inst_results(j).any(|r| r == b)))
        {
            return false;
        }
        for &j in body {
            match *f.inst(j) {
                InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                    let (b2, o2) = decompose(f, a2, off2 as i64);
                    if b2 == base && within(off, size, o2, t2.bytes() as i64) {
                        return true;
                    }
                }
                // A copy reads its source before writing anything (e.g. the
                // element moved into the scratch buffer of a partition).
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [_, src, n] } => {
                    let (b2, o2) = decompose(f, src, 0);
                    return crate::util::iconst_of(f, n)
                        .and_then(|(_, len)| i64::try_from(len).ok())
                        .is_some_and(|len| b2 == base && within(off, size, o2, len));
                }
                ref d if d.is_pure() => {}
                _ => return false,
            }
        }
        match *f.inst(last) {
            InstData::Jump { dest } if dest.block != blk => blk = dest.block,
            // Both edges to one block (a select not formed yet).
            InstData::Brif { then_dest, else_dest, .. } if then_dest.block == else_dest.block && then_dest.block != blk => {
                blk = then_dest.block
            }
            _ => return false,
        }
    }
    false
}

/// The CFG and dominator tree of the function, computed on first use and
/// dropped by the caller whenever it changes the function.
type Analyses = std::rc::Rc<crate::util::Analyses>;

/// A load that may run at the end of `h` because the same bytes were
/// already read on every path to `h`, by a load in a dominator of `h`, and
/// no call (which could free them) lies on any path from that load to `h`
/// (e.g. the pivot of a partition, read once before the loop and compared
/// field by field in it).
/// The analyses are shared between queries.
fn loaded_before_cached(f: &Function, i: Inst, h: Block, an: &mut Option<Analyses>) -> bool {
    if !matches!(*f.inst(i), InstData::Load { flags, ty, .. } if !flags.contains(MemFlags::VOLATILE) && !ty.is_vector()) {
        return false;
    }
    let ana = an.get_or_insert_with(|| crate::util::analyses_dom(f));
    loaded_before_in(f, &ana.cfg, ana.dt(), i, h)
}

/// [`loaded_before_cached`] with the CFG and dominator tree of `f` at hand.
pub(crate) fn loaded_before_in(f: &Function, cfg: &forge_ir::analysis::Cfg, dt: &forge_ir::analysis::DomTree, i: Inst, h: Block) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (b1, o1) = decompose(f, addr, offset as i64);
    if matches!(b1, Base::Unknown) {
        return false;
    }
    let s1 = ty.bytes() as i64;
    // A call, or a synchronizing atomic: either may let another thread
    // free or change what the earlier load read.
    let is_call = |j: &Inst| f.inst(*j).is_call() || f.inst(*j).is_sync_barrier();
    let mut d = Some(h);
    for _ in 0..64 {
        let Some(db) = d else { return false };
        let ins = f.block_insts(db);
        let cover = ins.iter().rposition(|&j| match *f.inst(j) {
            InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                let (b2, o2) = decompose(f, a2, off2 as i64);
                b2 == b1 && within(o1, s1, o2, t2.bytes() as i64)
            }
            _ => false,
        });
        if let Some(k) = cover {
            // No call or barrier after it in its block, nor on any path from it to h.
            if ins[k + 1..].iter().any(is_call) {
                return false;
            }
            if db == h {
                return true;
            }
            let mut seen = vec![false; f.blocks.len()];
            let mut work = vec![h];
            seen[h.index()] = true;
            while let Some(b) = work.pop() {
                if f.block_insts(b).iter().any(is_call) {
                    return false;
                }
                for &p in cfg.preds(b) {
                    if p != db && !seen[p.index()] {
                        seen[p.index()] = true;
                        work.push(p);
                    }
                }
            }
            return true;
        }
        d = dt.idom(db);
    }
    false
}

/// `select` is not defined on `v128` values: such diamonds stay branches.
fn needs_vector_select(f: &Function, a: &[Value], b: &[Value]) -> bool {
    a.iter().zip(b).any(|(&x, &y)| f.resolve(x) != f.resolve(y) && f.value_type(x).is_vector())
}

pub fn ifconv(f: &mut Function) -> bool {
    ifconv_where(f, None, Mode::Normal)
}

/// [`ifconv`] of the branches that end one of `blocks` (by index), as many
/// rounds as [`run`] makes. Operands are left with no alias.
pub(crate) fn run_in(f: &mut Function, blocks: &BitSet) -> bool {
    let mut changed = false;
    for round in 0..MAX_ROUNDS {
        if !ifconv_where(f, Some(blocks), Mode::round(round)) {
            break;
        }
        changed = true;
    }
    if changed {
        resolve_aliases(f);
        pipe_fast_mark_cfg_dirty();
    }
    changed
}

/// Unwraps zero-extensions and constant additive offsets (`x - lo` / `x + k`)
/// to recover the underlying value being range-tested by a compare.
fn unwrap_range_tested(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        v = f.resolve(v);
        match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => v = arg,
            Some(&InstData::Binary { op: BinaryOp::Isub | BinaryOp::Iadd, args: [a, b] })
                if iconst_of(f, b).is_some() =>
            {
                v = a;
            }
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] })
                if iconst_of(f, a).is_some() =>
            {
                v = b;
            }
            _ => break,
        }
    }
    f.resolve(v)
}

/// Whether `h` is the `default` target of a non-empty `Switch` whose selector
/// matches the value range-tested by `cond` against a constant (e.g. a byte
/// classifier's `0x00..=0x1f` fallback arm). Keeping `h`'s `brif` intact
/// avoids speculating the cold fallback arm onto the common default path and
/// lets downstream switch lowering + range-threading bypass `h` entirely.
fn is_switch_default_range_test(
    f: &Function,
    h: Block,
    cond: Value,
    cache: &mut Option<FxHashMap<Block, SmallVec<[Value; 2]>>>,
) -> bool {
    let Some(&InstData::Icmp { args: [a, b], .. }) = f.value_inst_data(f.resolve(cond)) else {
        return false;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let tested = if iconst_of(f, b).is_some() {
        unwrap_range_tested(f, a)
    } else if iconst_of(f, a).is_some() {
        unwrap_range_tested(f, b)
    } else {
        return false;
    };
    let map = cache.get_or_insert_with(|| {
        let mut m: FxHashMap<Block, SmallVec<[Value; 2]>> = FxHashMap::default();
        for &blk in &f.layout {
            if let Some(t) = f.terminator(blk)
                && let InstData::Switch { arg, table } = *f.inst(t)
            {
                let sw = &f.switches[table.index()];
                if !sw.cases.is_empty() {
                    let v = unwrap_range_tested(f, arg);
                    let entry = m.entry(sw.default.block).or_default();
                    if !entry.contains(&v) {
                        entry.push(v);
                    }
                }
            }
        }
        m
    });
    map.get(&h).is_some_and(|vals| vals.contains(&tested))
}

/// Whether flattening into `join` would turn a branch into `select(cond, c0, c1)`
/// for a parameter that is immediately switched on in `join` (or a single-pred
/// successor of `join`), duplicating the test without removing the branch.
fn is_tag_switched_join(f: &Function, join: Block, npreds: &[u32], targs: &[Value], eargs: &[Value]) -> bool {
    let jparams = f.block_params(join);
    if jparams.is_empty() {
        return false;
    }
    let Some(jterm) = f.terminator(join) else { return false };
    let sw_arg = match *f.inst(jterm) {
        InstData::Switch { arg, .. } => Some(f.resolve(arg)),
        InstData::Brif { then_dest, else_dest, .. } => {
            [then_dest.block, else_dest.block].into_iter().find_map(|sb| {
                if sb != join && npreds[sb.index()] == 1 {
                    f.terminator(sb).and_then(|st| match *f.inst(st) {
                        InstData::Switch { arg, .. } => Some(f.resolve(arg)),
                        _ => None,
                    })
                } else {
                    None
                }
            })
        }
        _ => None,
    };
    let Some(sw_arg) = sw_arg else { return false };
    let Some(k) = jparams.iter().position(|&p| f.resolve(p) == sw_arg) else { return false };
    let (Some(&ta), Some(&ea)) = (targs.get(k), eargs.get(k)) else { return false };
    match (iconst_of(f, ta), iconst_of(f, ea)) {
        (Some((_, ca)), Some((_, cb))) => ca != cb,
        _ => false,
    }
}

/// Only for the vectorizer's private copy. Spend the full diamond budget
/// on a pure integer arm, and discard the copy if the loop stays scalar.
pub(crate) fn trial_reduction(f: &mut Function, head: Block) -> bool {
    let mut only = BitSet::new(f.blocks.len());
    only.insert(head.index());
    ifconv_where(f, Some(&only), Mode::ReductionTrial)
}

fn ifconv_where(f: &mut Function, only: Option<&BitSet>, mode: Mode) -> bool {
    let float_loop_only = mode == Mode::FloatLoop;
    let Some(entry) = f.entry_block() else { return false };
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut changed = false;
    let mut an: Option<Analyses> = None;
    let mut facts = CondStoreFacts::default();
    let mut uses_cache: Option<Vec<u32>> = None;
    let mut loop_blocks: Option<Option<BitSet>> = None;
    let mut sw_defaults: Option<FxHashMap<Block, SmallVec<[Value; 2]>>> = None;
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        if only.is_some_and(|s| !s.contains(h.index())) {
            continue;
        }
        if float_loop_only && !is_in_loop(f, h, &mut loop_blocks) {
            continue;
        }
        let Some(t) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        let (tb, eb) = (then_dest.block, else_dest.block);
        if tb == eb {
            // brif c, j(a..), j(b..)  =>  jump j(select c, a, b ..)
            let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect();
            let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect();
            let is_float = is_float_diamond(f, cond, &ta, &ea);
            if float_loop_only && !is_float {
                continue;
            }
            let nsel = ta.iter().zip(&ea).filter(|(a, b)| a != b).count();
            let max_sel = if nsel > MAX_SELECTS && is_in_loop(f, h, &mut loop_blocks) {
                MAX_LOOP_SELECTS
            } else {
                MAX_SELECTS
            };
            if nsel > max_sel || needs_vector_select(f, &ta, &ea) {
                continue;
            }
            let cond = f.resolve(cond);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
            let mut new_insts: Vec<Inst> = Vec::new();
            for (&a, &b) in ta.iter().zip(&ea) {
                if a == b {
                    vals.push(a);
                } else {
                    let (si, sv) = make1(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                    new_insts.push(si);
                    vals.push(sv);
                }
            }
            let dest = f.block_call(tb, &vals);
            let insts = &mut f.blocks[h.index()].insts;
            let term = insts.pop().unwrap();
            insts.extend(new_insts);
            insts.push(term);
            f.insts[term.index()] = InstData::Jump { dest };
            npreds[tb.index()] -= 1;
            changed = true;
            an = None;
            facts.alias = None;
            uses_cache = None;
            loop_blocks = None;
            sw_defaults = None;
            continue;
        }
        if tb == entry || eb == entry {
            continue;
        }
        if !float_loop_only
            && let Some((tr, er)) = return_arms(f, h, tb, eb, &npreds)
        {
            // Both sides return: merge them into one select + return.
            let targs = subst(f, tb, then_dest.args, tr);
            let eargs = subst(f, eb, else_dest.args, er);
            if targs.iter().zip(&eargs).filter(|(a, b)| a != b).count() > MAX_SELECTS || needs_vector_select(f, &targs, &eargs) {
                continue;
            }
            for (side, bc) in [(tb, then_dest), (eb, else_dest)] {
                // A shared return keeps its parameters for the remaining edges.
                // Its return operands on this edge were translated by subst.
                if npreds[side.index()] > 1 {
                    continue;
                }
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(side));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    f.replace_uses(p, a);
                }
            }
            let mut moved: Vec<Inst> = Vec::new();
            for side in [tb, eb] {
                npreds[side.index()] -= 1;
                if npreds[side.index()] != 0 {
                    continue;
                }
                let insts = std::mem::take(&mut f.blocks[side.index()].insts);
                let (&last, body) = insts.split_last().unwrap();
                moved.extend_from_slice(body);
                f.blocks[side.index()].insts = vec![last];
            }
            let cond = f.resolve(cond);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
            for (&a, &b) in targs.iter().zip(&eargs) {
                let (a, b) = (f.resolve(a), f.resolve(b));
                if a == b {
                    vals.push(a);
                } else {
                    let (si, sv) = make1(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                    moved.push(si);
                    vals.push(sv);
                }
            }
            let args = f.make_list(&vals);
            crate::util::drop_speculation_unsafe_flags(f, &moved);
            let insts = &mut f.blocks[h.index()].insts;
            insts.pop();
            insts.extend(moved);
            let r = f.make_inst(InstData::Return { args }, &[]);
            f.append_inst(h, r);
            changed = true;
            an = None;
            facts.alias = None;
            uses_cache = None;
            loop_blocks = None;
            sw_defaults = None;
            continue;
        }
        let ts = side_block(f, tb, &npreds, h, entry, &mut an, &mut uses_cache, &mut loop_blocks, mode);
        let es = side_block(f, eb, &npreds, h, entry, &mut an, &mut uses_cache, &mut loop_blocks, mode);
        // (join, then-side info, else-side info, combined weight, merged budget)
        // Each side is `Option<(Block, BlockCall /* jump dest */, bool /* shared */)>`.
        let (join, t_side, e_side, total_weight, budget) = match (ts, es) {
            (Some((tj, tsh, tw, tb_bud)), Some((ej, esh, ew, eb_bud))) if tj.block == ej.block => {
                (tj.block, Some((tb, tj, tsh)), Some((eb, ej, esh)), tw + ew, tb_bud.merge(eb_bud))
            }
            (Some((tj, tsh, tw, tb_bud)), _) if tj.block == eb => (eb, Some((tb, tj, tsh)), None, tw, tb_bud),
            (_, Some((ej, esh, ew, eb_bud))) if ej.block == tb => (tb, None, Some((eb, ej, esh)), ew, eb_bud),
            _ => {
                // The vectorizer's trial speculates one pure integer arm and
                // nothing else (Wave29Sort.trial_loop): no memory rewrite there.
                if mode == Mode::Normal
                    && try_cond_store_ifconv(
                        f,
                        h,
                        cond,
                        then_dest,
                        else_dest,
                        entry,
                        &mut npreds,
                        &mut an,
                        &mut facts,
                        &mut loop_blocks,
                    )
                {
                    changed = true;
                    an = None;
                    facts.alias = None;
                    uses_cache = None;
                    loop_blocks = None;
                    sw_defaults = None;
                }
                continue;
            }
        };
        if join == h || join == entry {
            continue;
        }
        // Profitability: do not speculate a triangle's side arm when one side
        // is an empty bypass and either (a) `h` is a switch-default range check
        // on the switch selector (keeping the `brif` lets switch lowering +
        // range-threading bypass `h` on the fast path), or (b) `h` is outside
        // any loop and the side arm performs overflow/saturating arithmetic
        // (`uadd_overflow + select`, 3+ insns + flag chain). Inside a loop,
        // non-switch-default saturating triangles still if-convert so
        // vectorization and straight-line `select` chains are preserved.
        if let Some(side) = match (t_side, e_side) {
            (Some((s, _, _)), None) | (None, Some((s, _, _))) => Some(s),
            _ => None,
        } {
            if is_switch_default_range_test(f, h, cond, &mut sw_defaults) {
                continue;
            }
            let has_overflow = f
                .block_insts(side)
                .iter()
                .any(|&i| matches!(f.inst(i), InstData::Overflow { .. }));
            if has_overflow && !is_in_loop(f, h, &mut loop_blocks) {
                continue;
            }
        }
        // Pre-check operand counts and vector-select constraints before mutating IR.
        let targs_preview = match t_side {
            Some((s, tj, _)) => subst(f, s, then_dest.args, tj.args),
            None => f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect(),
        };
        let eargs_preview = match e_side {
            Some((s, ej, _)) => subst(f, s, else_dest.args, ej.args),
            None => f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect(),
        };
        if is_tag_switched_join(f, join, &npreds, &targs_preview, &eargs_preview) {
            continue;
        }
        let is_float = is_float_diamond(f, cond, &targs_preview, &eargs_preview);
        if float_loop_only && !is_float {
            continue;
        }
        match budget {
            SideBudget::Standard => {}
            SideBudget::IntLoop => {
                if total_weight > MAX_LOOP_DIAMOND_COST {
                    continue;
                }
            }
            SideBudget::FloatLoop => {
                if (!is_float && mode != Mode::ReductionTrial) || total_weight > MAX_LOOP_DIAMOND_COST {
                    continue;
                }
            }
        }
        // Note: cloning a shared side only replaces values defined inside that
        // side (so two operands equal in preview stay distinct after cloning,
        // while differing types/vectors remain identical). Check the upper bound
        // on selects and vector selects conservatively.
        let nsel = targs_preview.iter().zip(&eargs_preview).filter(|(a, b)| a != b).count();
        let max_sel = if nsel > MAX_SELECTS && is_in_loop(f, h, &mut loop_blocks) {
            MAX_LOOP_SELECTS
        } else {
            MAX_SELECTS
        };
        if nsel > max_sel || needs_vector_select(f, &targs_preview, &eargs_preview) {
            continue;
        }
        let mut moved: Vec<Inst> = Vec::new();
        let mut join_delta: i32 = match (t_side, e_side) {
            (Some(_), Some(_)) => 1,
            _ => 0,
        };
        let mut lower_side = |f: &mut Function, side: Option<(Block, BlockCall, bool)>, bc: BlockCall| -> SmallVec<[Value; 4]> {
            let Some((s, dest, shared)) = side else {
                return f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
            };
            if !shared {
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(s));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    f.replace_uses(p, a);
                }
                let res: SmallVec<[Value; 4]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                let insts = std::mem::take(&mut f.blocks[s.index()].insts);
                let (&last, body) = insts.split_last().unwrap();
                moved.extend_from_slice(body);
                // Keep the (now unreachable) side block well-formed.
                f.blocks[s.index()].insts = vec![last];
                npreds[s.index()] = 0;
                join_delta -= 1;
                res
            } else {
                // Clone `s`'s body into `moved` without touching `s`, leaving it
                // intact for its remaining predecessor(s).
                let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(s));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    vmap.insert(p, a);
                }
                let body_len = f.block_insts(s).len() - 1;
                for k in 0..body_len {
                    let i = f.block_insts(s)[k];
                    let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
                    let ni = f.make_inst(*f.inst(i), &tys);
                    let pairs: SmallVec<[(Value, Value); 2]> = f.inst_results(i).zip(f.inst_results(ni)).collect();
                    vmap.extend(pairs);
                    f.copy_loc(i, ni);
                    crate::unroll::remap_inst(f, ni, &vmap);
                    moved.push(ni);
                }
                npreds[s.index()] = npreds[s.index()].saturating_sub(1);
                f.list(dest.args)
                    .iter()
                    .map(|&v| {
                        let r = f.resolve(v);
                        vmap.get(&r).copied().unwrap_or(r)
                    })
                    .collect()
            }
        };
        let targs = lower_side(f, t_side, then_dest);
        let eargs = lower_side(f, e_side, else_dest);
        let cond = f.resolve(cond);
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for (&a, &b) in targs.iter().zip(&eargs) {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if a == b {
                vals.push(a);
            } else {
                let ty = f.value_type(a);
                let (si, sv) = make1(f, InstData::Select { cond, args: [a, b] }, ty);
                moved.push(si);
                vals.push(sv);
            }
        }
        let dest = f.block_call(join, &vals);
        crate::util::drop_speculation_unsafe_flags(f, &moved);
        let insts = &mut f.blocks[h.index()].insts;
        insts.pop();
        insts.extend(moved);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(h, j);
        npreds[join.index()] = (npreds[join.index()] as i32 + join_delta).max(0) as u32;
        changed = true;
        an = None;
        facts.alias = None;
        uses_cache = None;
        loop_blocks = None;
        sw_defaults = None;
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::util::resolve_aliases(f);
    }
    changed
}

/// Returns true if instruction `j` may write memory aliasing `(base, off, size)`.
fn write_may_alias(
    f: &Function,
    j: Inst,
    target_base: crate::alias::Base,
    target_off: i64,
    target_size: i64,
) -> bool {
    use crate::alias::{Base, decompose};
    let d = *f.inst(j);
    if !d.writes_memory() {
        return false;
    }
    let InstData::Store { value, flags, addr, offset } = d else {
        return true;
    };
    if flags.contains(MemFlags::VOLATILE) {
        return true;
    }
    let (wb, wo) = decompose(f, addr, offset as i64);
    let ws = f.value_type(f.resolve(value)).bytes() as i64;
    if wb == target_base && !matches!(wb, Base::Unknown) {
        let disjoint = wo.checked_add(ws).is_some_and(|we| we <= target_off)
            || target_off.checked_add(target_size).is_some_and(|te| te <= wo);
        if disjoint {
            return false;
        }
    }
    if let (Base::Slot(s1), Base::Slot(s2)) = (wb, target_base)
        && s1 != s2
    {
        return false;
    }
    true
}

/// Path A: look for a dominating non-volatile `Load` of exact `(target_base, target_off, ty)`
/// in `h` (or a dominator of `h`) with zero intervening calls, sync barriers, or
/// may-aliasing memory writes along any path from that load to the end of `h`.
#[allow(clippy::too_many_arguments)]
fn find_dominating_reusable_load(
    f: &Function,
    h: Block,
    ty: Type,
    target_base: crate::alias::Base,
    target_off: i64,
    an: &mut Option<Analyses>,
    work_done: &mut usize,
) -> Option<(Value, MemFlags)> {
    use crate::alias::{Base, decompose};
    if matches!(target_base, Base::Unknown) {
        return None;
    }
    let target_size = ty.bytes() as i64;
    let blocks_reuse = |j: Inst| {
        let d = f.inst(j);
        d.is_call()
            || d.is_sync_barrier()
            || write_may_alias(f, j, target_base, target_off, target_size)
    };
    // Fast path: scan backward in `h` before its terminator.
    let h_insts = f.block_insts(h);
    if !walk_within(work_done, h_insts.len()) {
        return None;
    }
    let h_body = &h_insts[..h_insts.len().saturating_sub(1)];
    for &j in h_body.iter().rev() {
        if let InstData::Load { ty: lty, flags, addr, offset } = *f.inst(j)
            && !flags.contains(MemFlags::VOLATILE)
            && lty == ty
            && decompose(f, addr, offset as i64) == (target_base, target_off)
        {
            return Some((f.first_result(j), flags));
        }
        if blocks_reuse(j) {
            return None;
        }
    }
    // Slow path: walk up immediate dominators, ensuring no path from `db` to `h`
    // has any call, sync barrier, or may-aliasing write.
    let ana = an.get_or_insert_with(|| crate::util::analyses_dom(f));
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut d = dt.idom(h);
    for _ in 0..16 {
        let db = d?;
        let ins = f.block_insts(db);
        if !walk_within(work_done, ins.len()) {
            return None;
        }
        let body = &ins[..ins.len().saturating_sub(1)];
        let mut found = None;
        for (idx, &j) in body.iter().enumerate().rev() {
            if let InstData::Load { ty: lty, flags, addr, offset } = *f.inst(j)
                && !flags.contains(MemFlags::VOLATILE)
                && lty == ty
                && decompose(f, addr, offset as i64) == (target_base, target_off)
            {
                found = Some((idx, j, flags));
                break;
            }
            if blocks_reuse(j) {
                return None;
            }
        }
        if let Some((_, load_inst, flags)) = found {
            // Check every block strictly between `db` and `h` (inclusive of `h`, already checked).
            if !walk_within(work_done, f.blocks.len() / 64) {
                return None;
            }
            let mut seen = BitSet::new(f.blocks.len());
            seen.insert(h.index());
            seen.insert(db.index());
            let mut work: SmallVec<[Block; 8]> = cfg.preds(h).iter().copied().filter(|p| seen.insert(p.index())).collect();
            while let Some(b) = work.pop() {
                if !walk_within(work_done, f.block_insts(b).len()) || f.block_insts(b).iter().any(|&j| blocks_reuse(j)) {
                    return None;
                }
                work.extend(cfg.preds(b).iter().copied().filter(|p| seen.insert(p.index())));
            }
            return Some((f.first_result(load_inst), flags));
        }
        d = dt.idom(db);
    }
    None
}

/// Checks if a dominating `icmp ult idx, limit_const` proves `idx < limit_const`
/// at `h`, returning the tightest constant upper bound found.
fn dominating_ult_const_bound(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    idx: Value,
    h: Block,
) -> Option<u128> {
    let idx = f.resolve(idx);
    let idx_ty = f.value_type(idx);
    if !idx_ty.is_int() || idx_ty.bits() > 64 {
        return None;
    }
    let mut cur = h;
    let mut best: Option<u128> = None;
    for _ in 0..32 {
        let Some(dom) = dt.idom(cur) else { break };
        if let Some(t) = f.terminator(dom)
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && then_dest.block != else_dest.block
            && let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond))
        {
            let took_then = dt.dominates(then_dest.block, h) && cfg.preds(then_dest.block).len() == 1;
            let took_else = dt.dominates(else_dest.block, h) && cfg.preds(else_dest.block).len() == 1;
            let eff_cc = if took_then && !took_else {
                Some(cc)
            } else if took_else && !took_then {
                Some(cc.inverse())
            } else {
                None
            };
            if let Some(eff_cc) = eff_cc {
                let (x, y) = (f.resolve(x), f.resolve(y));
                let bound = if x == idx {
                    iconst_of(f, y).and_then(|(_, c)| match eff_cc {
                        IntCC::Ult => Some(mask(idx_ty, c)),
                        IntCC::Ule => mask(idx_ty, c).checked_add(1),
                        _ => None,
                    })
                } else if y == idx {
                    iconst_of(f, x).and_then(|(_, c)| match eff_cc.swap() {
                        IntCC::Ult => Some(mask(idx_ty, c)),
                        IntCC::Ule => mask(idx_ty, c).checked_add(1),
                        _ => None,
                    })
                } else {
                    None
                };
                if let Some(b) = bound {
                    best = Some(best.map_or(b, |prev| prev.min(b)));
                }
            }
        }
        cur = dom;
    }
    best
}

/// Checks if `addr + offset` (of `size` bytes) is proven in bounds of a stack
/// slot by a dominating `idx <u const_bound`.
fn indexed_deref_proven(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    addr: Value,
    offset: i64,
    size: i64,
    h: Block,
) -> bool {
    use crate::alias::{Base, decompose};
    if offset < 0 || size <= 0 {
        return false;
    }
    let addr = f.resolve(addr);
    let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(addr) else {
        return false;
    };
    let (x, y) = (f.resolve(x), f.resolve(y));
    let limit_of = |base_val: Value| match decompose(f, base_val, 0) {
        (Base::Slot(s), o) => Some((o, f.slots[s.index()].size as i64)),
        _ => None,
    };
    let extract_scaled = |v: Value| -> Option<(Value, u128)> {
        let v = f.resolve(v);
        match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [a, sh] }) => {
                let (_, k) = iconst_of(f, sh)?;
                (k < 60).then_some((f.resolve(a), 1u128 << k))
            }
            Some(&InstData::Binary { op: BinaryOp::Imul, args: [a, b] }) => {
                if let Some((_, c)) = iconst_of(f, b) {
                    Some((f.resolve(a), mask(f.value_type(v), c)))
                } else if let Some((_, c)) = iconst_of(f, a) {
                    Some((f.resolve(b), mask(f.value_type(v), c)))
                } else {
                    None
                }
            }
            _ => Some((v, 1)),
        }
    };
    for (base_v, idx_v) in [(x, y), (y, x)] {
        let Some((base_off, limit)) = limit_of(base_v) else { continue };
        let Some(total_off) = base_off.checked_add(offset) else { continue };
        if total_off < 0 {
            continue;
        }
        let Some((idx, stride)) = extract_scaled(idx_v) else { continue };
        let Some(bound) = dominating_ult_const_bound(f, cfg, dt, idx, h) else { continue };
        if bound == 0 {
            // Never reached; nothing to speculate for.
            continue;
        }
        let Some(max_end) = (bound - 1)
            .checked_mul(stride)
            .and_then(|m| m.checked_add(total_off as u128))
            .and_then(|m| m.checked_add(size as u128))
        else {
            continue;
        };
        if max_end <= limit as u128 {
            return true;
        }
    }
    false
}

/// Checks if `(base, off, size)` was already loaded or stored on every path to `h`
/// with no intervening call or sync barrier (proving dereferenceability at `h`).
fn accessed_before_in(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    b1: crate::alias::Base,
    o1: i64,
    s1: i64,
    h: Block,
) -> bool {
    use crate::alias::{Base, decompose};
    if matches!(b1, Base::Unknown) {
        return false;
    }
    let is_call = |j: &Inst| f.inst(*j).is_call() || f.inst(*j).is_sync_barrier();
    let mut d = Some(h);
    for _ in 0..64 {
        let Some(db) = d else { return false };
        let ins = f.block_insts(db);
        let cover = ins.iter().rposition(|&j| match *f.inst(j) {
            InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                let (b2, o2) = decompose(f, a2, off2 as i64);
                b2 == b1 && within(o1, s1, o2, t2.bytes() as i64)
            }
            InstData::Store { value, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                let (b2, o2) = decompose(f, a2, off2 as i64);
                let s2 = f.value_type(f.resolve(value)).bytes() as i64;
                b2 == b1 && within(o1, s1, o2, s2)
            }
            _ => false,
        });
        if let Some(k) = cover {
            if ins[k + 1..].iter().any(is_call) {
                return false;
            }
            if db == h {
                return true;
            }
            let mut seen = vec![false; f.blocks.len()];
            let mut work = vec![h];
            seen[h.index()] = true;
            while let Some(b) = work.pop() {
                if f.block_insts(b).iter().any(is_call) {
                    return false;
                }
                for &p in cfg.preds(b) {
                    if p != db && !seen[p.index()] {
                        seen[p.index()] = true;
                        work.push(p);
                    }
                }
            }
            return true;
        }
        d = dt.idom(db);
    }
    false
}

/// Whether slot `s` is live at the end of `h`, on every path. A slot without
/// lifetime markers is live as long as the frame. One with markers is dead when
/// the function starts, so every path back from `h` has to meet a
/// `lifetime_start` of it, and no `lifetime_end` first. Slots with disjoint
/// lifetimes share their storage: a store to a dead one can land in another.
fn slot_live_at(
    f: &Function,
    s: StackSlot,
    h: Block,
    scoped: &mut Option<BitSet>,
    an: &mut Option<Analyses>,
    work_done: &mut usize,
) -> bool {
    if scoped.is_none() && !walk_within(work_done, f.insts.len()) {
        return false;
    }
    let scoped = scoped.get_or_insert_with(|| {
        let mut set = BitSet::new(f.slots.len());
        for (_, i) in f.layout_insts() {
            if let Some(s) = f.inst(i).lifetime_slot() {
                set.insert(s.index());
            }
        }
        set
    });
    if !scoped.contains(s.index()) {
        return true;
    }
    let cfg = &an.get_or_insert_with(|| crate::util::analyses_dom(f)).cfg;
    let entry = f.entry_block();
    if !walk_within(work_done, f.blocks.len() / 64) {
        return false;
    }
    let mut seen = BitSet::new(f.blocks.len());
    seen.insert(h.index());
    let mut work = vec![h];
    while let Some(b) = work.pop() {
        if !walk_within(work_done, f.block_insts(b).len()) {
            return false;
        }
        let last = f.block_insts(b).iter().rev().find_map(|&i| match *f.inst(i) {
            InstData::Lifetime { kind, slot } if slot == s => Some(kind),
            _ => None,
        });
        match last {
            Some(LifetimeKind::Start) => {}
            Some(LifetimeKind::End) => return false,
            None if Some(b) == entry => return false,
            None => work.extend(cfg.preds(b).iter().copied().filter(|p| seen.insert(p.index()))),
        }
    }
    true
}

/// What [`try_cond_store_ifconv`] asks about the whole function. Every rewrite
/// of the pass throws `alias` away, so computing it again and again would be
/// quadratic in a function with thousands of conditional stores.
#[derive(Default)]
struct CondStoreFacts {
    alias: Option<crate::alias::AliasInfo>,
    /// The slots that have lifetime markers. No rewrite moves a marker.
    scoped: Option<BitSet>,
    /// Instructions and blocks walked so far.
    work: usize,
}

/// Whether another walk over `n` instructions or blocks is within
/// [`MAX_COND_STORE_WORK`], added to the `work` done.
fn walk_within(work: &mut usize, n: usize) -> bool {
    *work = work.saturating_add(n);
    *work <= MAX_COND_STORE_WORK
}

impl CondStoreFacts {
    /// Whether one more walk over `f` is within [`MAX_COND_STORE_WORK`].
    fn may_walk(&mut self, f: &Function) -> bool {
        walk_within(&mut self.work, f.insts.len())
    }
}

/// Conditional-store triangle if-conversion (Wave 31 Pillar 31B, Lean-proved in
/// `wave31_ifconv_cond_store.lean`):
///
/// ```text
/// h:    brif cond, side, join(jargs)     =>  h: ...pure side insts...
/// side: ...pure...                              [old = load addr]  (or reused dominating load)
///       store new_val, addr+off                 sel = select cond, new_val, old
///       jump join(sargs)                        store sel, addr+off
///                                               jump join(select...)
/// ```
///
/// The store then runs on paths that never made it, so it has to be one that
/// nobody can notice. Enforced:
/// 1. The target is a stack slot that no other thread or callee can see, live
///    at `h` ([`slot_live_at`]; `live_slot_specStore_eq`, `slot_live_at_sound`,
///    `dead_slot_counterexample`). A parameter never qualifies: `noalias` says who
///    may access the memory, not that it is writable, and a store of the old
///    value to a read-only page faults (`noalias_is_not_writable_counterexample`).
/// 2. The access is in bounds at `h` (dominating load, constant offset in the
///    slot, bounded index, prior access, or join coverage).
/// 3. Zero intervening calls, sync barriers, lifetime markers or may-aliasing
///    writes when reusing a dominating load.
/// 4. Non-atomic, non-volatile scalar `InstData::Store` only.
#[allow(clippy::too_many_arguments)]
fn try_cond_store_ifconv(
    f: &mut Function,
    h: Block,
    cond: Value,
    then_dest: BlockCall,
    else_dest: BlockCall,
    entry: Block,
    npreds: &mut [u32],
    an: &mut Option<Analyses>,
    facts: &mut CondStoreFacts,
    loop_blocks: &mut Option<Option<BitSet>>,
) -> bool {
    use crate::alias::{Base, decompose};

    if f.slots.is_empty() {
        return false;
    }
    for (side_is_then, side_bc, join_bc) in [(true, then_dest, else_dest), (false, else_dest, then_dest)] {
        let side = side_bc.block;
        let join = join_bc.block;
        if side == h || side == entry || join == h || join == entry || side == join {
            continue;
        }
        if npreds[side.index()] != 1 || f.blocks[side.index()].cold || !f.block_params(side).is_empty() {
            continue;
        }
        let side_insts = f.block_insts(side);
        let Some((&last, body)) = side_insts.split_last() else { continue };
        let InstData::Jump { dest: side_jump } = *f.inst(last) else { continue };
        if side_jump.block != join {
            continue;
        }
        // Must have exact single scalar non-volatile non-atomic Store.
        let mut store_pos = None;
        let mut bad_body = false;
        let mut non_const_other = 0usize;
        for (pos, &i) in body.iter().enumerate() {
            match *f.inst(i) {
                InstData::Store { flags, value, .. } => {
                    if store_pos.is_some()
                        || flags.contains(MemFlags::VOLATILE)
                        || f.value_type(f.resolve(value)).is_vector()
                    {
                        bad_body = true;
                        break;
                    }
                    store_pos = Some(pos);
                }
                InstData::Load { flags, ty, .. } => {
                    // Reject volatile, vector, or loads occurring AFTER the store.
                    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() || store_pos.is_some() {
                        bad_body = true;
                        break;
                    }
                    non_const_other += 1;
                }
                ref d if speculatable_pure(d) => {
                    if !matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. }) {
                        non_const_other += 1;
                    }
                }
                _ => {
                    bad_body = true;
                    break;
                }
            }
        }
        let Some(store_idx) = store_pos else { continue };
        if bad_body || non_const_other > MAX_PURE_SIDE_INSTS {
            continue;
        }
        let store_inst = body[store_idx];
        let InstData::Store { flags: store_flags, value: new_val, addr, offset } = *f.inst(store_inst) else {
            unreachable!()
        };
        let addr = f.resolve(addr);
        let new_val = f.resolve(new_val);
        let ty = f.value_type(new_val);
        let size = ty.bytes() as i64;
        let (base, off) = decompose(f, addr, offset as i64);

        // Check join args select limits before doing alias/dom work.
        let sargs: SmallVec<[Value; 4]> = f.list(side_jump.args).iter().map(|&v| f.resolve(v)).collect();
        let jargs: SmallVec<[Value; 4]> = f.list(join_bc.args).iter().map(|&v| f.resolve(v)).collect();
        let nsel = sargs.iter().zip(&jargs).filter(|(a, b)| a != b).count();
        if loop_blocks.is_none() && !facts.may_walk(f) {
            return false;
        }
        let in_loop = is_in_loop(f, h, loop_blocks);
        let max_sel = if in_loop { MAX_LOOP_SELECTS } else { MAX_SELECTS };
        if nsel > max_sel || needs_vector_select(f, &sargs, &jargs) || is_tag_switched_join(f, join, npreds, &sargs, &jargs) {
            continue;
        }

        // Guard 1: a private slot (`neg1`, `neg2a`), with a constant offset or,
        // in a loop, any address into it.
        let is_in_bounds_slot = matches!(base, Base::Slot(s) if within(off, size, 0, f.slots[s.index()].size as i64));
        if !is_in_bounds_slot && !in_loop {
            continue;
        }
        if facts.alias.is_none() && !facts.may_walk(f) {
            return false;
        }
        let alias = facts.alias.get_or_insert_with(|| crate::alias::AliasInfo::compute(f));
        let slot = match base {
            Base::Slot(s) => Some(s),
            Base::Val(_) => alias.private_slot_of(f, addr).ok().flatten(),
            _ => None,
        };
        let Some(slot) = slot else { continue };
        if !alias.slot_unseen_in(slot, &[h, side]) || !slot_live_at(f, slot, h, &mut facts.scoped, an, &mut facts.work) {
            continue;
        }

        // Guard 2: Dereferenceability at `h` + obtaining `old` (`neg2b`, `neg3`).
        // Path A: reuse a dominating non-volatile Load of exact `(base, off, ty)`.
        let dom_load = find_dominating_reusable_load(f, h, ty, base, off, an, &mut facts.work);

        // Determine if dereferenceability is independently proven for Path B.
        let mut deref_proven = dom_load.is_some() || is_in_bounds_slot;
        let mut proven_notrap = is_in_bounds_slot || dom_load.is_some_and(|(_, fl)| fl.contains(MemFlags::NOTRAP));
        if !deref_proven {
            let ana = an.get_or_insert_with(|| crate::util::analyses_dom(f));
            let (cfg, dt) = (&ana.cfg, ana.dt());
            if indexed_deref_proven(f, cfg, dt, addr, offset as i64, size, h) {
                deref_proven = true;
                proven_notrap = true;
            } else if (facts.may_walk(f) && accessed_before_in(f, cfg, dt, base, off, size, h))
                || covered_access_at_join(f, base, off, size, join, &mut facts.work)
            {
                deref_proven = true;
            }
        }
        if !deref_proven {
            continue;
        }

        // Verify every Load in `side` is safe to speculate into `h`, and check if `side`
        // already loads `(base, off, ty)` before the store (e.g. `conditional_add_i32`).
        let mut side_old_load: Option<Value> = None;
        let mut loads_ok = true;
        for &i in &body[..store_idx] {
            let InstData::Load { ty: lty, addr: laddr, offset: loff, .. } = *f.inst(i) else { continue };
            let (lb, lo) = decompose(f, laddr, loff as i64);
            if lb == base && lo == off && lty == ty {
                // Exact same address already proven dereferenceable at `h`!
                side_old_load = Some(f.first_result(i));
            } else if !(dereferenceable_load(f, i)
                || covered_load(f, i, join, &mut facts.work)
                || (facts.may_walk(f) && loaded_before_cached(f, i, h, an)))
            {
                loads_ok = false;
                break;
            }
        }
        if !loads_ok {
            continue;
        }

        // All guards passed! Perform the rewrite:
        // Move `side`'s body (excluding the original conditional Store) into `h`.
        let side_owned = std::mem::take(&mut f.blocks[side.index()].insts);
        let (&side_term, side_body) = side_owned.split_last().unwrap();
        let mut moved: Vec<Inst> = Vec::with_capacity(side_body.len() + nsel + 3);
        for (pos, &ins) in side_body.iter().enumerate() {
            if pos != store_idx {
                moved.push(ins);
            }
        }
        // Keep unreachable `side` well-formed until `remove_unreachable_blocks`.
        f.blocks[side.index()].insts = vec![side_term];
        npreds[side.index()] = 0;

        // Drop speculation-unsafe flags (`BOOL`, `ALIGN16`) on moved loads.
        crate::util::drop_speculation_unsafe_flags(f, &moved);
        // Also drop `NOTRAP` on moved loads whose address was not statically proven notrap.
        if !proven_notrap {
            for &ins in &moved {
                if let InstData::Load { flags, .. } = &mut f.insts[ins.index()] {
                    *flags = flags.without(MemFlags::NOTRAP);
                }
            }
        }

        // Obtain `old` value: reuse Path A dominating load, or `side`'s matching load,
        // or emit a speculated Load in `h`.
        let old_val = if let Some((dom_v, _)) = dom_load {
            dom_v
        } else if let Some(side_v) = side_old_load {
            side_v
        } else {
            let mut lflags = store_flags
                .without(MemFlags::BOOL)
                .without(MemFlags::ALIGN16)
                .without(MemFlags::READONLY);
            if !proven_notrap {
                lflags = lflags.without(MemFlags::NOTRAP);
            }
            let (li, lv) = make1(f, InstData::Load { ty, flags: lflags, addr, offset }, ty);
            moved.push(li);
            lv
        };

        let cond = f.resolve(cond);
        let sel_args = if side_is_then { [new_val, old_val] } else { [old_val, new_val] };
        let (si, sel_val) = make1(f, InstData::Select { cond, args: sel_args }, ty);
        moved.push(si);

        let mut clean_store_flags = store_flags.without(MemFlags::BOOL).without(MemFlags::ALIGN16);
        if !proven_notrap {
            clean_store_flags = clean_store_flags.without(MemFlags::NOTRAP);
        }
        let st = f.make_inst(
            InstData::Store { flags: clean_store_flags, value: sel_val, addr, offset },
            &[],
        );
        moved.push(st);

        // Select any differing join arguments.
        let (targs, eargs) = if side_is_then { (&sargs, &jargs) } else { (&jargs, &sargs) };
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for (&a, &b) in targs.iter().zip(eargs) {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if a == b {
                vals.push(a);
            } else {
                let (jsi, jsv) = make1(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                moved.push(jsi);
                vals.push(jsv);
            }
        }
        let dest = f.block_call(join, &vals);
        let h_insts = &mut f.blocks[h.index()].insts;
        h_insts.pop();
        h_insts.extend(moved);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(h, j);
        npreds[join.index()] = npreds[join.index()].saturating_sub(1);
        return true;
    }
    false
}

/// At least one return must be private: it moves into the head. A shared
/// return stays in place and supplies only its operands on this edge.
fn return_arms(f: &Function, h: Block, t: Block, e: Block, npreds: &[u32]) -> Option<(ValueList, ValueList)> {
    let arm = |b: Block| {
        let n = npreds[b.index()];
        if n == 0 || b == h || f.blocks[b.index()].cold {
            return None;
        }
        let (&last, body) = f.block_insts(b).split_last()?;
        let InstData::Return { args } = *f.inst(last) else { return None };
        (n == 1 || body.is_empty()).then_some((args, body))
    };
    let (ta, tb) = arm(t)?;
    let (ea, eb) = arm(e)?;
    let private = (npreds[t.index()] == 1, npreds[e.index()] == 1);
    if private == (false, false) {
        return None;
    }
    let mut insts = tb.iter().chain(eb);
    if private == (true, true) && tb.len().max(eb.len()) <= MAX_SIDE_INSTS {
        // Both arms execute eagerly. Wave29Sort.guarded_comparator requires
        // every load on both sides to be covered by an entry reference.
        return insts.all(|&i| speculatable_pure(f.inst(i)) || dereferenceable_load(f, i)).then_some((ta, ea));
    }
    // Across a shared exit, or when small immediates pushed an arm over
    // its usual limit, bound the cost of executing both sides together.
    if tb.len() + eb.len() > MAX_SIDE_INSTS + 2 {
        return None;
    }
    let mut immediates = 0;
    for &i in insts {
        match *f.inst(i) {
            InstData::Iconst { ty, imm } if ty.bits() <= 64 && (-4095..=4095).contains(&imm) => immediates += 1,
            InstData::Icmp { args: [x, _], .. }
            | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, args: [x, _] }
                if f.value_type(x).bits() <= 64 => {}
            _ => return None,
        }
    }
    (immediates <= 2 && tb.len() + eb.len() - immediates <= MAX_SIDE_INSTS).then_some((ta, ea))
}

/// Join args of side block `s` with its params replaced by the branch args.
fn subst(f: &Function, s: Block, branch_args: ValueList, join_args: ValueList) -> SmallVec<[Value; 4]> {
    let params = f.block_params(s);
    let bargs = f.list(branch_args);
    f.list(join_args)
        .iter()
        .map(|&v| {
            let v = f.resolve(v);
            match params.iter().position(|&p| p == v) {
                Some(i) => f.resolve(bargs[i]),
                None => v,
            }
        })
        .collect()
}


#[cfg(test)]
mod bit_diamond_tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    const DIAMOND: &str = r#"
func @get(i64, i32) -> i32 export {
block0(base: i64, id: i32):
  mask = iconst.i32 2147483648
  c = band id, mask
  brif c, block1, block2
block1:
  a = iconst.i64 856
  jump block3(a)
block2:
  b = iconst.i64 888
  jump block3(b)
block3(off: i64):
  p = iadd base, off
  result = load.i32 p
  return result
}
"#;

    fn optimize(m: &mut Module, level: crate::OptLevel) -> bool {
        let id = m.decls.func_by_name("get").unwrap();
        let changed = bit_const_diamond(m.bodies[id.index()].as_mut().unwrap(), &PassCtx { decls: &m.decls, level, attrs: None });
        forge_ir::verify::verify_module(m).unwrap();
        changed
    }

    #[test]
    fn bit_diamond_selects_the_same_address_for_both_signs_and_inversions() {
        let conds = [
            "mask = iconst.i32 2147483648\n  c = band id, mask",
            "zero = iconst.i32 0\n  c = icmp slt id, zero",
            "zero = iconst.i32 0\n  c = icmp sge id, zero",
            "mask = iconst.i32 2147483648\n  bits = band id, mask\n  zero = iconst.i32 0\n  c = icmp eq bits, zero",
            "mask = iconst.i32 256\n  c = band id, mask",
        ];
        for cond in conds {
            for swap in [false,true] {
                let src = DIAMOND.replace("mask = iconst.i32 2147483648\n  c = band id, mask", cond);
                let src = if swap { src.replace("856","999").replace("888","856").replace("999","888") } else { src };
                let mut orig = forge_ir::parse::parse_module(&src).unwrap();
                orig.decls.x86_64 = true;
                let mut opt = orig.clone();
                assert!(optimize(&mut opt, crate::OptLevel::O3), "{src}");
                let f = opt.body(opt.decls.func_by_name("get").unwrap()).unwrap();
                assert!(!f.layout_insts().any(|(_,i)| matches!(f.inst(i), InstData::Brif { .. })), "{opt}");
                assert_eq!(f.layout_insts().filter(|&(_,i)| matches!(f.inst(i), InstData::Load { .. })).count(),1);
                let mut a = Interpreter::new(&orig);
                let mut b = Interpreter::new(&opt);
                let pa = a.mem.malloc(896).unwrap();
                let pb = b.mem.malloc(896).unwrap();
                for (off,val) in [(856,0x12345678),(888,0xfeedbeef)] {
                    a.mem.write_uint(pa+off,4,val).unwrap();
                    b.mem.write_uint(pb+off,4,val).unwrap();
                }
                for id in [0,1,255,256,257,0x7fff_ffff,0x8000_0000,0x8000_0001,0xffff_ffff] {
                    let args = |p| [Val::u64(p),Val::new(Type::I32,id)];
                    assert_eq!(a.call("get",&args(pa)),b.call("get",&args(pb)), "{src} id={id}");
                }
            }
        }
    }

    #[test]
    fn bit_diamond_folds_single_bit_arithmetic_delta_with_carry() {
        let src = DIAMOND.replace("856", "1648").replace("888", "1712")
            .replace("return result", "other = load.i32 p+4\n  sum = iadd result, other\n  return sum");
        for swap in [false, true] {
            let src = if swap { src.replace("1648", "9999").replace("1712", "1648").replace("9999", "1712") } else { src.clone() };
            let mut orig = forge_ir::parse::parse_module(&src).unwrap();
            orig.decls.x86_64 = true;
            let mut opt = orig.clone();
            assert!(optimize(&mut opt, crate::OptLevel::O3));
            let f = opt.body(opt.decls.func_by_name("get").unwrap()).unwrap();
            assert!(!f.layout_insts().any(|(_,i)| matches!(f.inst(i), InstData::Brif { .. })));
            let mut a = Interpreter::new(&orig);
            let mut b = Interpreter::new(&opt);
            let pa = a.mem.malloc(1720).unwrap();
            let pb = b.mem.malloc(1720).unwrap();
            for (off,val) in [(1648,10),(1652,20),(1712,40),(1716,80)] {
                a.mem.write_uint(pa+off,4,val).unwrap();
                b.mem.write_uint(pb+off,4,val).unwrap();
            }
            for id in [0,1,0x7fff_ffff,0x8000_0000,0xffff_ffff] {
                let args = |p| [Val::u64(p),Val::new(Type::I32,id)];
                assert_eq!(a.call("get",&args(pa)), b.call("get",&args(pb)));
            }
        }
    }

    #[test]
    fn bit_diamond_keeps_other_targets_and_non_address_or_multi_bit_constants() {
        let mut m = forge_ir::parse::parse_module(DIAMOND).unwrap();
        assert!(!optimize(&mut m, crate::OptLevel::O3));
        m.decls.x86_64 = true;
        assert!(!optimize(&mut m, crate::OptLevel::O2));
        let srcs = [
            DIAMOND.replace("2147483648", "2147483649"),
            DIAMOND.replace("888", "900"),
            DIAMOND.replace("2147483648", "1"),
            DIAMOND.replace("a = iconst.i64 856", "a = load.i64 base+8"),
            DIAMOND.replace("p = iadd base, off\n  result = load.i32 p", "result = trunc.i32 off"),
        ];
        for src in srcs {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            assert!(!optimize(&mut m, crate::OptLevel::O3), "{src}");
        }
    }
}

#[cfg(test)]
mod load_select_tests {
    use super::*;

    const DIAMOND: &str = r#"
func @f(i64, i8) -> i64 export {
block0(p: i64, c: i8):
  brif c, block1, block2
block1:
  a = load.i64 p+8
  return a
block2:
  b = load.i64 p+16
  return b
}
"#;

    #[test]
    fn choose_address_reads_only_one_original_load() {
        let mut m = forge_ir::parse::parse_module(DIAMOND).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(select_load_arms(f));
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Brif { .. })));
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn choose_address_can_forward_one_load_to_a_join() {
        let src = DIAMOND.replace("return a", "jump block3(a)")
            .replace("return b", "jump block3(b)\nblock3(v: i64):\n  return v");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(select_load_arms(f));
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn choose_address_respects_profile_bias_and_volatile_accesses() {
        let mut m = forge_ir::parse::parse_module(DIAMOND).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_block_counts = vec![1000, 999, 1];
        assert!(!select_load_arms(f));
        let src = DIAMOND.replace("load.i64 p+8", "load.i64 volatile p+8");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!select_load_arms(m.bodies[id.index()].as_mut().unwrap()));
    }

    #[test]
    fn choose_address_rejects_large_displacement_delta() {
        let src = DIAMOND.replace("p+16", "p+24");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!select_load_arms(m.bodies[id.index()].as_mut().unwrap()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    const COMPARE: &str = r#"
func @less(i64, i64) -> i8 local {
  ro_args 0 16 1 16
block0(a: i64, b: i64):
  x = load.i64 a
  y = load.i64 b
  ties = icmp eq x, y
  brif ties, block1, block2
block1:
  u = load.i64 notrap a+8
  v = load.i64 notrap b+8
  tie = icmp ult u, v
  return tie
block2:
  first = icmp ult x, y
  return first
}
func @drive(i64, i64, i64, i64) -> i8 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(x: i64, y: i64, u: i64, v: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  store x, a
  store y, b
  store u, a+8
  store v, b+8
  r = call @less(a, b)
  return r
}
"#;

    fn compare_module(src: &str, convert: bool) -> Module {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let id = m.decls.func_by_name("less").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert_eq!(early_comparator(f, &cx), convert);
        assert_eq!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })), convert);
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    #[test]
    fn early_comparator_needs_the_entire_field_on_both_paths() {
        let orig = forge_ir::parse::parse_module(COMPARE).unwrap();
        let opt = compare_module(COMPARE, true);
        let id = orig.decls.func_by_name("drive").unwrap();
        let edges = [0, 1, -1, i64::MIN, i64::MAX];
        for x in edges {
            for y in edges {
                for u in edges {
                    for v in edges {
                        let args = [x, y, u, v].map(Val::i64);
                        let before = run_outcome(&orig, id, &args, 200);
                        assert!(before.result.is_ok());
                        check_refines(&before, &run_outcome(&opt, id, &args, 200)).unwrap();
                    }
                }
            }
        }
        compare_module(&COMPARE.replace("0 16 1 16", "0 15 1 16"), false);
        compare_module(&COMPARE.replace("b+8", "b-8"), false);
        compare_module(&COMPARE.replace("notrap b", "volatile b"), false);
        // Unequal first keys skip the invalid load. Deliberately lying about
        // the extent reproduces the fault that the guard prevents.
        let bad = COMPARE.replace("notrap a+8", "notrap a+1048576");
        let guarded = compare_module(&bad, false);
        let unchecked = compare_module(&bad.replace("0 16 1 16", "0 1048584 1 16"), true);
        let args = [0, 1, -1, 0].map(Val::i64);
        assert!(run_outcome(&guarded, id, &args, 200).result.is_ok());
        assert!(run_outcome(&unchecked, id, &args, 200).result.is_err());
    }

    const SHARED_RETURN: &str = r#"
func @f(i8, i8, i64, i64) -> i64, i64 export {
block0(outer: i8, inner: i8, x: i64, y: i64):
  brif outer, block1, block3(y, x)
block1:
  brif inner, block2(y), block3(x, y)
block2(p: i64):
  one = iconst.i64 1
  sum = iadd p, one
  return sum, y
block3(a: i64, b: i64):
  return b, a
}
"#;

    #[test]
    fn tls_addr_is_not_speculated() {
        assert!(!speculatable_pure(&InstData::TlsAddr { data: forge_ir::DataId::new(0) }));
        assert!(speculatable_pure(&InstData::Iconst { ty: forge_ir::Type::I64, imm: 1 }));
    }

    #[test]
    fn shared_return_keeps_other_edges_and_reorders_results() {
        for branch in ["block2(y), block3(x, y)", "block3(x, y), block2(y)"] {
            let src = SHARED_RETURN.replace("block2(y), block3(x, y)", branch);
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(ifconv(f));
            let text = forge_ir::print::function_to_string(f, None);
            assert_eq!(text.matches("brif ").count(), 1, "{text}");
            assert_eq!(text.matches("select ").count(), 2, "{text}");
            assert_eq!(text.matches("return ").count(), 2, "{text}");
            forge_ir::verify::verify_module(&m).unwrap();
            for outer in [0, 1] {
                for inner in [0, -1] {
                    let args = [Val::i8(outer), Val::i8(inner), Val::i64(7), Val::i64(-1)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn shared_return_only_speculates_cheap_private_integer_work() {
        for (from, to) in [
            ("block2(p: i64):", "block2(p: i64): cold"),
            ("iadd p, one", "load.i64 p"),
            ("iadd p, one", "udiv one, p"),
            ("iadd p, one", "nonnull.i64 p"),
            ("sum = iadd", "store one, p\n  sum = iadd"),
            ("return b, a", "diff = isub b, a\n  return diff, a"),
        ] {
            let src = SHARED_RETURN.replace(from, to);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_mut().unwrap();
            assert!(!ifconv(f), "{src}");
        }
    }

    #[test]
    fn two_shared_returns_keep_their_original_return_sites() {
        let mut m = forge_ir::parse::parse_module(r#"
func @f(i8, i8, i64, i64) -> i64 export {
block0(a: i8, b: i8, x: i64, y: i64):
  brif a, block1, block2
block1:
  brif b, block3(x), block4(y)
block2:
  brif b, block3(y), block4(x)
block3(p: i64):
  return p
block4(q: i64):
  return q
}
"#).unwrap();
        assert!(!ifconv(m.bodies[0].as_mut().unwrap()));
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn return_diamond_budgets_small_literals_and_work_on_both_sides() {
        let src = r#"
func @f(i8, i64) -> i64 export {
block0(cond: i8, x: i64):
  brif cond, block1, block2
block1:
  one = iconst.i64 1
  inc = iadd x, one
  seven = iconst.i64 7
  masked = band inc, seven
  return masked
block2:
  diff = isub x, x
  return diff
}
"#;
        for (other, expect) in [
            ("diff = isub x, x", true),
            ("diff = load.i64 x", false),
            ("tmp = iadd x, x\n  diff = bxor x, tmp", false),
        ] {
            let orig = forge_ir::parse::parse_module(&src.replace("diff = isub x, x", other)).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(ifconv(f), expect);
            forge_ir::verify::verify_module(&m).unwrap();
            if expect {
                assert_eq!(m.body(id).unwrap().layout.len(), 1);
                for cond in [0, 3] {
                    for x in [0, 6, 7, i64::MAX, -1] {
                        let args = [Val::i8(cond), Val::i64(x)];
                        check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn reference_fields_can_be_compared_without_short_circuit_branches() {
        for (bytes, flags, expected) in [(16, "notrap", true), (8, "notrap", false), (16, "notrap volatile", false)] {
            let src = format!(r#"
func @f(i64, i64) -> i8 export {{
  deref_args 0 {bytes} 1 {bytes}
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap v0
  v3 = load.i64 notrap v1
  v4 = icmp eq v2, v3
  brif v4, block1, block2
block1:
  v5 = load.i64 {flags} v0+8
  v6 = load.i64 {flags} v1+8
  v7 = icmp eq v5, v6
  return v7
block2:
  v8 = iconst.i8 0
  return v8
}}
"#);
            let mut module = forge_ir::parse::parse_module(&src).unwrap();
            let f = module.bodies[0].as_mut().unwrap();
            assert_eq!(ifconv(f), expected, "{src}");
            forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        }
    }

    /// The side block's load runs unconditionally once it is a select arm:
    /// it can no longer promise a `bool`.
    #[test]
    fn a_speculated_bool_load_drops_its_range() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f(i64, i64) -> i64 export {
  ro_args 0 3
  deref_args 0 3
block0(v0: i64, v1: i64):
  v2 = iconst.i8 0
  v3 = load.i16 notrap readonly v0
  v8 = iconst.i16 7
  v4 = icmp eq v3, v8
  brif v4, block1, block2(v2)
block1:
  v5 = load.i8 notrap readonly bool v0+1
  jump block2(v5)
block2(v6: i8):
  v7 = uext.i64 v6
  return v7
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        assert!(ifconv(f));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        let text = forge_ir::print::function_to_string(f, None);
        assert!(text.contains("select"), "{text}");
        assert!(!text.contains("bool"), "{text}");
    }

    /// An earlier load proves a place readable only while no other thread
    /// can have freed it since: a synchronizing atomic between the two
    /// loads (in the earlier load's block or on the way) breaks the proof.
    #[test]
    fn loaded_before_stops_at_synchronizing_atomics() {
        for (barrier, ok) in [
            ("", true),
            ("v9 = atomic_load.i64 relaxed v1", true),
            ("v9 = atomic_load.i64 acquire v1", false),
            ("v9 = atomic_load.i64 seqcst v1", false),
            ("atomic_store release v1, v1", false),
            ("atomic_store relaxed v1, v1", false),
            ("fence seqcst", false),
            ("v9 = atomic_rmw.i64 add acqrel v1, v1", false),
            ("v9 = atomic_cas.i64 seqcst v1, v1, v1", false),
        ] {
            for in_first_block in [true, false] {
                let (b0, b1) = if in_first_block { (barrier, "") } else { ("", barrier) };
                let src = format!(r#"
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = load.i64 v0
  {b0}
  jump block1
block1:
  {b1}
  jump block2
block2:
  jump block3
block3:
  v3 = load.i64 v0
  v4 = iadd v2, v3
  return v4
}}
"#);
                let m = forge_ir::parse::parse_module(&src).unwrap();
                let f = m.bodies.iter().flatten().next().unwrap();
                let ana = crate::util::analyses_dom(f);
                // `h` is where the load at the head of the next block moves.
                let h = f.layout[2];
                let i = f.block_insts(f.layout[3])[0];
                assert_eq!(loaded_before_in(f, &ana.cfg, ana.dt(), i, h), ok, "{src}");
            }
        }
    }

    /// Both loads are read where the first one was: an acquire load or a
    /// fence between them would let the second read data before it is
    /// published.
    #[test]
    fn swap_loads_stop_at_sync_barriers() {
        for (barrier, swapped) in [
            ("", true),
            ("v9 = atomic_load.i64 relaxed v2", true),
            ("v9 = atomic_load.i64 acquire v2", false),
            ("fence acquire", false),
            ("fence seqcst", false),
        ] {
            let src = format!(r#"
func @f(i8, i64, i64) -> i64 export {{
block0(v0: i8, v1: i64, v2: i64):
  v3 = select v0, v1, v2
  v4 = load.i64 v3
  {barrier}
  v5 = select v0, v2, v1
  v6 = load.i64 v5
  v7 = iadd v4, v6
  return v7
}}
"#);
            let mut module = forge_ir::parse::parse_module(&src).unwrap();
            let f = module.bodies[0].as_mut().unwrap();
            assert_eq!(swap_loads(f), swapped, "{src}");
            forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        }
    }

    /// A wrapped offset must not look like it stays inside the join's load:
    /// `p + 2^63 - 8` names memory far away, so the join's 8 bytes at `p` do
    /// not prove the side load readable. Same for a stack slot.
    #[test]
    fn a_wrapped_side_load_offset_is_not_covered_by_the_join_load() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @f(i8, i64) -> i64 export {
block0(c: i8, p: i64):
  brif c, block1, block2
block1:
  big = iconst.i64 9223372036854775800
  at = iadd p, big
  v = load.i64 at
  jump block3
block2:
  jump block3
block3:
  j = load.i64 notrap p
  return j
}
func @g(i8) -> i64 export {
  ss0 = slot 8 align 8
block0(c: i8):
  s = stack_addr ss0
  brif c, block1, block2
block1:
  big = iconst.i64 9223372036854775800
  at = iadd s, big
  v = load.i64 at
  jump block3
block2:
  jump block3
block3:
  j = load.i64 notrap s
  return j
}
"#,
        )
        .unwrap();
        for f in m.bodies.iter_mut().flatten() {
            assert!(!ifconv(f), "{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        }
    }

    /// The join runs on to the loop header, whose load is of the next trip's
    /// address: `@step` may have freed this one. `p` is a header parameter in
    /// `@param` and computed in the header in `@index`. In `@same`, the header
    /// loads an address the loop never changes, and the side load may run early.
    #[test]
    fn the_next_trips_load_does_not_cover_a_side_load() {
        let mut m = forge_ir::parse::parse_module(
            r#"
decl @step(i64) -> i8 import
func @param(i64) -> i64 export {
block0(p0: i64):
  zero = iconst.i64 0
  jump block1(p0, zero)
block1(p: i64, acc: i64):
  x = load.i64 p
  t = iadd acc, x
  c = call @step(p)
  brif c, block2, block3(zero)
block2:
  y = load.i64 p
  jump block3(y)
block3(z: i64):
  u = iadd t, z
  step = iconst.i64 4096
  q = iadd p, step
  jump block1(q, u)
}
func @index(i64) -> i64 export {
block0(base: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  twelve = iconst.i64 12
  o = ishl i, twelve
  p = iadd base, o
  x = load.i64 p
  t = iadd acc, x
  c = call @step(p)
  brif c, block2, block3(zero)
block2:
  y = load.i64 p
  jump block3(y)
block3(z: i64):
  u = iadd t, z
  one = iconst.i64 1
  n = iadd i, one
  jump block1(n, u)
}
func @same(i64) -> i64 export {
block0(p: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(acc: i64):
  x = load.i64 p
  t = iadd acc, x
  c = call @step(p)
  brif c, block2, block3(zero)
block2:
  y = load.i64 p
  jump block3(y)
block3(z: i64):
  u = iadd t, z
  jump block1(u)
}
"#,
        )
        .unwrap();
        for (name, converted) in [("param", false), ("index", false), ("same", true)] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(ifconv(f), converted, "{name}: {}", forge_ir::print::function_to_string(f, Some(&m.decls)));
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
        }
    }

    /// `1 + i64::MAX` wraps i64: the load offsets are not the ones the select
    /// arms name, so the pair is left alone.
    #[test]
    fn a_swap_offset_that_overflows_i64_is_not_swapped() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @f(i8, i64) -> i64 export {
block0(c: i8, p: i64):
  big = iconst.i64 9223372036854775807
  zero = iconst.i64 0
  s = select c, big, zero
  a = iadd p, s
  x = load.i64 notrap a+1
  t = select c, zero, big
  b = iadd p, t
  y = load.i64 notrap b+1
  r = iadd x, y
  return r
}
"#,
        )
        .unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(!swap_loads(f));
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
    }

    /// Range-table binary search comparator (`if x < lo -> shared; else if x > hi -> shared; else -> join(0)`):
    /// cloning the tiny shared pure block lets both branches if-convert to `select`.
    #[test]
    fn if_converts_chained_range_check_with_shared_side_block() {
        let orig = forge_ir::parse::parse_module(
            r#"
func @range_step(i32, i32, i32, i64) -> i64 export {
block0(x: i32, lo: i32, hi: i32, half: i64):
  c1 = icmp ult x, lo
  brif c1, block2, block1
block1:
  c2 = icmp ugt x, hi
  brif c2, block2, block3
block2:
  gt = icmp ugt x, hi
  one = iconst.i8 1
  r = bxor gt, one
  jump block4(r)
block3:
  z = iconst.i8 0
  jump block4(z)
block4(flag: i8):
  z64 = iconst.i64 0
  add = select flag, z64, half
  return add
}
"#,
        )
        .unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("range_step").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(f.layout.len(), 1, "expected branchless single block:\n{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        for lo in [0u32, 10, 100] {
            for hi in [lo, lo + 5] {
                for x in [0u32, lo.saturating_sub(1), lo, lo + 2, hi, hi + 1, u32::MAX] {
                    let args = [Val::i32(x as i32), Val::i32(lo as i32), Val::i32(hi as i32), Val::u64(42)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn shared_side_block_with_escaping_def_is_not_if_converted() {
        let orig = forge_ir::parse::parse_module(
            r#"
func @loop_dom(i64, i64) -> i64 export {
block0(n: i64, init: i64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  c1 = icmp ult i, n
  brif c1, block2, block3(acc)
block2:
  acc1 = iadd acc, i1
  c2 = icmp ult i1, n
  brif c2, block1(i1, acc1), block3(acc1)
block3(res: i64):
  return res
}
"#,
        )
        .unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("loop_dom").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        for n in [0i64, 1, 2, 5] {
            let args = [Val::i64(n), Val::i64(10)];
            check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
        }
    }

    /// Issue #191 `interpolate(a, x, y)`: `if a == 0.0 { x } else if a == 1.0 { y } else { x + a * (y - x) }`.
    /// Inside a loop, the outer branch sees a 5-instruction pure arm after the
    /// inner diamond flattens and must still if-convert so `loop_vectorize` sees
    /// a single chain, while preserving exact IEEE-754 `NaN` / `-0.0` semantics.
    #[test]
    fn loop_lerp_float_diamond_flattens_and_preserves_ieee754() {
        let src = r#"
func @lerp_loop(i64, i64, i64, i64) export {
block0(buf: i64, a_ptr: i64, b_ptr: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block7
block2:
  sh = iconst.i64 2
  off = ishl i, sh
  pbuf = iadd buf, off
  pa = iadd a_ptr, off
  pb = iadd b_ptr, off
  al = load.f32 notrap pbuf
  x = load.f32 notrap pa
  y = load.f32 notrap pb
  f0 = fconst.f32 0x0
  is0 = fcmp eq al, f0
  brif is0, block6(x), block3
block3:
  f1 = fconst.f32 0x3f800000
  is1 = fcmp eq al, f1
  brif is1, block6(y), block4
block4:
  diff = fsub y, x
  prod = fmul al, diff
  res = fadd x, prod
  jump block6(res)
block6(v: f32):
  store notrap v, pbuf
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block7:
  return
}
func @drive(f32, f32, f32) -> i32 export {
  ss0 = slot 4 align 4
  ss1 = slot 4 align 4
  ss2 = slot 4 align 4
block0(al: f32, x: f32, y: f32):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  store al, p0
  store x, p1
  store y, p2
  one = iconst.i64 1
  call @lerp_loop(p0, p1, p2, one)
  out = load.f32 p0
  bits = bitcast.i32 out
  return bits
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("lerp_loop").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Only the loop header branch remains; both float diamonds became `select`.
        assert_eq!(text.matches("brif ").count(), 1, "{text}");
        assert_eq!(text.matches("select ").count(), 2, "{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        let vals = [0.0f32, -0.0, 1.0, 0.5, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for al in vals {
            for x in [0.0f32, -0.0, 2.0, f32::NAN] {
                for y in [0.0f32, -0.0, 5.0, f32::NAN] {
                    let args = [
                        Val::new(Type::F32, al.to_bits() as u128),
                        Val::new(Type::F32, x.to_bits() as u128),
                        Val::new(Type::F32, y.to_bits() as u128),
                    ];
                    check_refines(&run_outcome(&orig, drive, &args, 500), &run_outcome(&m, drive, &args, 500))
                        .unwrap_or_else(|e| panic!("al={al:?} x={x:?} y={y:?}: {e}"));
                }
            }
        }
    }

    /// Loop-expanded pure budget must still never speculate trapping ops
    /// (`sdiv`/`udiv`), `nonnull`, unproven loads, or heavy multi-`fdiv` arms.
    #[test]
    fn loop_ifconv_refuses_trapping_nonnull_and_heavy_fdiv() {
        let base = r#"
func @f(i64, i64, i64) -> i64 export {
block0(n: i64, a: i64, b: i64):
  z = iconst.i64 0
  jump block1(z, a)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  c = icmp ne b, z
  brif c, block3, block4
block3:
  BODY
  jump block5(r)
block4:
  jump block5(acc)
block5(v: i64):
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, v)
block6:
  return acc
}
"#;
        for body in [
            "r = sdiv acc, b",
            "r = udiv acc, b",
            "r = nonnull.i64 b",
            "r = load.i64 b",
            "fa = bitcast.f64 acc\n  fb = bitcast.f64 b\n  d1 = fdiv fa, fb\n  d2 = fdiv d1, fb\n  d3 = fdiv d2, fb\n  r = bitcast.i64 d3",
        ] {
            let src = base.replace("BODY", body);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_mut().unwrap();
            assert!(!ifconv(f), "must not speculate:\n{src}");
        }
    }

    /// Acyclic diamonds keep their original instruction-count budget (not
    /// gated by the loop-only `MAX_LOOP_DIAMOND_COST` weighted cap).
    #[test]
    fn acyclic_diamond_not_capped_by_loop_weight() {
        let src = r#"
func @f(i8, f64, f64) -> f64 export {
block0(c: i8, a: f64, b: f64):
  brif c, block1, block2
block1:
  x1 = fdiv a, b
  x2 = fdiv x1, b
  jump block3(x2)
block2:
  y1 = fdiv b, a
  y2 = fdiv y1, a
  jump block3(y2)
block3(r: f64):
  return r
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(ifconv(f), "acyclic diamond within MAX_PURE_SIDE_INSTS should still convert");
        forge_ir::verify::verify_module(&m).unwrap();
    }

    /// Integer-only loop diamonds keep the original `MAX_PURE_SIDE_INSTS = 4`
    /// budget so predictable scalar decoder/scanner loops (e.g. inflate,
    /// strings) do not flatten into heavy unconditional select chains, while
    /// float diamonds still respect `MAX_LOOP_PURE_SIDE_INSTS` (rejecting heavy
    /// `fdiv` chains).
    #[test]
    fn loop_integer_diamond_keeps_standard_budget_and_float_fdiv_stays_capped() {
        let int_loop = r#"
func @decode_step(i64, i64, i64) -> i64 export {
block0(n: i64, a: i64, b: i64):
  z = iconst.i64 0
  jump block1(z, a)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  c = icmp ne b, z
  brif c, block3, block4
block3:
  k1 = iconst.i64 3
  t1 = ishl acc, k1
  t2 = bxor t1, b
  t3 = iadd t2, i
  t4 = imul t3, b
  r = isub t4, acc
  jump block5(r)
block4:
  jump block5(acc)
block5(v: i64):
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, v)
block6:
  return acc
}
"#;
        let mut m = forge_ir::parse::parse_module(int_loop).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(!ifconv(f), "5-op integer loop diamond must not use widened float budget");

        let heavy_float_fdiv = r#"
func @heavy_fdiv(i64, f64, f64) -> f64 export {
block0(n: i64, a: f64, b: f64):
  z = iconst.i64 0
  jump block1(z, a)
block1(i: i64, acc: f64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  fz = fconst.f64 0x0
  c = fcmp gt acc, fz
  brif c, block3, block4
block3:
  d1 = fdiv acc, b
  d2 = fdiv d1, b
  d3 = fdiv d2, b
  s1 = fadd d3, b
  r = fmul s1, acc
  jump block5(r)
block4:
  jump block5(acc)
block5(v: f64):
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, v)
block6:
  return acc
}
"#;
        let mut m2 = forge_ir::parse::parse_module(heavy_float_fdiv).unwrap();
        forge_ir::verify::verify_module(&m2).unwrap();
        let f2 = m2.bodies[0].as_mut().unwrap();
        assert!(!ifconv(f2), "float loop diamond exceeding weighted fdiv cap must not flatten");
    }

    #[test]
    fn triangle_with_overflow_arm_is_not_speculated() {
        let ir = r#"
func @f(i8, i64) -> i64 export {
block0(b: i8, acc: i64):
  k31 = iconst.i8 31
  c = icmp ule b, k31
  brif c, block1, block2(acc)
block1:
  k5 = iconst.i64 5
  s, ov = uadd_overflow acc, k5
  max = iconst.i64 -1
  sat = select ov, max, s
  jump block2(sat)
block2(out: i64):
  return out
}
"#;
        let mut m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(!ifconv(f), "overflow/saturating_add triangle arm must not be speculated");
    }

    #[test]
    fn switch_default_range_test_triangle_is_not_speculated() {
        let ir = r#"
func @f(i8, i64) -> i64 export {
block0(b: i8, acc: i64):
  switch b, block2 [34: block1, 92: block1]
block1:
  k1 = iconst.i64 1
  r1 = iadd acc, k1
  jump block4(r1)
block2:
  k31 = iconst.i8 31
  c = icmp ule b, k31
  brif c, block3, block4(acc)
block3:
  k5 = iconst.i64 5
  r5 = iadd acc, k5
  jump block4(r5)
block4(out: i64):
  return out
}
"#;
        let mut m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(
            !ifconv(f),
            "switch-default range-check triangle must stay a branch so range threading can bypass it"
        );

        // Positive control: an ordinary non-switch, non-overflow triangle still flattens.
        let plain = r#"
func @g(i8, i64) -> i64 export {
block0(b: i8, acc: i64):
  k31 = iconst.i8 31
  c = icmp ule b, k31
  brif c, block1, block2(acc)
block1:
  k5 = iconst.i64 5
  r5 = iadd acc, k5
  jump block2(r5)
block2(out: i64):
  return out
}
"#;
        let mut m2 = forge_ir::parse::parse_module(plain).unwrap();
        forge_ir::verify::verify_module(&m2).unwrap();
        assert!(ifconv(m2.bodies[0].as_mut().unwrap()));
    }

    #[test]
    fn in_loop_saturating_add_triangle_is_still_speculated() {
        // Inside a loop, a plain `if p { acc = acc.saturating_add(x) }` triangle
        // (not a switch-default range test) must still if-convert so the loop
        // body stays branchless and vectorizable.
        let ir = r#"
func @sat_loop(i64, i64, i64) -> i64 export {
block0(n: i64, step: i64, init: i64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block5(acc)
block2:
  one = iconst.i64 1
  bit = band i, one
  c = icmp ne bit, z
  brif c, block3, block4(acc)
block3:
  s, ov = uadd_overflow acc, step
  max = iconst.i64 -1
  sat = select ov, max, s
  jump block4(sat)
block4(next_acc: i64):
  ni = iadd i, one
  jump block1(ni, next_acc)
block5(out: i64):
  return out
}
"#;
        let orig = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("sat_loop").unwrap();
        assert!(
            ifconv(m.bodies[id.index()].as_mut().unwrap()),
            "in-loop saturating_add triangle should still speculate to select"
        );
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Only the loop header branch remains; the inner saturating_add became select.
        assert_eq!(text.matches("brif ").count(), 1, "{text}");
        for (n, step, init) in [(0u64, 5, 10), (5, 7, 0), (4, 10, u64::MAX - 12)] {
            let args = [Val::u64(n), Val::u64(step), Val::u64(init)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Meanwhile, an in-loop switch-default range check with a saturating_add
        // arm (the JSON byte-classifier shape) is still preserved as a branch.
        let sw_loop = r#"
func @sw_sat_loop(i64, i8, i64) -> i64 export {
block0(n: i64, b: i8, init: i64):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block6(acc)
block2:
  switch b, block3 [34: block5(acc), 92: block5(acc)]
block3:
  k31 = iconst.i8 31
  c = icmp ule b, k31
  brif c, block4, block5(acc)
block4:
  k5 = iconst.i64 5
  s, ov = uadd_overflow acc, k5
  max = iconst.i64 -1
  sat = select ov, max, s
  jump block5(sat)
block5(next_acc: i64):
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, next_acc)
block6(out: i64):
  return out
}
"#;
        let mut m2 = forge_ir::parse::parse_module(sw_loop).unwrap();
        forge_ir::verify::verify_module(&m2).unwrap();
        assert!(
            !ifconv(m2.bodies[0].as_mut().unwrap()),
            "in-loop switch-default range check must not speculate its saturating_add arm"
        );
    }

    const RELU: &str = r#"
func @relu_f32(ptr, i64) export {
  noalias_args 0
block0(a: ptr, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  fz = fconst.f32 0x0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  off = ishl i, two
  addr = iadd a, off
  x = load.f32 addr
  neg = fcmp lt x, fz
  brif neg, block3, block4
block3:
  store fz, addr
  jump block4
block4:
  ni = iadd i, one
  jump block1(ni)
block5:
  return
}
"#;
    const ASCII_LOWER: &str = r#"
func @ascii_lower(ptr, i64) export {
  noalias_args 0
block0(s: ptr, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  kA = iconst.i8 65
  kZ = iconst.i8 90
  k32 = iconst.i8 32
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  addr = iadd s, i
  b = load.i8 addr
  ge = icmp uge b, kA
  brif ge, block3, block5
block3:
  le = icmp ule b, kZ
  brif le, block4, block5
block4:
  lo = bor b, k32
  store lo, addr
  jump block5
block5:
  ni = iadd i, one
  jump block1(ni)
block6:
  return
}
"#;
    const CONDITIONAL_ADD: &str = r#"
func @conditional_add_i32(ptr, ptr) export {
  noalias_args 0 1
  deref_args 0 32 1 32
  ro_args 1 32
block0(a: ptr, b: ptr):
  z = iconst.i64 0
  n = iconst.i64 8
  one = iconst.i64 1
  two = iconst.i64 2
  iz = iconst.i32 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  off = ishl i, two
  pb = iadd b, off
  y = load.i32 pb
  pos = icmp sgt y, iz
  brif pos, block3, block4
block3:
  pa = iadd a, off
  x = load.i32 pa
  nx = iadd x, y
  store nx, pa
  jump block4
block4:
  ni = iadd i, one
  jump block1(ni)
block5:
  return
}
"#;

    /// `src` with its first parameter's memory (`bytes` of it) copied to a
    /// slot, worked on there and copied back: what `extra` adds goes before
    /// the first copy.
    fn on_a_private_slot(src: &str, param: &str, bytes: u32, extra: &str) -> String {
        let entry = src.lines().find(|l| l.starts_with("block0(")).unwrap();
        let ret = "  return\n";
        assert_eq!(src.matches(ret).count(), 1);
        src.replace(
            entry,
            &format!(
                "  ss0 = slot {bytes} align 4\n{}\n{extra}  nb = iconst.i64 {bytes}\n  {param} = stack_addr ss0\n  memcpy {param}, orig, nb",
                entry.replace(&format!("{param}: ptr"), "orig: ptr")
            ),
        )
        .replace(ret, &format!("  memcpy orig, {param}, nb\n  return\n"))
    }

    fn converts(src: &str) -> Option<(Module, Module)> {
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        if !ifconv(opt.bodies.iter_mut().flatten().next().unwrap()) {
            return None;
        }
        forge_ir::verify::verify_module(&opt).unwrap_or_else(|e| panic!("{e}\n{opt}"));
        Some((orig, opt))
    }

    fn count(m: &Module, what: fn(&InstData) -> bool) -> usize {
        let f = m.bodies.iter().flatten().next().unwrap();
        f.layout_insts().filter(|&(_, i)| what(f.inst(i))).count()
    }

    /// The memory of each argument after `m` ran on copies of `mem`.
    fn run_on(m: &Module, name: &str, mem: &[&[u8]], extra: &[forge_interp::Val]) -> Vec<Vec<u8>> {
        let mut vm = forge_interp::Interpreter::new(m);
        let ptrs: Vec<u64> = mem
            .iter()
            .map(|b| {
                let p = vm.mem.malloc(b.len() as u64).unwrap();
                vm.mem.slice_mut(p, b.len() as u64).unwrap().copy_from_slice(b);
                p
            })
            .collect();
        let args: Vec<forge_interp::Val> = ptrs.iter().map(|&p| forge_interp::Val::ptr(p)).chain(extra.iter().cloned()).collect();
        vm.call(name, &args).unwrap();
        ptrs.iter().zip(mem).map(|(&p, b)| vm.mem.slice(p, b.len() as u64).unwrap().to_vec()).collect()
    }

    /// The vectorizer's trial converts pure arms only: a conditional store
    /// that the ordinary pass turns into a select stays a branch there.
    #[test]
    fn reduction_trial_leaves_conditional_stores_alone() {
        let m = forge_ir::parse::parse_module(&on_a_private_slot(RELU, "a", 32, "")).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let head = f.layout[2];
        let mut trial = f.clone();
        assert!(!trial_reduction(&mut trial, head), "{trial}");
        assert_eq!(trial.to_string(), f.to_string());
        assert!(ifconv(&mut f.clone()));
    }

    /// `noalias` and `dereferenceable` say nothing about writing: the memory
    /// behind a `&mut` or an `Option<&T>` parameter can be a read-only page
    /// as long as the condition never holds.
    #[test]
    fn cond_store_through_a_parameter_stays_conditional() {
        assert!(CONDITIONAL_ADD.contains("  deref_args 0 32"));
        let deref = |src: &str| src.replace("  noalias_args", "  deref_args 0 32\n  noalias_args");
        for src in [RELU, ASCII_LOWER, CONDITIONAL_ADD, &deref(RELU), &deref(ASCII_LOWER)] {
            assert!(converts(src).is_none(), "{src}");
        }
    }

    #[test]
    fn cond_store_relu_f32_and_ascii_lower_reuse_dominating_load_bit_exact() {
        let is_load = |d: &InstData| matches!(d, InstData::Load { .. });
        let is_select = |d: &InstData| matches!(d, InstData::Select { .. });
        // Every bit pattern the condition leaves alone has to survive.
        let cases: [u32; 7] = [
            0x8000_0000, // -0.0f32 (must stay -0.0!)
            0x7fc1_2345, // quiet NaN payload (must stay identical!)
            0x7f80_0001, // signaling NaN payload (must stay identical!)
            (-3.5f32).to_bits(),
            0x0000_0000, // +0.0f32
            4.25f32.to_bits(),
            (-0.0001f32).to_bits(),
        ];
        let mem: Vec<u8> = cases.iter().flat_map(|b| b.to_le_bytes()).collect();
        let (orig, opt) = converts(&on_a_private_slot(RELU, "a", 28, "")).expect("relu_f32 on a slot must if-convert");
        assert_eq!((count(&opt, is_select), count(&opt, is_load)), (1, 1), "must reuse the dominating load:\n{opt}");
        let n = [forge_interp::Val::u64(7)];
        let got = run_on(&opt, "relu_f32", &[&mem], &n);
        assert_eq!(got, run_on(&orig, "relu_f32", &[&mem], &n));
        assert_eq!(got[0][..12], mem[..12], "-0.0 and NaN payloads");

        // `b >= 'A' && b <= 'Z'`: the load is in a dominator of the last test.
        let text = b"Hello, WORLD! 0123 @AZ[az`";
        let (orig, opt) = converts(&on_a_private_slot(ASCII_LOWER, "s", 26, "")).expect("ascii_lower on a slot must if-convert");
        assert_eq!((count(&opt, is_select), count(&opt, is_load)), (1, 1), "{opt}");
        let n = [forge_interp::Val::u64(26)];
        let got = run_on(&opt, "ascii_lower", &[text], &n);
        assert_eq!(got, run_on(&orig, "ascii_lower", &[text], &n));
        assert_eq!(got[0], b"hello, world! 0123 @az[az`");
    }

    #[test]
    fn cond_store_conditional_add_i32_and_private_slot_path_b() {
        // Path B: the slot is only loaded inside `side`, with the index bounded by 8.
        let (orig, opt) = converts(&on_a_private_slot(CONDITIONAL_ADD, "a", 32, "")).expect("must if-convert via Path B");
        assert_eq!(count(&opt, |d| matches!(d, InstData::Select { .. })), 1, "{opt}");
        // It uses the side's own load: `pb` and `pa`, not three.
        assert_eq!(count(&opt, |d| matches!(d, InstData::Load { .. })), 2, "must not duplicate side load:\n{opt}");
        let bytes = |v: [i32; 8]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let a = bytes([10, 20, -5, 100, i32::MAX, 0, -1, 42]);
        let b = bytes([3, -2, 0, 7, 1, -99, 5, 0]);
        assert_eq!(run_on(&opt, "conditional_add_i32", &[&a, &b], &[]), run_on(&orig, "conditional_add_i32", &[&a, &b], &[]));

        // Outside a loop, at a constant offset.
        let slot_store = r#"
func @slot_cond(i32, i32) -> i32 export {
  ss0 = slot 4 align 4
block0(c: i32, v: i32):
  p = stack_addr ss0
  init = iconst.i32 7
  store init, p
  z = iconst.i32 0
  ok = icmp ne c, z
  brif ok, block1, block2
block1:
  store v, p
  jump block2
block2:
  out = load.i32 p
  return out
}
"#;
        let (orig, opt) = converts(slot_store).expect("private stack slot cond store must if-convert");
        for (c, v) in [(0, 99), (1, 99), (-1, 123)] {
            let call = |m| forge_interp::Interpreter::new(m).call("slot_cond", &[forge_interp::Val::i32(c), forge_interp::Val::i32(v)]).unwrap();
            assert_eq!(call(&orig), call(&opt));
        }
    }

    /// A slot with lifetime markers is dead at entry and after its
    /// `lifetime_end`; writing it there is undefined, and another slot may
    /// have its storage.
    #[test]
    fn cond_store_needs_a_live_slot() {
        // block1 or block2 (which the calls keep), then the triangle
        // block3/block4/block5.
        let src = |entry: &str, left: &str, right: &str, head: &str| {
            format!(
                "decl @sink() import
func @f(i32, i32, i32) -> i32 export {{
  ss0 = slot 8 align 4
block0(c: i32, d: i32, v: i32):
{entry}  p = stack_addr ss0
  z = iconst.i32 0
  a = icmp ne d, z
  brif a, block1, block2
block1:
  call @sink()
{left}  jump block3
block2:
  call @sink()
{right}  jump block3
block3:
{head}  t = icmp ne c, z
  brif t, block4, block5
block4:
  store v, p+4
  jump block5
block5:
  r = select t, v, z
  return r
}}
"
            )
        };
        const START: &str = "  lifetime_start ss0\n";
        const END: &str = "  lifetime_end ss0\n";
        for (live, entry, left, right, head) in [
            (true, "", "", "", ""),
            (true, START, "", "", ""),
            (true, "", START, START, ""),
            (true, "", "", "", START),
            (true, START, END, END, START),
            (true, START, "  lifetime_end ss0\n  lifetime_start ss0\n", "", ""),
            (false, "", START, "", ""),
            (false, "", "", START, ""),
            (false, START, END, "", ""),
            (false, START, "", "", END),
            // Only its end is marked: dead at entry all the same.
            (false, "", END, "", ""),
        ] {
            let src = src(entry, left, right, head);
            assert_eq!(converts(&src).is_some(), live, "{src}");
        }

        // In a loop: the marker before it covers every trip, unless a trip
        // ends the lifetime.
        let marked = on_a_private_slot(RELU, "a", 28, START);
        assert!(converts(&marked).is_some());
        assert!(converts(&marked.replace("  ni = iadd i, one\n", "  ni = iadd i, one\n  lifetime_end ss0\n")).is_none());
        assert!(converts(&marked.replace(START, "").replace("  ni = iadd i, one\n", "  ni = iadd i, one\n  lifetime_start ss0\n")).is_none());
        // The review's program: block3 is reached with the slot live only.
        let dead = r#"
decl @sink(i64) import
func @f(i32, i32, i32) -> i32 export {
  ss0 = slot 64 align 4
  ss1 = slot 64 align 4
block0(c: i32, v: i32, w: i32):
  p = stack_addr ss0
  q = stack_addr ss1
  five = iconst.i32 5
  k15 = iconst.i32 15
  two = iconst.i64 2
  ix32 = band v, k15
  ix = uext.i64 ix32
  off = ishl ix, two
  g1 = icmp ugt c, five
  brif g1, block1, block2
block1:
  lifetime_start ss0
  call @sink(ix)
  store w, p+0
  store w, p+4
  store w, p+8
  store w, p+12
  store w, p+16
  store w, p+20
  store w, p+24
  store w, p+28
  store w, p+32
  store w, p+36
  store w, p+40
  store w, p+44
  store w, p+48
  store w, p+52
  store w, p+56
  store w, p+60
  jump block2
block2:
  x = imul v, w
  call @sink(ix)
  k = iconst.i32 7
  h = band c, k
  h1 = icmp eq h, k
  brif h1, block3, block4(x)
block3:
  store v, p+8
  jump block4(v)
block4(y: i32):
  call @sink(off)
  brif g1, block5, block6
block5:
  call @sink(ix)
  pp = iadd p, off
  r = load.i32 pp
  lifetime_end ss0
  s = iadd r, y
  return s
block6:
  lifetime_start ss1
  store y, q+0
  store y, q+4
  store y, q+8
  store y, q+12
  store y, q+16
  store y, q+20
  store y, q+24
  store y, q+28
  store y, q+32
  store y, q+36
  store y, q+40
  store y, q+44
  store y, q+48
  store y, q+52
  store y, q+56
  store y, q+60
  qq = iadd q, off
  t = load.i32 qq
  lifetime_end ss1
  return t
}
"#;
        assert!(converts(dead).is_none(), "{dead}");
    }

    /// Each conversion makes the next one look at the whole function again: a
    /// huge function converts some of its conditional stores and stops.
    #[test]
    fn cond_store_work_is_bounded() {
        let src = |n: usize| {
            let mut s = "func @f(ptr, i32, i32) export {
  ss0 = slot 256 align 4
block0(p: ptr, v: i32, k: i32):
  a = stack_addr ss0
  nb = iconst.i64 256
  memcpy a, p, nb
  jump block1
"
            .to_string();
            for i in 0..n {
                let (h, off) = (1 + 2 * i, 4 * (i % 64));
                s += &format!(
                    "block{h}:\n  x{i} = load.i32 a+{off}\n  c{i} = icmp ult x{i}, k\n  brif c{i}, block{}, block{}\n",
                    h + 1,
                    h + 2
                );
                s += &format!("block{}:\n  store v, a+{off}\n  jump block{}\n", h + 1, h + 2);
            }
            s + &format!("block{}:\n  memcpy p, a, nb\n  return\n}}\n", 1 + 2 * n)
        };
        let branches = |m: &Module| count(m, |d| matches!(d, InstData::Brif { .. }));
        let (_, small) = converts(&src(200)).unwrap();
        assert_eq!(branches(&small), 0);
        let (orig, large) = converts(&src(3000)).unwrap();
        assert!((1..3000).contains(&branches(&large)), "{}", branches(&large));
        let mem: Vec<u8> = (0..=255).collect();
        let args = [forge_interp::Val::i32(5), forge_interp::Val::i32(0x4000_0000)];
        assert_eq!(run_on(&large, "f", &[&mem], &args), run_on(&orig, "f", &[&mem], &args));
    }

    /// Triangles that fail after a long walk count too: the one at the end,
    /// which takes a short walk, converts in a small function and not in a huge
    /// one. In `slots`, each walk looks for the marker of a dead slot, back to
    /// the entry. In `loads`, each goes from an arm of a switch round the loop
    /// to the load before it.
    #[test]
    fn cond_store_walks_that_find_nothing_are_bounded() {
        const HEAD: &str = "func @f(ptr, i32, i32) export {
  ss0 = slot 65536 align 4
  ss1 = slot 4 align 4
  ss2 = slot 4 align 4
block0(p: ptr, v: i32, k: i32):
  a = stack_addr ss0
  d = stack_addr ss1
  e = stack_addr ss2
  nb = iconst.i64 65536
  memcpy a, p, nb
";
        let last = |b: usize, end: &str| {
            let (side, join) = (b + 1, b + 2);
            format!(
                "block{b}:
  lifetime_start ss2
  store k, e
  x = load.i32 p
  c = icmp ult x, k
  brif c, block{side}, block{join}
block{side}:
  store v, e
  jump block{join}
block{join}:
  r = load.i32 e
  store r, p
{end}  return
}}
"
            )
        };
        let slots = |n: usize| {
            let mut s = format!("{HEAD}  jump block1\n");
            for h in (1..2 * n).step_by(2) {
                let (side, join) = (h + 1, h + 2);
                s += &format!(
                    "block{h}:
  x{h} = load.i32 p
  c{h} = icmp ult x{h}, k
  brif c{h}, block{side}, block{join}
block{side}:
  store v, d
  jump block{join}
"
                );
            }
            s + &last(1 + 2 * n, "  lifetime_start ss1\n  lifetime_end ss1\n")
        };
        let loads = |n: usize| {
            let (latch, exit) = (2 + 2 * n, 3 + 2 * n);
            let mut s = HEAD.to_string();
            for i in 0..n {
                s += &format!("  o{i} = load.i32 a+{}\n", 4 * i);
            }
            let cases: Vec<_> = (0..n).map(|i| format!("{i}: block{}", 2 + 2 * i)).collect();
            s += &format!(
                "  jump block1
block1:
  q = load.i64 p
  sel = load.i32 p
  switch sel, block{latch} [{}]
",
                cases.join(", ")
            );
            for i in 0..n {
                let h = 2 + 2 * i;
                let side = h + 1;
                s += &format!(
                    "block{h}:
  c{i} = icmp ult o{i}, k
  brif c{i}, block{side}, block{latch}
block{side}:
  y{i} = load.i32 q
  store y{i}, a+{}
  jump block{latch}
",
                    4 * i
                );
            }
            s += &format!("block{latch}:\n  more = load.i8 p\n  brif more, block1, block{exit}\n");
            s + &last(exit, "")
        };
        let branches = |m: &Module| count(m, |d| matches!(d, InstData::Brif { .. }));
        for (name, src, left) in [("slots", slots(20), 20), ("loads", loads(20), 21)] {
            let (_, m) = converts(&src).unwrap_or_else(|| panic!("{name}: the last triangle converts\n{src}"));
            assert_eq!(branches(&m), left, "{name}: and only that one\n{m}");
        }
        assert!(converts(&slots(4000)).is_none());
        assert!(converts(&loads(4000)).is_none());
    }

    /// What [`covered_access_at_join`] walks counts against the budget too:
    /// the blocks up to the load, and nothing is covered once it is spent.
    #[test]
    fn the_walk_from_the_join_counts_against_the_budget() {
        let src = "func @f(ptr, i32) -> i32 export {
block0(p: ptr, k: i32):
  a = iadd k, k
  b = iadd a, k
  jump block1
block1:
  c = iadd b, k
  x = load.i32 p+8
  jump block2
block2:
  d = iadd c, x
  return d
}
";
        let m = forge_ir::parse::parse_module(src).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let (entry, base) = (Block::new(0), crate::alias::Base::Val(f.block_params(Block::new(0))[0]));
        for (from, to, off, covered, walked) in
            [(1, 0, 8, true, 3), (1, 0, 8, true, 3), (1, MAX_COND_STORE_WORK - 3, 8, true, 3), (1, MAX_COND_STORE_WORK - 2, 8, false, 3), (1, 0, 4, false, 5)]
        {
            let mut work = to;
            assert_eq!(covered_access_at_join(f, base, off, 4, Block::new(from), &mut work), covered, "{to} {off}");
            assert_eq!(work - to, walked, "{to} {off}");
        }
        // `p` is defined in the entry block, so from there nothing is covered.
        assert!(!covered_access_at_join(f, base, 8, 4, entry, &mut 0));
    }

    /// A conditional store next to a tag the join switches on: as a select,
    /// the tag would be tested twice (`is_tag_switched_join`).
    #[test]
    fn a_conditional_store_next_to_a_switched_tag_stays_a_branch() {
        let src = |tag: &str| {
            format!(
                "func @f(ptr, i32, i32) -> i32 export {{
  ss0 = slot 32 align 4
block0(p: ptr, v: i32, k: i32):
  a = stack_addr ss0
  size = iconst.i64 32
  memcpy a, p, size
  zero = iconst.i64 0
  one = iconst.i64 1
  c = icmp ult v, k
  brif c, block1, block2({tag}, v)
block1:
  store v, a+8
  jump block2(zero, k)
block2(t: i64, u: i32):
  r = load.i32 a+8
  s = iadd r, u
  switch t, block5 [0: block3, 1: block4]
block3:
  return s
block4:
  return r
block5: cold
  trap 1
}}
"
            )
        };
        assert!(converts(&src("one")).is_none());
        assert!(converts(&src("zero")).is_some(), "control: the tag is the same either way");
    }

    /// As `the_next_trips_load_does_not_cover_a_side_load`, for a side block
    /// that also stores to a private slot.
    #[test]
    fn the_next_trips_load_does_not_cover_the_load_next_to_a_conditional_store() {
        let src = |addr: &str, entry: &str, next: &str| {
            format!(
                "decl @step(i64) -> i8 import
func @f(i64) -> i64 export {{
  ss0 = slot 32 align 8
block0(base: i64):
  a = stack_addr ss0
  size = iconst.i64 32
  zero = iconst.i64 0
  zb = iconst.i8 0
  memset a, zb, size
  jump block1({entry}, zero)
block1(n: i64, acc: i64):
{addr}  x = load.i64 p
  t = iadd acc, x
  w = load.i64 a+8
  u = iadd t, w
  c = call @step(p)
  brif c, block2, block3
block2:
  y = load.i64 p
  store y, a+8
  jump block3
block3:
  k = iconst.i64 {next}
  m = iadd n, k
  jump block1(m, u)
}}
"
            )
        };
        const COPY: &str = "  p = iadd n, zero\n";
        const INDEX: &str = "  twelve = iconst.i64 12\n  o = ishl n, twelve\n  p = iadd base, o\n";
        const SAME: &str = "  p = iadd base, zero\n";
        for (src, converted) in [(src(COPY, "base", "4096"), false), (src(INDEX, "zero", "1"), false), (src(SAME, "zero", "1"), true)] {
            assert_eq!(converts(&src).is_some(), converted, "{src}");
        }
    }

    #[test]
    fn cond_store_rejects_all_four_lean_negative_counterexamples() {
        // Neg1: a parameter another thread may read, with and without what
        // says that it is immutable (Neg2a).
        let neg1 = RELU.replace("  noalias_args 0\n", "");
        for facts in ["", "  noalias_args 0\n  ro_args 0 0\n", "  noalias_args 0\n  ro_slices 0 1 4\n"] {
            let src = neg1.replace("block0(", &format!("{facts}block0("));
            assert!(converts(&src).is_none(), "neg1/neg2a: {src}");
        }
        // The same for a slot whose address has got out.
        let escaped = on_a_private_slot(RELU, "a", 28, "").replace("func @", "decl @sink(ptr) import\nfunc @").replace(
            "  memcpy a, orig, nb\n",
            "  memcpy a, orig, nb\n  call @sink(a)\n",
        );
        assert!(converts(&escaped).is_none(), "neg1: {escaped}");
        assert!(converts(&escaped.replace("  call @sink(a)\n", "")).is_some(), "neg1 control");

        // Neg2b: an index nothing bounds outside the side block, even with `store notrap` in it.
        let neg2b = r#"
func @neg2b(ptr, i64, i64) export {
  noalias_args 0
block0(a: ptr, n: i64, lim: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  val = iconst.i32 42
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  inb = icmp ult i, lim
  brif inb, block3, block4
block3:
  off = ishl i, two
  addr = iadd a, off
  store notrap val, addr
  jump block4
block4:
  ni = iadd i, one
  jump block1(ni)
block5:
  return
}
"#;
        assert!(converts(&on_a_private_slot(neg2b, "a", 32, "")).is_none(), "neg2b: must reject an unguarded index even with store notrap");
        assert!(converts(&on_a_private_slot(&neg2b.replace("icmp ult i, n", "icmp ult i, two"), "a", 32, "")).is_some(), "neg2b control");

        // Neg3: with a store between the dominating load and the branch the
        // old value has to be loaded again.
        let neg3 = r#"
func @neg3(ptr, ptr, i64) export {
  noalias_args 0
block0(a: ptr, other: ptr, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  k99 = iconst.i32 99
  k7 = iconst.i32 7
  k10 = iconst.i32 10
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  off = ishl i, two
  addr = iadd a, off
  old = load.i32 addr
  store k99, addr
  c = icmp eq old, k10
  brif c, block3, block4
block3:
  store k7, addr
  jump block4
block4:
  ni = iadd i, one
  jump block1(ni)
block5:
  return
}
"#;
        let (orig, opt) = converts(&on_a_private_slot(neg3, "a", 4, "")).expect("neg3 converts by loading again");
        for first in [5i32, 10] {
            let got = run_on(&opt, "neg3", &[&first.to_le_bytes(), &[0; 4]], &[forge_interp::Val::u64(1)]);
            assert_eq!(got, run_on(&orig, "neg3", &[&first.to_le_bytes(), &[0; 4]], &[forge_interp::Val::u64(1)]));
            assert_eq!(got[0], if first == 10 { 7i32 } else { 99 }.to_le_bytes(), "neg3: must not store the stale value");
        }

        // Neg4: atomic store must NEVER be if-converted.
        let neg4 = r#"
func @neg4(ptr, i64) export {
  noalias_args 0
block0(a: ptr, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  k42 = iconst.i32 42
  k0 = iconst.i32 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  x = load.i32 a
  c = icmp eq x, k0
  brif c, block3, block4
block3:
  atomic_store release k42, a
  jump block4
block4:
  ni = iadd i, one
  jump block1(ni)
block5:
  return
}
"#;
        assert!(converts(&on_a_private_slot(neg4, "a", 64, "")).is_none(), "neg4: must reject atomic_store");
        assert!(converts(&on_a_private_slot(&neg4.replace("atomic_store release", "store"), "a", 64, "")).is_some(), "neg4 control");
    }

    #[test]
    fn widened_integer_loop_diamonds_handle_argmax_and_4_selects_without_heavy_ops() {
        use forge_interp::{Interpreter, Val};

        // 4-select integer loop diamond with 5 cheap pure ops (no imul/div/overflow).
        let quad = r#"
func @quad_argmax(i64, i32) -> i32 export {
block0(n: i64, seed: i32):
  z = iconst.i64 0
  iz = iconst.i32 0
  jump block1(z, iz, iz, iz, iz)
block1(i: i64, a: i32, b: i32, c: i32, d: i32):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  ti = trunc.i32 i
  v = bxor ti, seed
  gt = icmp ugt v, a
  brif gt, block3, block4
block3:
  k1 = iconst.i32 1
  k3 = iconst.i32 3
  nb = iadd b, k1
  nc = ishl v, k1
  nd1 = bxor d, nc
  nd2 = iadd nd1, k3
  nd = bor nd2, k1
  jump block5(v, nb, nc, nd)
block4:
  jump block5(a, b, c, d)
block5(na: i32, nb2: i32, nc2: i32, nd3: i32):
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, na, nb2, nc2, nd3)
block6:
  s1 = iadd a, b
  s2 = iadd c, d
  res = iadd s1, s2
  return res
}
"#;
        let orig = forge_ir::parse::parse_module(quad).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        assert!(ifconv(opt.bodies[0].as_mut().unwrap()), "4-select cheap integer loop diamond must flatten");
        forge_ir::verify::verify_module(&opt).unwrap();
        let f_opt = opt.bodies[0].as_ref().unwrap();
        let sel_cnt = f_opt
            .layout_insts()
            .filter(|&(_, i)| matches!(f_opt.inst(i), InstData::Select { .. }))
            .count();
        assert_eq!(sel_cnt, 4, "expected 4 selects:\n{f_opt}");

        let mut vm0 = Interpreter::new(&orig);
        let mut vm1 = Interpreter::new(&opt);
        for (n, seed) in [(0u64, 0u32), (1, 7), (25, 0x5a5a_1234), (100, 0xffff_0001)] {
            assert_eq!(
                vm0.call("quad_argmax", &[Val::u64(n), Val::i32(seed as i32)]).unwrap(),
                vm1.call("quad_argmax", &[Val::u64(n), Val::i32(seed as i32)]).unwrap(),
                "n={n}, seed={seed}"
            );
        }
    }

    #[test]
    fn tag_switched_join_triangle_is_not_if_converted() {
        let src = r#"
func @take_while_step(i64, i64, i8, i8) -> i64 export {
block0(count: i64, rem: i64, a: i8, b: i8):
  zero = iconst.i64 0
  one = iconst.i64 1
  eq = icmp eq a, b
  brif eq, block1, block2(one, count)
block1:
  c1 = iadd count, one
  jump block2(zero, c1)
block2(tag: i64, nc: i64):
  brif rem, block3, block5(nc)
block3:
  switch tag, block4 [0: block5(nc), 1: block6(nc)]
block4: cold
  trap 1
block5(r: i64):
  return r
block6(r2: i64):
  z = iadd r2, one
  return z
}"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(
            !ifconv(m.bodies[0].as_mut().unwrap()),
            "triangle feeding a switch-dispatched tag must stay a branch"
        );
    }
}
