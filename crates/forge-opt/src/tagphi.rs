//! A slot load at the top of a merge block becomes a block parameter when
//! some incoming edge stores a constant there.
//!
//! ```text
//! a: memcpy ss, p, 368; jump m        a: memcpy ss, p, 368; t0 = load ss; jump m(t0)
//! c: store 0, ss; jump m              c: store 0, ss; jump m(0)
//! m: t = load.i32 ss                  m(t):
//!    brif t, some, none                  brif t, some, none
//! ```
//! `Option<T>` and `Result<T, E>` of a large `T` live in a stack slot: one
//! way in copies the value, the other only writes the tag, and the code
//! after the merge reads the tag back and branches. With the tag as a
//! parameter that is a constant on one edge, the threading passes send that
//! edge straight to its side of the branch; what is left of the merge has
//! one predecessor, and the copy of the value into the next temporary is
//! on a straight line again (`memcpyopt` merges the two slots, or forwards
//! the copy).
//!
//! The slot does not escape, so only this function's stores, memory
//! operations and atomics write it. An edge's value is the constant of the
//! last store of exactly those bytes in its block, when no other write of
//! the slot follows it there; any other edge reloads the bytes at the end
//! of its block (a load of a stack slot, on a path that loaded them
//! anyway). Only when at least one edge has a constant.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, decompose};
use crate::util::*;

/// Incoming edges of a merge block that is looked at.
const MAX_EDGES: usize = 8;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if f.slots.is_empty() || f.layout.len() < 3 {
        return false;
    }
    let entry = f.entry_block();
    // Fast pre-check: at least one non-entry block must have a non-volatile
    // integer load from a stack slot before its first write/call/terminator.
    let mut cand_blocks: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        if Some(b) == entry {
            continue;
        }
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            if d.writes_memory() || d.is_call() || d.is_terminator() {
                break;
            }
            if let InstData::Load { ty, flags, addr, .. } = d
                && ty.is_int()
                && !flags.contains(MemFlags::VOLATILE)
                && matches!(decompose(f, addr, 0).0, Base::Slot(_))
            {
                cand_blocks.push(b);
                break;
            }
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }
    let (escaped, slots) = AliasInfo::slots(f);
    if escaped.count() == f.slots.len() {
        return false;
    }
    let defer_wide = crate::util::defer_wide_slots();
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index()) && !(defer_wide && f.slots[s.index()].size >= 32)).then_some(s)
    };
    // Verify at least one candidate block actually loads from a non-escaped slot
    // before building incoming edges and terminator-to-block mapping.
    cand_blocks.retain(|b| {
        let b = *b;
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            if d.writes_memory() || d.is_call() || d.is_terminator() {
                break;
            }
            if let InstData::Load { ty, flags, addr, .. } = d
                && ty.is_int()
                && !flags.contains(MemFlags::VOLATILE)
                && slot_of(f, addr).is_some()
            {
                return true;
            }
        }
        false
    });
    if cand_blocks.is_empty() {
        return false;
    }
    let incoming = incoming_edges(f);
    let term_block = {
        let mut m = rustc_hash::FxHashMap::default();
        for &b in &f.layout {
            if let Some(t) = f.terminator(b) {
                m.insert(t, b);
            }
        }
        m
    };
    let mut changed = false;
    for b in cand_blocks {
        let inc = &incoming[b.index()];
        if inc.len() < 2 || inc.len() > MAX_EDGES {
            continue;
        }
        // Plain branches only: an edge argument is added to each, and a
        // load before the terminator of some.
        if inc.iter().any(|&(t, _)| !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. }) || !term_block.contains_key(&t)) {
            continue;
        }
        let mut k = 0;
        while k < f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            // Nothing before the load may write the slot.
            if d.writes_memory() || d.is_call() || d.is_terminator() {
                break;
            }
            if let InstData::Load { ty, flags, addr, offset } = d
                && ty.is_int()
                && !flags.contains(MemFlags::VOLATILE)
                && let Some(s) = slot_of(f, addr)
                && let (Base::Slot(x), off) = decompose(f, addr, offset as i64)
                && x == s
                && split_load(f, &slot_of, b, i, s, off, ty, inc, &term_block)
            {
                changed = true;
                continue;
            }
            k += 1;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// What block `p` leaves in the `ty` at `off` of slot `s`: the value of
/// the last store of exactly those bytes, if no other write of the slot
/// comes after it in the block.
fn left_by(f: &Function, slot_of: &dyn Fn(&Function, Value) -> Option<StackSlot>, p: Block, s: StackSlot, off: i64, ty: Type) -> Option<Value> {
    let size = ty.bytes() as i64;
    for &i in f.block_insts(p).iter().rev() {
        match *f.inst(i) {
            InstData::Load { .. } | InstData::StackAddr { .. } => {}
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
            InstData::Store { flags, value, addr, offset } => {
                if slot_of(f, addr) != Some(s) {
                    continue;
                }
                let (Base::Slot(x), o) = decompose(f, addr, offset as i64) else { return None };
                let vty = f.value_type(value);
                if x != s {
                    return None;
                }
                if o == off && vty == ty {
                    return (!flags.contains(MemFlags::VOLATILE)).then_some(f.resolve(value));
                }
                if o < off + size && off < o + vty.bytes() as i64 {
                    return None;
                }
            }
            InstData::MemOp { args: [d, _, len], .. } => {
                if slot_of(f, d) == Some(s) {
                    // Skip constant-range `MemOp` disjoint from `[off, off + size)`
                    // (`wave27_memory_avx_memops_and_copies.lean` §4 `T4_1_left_by_skips_disjoint_memop`, `C4_1`).
                    if let (Base::Slot(x), mo) = decompose(f, d, 0)
                        && x == s
                        && let Some(mlen) = iconst_of(f, len).and_then(|(_, v)| i64::try_from(v).ok())
                        && mlen >= 0
                        && let Some(mend) = mo.checked_add(mlen)
                        && (mend <= off || off.checked_add(size).is_some_and(|end| end <= mo))
                    {
                        continue;
                    }
                    return None;
                }
            }
            _ => {
                let mut takes = false;
                f.for_each_arg(i, |v| takes |= slot_of(f, v) == Some(s));
                if takes {
                    return None;
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn split_load(
    f: &mut Function,
    slot_of: &dyn Fn(&Function, Value) -> Option<StackSlot>,
    b: Block,
    load: Inst,
    s: StackSlot,
    off: i64,
    ty: Type,
    inc: &[(Inst, u32)],
    term_block: &rustc_hash::FxHashMap<Inst, Block>,
) -> bool {
    let InstData::Load { flags, addr, offset, .. } = *f.inst(load) else { return false };
    let preds: SmallVec<[Block; MAX_EDGES]> = inc.iter().map(|&(t, _)| term_block[&t]).collect();
    let left: SmallVec<[Option<Value>; MAX_EDGES]> = preds.iter().map(|&p| left_by(f, slot_of, p, s, off, ty)).collect();
    if !left.iter().any(|v| v.is_some_and(|v| iconst_of(f, v).is_some())) {
        return false;
    }
    // The address must be computable at the end of the other predecessors:
    // rebuild it from the slot.
    let Ok(soff) = i32::try_from(off) else { return false };
    let mut reloaded: SmallVec<[(Block, Value); MAX_EDGES]> = SmallVec::new();
    let mut vals: SmallVec<[Value; MAX_EDGES]> = SmallVec::new();
    for (k, &p) in preds.iter().enumerate() {
        let v = match left[k] {
            Some(v) => v,
            None => match reloaded.iter().find(|x| x.0 == p) {
                Some(x) => x.1,
                None => {
                    // A pointer of the target's width (`i32` on wasm32).
                    let ptr_ty = f.ptr_ty();
                    let (ai, a) = make1(f, InstData::StackAddr { slot: s, offset: 0 }, ptr_ty);
                    let (li, v) = make1(f, InstData::Load { ty, flags, addr: a, offset: soff }, ty);
                    let at = f.block_insts(p).len() - 1;
                    f.blocks[p.index()].insts.splice(at..at, [ai, li]);
                    reloaded.push((p, v));
                    v
                }
            },
        };
        vals.push(v);
    }
    let _ = (addr, offset);
    let param = f.append_block_param(b, ty);
    for (k, &(t, e)) in inc.iter().enumerate() {
        append_edge_args(f, t, e as usize, &[vals[k]]);
    }
    let old = f.first_result(load);
    f.blocks[b.index()].insts.retain(|&x| x != load);
    f.replace_uses(old, param);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn wave27_tagphi_skips_disjoint_memop_and_rejects_overlap() {
        // Positive (T4_1): tag stored at ss0+0 followed by disjoint payload memcpy at ss0+8.
        let disjoint = r#"
func @disjoint_tag(i64, ptr) -> i64 export {
  ss0 = slot 40 align 8
block0(cond: i64, payload: ptr):
  brif cond, block1, block2
block1:
  p1 = stack_addr ss0
  k1 = iconst.i64 1
  store k1, p1
  p1_hi = stack_addr ss0+8
  n32 = iconst.i64 32
  memcpy p1_hi, payload, n32
  jump block3
block2:
  p2 = stack_addr ss0
  k0 = iconst.i64 0
  store k0, p2
  jump block3
block3:
  p3 = stack_addr ss0
  tag = load.i64 p3
  return tag
}
"#;
        let orig = parse_module(disjoint).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(opt.bodies[0].as_mut().unwrap(), &cx), "disjoint payload memcpy must not block tagphi:\n{}", opt.bodies[0].as_ref().unwrap());
        verify_module(&opt).unwrap();
        assert_eq!(opt.bodies[0].as_ref().unwrap().block_params(Block(3)).len(), 1);
        // Negative (C4_1): overlapping memcpy at ss0+0 invalidates the tag store at ss0+0.
        let overlap = r#"
func @overlap_tag(i64, ptr) -> i64 export {
  ss0 = slot 40 align 8
block0(cond: i64, payload: ptr):
  brif cond, block1, block2
block1:
  p1 = stack_addr ss0
  k1 = iconst.i64 1
  store k1, p1
  n32 = iconst.i64 32
  memcpy p1, payload, n32
  jump block3
block2:
  p2 = stack_addr ss0
  k0 = iconst.i64 0
  store k0, p2
  jump block3
block3:
  p3 = stack_addr ss0
  tag = load.i64 p3
  return tag
}
"#;
        let orig_ov = parse_module(overlap).unwrap();
        let mut opt_ov = orig_ov.clone();
        let cx_ov = PassCtx { decls: &opt_ov.decls, level: crate::OptLevel::O2, attrs: None };
        let _ = run(opt_ov.bodies[0].as_mut().unwrap(), &cx_ov);
        verify_module(&opt_ov).unwrap();
        // Verify block1 did NOT forward constant `k1 = 1` across the overlapping memcpy (must reload).
        let f_ov = opt_ov.bodies[0].as_ref().unwrap();
        let j1 = f_ov.terminator(Block(1)).unwrap();
        if let InstData::Jump { dest } = *f_ov.inst(j1)
            && !dest.args.is_empty()
        {
            let passed = f_ov.list(dest.args)[0];
            assert!(
                iconst_of(f_ov, passed).is_none(),
                "overlapping memcpy must not forward overwritten constant tag:\n{f_ov}"
            );
        }
        // Check semantic refinement on disjoint case with an exported global buffer.
        let with_buf = r#"
data @buf local data align 8 zero 32
func @harness(i64) -> i64 export {
  ss0 = slot 40 align 8
block0(cond: i64):
  buf = symbol_addr @buf
  brif cond, block1, block2
block1:
  p1 = stack_addr ss0
  k1 = iconst.i64 1
  store k1, p1
  p1_hi = stack_addr ss0+8
  n32 = iconst.i64 32
  memcpy p1_hi, buf, n32
  jump block3
block2:
  p2 = stack_addr ss0
  k0 = iconst.i64 0
  store k0, p2
  jump block3
block3:
  p3 = stack_addr ss0
  tag = load.i64 p3
  return tag
}
"#;
        let orig_h = parse_module(with_buf).unwrap();
        let mut opt_h = orig_h.clone();
        let cx_h = PassCtx { decls: &opt_h.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(opt_h.bodies[0].as_mut().unwrap(), &cx_h));
        verify_module(&opt_h).unwrap();
        let hid = orig_h.decls.func_by_name("harness").unwrap();
        for cond in [0i64, 1] {
            let exp = run_outcome(&orig_h, hid, &[Val::i64(cond)], 1000);
            check_refines(&exp, &run_outcome(&opt_h, hid, &[Val::i64(cond)], 1000)).unwrap();
        }
    }
}
