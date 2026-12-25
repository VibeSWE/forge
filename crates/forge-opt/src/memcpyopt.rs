//! Copy optimizations for moves of large values (Rust moves are `memcpy`s).
//!
//! * **Copy forwarding.** After `memcpy B, A, n`, and while neither range
//!   is overwritten, reads of `B` read `A` instead: a later `memcpy C, B, ..`
//!   becomes `memcpy C, A, ..` and `load B+k` becomes `load A+k`. A value
//!   moved through temporaries (`Box::new(expr)`: `t1 = e; t2 = t1; t3 =
//!   t2; *heap = t3`) is then copied once, and DSE removes the dead
//!   temporaries. Facts flow through straight-line code: a block with a
//!   single predecessor starts with its predecessor's facts.
//! * **Build in place.** A non-escaping slot that is only written by stores
//!   in blocks that dominate its single reader `memcpy D, S, n`
//!   is built directly in `D`: the stores sink to the copy, write `D`, and
//!   the copy disappears (e.g. `Box::new` builds the value before
//!   `__rust_alloc` returns its destination, `Vec::push` before the vector
//!   has grown). Uninitialized bytes in `S` can leave the old bytes in
//!   `D` intact. With no writes at all, the copy just goes. One of the
//!   writes may be a fill or a copy into the slot (`Entry { generation, value }`
//!   around a large `value`, `Some(x)`, `Ok(x)`: the value is copied into
//!   the temporary, a header is stored next to it, and the whole is copied
//!   out). It moves to the final copy like the stores. A copy reads its
//!   source there when nothing on the way can write that source. A store
//!   to bytes of the slot outside the copy (the count that an array builder
//!   keeps next to its elements) is read by nothing and is removed.
//! * **Slot merging.** A temporary slot `S` that is written, then copied
//!   whole into a range of another slot `D` (`memcpy D+k, S, n`), and not
//!   used again, is that range of `D` from the start when nothing reads or
//!   writes it in between: the accesses of `S` (stores, loads, copies and
//!   fills into it, copies out of it) address `D+k` and the copy
//!   disappears. This is what collapses `Arc::new(Mutex::new(v))`, where
//!   each wrapper is a temporary holding a copy of the previous one plus a
//!   header: one copy of `v` instead of one per wrapper. The accesses must
//!   all be on the straight-line path leading to the copy (as for building
//!   in place), and the paths that leave it early must not use `D`'s range
//!   before they come back to the first access or leave the function.
//!   A source written in a loop whose destination is untouched until the
//!   copy and never kept (see `merge_renamed_slots`) merges the same way,
//!   which collapses a lookup table filled in a loop and then copied out.
//!   (A copy out of a slot that nothing writes moves uninitialized bytes:
//!   it is removed.)
//! * **Building in the return slot.** A temporary whose only way out is
//!   `memcpy ret, S, n`, where `ret` is the function's own `sret` pointer,
//!   is the return slot from the start, however its writes branch and on
//!   however many paths it is copied out (see [`merge_into_return_slot`]).
//! * **Narrow copies.** A copy out of a non-escaping slot moves only the
//!   bytes that something in the function writes: the others are
//!   uninitialized wherever the copy runs. An empty inline vector (a
//!   length and `N` uninitialized elements), `None` in an `Option` of a
//!   large type, an enum built in its small variant: a few stores into a
//!   slot of hundreds of bytes, which is then moved whole, often twice. The
//!   copy is split into its written ranges when they are few and leave
//!   enough out; SROA then turns those into loads and stores, and the next
//!   run builds the value in place.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

/// Stack slot that `v` derives from via `StackAddr` and constant `iadd`/`isub`
/// offsets, matching `AliasInfo`'s `slot_of` walk.
fn direct_slot_of(f: &Function, mut v: Value, resolved: bool) -> Option<StackSlot> {
    let is_iconst = |x: Value| matches!(f.value_inst_data(x), Some(InstData::Iconst { .. }));
    for _ in 0..64 {
        if !resolved {
            v = f.resolve(v);
        }
        let d = f.value_inst_data(v)?;
        match *d {
            InstData::StackAddr { slot, .. } => return Some(slot),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                if is_iconst(y) {
                    v = x;
                } else if is_iconst(x) {
                    v = y;
                } else {
                    return None;
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if is_iconst(y) => {
                v = x;
            }
            _ => return None,
        }
    }
    None
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Each transformation starts from a copy with a known, nonzero length.
    // Collect candidate signals without building CFG or alias facts first.
    let resolved = crate::util::pipe_operands_resolved(f);
    let has_slots = !f.slots.is_empty();
    let entry = f.layout.first().copied();
    let mut copy_count = 0u32;
    let mut has_load = false;
    let mut may_forward = false;
    let mut copy_dsts: SmallVec<[(Inst, Loc); 16]> = SmallVec::new();
    let mut has_slot_to_slot = false;
    let mut has_sret_copy = false;
    let mut slot_to_slot_src_mask = 0u64;
    let mut slot_to_slot_src_high = false;
    let mut has_rename_cand = false;
    let mut has_sret_call = false;
    let sret_param = has_slots.then(|| func_sret_param(f)).flatten();
    let return_slot = return_slot_of(f);
    let mut has_return_cand = false;
    let mut slot_src_mask = 0u64;
    let mut slot_src_high = false;
    let mut narrow_src_mask = 0u64;
    let mut narrow_src_high = false;
    let mut entry_escaped = 0u64;
    for &b in &f.layout {
        let is_entry = has_slots && Some(b) == entry;
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                    has_load = true;
                }
                InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } => {
                    if let Some(len) = const_len(f, n) {
                        copy_count += 1;
                        let dl = loc(f, d, 0, len);
                        let sl = loc(f, s, 0, len);
                        if dl.base != Base::Unknown
                            && sl.base != Base::Unknown
                            && !(dl.base == sl.base && dl.overlaps(&sl, f.ptr_32))
                            && !may_forward
                        {
                            if copy_dsts.len() < 16 {
                                copy_dsts.push((i, dl));
                            } else {
                                may_forward = true;
                            }
                        }
                        if has_slots {
                            match sl.base {
                                Base::Slot(ss) => {
                                    has_return_cand |= return_slot.is_some_and(|ret| is_return_copy(f, ret, &dl, &sl));
                                    if ss.index() < 64 {
                                        slot_src_mask |= 1u64 << ss.index();
                                    } else {
                                        slot_src_high = true;
                                    }
                                    if len >= NARROW_MIN_SAVED as u64 {
                                        if ss.index() < 64 {
                                            narrow_src_mask |= 1u64 << ss.index();
                                        } else {
                                            narrow_src_high = true;
                                        }
                                    }
                                    if let Base::Slot(sd) = dl.base
                                        && ss != sd
                                    {
                                        has_slot_to_slot = true;
                                        if ss.index() < 64 {
                                            slot_to_slot_src_mask |= 1u64 << ss.index();
                                        } else {
                                            slot_to_slot_src_high = true;
                                        }
                                        if !has_rename_cand && sl.off == 0 && dl.off == 0 {
                                            let (ssz, sal) = (f.slots[ss.index()].size, f.slots[ss.index()].align);
                                            let (dsz, dal) = (f.slots[sd.index()].size, f.slots[sd.index()].align);
                                            if ssz >= MERGE_RENAME_MIN && len == u64::from(ssz) && ssz == dsz && sal == dal {
                                                has_rename_cand = true;
                                            }
                                        }
                                    }
                                    has_sret_copy |= matches!(dl.base, Base::Val(v) if sret_param == Some(v));
                                }
                                Base::Unknown => slot_src_high = true,
                                _ => {}
                            }
                        }
                    }
                }
                InstData::Call { callee, args } if has_slots => {
                    if !has_sret_call
                        && cx.decls.func(callee).sig.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn)
                    {
                        has_sret_call = true;
                    }
                    if is_entry {
                        for &a in f.list(args) {
                            if let Some(s) = direct_slot_of(f, a, resolved)
                                && s.index() < 64
                            {
                                entry_escaped |= 1u64 << s.index();
                            }
                        }
                    }
                }
                InstData::CallIndirect { callee, args, .. } if is_entry => {
                    if let Some(s) = direct_slot_of(f, callee, resolved)
                        && s.index() < 64
                    {
                        entry_escaped |= 1u64 << s.index();
                    }
                    for &a in f.list(args) {
                        if let Some(s) = direct_slot_of(f, a, resolved)
                            && s.index() < 64
                        {
                            entry_escaped |= 1u64 << s.index();
                        }
                    }
                }
                InstData::Return { args } if is_entry => {
                    for &a in f.list(args) {
                        if let Some(s) = direct_slot_of(f, a, resolved)
                            && s.index() < 64
                        {
                            entry_escaped |= 1u64 << s.index();
                        }
                    }
                }
                InstData::Store { value, .. } if is_entry => {
                    if let Some(s) = direct_slot_of(f, value, resolved)
                        && s.index() < 64
                    {
                        entry_escaped |= 1u64 << s.index();
                    }
                }
                _ => {}
            }
        }
    }
    if copy_count == 0 {
        return false;
    }
    let has_unescaped_slot_src = has_slots && (slot_src_high || (slot_src_mask & !entry_escaped) != 0);
    let has_narrow_cand = has_slots && (narrow_src_high || (narrow_src_mask & !entry_escaped) != 0);
    let has_merge_slot_cand = has_slots && (slot_to_slot_src_high || (slot_to_slot_src_mask & !entry_escaped) != 0);
    if !may_forward && !copy_dsts.is_empty() && (has_load || copy_count >= 2) {
        'fwd_scan: for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                        let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                        if l.base != Base::Unknown && copy_dsts.iter().any(|(_, dl)| dl.covers(&l)) {
                            may_forward = true;
                            break 'fwd_scan;
                        }
                    }
                    InstData::MemOp { kind: MemOpKind::Copy, args: [_, s, n] } if copy_count >= 2 => {
                        if let Some(len) = const_len(f, n) {
                            let sl = loc(f, s, 0, len);
                            if sl.base != Base::Unknown
                                && copy_dsts.iter().any(|(ci, dl)| *ci != i && dl.covers(&sl))
                            {
                                may_forward = true;
                                break 'fwd_scan;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !has_slots {
        if !may_forward {
            return false;
        }
        let ana = crate::util::analyses_rpo(f);
        let shared = AliasInfo::try_shared(f, true);
        let owned;
        let alias: &AliasInfo = match &shared {
            Some(s) => s,
            None => {
                owned = AliasInfo::shared_recycled(f, ana.rpo(), cx, true);
                &owned
            }
        };
        return forward(f, cx, alias, &ana);
    }
    // Call-slot (`sret`) elision and slot merging first: forwarding would turn
    // reads of the final destination into reads of the temporary and keep it alive.
    let mut changed = has_slot_to_slot && has_sret_call && elide_call_slots(f, cx);
    if changed {
        crate::alias::forget_shared();
    }
    if (has_merge_slot_cand || changed) && merge_slots(f) {
        changed = true;
    }
    if (has_rename_cand || changed) && merge_renamed_slots(f, cx) {
        changed = true;
        crate::alias::forget_shared();
    }
    if has_return_cand && merge_into_return_slot(f, cx, !changed) {
        changed = true;
        crate::alias::forget_shared();
    }
    if has_slot_to_slot && push_join_copies(f) {
        changed = true;
        crate::alias::forget_shared();
        if has_sret_call && elide_call_slots(f, cx) {
            crate::alias::forget_shared();
        }
    }
    if has_sret_copy && merge_sret_slots(f) {
        changed = true;
        crate::alias::forget_shared();
    }
    if !changed && !has_unescaped_slot_src && !may_forward {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let shared = AliasInfo::try_shared(f, !changed);
    let mut owned = None;
    let alias_ref: &AliasInfo = match &shared {
        Some(s) => s,
        None => owned.insert(AliasInfo::shared_recycled(f, ana.rpo(), cx, !changed)),
    };
    let built = (changed || has_unescaped_slot_src) && build_in_place(f, cx, alias_ref, &ana);
    if built {
        drop(shared);
        changed = true;
        owned = Some(AliasInfo::shared_recycled(f, ana.rpo(), cx, false));
        let alias = owned.as_ref().unwrap();
        if forward(f, cx, alias, &ana) {
            let (escaped, slots) = AliasInfo::slots(f);
            narrow_copies(f, &escaped, &slots);
            return true;
        }
        return narrow_copies(f, &alias.escaped, &alias.slot_of) || changed;
    }
    // Only reuse the slot facts while the instructions that produced them
    // are unchanged. Forwarding can introduce a new address or remove a copy.
    if (changed || may_forward) && forward(f, cx, alias_ref, &ana) {
        drop(shared);
        let (escaped, slots) = AliasInfo::slots(f);
        narrow_copies(f, &escaped, &slots);
        return true;
    }
    ((changed || has_narrow_cand) && narrow_copies(f, &alias_ref.escaped, &alias_ref.slot_of)) || changed
}

/// Push a stack-to-stack `memcpy(D, S, len)` at the head of a join block `J`
/// into all predecessors of `J` (when every predecessor jumps unconditionally
/// to `J`) if at least one predecessor ends with the reverse copy
/// `memcpy(S, D, len)` (eliminating both copies via `forward` + `dse`), or
/// nearly all predecessors end with a forwardable copy into `S`.
fn block_head_slot_copy(f: &Function, j: Block) -> Option<(usize, Inst)> {
    for (idx, &i) in f.block_insts(j).iter().enumerate() {
        match *f.inst(i) {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::Unary { .. }
            | InstData::Icmp { .. }
            | InstData::Fcmp { .. }
            | InstData::Select { .. } => {}
            InstData::Binary { op, .. } if !matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem) => {}
            InstData::MemOp { kind: MemOpKind::Copy, args: [dv, sv, nv] } => {
                let len = const_len(f, nv)?;
                if len < 16 {
                    return None;
                }
                let (Base::Slot(sd), _) = decompose(f, dv, 0) else { return None };
                let (Base::Slot(ss), _) = decompose(f, sv, 0) else { return None };
                return (sd != ss).then_some((idx, i));
            }
            _ => break,
        }
    }
    None
}

fn push_join_copies(f: &mut Function) -> bool {
    // Needs at least two predecessors jumping into a join block.
    if f.layout.len() < 3 {
        return false;
    }
    // Quick check without building CFG: is there any non-entry block whose
    // leading memory op is a >= 16-byte slot-to-slot copy?
    if !f.layout.iter().skip(1).any(|&j| block_head_slot_copy(f, j).is_some()) {
        return false;
    }
    let mut changed = false;
    for _ in 0..4 {
        let cfg = forge_ir::analysis::Cfg::compute(f);
        let mut step = false;
        let layout: Vec<Block> = f.layout.clone();
        for j in layout {
            let preds = cfg.preds(j);
            if preds.len() < 2 || preds.len() > 8 {
                continue;
            }
            if preds.iter().any(|&p| {
                p == j
                    || !matches!(
                        f.terminator(p).map(|t| f.inst(t)),
                        Some(InstData::Jump { dest }) if dest.block == j
                    )
            }) {
                continue;
            }
            let Some((cidx, ci)) = block_head_slot_copy(f, j) else { continue };
            let InstData::MemOp { kind: MemOpKind::Copy, args: [dv, sv, nv] } = *f.inst(ci) else { continue };
            let Some(len) = const_len(f, nv) else { continue };
            let (Base::Slot(sd), doff) = decompose(f, dv, 0) else { continue };
            let (Base::Slot(ss), soff) = decompose(f, sv, 0) else { continue };
            let (Ok(doff32), Ok(soff32)) = (i32::try_from(doff), i32::try_from(soff)) else { continue };
            let dl = Loc { base: Base::Slot(sd), off: doff, size: len };
            let sl = Loc { base: Base::Slot(ss), off: soff, size: len };

            // Check that no predecessor ends `sd` or `ss` before jumping to `j`,
            // and count how many predecessors have a reverse copy or forwardable copy.
            let mut has_reverse = false;
            let mut fwd_count = 0usize;
            let mut ok = true;
            for &p in preds {
                let pinsts = f.block_insts(p);
                let mut found_pred_copy = false;
                for &pi in pinsts.iter().rev().skip(1) {
                    match *f.inst(pi) {
                        InstData::Lifetime { kind: LifetimeKind::End, slot } if slot == sd || slot == ss => {
                            ok = false;
                            break;
                        }
                        InstData::Lifetime { .. }
                        | InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Vconst { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::TlsAddr { .. }
                        | InstData::Unary { .. }
                        | InstData::Binary { .. }
                        | InstData::Icmp { .. }
                        | InstData::Fcmp { .. }
                        | InstData::Select { .. } => continue,
                        InstData::MemOp { kind: MemOpKind::Copy, args: [pd, ps, pn] } => {
                            if let Some(plen) = const_len(f, pn)
                                && plen >= len
                            {
                                let pdl = loc(f, pd, 0, plen);
                                let psl = loc(f, ps, 0, plen);
                                if pdl.covers(&sl) {
                                    let k = sl.off - pdl.off;
                                    let mapped = Loc { base: psl.base, off: psl.off + k, size: len };
                                    if mapped == dl {
                                        has_reverse = true;
                                        fwd_count += 1;
                                        found_pred_copy = true;
                                    } else if psl.base != Base::Unknown && psl.base != Base::Slot(ss) {
                                        fwd_count += 1;
                                        found_pred_copy = true;
                                    }
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                if !ok {
                    break;
                }
                let _ = found_pred_copy;
            }
            if !ok || (!has_reverse && fwd_count + 1 < preds.len()) {
                continue;
            }

            // Push `memcpy(sd+doff, ss+soff, len)` right before `Jump` in every predecessor of `j`.
            let pty = f.ptr_ty();
            let pred_list: SmallVec<[Block; 8]> = preds.iter().copied().collect();
            for p in pred_list {
                let (di, daddr) = make1(f, InstData::StackAddr { slot: sd, offset: doff32 }, pty);
                let (si, saddr) = make1(f, InstData::StackAddr { slot: ss, offset: soff32 }, pty);
                let (ni, nval) = make_const(f, pty, len as u128).unwrap();
                let copy_inst = f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [daddr, saddr, nval] }, &[]);
                let pinsts = &mut f.blocks[p.index()].insts;
                let term = pinsts.pop().unwrap();
                pinsts.extend([di, si, ni, copy_inst, term]);
            }
            f.blocks[j.index()].insts.remove(cidx);
            changed = true;
            step = true;
            break;
        }
        if !step {
            break;
        }
    }
    changed
}

#[derive(Copy, Clone)]
struct Fact {
    /// Bytes `dst` hold the same contents as `src_loc`...
    dst: Loc,
    src_loc: Loc,
    /// ...which starts at this address value.
    src: Value,
    /// The source's slot, when a lifetime marker of it came since the
    /// copy: reading the source past it needs the slot unscoped.
    unscope: Option<StackSlot>,
}

const MAX_FACTS: usize = 16;

/// All of slot `s`.
fn whole_slot(f: &Function, s: StackSlot) -> Loc {
    Loc { base: Base::Slot(s), off: 0, size: u64::from(f.slots[s.index()].size) }
}

fn const_len(f: &Function, v: Value) -> Option<u64> {
    iconst_of(f, v).map(|(_, k)| k as u64).filter(|&n| n > 0 && n < (1 << 30))
}

fn forward(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, ana: &Analyses) -> bool {
    let cfg = &ana.cfg;
    let rpo = ana.rpo();
    let mut end_facts: Vec<SmallVec<[Fact; 4]>> = vec![SmallVec::new(); f.blocks.len()];
    let mut changed = false;
    let mut unscope: SmallVec<[StackSlot; 4]> = SmallVec::new();
    let mut used = |fa: &Fact| {
        if let Some(s) = fa.unscope
            && !unscope.contains(&s)
        {
            unscope.push(s);
        }
    };
    for &b in rpo {
        let preds = cfg.preds(b);
        let mut facts: SmallVec<[Fact; 4]> = match preds {
            [p] if *p != b && !end_facts[p.index()].is_empty() => end_facts[p.index()].clone(),
            _ => SmallVec::new(),
        };
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[idx];
            let d = f.inst(i);
            if facts.is_empty() && !matches!(*d, InstData::MemOp { kind: MemOpKind::Copy, .. }) {
                idx += 1;
                continue;
            }
            match *d {
                InstData::Load { ty, flags, addr, offset } if !facts.is_empty() && !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    if let Some(fa) = facts.iter().find(|fa| fa.dst.covers(&l)) {
                        let k = l.off - fa.dst.off;
                        if let Ok(k) = i32::try_from(k) {
                            let mut flags = flags.without(MemFlags::STACK).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
                            if !matches!(fa.src_loc.base, Base::Slot(_)) {
                                // Dereferenceable here, but not necessarily
                                // wherever a speculating pass may move it.
                                flags = flags.without(MemFlags::NOTRAP);
                            }
                            f.insts[i.index()] = InstData::Load { ty, flags, addr: fa.src, offset: k };
                            used(fa);
                            changed = true;
                        }
                    }
                }
                InstData::Store { addr, offset, value, .. } if !facts.is_empty() => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    facts.retain(|fa| !alias.may_alias(&l, &fa.dst) && !alias.may_alias(&l, &fa.src_loc));
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    let len = const_len(f, n);
                    let dl = loc(f, d, 0, len.unwrap_or(u64::MAX));
                    if !facts.is_empty()
                        && kind == MemOpKind::Copy
                        && let Some(len) = len
                    {
                        let sl = loc(f, s, 0, len);
                        if let Some(fa) = facts.iter().find(|fa| fa.dst.covers(&sl)).copied() {
                            let k = sl.off - fa.dst.off;
                            let nsl = Loc { base: fa.src_loc.base, off: fa.src_loc.off + k, size: len };
                            if !alias.may_alias(&dl, &nsl) || dl == nsl {
                                used(&fa);
                                let ns = if k == 0 {
                                    fa.src
                                } else {
                                    let ptr_ty = f.ptr_ty();
                                    let (ci, c) = make_const(f, ptr_ty, k as u64 as u128).unwrap();
                                    let (ai, a) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [fa.src, c] }, ptr_ty);
                                    f.blocks[b.index()].insts.insert(idx, ai);
                                    f.blocks[b.index()].insts.insert(idx, ci);
                                    idx += 2;
                                    a
                                };
                                if dl == nsl {
                                    // Copying a range onto itself.
                                    f.blocks[b.index()].insts.remove(idx);
                                    changed = true;
                                    continue;
                                }
                                f.insts[i.index()] = InstData::MemOp { kind, args: [d, ns, n] };
                                changed = true;
                            }
                        }
                    }
                    // The destination changes.
                    if !facts.is_empty() {
                        facts.retain(|fa| !alias.may_alias(&dl, &fa.dst) && !alias.may_alias(&dl, &fa.src_loc));
                    }
                    if kind == MemOpKind::Copy
                        && let Some(len) = len
                        && let InstData::MemOp { args: [_, s, _], .. } = *f.inst(i)
                    {
                        let sl = loc(f, s, 0, len);
                        if !alias.may_alias(&dl, &sl) && dl.base != Base::Unknown && sl.base != Base::Unknown {
                            if facts.len() == MAX_FACTS {
                                facts.remove(0);
                            }
                            facts.push(Fact { dst: dl, src_loc: sl, src: s, unscope: None });
                        }
                    }
                }
                ref d if d.is_call() => {
                    if cx.attrs.is_some() {
                        facts.retain(|fa| !alias.call_may_write(f, cx, i, &fa.dst) && !alias.call_may_write(f, cx, i, &fa.src_loc));
                    } else {
                        facts.retain(|fa| !alias.call_may_touch(&fa.dst) && !alias.call_may_touch(&fa.src_loc));
                    }
                }
                // A marker ends what its slot held. A copy into it is gone;
                // a copy out of it still holds what the slot did, which the
                // slot keeps when it has no markers (`x = move t;
                // StorageDead(t)`, then reads of `x` read `t`).
                InstData::Lifetime { slot, .. } => {
                    let wl = whole_slot(f, slot);
                    facts.retain(|fa| {
                        if alias.may_alias(&fa.dst, &wl) {
                            return false;
                        }
                        if fa.src_loc.base == Base::Slot(slot) {
                            fa.unscope = Some(slot);
                            return true;
                        }
                        !alias.may_alias(&fa.src_loc, &wl)
                    });
                }
                // A synchronizing atomic (an acquire load, a fence) may make
                // the writes of another thread visible: what the copy holds need
                // not be what its source reads after it.
                ref d if d.writes_memory() || d.is_sync_barrier() => facts.clear(),
                _ => {}
            }
            idx += 1;
        }
        if !facts.is_empty() {
            end_facts[b.index()] = facts;
        }
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    changed
}

/// Blocks looked at between a copy into a temporary and the copy out of it.
const COPY_IN_REGION: usize = 24;

/// Is `src` left as it is from the copy into slot `slot` at `from` (block,
/// position) to the copy out of it at `to`? `from`'s block dominates
/// `to`'s. The writes of the slot itself are not looked at: they move.
#[allow(clippy::too_many_arguments)]
fn source_kept(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    slot_of: &dyn Fn(&Function, Value) -> Option<StackSlot>,
    slot: StackSlot,
    src: &Loc,
    from: (Block, usize),
    to: (Block, usize),
    crosses_own_marker: &std::cell::Cell<bool>,
) -> bool {
    let clobbers = |i: Inst| -> bool {
        match *f.inst(i) {
            InstData::Store { addr, offset, value, .. } => {
                slot_of(f, addr) != Some(slot) && alias.may_alias(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), src)
            }
            InstData::MemOp { args: [d, _, n], .. } => {
                slot_of(f, d) != Some(slot) && alias.may_alias(&loc(f, d, 0, const_len(f, n).unwrap_or(u64::MAX)), src)
            }
            ref d if d.is_call() => {
                if cx.attrs.is_some() {
                    alias.call_may_write(f, cx, i, src)
                } else {
                    alias.call_may_touch(src)
                }
            }
            // Past a marker of the source's own slot (the temporary that
            // dies right after it is moved), the source still holds its
            // bytes once the caller unscopes it.
            InstData::Lifetime { slot: x, .. } if src.base == Base::Slot(x) => {
                crosses_own_marker.set(true);
                false
            }
            InstData::Lifetime { slot: x, .. } => x != slot && alias.may_alias(&whole_slot(f, x), src),
            ref d => d.writes_memory() || d.is_sync_barrier(),
        }
    };
    let ((ob, k), (b, mpos)) = (from, to);
    if ob == b {
        return !f.block_insts(b)[k + 1..mpos].iter().any(|&i| clobbers(i));
    }
    // The blocks on the paths from `ob` to `b`: backwards from `b`, every
    // path meets `ob`. Coming back to `b` first means the copy out runs
    // again without the copy in.
    let mut region: SmallVec<[Block; 16]> = SmallVec::new();
    let mut work: SmallVec<[Block; 16]> = cfg.preds(b).iter().copied().collect();
    while let Some(x) = work.pop() {
        if x == ob || region.contains(&x) {
            continue;
        }
        if x == b || region.len() >= COPY_IN_REGION {
            return false;
        }
        region.push(x);
        work.extend(cfg.preds(x).iter().copied());
    }
    // A call that unwinds into the region wrote what it wrote before it
    // left: `call_may_write` only speaks of the calls that return.
    let unwinds_in = |x: Block| match f.terminator(x).map(|t| f.inst(t)) {
        Some(&InstData::Invoke { unwind, .. }) => unwind.block == b || region.contains(&unwind.block),
        _ => false,
    };
    if unwinds_in(ob) || region.iter().any(|&x| unwinds_in(x)) {
        return false;
    }
    !f.block_insts(ob)[k + 1..].iter().any(|&i| clobbers(i))
        && !region.iter().any(|&x| f.block_insts(x).iter().any(|&i| clobbers(i)))
        && !f.block_insts(b)[..mpos].iter().any(|&i| clobbers(i))
}

/// See the module docs ("build in place").
fn build_in_place(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, ana: &Analyses) -> bool {
    let (escaped, slots) = (&alias.escaped, &alias.slot_of);
    let ns = f.slots.len();
    if escaped.count() == ns {
        return false;
    }
    // Per slot: the single copy out of it, and whether it is otherwise read;
    // the single bulk write into it.
    let mut bulk_in: Vec<Option<(Block, Inst)>> = vec![None; ns];
    let mut copy_out: Vec<Option<(Block, Inst)>> = vec![None; ns];
    let mut bad = BitSet::new(ns);
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { addr, .. } => {
                    if let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::Store { flags, addr, .. } => {
                    // The access itself is observable: changing its address
                    // or moving it past another volatile access is invalid.
                    if flags.contains(MemFlags::VOLATILE) && let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    if let Some(sd) = slot_of(f, d) {
                        // One fill or copy from elsewhere may write the slot.
                        if !matches!(kind, MemOpKind::Copy | MemOpKind::Set)
                            || const_len(f, n).is_none()
                            || bulk_in[sd.index()].is_some()
                            || (kind == MemOpKind::Copy && slot_of(f, s) == Some(sd))
                        {
                            bad.insert(sd.index());
                        } else {
                            bulk_in[sd.index()] = Some((b, i));
                        }
                    }
                    if kind != MemOpKind::Set && let Some(ss) = slot_of(f, s) {
                        if kind != MemOpKind::Copy || const_len(f, n).is_none() || copy_out[ss.index()].is_some() {
                            bad.insert(ss.index());
                        } else {
                            copy_out[ss.index()] = Some((b, i));
                        }
                    }
                }
                InstData::StackAddr { .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
                // An atomic access reads or writes the slot where it is.
                _ => f.for_each_arg(i, |v| {
                    if let Some(s) = slot_of(f, v) {
                        bad.insert(s.index());
                    }
                }),
            }
        }
    }
    if !(0..ns).any(|s| !bad.contains(s) && copy_out[s].is_some()) {
        return false;
    }
    let ana_dom = crate::util::analyses_dom(f);
    let dt = ana_dom.dt();
    let mut changed = false;
    let mut fresh: Option<AliasInfo> = None;
    let mut fresh_stale = false;
    // Sources read past their own lifetime markers by a committed rewrite.
    let mut unscope: SmallVec<[StackSlot; 4]> = SmallVec::new();
    for s in 0..ns {
        if bad.contains(s) {
            continue;
        }
        let Some((b, mc)) = copy_out[s] else { continue };
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { continue };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        // (An earlier slot's rewrite may have moved this copy.)
        let Some(mpos) = f.block_insts(b).iter().position(|&x| x == mc) else { continue };
        if !dt.is_reachable(b) {
            continue;
        }
        // Every store into the slot must be in a block that dominates `b`
        // (before the copy in `b` itself): all of them have run before
        // every execution of the copy, and of two that write the same
        // bytes, the one in the dominated block ran last (after it, the
        // other cannot run again without passing it on the way to `b`). A
        // stored value is the one its definition last made, for the same
        // reason. They then move to the copy, in that order, and write
        // `d` directly: the same bytes at the same moment as the copy. (A
        // copy in a loop whose slot was filled before it repeats the
        // stores on every turn, with the same values.)
        // A store to bytes of the slot that the copy leaves behind is read
        // by nothing (the count of the elements written so far, next to
        // the array that is moved out of its builder): it goes.
        let mut stores: Vec<(u32, usize, Inst, Block)> = Vec::new();
        let mut unread: SmallVec<[(Inst, Block); 2]> = SmallVec::new();
        let mut ok = true;
        for &ob in &f.layout {
            for (k, &i) in f.block_insts(ob).iter().enumerate() {
                if let InstData::Store { addr, offset, value, .. } = *f.inst(i)
                    && slot_of(f, addr).is_some_and(|x| x.index() == s)
                {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    let before = if ob == b { k < mpos } else { dt.is_reachable(ob) && dt.dominates(ob, b) };
                    if before && sl.covers(&l) {
                        stores.push((dt.rpo_index[ob.index()], k, i, ob));
                    } else if matches!(sl.base, Base::Slot(_)) && l.base == sl.base && !l.overlaps(&sl, f.ptr_32) {
                        unread.push((i, ob));
                    } else {
                        ok = false;
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        // The bulk write and its offset in the destination.
        let mut bulk_write: Option<(Inst, i64)> = None;
        let mut crossed: Option<StackSlot> = None;
        if let Some((ob, mi)) = bulk_in[s] {
            let Some(k) = f.block_insts(ob).iter().position(|&x| x == mi) else { continue };
            let InstData::MemOp { kind, args: [md, ms, mn] } = *f.inst(mi) else { continue };
            let Some(mlen) = const_len(f, mn) else { continue };
            let ml = loc(f, md, 0, mlen);
            let before = if ob == b { k < mpos } else { dt.is_reachable(ob) && dt.dominates(ob, b) };
            if !before || !sl.covers(&ml) {
                continue;
            }
            if kind == MemOpKind::Copy {
                // None of the writes moved to the destination may clobber
                // the copy's source. Recompute alias facts after rewrites
                // that may have introduced addresses.
                let src_loc = loc(f, ms, 0, mlen);
                let alias = if fresh_stale {
                    fresh.get_or_insert_with(|| AliasInfo::compute_with_order_cx(f, ana.rpo(), Some(cx)))
                } else {
                    alias
                };
                let crosses = std::cell::Cell::new(false);
                if alias.may_alias(&dl, &src_loc)
                    || !source_kept(f, cx, alias, &ana.cfg, &slot_of, StackSlot(s as u32), &src_loc, (ob, k), (b, mpos), &crosses)
                {
                    continue;
                }
                if crosses.get()
                    && let Base::Slot(x) = src_loc.base
                {
                    crossed = Some(x);
                }
            }
            stores.push((dt.rpo_index[ob.index()], k, mi, ob));
            bulk_write = Some((mi, ml.off - sl.off));
        }
        if stores.is_empty() {
            // Nothing writes the slot: the copy moves uninitialized bytes
            // (`[MaybeUninit::uninit(); N]` moved into the struct that holds
            // it: the 4 KB of stack scratch of every stable sort).
            f.blocks[b.index()].insts.retain(|&x| x != mc);
            for &(i, ob) in &unread {
                f.blocks[ob.index()].insts.retain(|&x| x != i);
            }
            changed = true;
            fresh = None;
            fresh_stale = true;
            continue;
        }
        stores.sort_unstable_by_key(|&(ci, k, ..)| (ci, k));
        let mut new: Vec<(Inst, InstData)> = Vec::new();
        for &(_, _, i, _) in &stores {
            let InstData::Store { flags, value, addr, offset } = *f.inst(i) else {
                // The bulk write into the slot: placed below.
                new.push((i, *f.inst(i)));
                continue;
            };
            let l = loc(f, addr, offset as i64, 0);
            let Ok(rel) = i32::try_from(l.off - sl.off) else { break };
            let flags = flags.without(MemFlags::STACK).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
            new.push((i, InstData::Store { flags, value, addr: d, offset: rel }));
        }
        if new.len() != stores.len() {
            continue;
        }
        for (i, ob) in stores.iter().map(|&(_, _, i, ob)| (i, ob)).chain(unread.iter().copied()) {
            f.blocks[ob.index()].insts.retain(|&x| x != i);
        }
        let mut order: Vec<Inst> = Vec::with_capacity(new.len() + 2);
        for (i, data) in new {
            match (data, bulk_write) {
                (InstData::MemOp { kind, args: [_, ms, mn] }, Some((mi, rel))) if mi == i => {
                    let to = if rel == 0 {
                        d
                    } else {
                        let ptr_ty = f.ptr_ty();
                        let (ci, c) = make_const(f, ptr_ty, rel as u64 as u128).unwrap();
                        let (ai, a) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [d, c] }, ptr_ty);
                        order.extend([ci, ai]);
                        a
                    };
                    f.insts[i.index()] = InstData::MemOp { kind, args: [to, ms, mn] };
                }
                _ => f.insts[i.index()] = data,
            }
            order.push(i);
        }
        let pos = f.block_insts(b).iter().position(|&x| x == mc).unwrap();
        f.blocks[b.index()].insts.splice(pos..pos + 1, order);
        unscope.extend(crossed);
        changed = true;
        fresh = None;
        fresh_stale = true;
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    changed
}

/// Bytes a copy out of a slot must leave behind before it is split into
/// its written ranges, and the ranges it may be split into.
const NARROW_MIN_SAVED: i64 = 32;
const NARROW_PARTS: usize = 3;
/// Written ranges no further apart than this are copied as one.
const NARROW_GAP: i64 = 8;
/// The longest range that is expanded into loads and stores, and the bytes
/// each further range beyond that must save.
const NARROW_INLINE: i64 = 64;
const NARROW_CALL: i64 = 256;

/// See the module docs ("narrow copies").
fn narrow_copies(f: &mut Function, escaped: &BitSet, slots: &[StackSlot]) -> bool {
    if escaped.count() == f.slots.len() {
        return false;
    }
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    // Per slot, the byte ranges written anywhere in the function; `None`
    // when a write has no constant place or size. (The address of a slot
    // that does not escape is only used by this function's accesses.)
    let mut written: Vec<Option<Vec<(i128, i128)>>> = vec![Some(Vec::new()); f.slots.len()];
    let mut copies: Vec<(Block, Inst)> = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let (addr, offset, size) = match *f.inst(i) {
                InstData::Load { .. } | InstData::StackAddr { .. } => continue,
                // An address computed from a slot's.
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => continue,
                InstData::Store { addr, offset, value, .. } => (addr, offset as i64, Some(f.value_type(value).bytes() as u64)),
                InstData::MemOp { kind, args: [d, src, n] } => {
                    let len = const_len(f, n);
                    if kind == MemOpKind::Copy && len.is_some() && slot_of(f, src).is_some() {
                        copies.push((b, i));
                    }
                    (d, 0, len)
                }
                // Atomic accesses and whatever else takes the address.
                _ => {
                    f.for_each_arg(i, |v| {
                        if let Some(s) = slot_of(f, v) {
                            written[s.index()] = None;
                        }
                    });
                    continue;
                }
            };
            let Some(s) = slot_of(f, addr) else { continue };
            match (decompose(f, addr, offset), size) {
                ((Base::Slot(x), off), Some(n)) if x == s => {
                    if let Some(w) = &mut written[s.index()] {
                        w.push((i128::from(off), i128::from(off) + i128::from(n)));
                    }
                }
                _ => written[s.index()] = None,
            }
        }
    }
    let mut changed = false;
    for (b, mc) in copies {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { continue };
        let len = const_len(f, n).unwrap() as i64;
        let Some(s) = slot_of(f, src) else { continue };
        let (Base::Slot(x), k) = decompose(f, src, 0) else { continue };
        let Some(w) = &written[s.index()] else { continue };
        if x != s {
            continue;
        }
        // The written bytes of the copied range, from its start. i128: a
        // derived address may sit near either end of i64, outside the slot.
        let (start, end) = (i128::from(k), i128::from(k) + i128::from(len));
        let mut parts: Vec<(i64, i64)> = w
            .iter()
            .filter_map(|&(a, e)| {
                let a = a.clamp(start, end) - start;
                let e = e.clamp(start, end) - start;
                (a < e).then_some((a as i64, e as i64))
            })
            .collect();
        parts.sort_unstable();
        let mut merged: SmallVec<[(i64, i64); 4]> = SmallVec::new();
        for (a, e) in parts {
            match merged.last_mut() {
                Some(l) if a <= l.1 + NARROW_GAP => l.1 = l.1.max(e),
                _ => merged.push((a, e)),
            }
        }
        let kept: i64 = merged.iter().map(|&(a, e)| e - a).sum();
        if merged.len() > NARROW_PARTS || len - kept < NARROW_MIN_SAVED {
            continue;
        }
        // A range of up to `NARROW_INLINE` bytes becomes loads and stores;
        // a longer one stays a call, and a second call costs what copying
        // a few hundred bytes does.
        let calls = merged.iter().filter(|&&(a, e)| e - a > NARROW_INLINE).count() as i64;
        if calls > 1 && len - kept < NARROW_CALL * (calls - 1) {
            continue;
        }
        let ptr_ty = f.ptr_ty();
        let mut new: Vec<Inst> = Vec::new();
        for &(a, e) in &merged {
            let (dp, sp) = if a == 0 {
                (d, src)
            } else {
                let (ci, c) = make_const(f, ptr_ty, a as u128).unwrap();
                let (di, dv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [d, c] }, ptr_ty);
                let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [src, c] }, ptr_ty);
                new.extend([ci, di, si]);
                (dv, sv)
            };
            let (li, lv) = make_const(f, ptr_ty, (e - a) as u128).unwrap();
            new.push(li);
            new.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [dp, sp, lv] }, &[]));
        }
        let pos = f.block_insts(b).iter().position(|&x| x == mc).unwrap();
        f.blocks[b.index()].insts.splice(pos..pos + 1, new);
        changed = true;
    }
    changed
}

/// Scans of [`merge_slots`] per run: a chain of `k` temporaries needs
/// about `k / 2` of them.
const MERGE_SCANS: usize = 6;
/// Blocks looked at on the paths that leave a merge's region early.
const MERGE_SIDE_BLOCKS: usize = 48;

/// See the module docs ("slot merging").
fn merge_slots(f: &mut Function) -> bool {
    let mut changed = false;
    for _ in 0..MERGE_SCANS {
        if !merge_scan(f, !changed) {
            break;
        }
        changed = true;
    }
    changed
}

/// May `i`, an instruction that is not one of the merged slot's accesses,
/// read or write the range `dl` of slot `ds`? `d_escaped`: something else
/// than this function's own accesses may hold the slot's address by then.
fn touches_slot(f: &Function, i: Inst, ds: StackSlot, dl: &Loc, d_escaped: bool) -> bool {
    let hit = |l: Loc| match l.base {
        Base::Slot(x) => x == ds && l.overlaps(dl, f.ptr_32),
        Base::Sym(_) | Base::Tls(_) => false,
        Base::Val(_) | Base::Unknown => d_escaped,
    };
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => hit(loc(f, addr, offset as i64, ty.bytes() as u64)),
        InstData::Store { addr, offset, value, .. } => hit(loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)),
        InstData::MemOp { kind, args: [d, s, n] } => {
            let len = const_len(f, n).unwrap_or(u64::MAX);
            hit(loc(f, d, 0, len)) || (kind != MemOpKind::Set && hit(loc(f, s, 0, len)))
        }
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Return { .. } | InstData::Trap { .. } | InstData::Invoke { .. } => false,
        // Accesses nothing; [`merge_scan`] looks at the destination's own.
        InstData::Lifetime { .. } => false,
        ref d if d.is_pure() => false,
        _ => {
            // A call that is given the slot, an atomic access to it.
            let mut used = false;
            f.for_each_arg(i, |v| used |= matches!(crate::alias::decompose(f, v, 0).0, Base::Slot(x) if x == ds));
            used || d_escaped
        }
    }
}

/// Per block, the smallest reverse-postorder number among the blocks it
/// can reach (itself included): a block cannot reach one with a smaller
/// number than that. `None` when the fixpoint takes too long.
fn lowest_reachable(cfg: &forge_ir::analysis::Cfg, rpo: &[Block], nblocks: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut num = vec![u32::MAX; nblocks];
    for (k, &b) in rpo.iter().enumerate() {
        num[b.index()] = k as u32;
    }
    let mut low = num.clone();
    for _ in 0..16 {
        let mut changed = false;
        for &b in rpo.iter().rev() {
            let mut m = low[b.index()];
            for &s in cfg.succs(b) {
                m = m.min(low[s.index()]);
            }
            if m != low[b.index()] {
                low[b.index()] = m;
                changed = true;
            }
        }
        if !changed {
            return Some((num, low));
        }
    }
    None
}

fn merge_scan(f: &mut Function, untouched: bool) -> bool {
    // The candidates: constant-size copies from a slot into another slot.
    let mut cands: Vec<(Block, u32, Inst)> = Vec::new();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            if let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(i)
                && const_len(f, n).is_some()
                && let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0)
                && let (Base::Slot(sd), _) = crate::alias::decompose(f, d, 0)
                && ss != sd
            {
                cands.push((b, k as u32, i));
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let (escaped, slot_of) = AliasInfo::shared_slots(f, untouched);
    let ns = f.slots.len();
    let mut is_src = BitSet::new(ns);
    let mut is_dst = BitSet::new(ns);
    let mut any = false;
    for &(_, _, i) in &cands {
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(i) else { unreachable!() };
        if let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0)
            && !escaped.contains(ss.index())
        {
            is_src.insert(ss.index());
            any = true;
            if let (Base::Slot(sd), _) = crate::alias::decompose(f, d, 0)
                && escaped.contains(sd.index())
            {
                is_dst.insert(sd.index());
            }
        }
    }
    if !any {
        return false;
    }
    let slot = |f: &Function, v: Value| slot_of.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
    // Every access of the candidate sources (their addresses do not escape:
    // loads, stores, memops and atomics are all there is), and where the
    // address of an escaping destination is used for something else than
    // an access of this function.
    let mut accesses: Vec<Vec<(Block, u32, Inst)>> = vec![Vec::new(); ns];
    let mut esc_sites: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match d {
                InstData::StackAddr { .. } | InstData::Iconst { .. } => continue,
                // An address computation.
                InstData::Binary { .. } if slot(f, f.first_result(i)).is_valid() => continue,
                _ => {}
            }
            let mut seen = StackSlot::INVALID;
            f.for_each_arg(i, |v| {
                let s = slot(f, v);
                if !s.is_valid() {
                    return;
                }
                if is_src.contains(s.index()) && s != seen {
                    accesses[s.index()].push((b, k as u32, i));
                    seen = s;
                }
                if is_dst.contains(s.index()) {
                    let address_only = match *d {
                        InstData::Load { .. } => true,
                        InstData::Store { value, .. } => slot(f, value) != s,
                        InstData::MemOp { args, .. } => slot(f, args[2]) != s,
                        _ => false,
                    };
                    if !address_only && esc_sites[s.index()].last() != Some(&(b, k as u32)) {
                        esc_sites[s.index()].push((b, k as u32));
                    }
                }
            });
        }
    }
    let cfg = &ana.cfg;
    let mut reach: Option<Option<(Vec<u32>, Vec<u32>)>> = None;
    let mut dirty = BitSet::new(ns);
    let mut removed: Vec<Inst> = Vec::new();
    // New address instructions, each to be placed before its user.
    let mut placed: rustc_hash::FxHashMap<Inst, SmallVec<[Inst; 2]>> = rustc_hash::FxHashMap::default();
    let mut touched_blocks: Vec<Block> = Vec::new();
    let mut seen_blocks = BitSet::new(f.blocks.len());
    let mut unscope: SmallVec<[StackSlot; 2]> = SmallVec::new();
    'cand: for &(b, mpos, mc) in &cands {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { unreachable!() };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        let (Base::Slot(ss), Base::Slot(ds)) = (sl.base, dl.base) else { continue };
        if !is_src.contains(ss.index()) || dirty.contains(ss.index()) || dirty.contains(ds.index()) {
            continue;
        }
        // The straight-line chain of single predecessors ending at `b`
        // (see `build_in_place`).
        let mut chain: SmallVec<[Block; 8]> = SmallVec::new();
        chain.push(b);
        let mut cur = b;
        while let [p] = cfg.preds(cur) {
            if *p == b || chain.contains(p) || chain.len() > 64 {
                break;
            }
            chain.push(*p);
            cur = *p;
        }
        chain.reverse();
        let last = chain.len() - 1;
        // The other accesses of the source, in execution order: all on the
        // chain, before the copy, inside the copied range.
        let mut accs: SmallVec<[(usize, u32, Inst); 16]> = SmallVec::new();
        for &(ab, ak, ai) in &accesses[ss.index()] {
            if ai == mc {
                continue;
            }
            match chain.iter().position(|&c| c == ab) {
                Some(ci) if ab != b || ak < mpos => accs.push((ci, ak, ai)),
                _ => continue 'cand,
            }
        }
        if accs.is_empty() {
            // Never written: the copy moves uninitialized bytes.
            removed.push(mc);
            dirty.insert(ss.index());
            dirty.insert(ds.index());
            if !touched_blocks.contains(&b) {
                touched_blocks.push(b);
            }
            continue;
        }
        accs.sort_unstable_by_key(|&(ci, k, _)| (ci, k));
        let (first_ci, first_k, _) = accs[0];
        let head = chain[first_ci];
        // The destination's address escapes somewhere. Where that cannot
        // run before the first access (it is not in the region and cannot
        // reach it: typically the code after the copy, and the cleanup
        // that drops the destination), nothing else holds the address
        // while the region runs.
        let mut d_escaped = escaped.contains(ds.index());
        if d_escaped {
            let r = reach.get_or_insert_with(|| lowest_reachable(cfg, ana.rpo(), f.blocks.len()));
            if let Some((num, low)) = r {
                let head_num = num[head.index()];
                // After the copy, in its block: harmless unless the block
                // leads back to the first access.
                let after_copy = cfg.succs(b).iter().all(|s| low[s.index()] > head_num);
                d_escaped = !esc_sites[ds.index()].iter().all(|&(eb, ek)| match chain.iter().position(|&c| c == eb) {
                    Some(ci) if ci >= first_ci => ci == last && ek > mpos && after_copy,
                    _ => low[eb.index()] > head_num,
                });
            }
        }
        // What each access becomes; reads must see bytes written before
        // them on the chain (not what an earlier run of the chain left).
        // i128: a derived address may sit near either end of i64.
        let rel = |l: &Loc| i32::try_from(i128::from(dl.off) + (i128::from(l.off) - i128::from(sl.off))).ok();
        // The other operand of a copy into or out of the source.
        let other_ok = |l: Loc| match l.base {
            Base::Slot(x) => x != ss && !(x == ds && l.overlaps(&dl, f.ptr_32)),
            Base::Sym(_) | Base::Tls(_) => true,
            Base::Val(_) | Base::Unknown => !d_escaped,
        };
        let mut writes: SmallVec<[Loc; 16]> = SmallVec::new();
        // (instruction, operand index for a memop, new offset)
        let mut plan: SmallVec<[(Inst, u8, i32); 16]> = SmallVec::new();
        for &(_, _, ai) in &accs {
            match *f.inst(ai) {
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    if !sl.covers(&l) || !writes.iter().any(|w| w.covers(&l)) {
                        continue 'cand;
                    }
                    let Some(r) = rel(&l) else { continue 'cand };
                    plan.push((ai, 0, r));
                }
                InstData::Store { flags, addr, offset, value } if !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    if !sl.covers(&l) {
                        continue 'cand;
                    }
                    let Some(r) = rel(&l) else { continue 'cand };
                    writes.push(l);
                    plan.push((ai, 0, r));
                }
                InstData::MemOp { kind, args: [md, ms, mn] } => {
                    let Some(mlen) = const_len(f, mn) else { continue 'cand };
                    let ml = loc(f, md, 0, mlen);
                    if ml.base == sl.base {
                        // Written; the source is somewhere else.
                        if !sl.covers(&ml) || (kind != MemOpKind::Set && !other_ok(loc(f, ms, 0, mlen))) {
                            continue 'cand;
                        }
                        let Some(r) = rel(&ml) else { continue 'cand };
                        writes.push(ml);
                        plan.push((ai, 0, r));
                    } else {
                        // Copied out before the final copy.
                        if kind == MemOpKind::Set {
                            continue 'cand;
                        }
                        let rl = loc(f, ms, 0, mlen);
                        if !sl.covers(&rl) || !writes.iter().any(|w| w.covers(&rl)) || !other_ok(ml) {
                            continue 'cand;
                        }
                        let Some(r) = rel(&rl) else { continue 'cand };
                        plan.push((ai, 1, r));
                    }
                }
                _ => continue 'cand,
            }
        }
        // Nothing else reads or writes the destination range from the
        // first access to the copy. When the only destination marker in
        // between is `lifetime_start` on a whole-slot copy (the usual MIR
        // order: build temp, start dst, copy), hoist `lifetime_start` before
        // the first access so `lifetime_end` stays intact for slot coloring.
        let whole_dst = dl.off == 0 && dl.size == u64::from(f.slots[ds.index()].size);
        let mut dst_starts: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut unscope_dst = false;
        let mut next = 0;
        for ci in first_ci..=last {
            let insts = f.block_insts(chain[ci]);
            let from = if ci == first_ci { first_k as usize } else { 0 };
            let to = if ci == last { mpos as usize } else { insts.len() };
            for &i in &insts[from..to] {
                if next < accs.len() && accs[next].2 == i {
                    next += 1;
                    continue;
                }
                if let InstData::Lifetime { kind, slot } = *f.inst(i)
                    && slot == ds
                {
                    if kind == LifetimeKind::Start && whole_dst {
                        dst_starts.push((chain[ci], i));
                    } else {
                        unscope_dst = true;
                    }
                }
                if touches_slot(f, i, ds, &dl, d_escaped) {
                    continue 'cand;
                }
            }
        }
        // ...nor on the paths that leave the chain in between, where the
        // destination now holds the bytes written so far: until they come
        // back to the first access (where everything is written again) or
        // leave the function.
        let mut work: SmallVec<[Block; 8]> = SmallVec::new();
        for ci in first_ci..last {
            for &s in cfg.succs(chain[ci]) {
                if s != chain[ci + 1] {
                    work.push(s);
                }
            }
        }
        if !work.is_empty() {
            seen_blocks.clear();
            let mut count = 0;
            while let Some(x) = work.pop() {
                if !seen_blocks.insert(x.index()) {
                    continue;
                }
                count += 1;
                // (A path that hands the destination to someone: what it
                // may do with it afterwards is not followed.)
                if count > MERGE_SIDE_BLOCKS || esc_sites[ds.index()].iter().any(|s| s.0 == x) {
                    continue 'cand;
                }
                let insts = f.block_insts(x);
                let to = if x == head { first_k as usize } else { insts.len() };
                for &i in &insts[..to] {
                    if touches_slot(f, i, ds, &dl, d_escaped) {
                        continue 'cand;
                    }
                }
                if x != head {
                    work.extend(cfg.succs(x).iter().copied());
                }
            }
        }
        // Merge: the accesses go to the destination, the copy disappears.
        if !unscope_dst && !dst_starts.is_empty() {
            let ls = f.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot: ds }, &[]);
            placed.entry(accs[0].2).or_default().push(ls);
            for &(sb, si) in &dst_starts {
                removed.push(si);
                if !touched_blocks.contains(&sb) {
                    touched_blocks.push(sb);
                }
            }
        }
        for &(ai, operand, r) in &plan {
            let mut addr_at = |f: &mut Function, offset: i32| {
                let ptr_ty = f.ptr_ty();
                let (ni, nv) = make1(f, InstData::StackAddr { slot: ds, offset }, ptr_ty);
                placed.entry(ai).or_default().push(ni);
                nv
            };
            match *f.inst(ai) {
                InstData::Load { ty, flags, .. } => {
                    let a = addr_at(f, 0);
                    f.insts[ai.index()] = InstData::Load { ty, flags: flags.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16), addr: a, offset: r };
                }
                InstData::Store { flags, value, .. } => {
                    let a = addr_at(f, 0);
                    f.insts[ai.index()] = InstData::Store { flags: flags.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16), value, addr: a, offset: r };
                }
                InstData::MemOp { kind, mut args } => {
                    args[operand as usize] = addr_at(f, r);
                    f.insts[ai.index()] = InstData::MemOp { kind, args };
                }
                _ => unreachable!(),
            }
        }
        removed.push(mc);
        dirty.insert(ss.index());
        dirty.insert(ds.index());
        if unscope_dst {
            unscope.push(ds);
        }
        for &(ci, _, _) in &accs {
            if !touched_blocks.contains(&chain[ci]) {
                touched_blocks.push(chain[ci]);
            }
        }
        if !touched_blocks.contains(&b) {
            touched_blocks.push(b);
        }
    }
    if removed.is_empty() {
        return false;
    }
    for b in touched_blocks {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 8);
        for i in old {
            if removed.contains(&i) {
                continue;
            }
            if let Some(p) = placed.get(&i) {
                new.extend(p.iter().copied());
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    true
}

/// Copies below this size are left to slot coloring: its pieces can share a
/// color with the destination, and renaming then moves the destination's
/// live range backwards without removing a group, which tends to cost more
/// frame than the copy saves. Large aggregate and table copies are where the
/// measured saving is.
const MERGE_RENAME_MIN: u32 = 256;

/// Most exact-shape candidates one scan considers, and the block visits its
/// reachability walks may spend. Together they bound the per-scan work on a
/// function with hundreds of large slot copies; the rest wait for a later
/// run of the pass.
const MAX_RENAME_CANDIDATES: usize = 256;
const MAX_RENAME_WORK: usize = 1 << 15;

/// `(block, instruction index, copy, source slot, destination slot)`.
type RenameCandidate = (Block, u32, Inst, StackSlot, StackSlot);

/// Whole-slot copies can often use one frame slot instead of two when the
/// source is built and then moved out: `memcpy D, S, n` where nothing
/// accesses `D` before the copy and nothing accesses `S` after it. Unlike
/// [`merge_scan`], the source's writers need not be on a straight line: a
/// table or aggregate filled in a loop and copied out afterwards becomes
/// one slot and the copy disappears. Both slots must have the same size and
/// alignment, and neither address may be kept anywhere (stored, returned or
/// passed to a call that is not `nocapture`): a `nocapture` call that only
/// uses the source while it runs is fine, unless either slot has lifetime
/// markers and a call can see it: dropping the markers makes an escaped slot
/// live from its `StackAddr` onward. The backend escapes ordinary call
/// arguments (`nocapture` included), but ABI `sret`/byref positions are
/// handled specially, so this guard deliberately counts every call argument
/// instead of mirroring those ABI rules.
/// The copy block must not be re-entered (no CFG cycle through it): a later
/// run would restore the destination from a source that the previous run's
/// writes to the merged slot may have changed. Bytes the source never wrote
/// stay indeterminate in the destination, as the copy would have left them.
fn merge_renamed_slots(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    for _ in 0..MERGE_SCANS {
        if !merge_renamed_scan(f, cx) {
            break;
        }
        changed = true;
    }
    changed
}

/// The blocks that can run after `b`, from its successors (not `b` itself).
/// `Some(false)` when `b` can be re-entered (a cycle, self-edge included).
/// `None` when the work budget runs out; either way the caller skips the
/// candidate. On `Some(true)`, `seen` is exactly the reachable-after set.
fn reachable_after(cfg: &forge_ir::analysis::Cfg, b: Block, seen: &mut [bool], work_budget: &mut usize) -> Option<bool> {
    seen.fill(false);
    let mut work: SmallVec<[Block; 16]> = SmallVec::new();
    for &s in cfg.succs(b) {
        if s == b {
            return Some(false);
        }
        if !seen[s.index()] {
            seen[s.index()] = true;
            work.push(s);
        }
    }
    while let Some(x) = work.pop() {
        if *work_budget == 0 {
            return None;
        }
        *work_budget -= 1;
        for &s in cfg.succs(x) {
            if s == b {
                return Some(false);
            }
            if !seen[s.index()] {
                seen[s.index()] = true;
                work.push(s);
            }
        }
    }
    Some(true)
}

fn has_rename_candidate(f: &Function) -> bool {
    for &b in &f.layout {
        for &mc in f.block_insts(b) {
            let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(mc) else { continue };
            let Some(len) = const_len(f, n) else { continue };
            let (Base::Slot(ss), 0) = decompose(f, s, 0) else { continue };
            let (Base::Slot(sd), 0) = decompose(f, d, 0) else { continue };
            let (ssz, sal) = (f.slots[ss.index()].size, f.slots[ss.index()].align);
            let (dsz, dal) = (f.slots[sd.index()].size, f.slots[sd.index()].align);
            if ss != sd && ssz >= MERGE_RENAME_MIN && len == u64::from(ssz) && ssz == dsz && sal == dal {
                return true;
            }
        }
    }
    false
}

fn merge_renamed_scan(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.len() < 2 || !has_rename_candidate(f) {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let cfg = &ana.cfg;
    let dt = ana.dt();
    // The exact candidates, in layout order and once: a copy of a whole slot
    // of equal size and alignment, at least `MERGE_RENAME_MIN` bytes.
    let mut cands: SmallVec<[RenameCandidate; 8]> = SmallVec::new();
    'collect: for &b in &f.layout {
        if !dt.is_reachable(b) {
            continue;
        }
        for (k, &mc) in f.block_insts(b).iter().enumerate() {
            let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(mc) else { continue };
            let Some(len) = const_len(f, n) else { continue };
            let (Base::Slot(ss), 0) = decompose(f, s, 0) else { continue };
            let (Base::Slot(sd), 0) = decompose(f, d, 0) else { continue };
            let (ssz, sal) = (f.slots[ss.index()].size, f.slots[ss.index()].align);
            let (dsz, dal) = (f.slots[sd.index()].size, f.slots[sd.index()].align);
            if ss == sd || ssz < MERGE_RENAME_MIN || len != u64::from(ssz) || ssz != dsz || sal != dal {
                continue;
            }
            cands.push((b, k as u32, mc, ss, sd));
            if cands.len() == MAX_RENAME_CANDIDATES {
                break 'collect;
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, false);
    let ns = f.slots.len();
    let mapped = |v| alias.private_slot_of(f, v).map(|s| s.filter(|s| s.is_valid()));

    // Index slot uses once per scan: `(block, instruction)` for accesses and
    // a flag for instructions that observe an address. Address-producing
    // instructions are skipped; their users are indexed. Unreachable code
    // can neither observe nor touch a slot.
    let mut slot_uses: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    let mut observed = BitSet::new(ns);
    // Scoped slots and slots a call can see. The backend escapes ordinary
    // call arguments (`nocapture` included) but handles ABI `sret`/byref
    // positions specially; counting every call argument here is deliberately
    // conservative rather than mirroring those ABI rules.
    let mut scoped = BitSet::new(ns);
    let mut call_exposed = BitSet::new(ns);
    let mut ambiguous = false;
    for &ub in &f.layout {
        if !dt.is_reachable(ub) {
            continue;
        }
        for (uk, &ui) in f.block_insts(ub).iter().enumerate() {
            let d = *f.inst(ui);
            if let InstData::Lifetime { slot, .. } = d {
                scoped.insert(slot.index());
            }
            // Address arithmetic keeps the address; its users are indexed.
            let arith = matches!(d, InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. });
            if arith {
                // Adding two slot addresses yields an address of neither.
                if let InstData::Binary { args: [x, y], .. } = d
                    && matches!(
                        (mapped(x), mapped(y)),
                        (Err(()), _) | (_, Err(())) | (Ok(Some(_)), Ok(Some(_)))
                    )
                {
                    ambiguous = true;
                }
                continue;
            }
            // Other pure instructions cannot touch memory. `icmp` and
            // `select` still need their slot operands checked below.
            if d.is_pure() && !matches!(d, InstData::Icmp { .. } | InstData::Select { .. }) {
                continue;
            }
            let identity = matches!(d, InstData::Icmp { .. });
            let is_call = d.is_call();
            f.for_each_arg(ui, |v| match mapped(v) {
                Ok(Some(s)) if identity => {
                    // `icmp eq &S, &D` is false before the merge and true
                    // after it. (Alias facts normally capture such a slot;
                    // this is the explicit guard.)
                    observed.insert(s.index());
                }
                Ok(Some(s)) => {
                    slot_uses[s.index()].push((ub, uk as u32));
                    if is_call {
                        call_exposed.insert(s.index());
                    }
                }
                Err(()) => ambiguous = true,
                _ => {}
            });
        }
    }
    // A value the alias facts could not place may point into either slot.
    if ambiguous {
        return false;
    }

    let mut seen = vec![false; f.blocks.len()];
    let mut work_budget = MAX_RENAME_WORK;
    let mut cur: Option<Block> = None;
    let mut cyclic = false;
    for &(b, k, mc, ss, sd) in &cands {
        if cur != Some(b) {
            cur = Some(b);
            cyclic = match reachable_after(cfg, b, &mut seen, &mut work_budget) {
                Some(acyclic) => !acyclic,
                None => break,
            };
        }
        if cyclic {
            continue;
        }
        let (si, di) = (ss.index(), sd.index());
        // A scoped call-exposed slot would lose its coloring range: keep it.
        if (scoped.contains(si) || scoped.contains(di)) && (call_exposed.contains(si) || call_exposed.contains(di)) {
            continue;
        }
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(mc) else { continue };
        if alias.private_slot_of(f, s) != Ok(Some(ss))
            || alias.private_slot_of(f, d) != Ok(Some(sd))
            || alias.is_captured(ss)
            || alias.is_captured(sd)
            || observed.contains(si)
            || observed.contains(di)
        {
            continue;
        }
        let at = (b, k);
        // The copy itself is the only bridge. Same-block uses before the
        // copy are fine; the block is acyclic, so it runs once. Uses of the
        // source at or after the copy, or in a block reachable after it,
        // are not.
        let after = |u: (Block, u32)| if u.0 == b { u.1 > k } else { seen[u.0.index()] };
        if slot_uses[si].iter().any(|&u| u != at && after(u)) {
            continue;
        }
        // Nothing reads or writes the destination before the copy; same-block
        // reads after it are fine.
        let dominated = |u: (Block, u32)| {
            if u.0 == b {
                u.1 > k
            } else {
                dt.dominates(b, u.0)
            }
        };
        if slot_uses[di].iter().any(|&u| u != at && !dominated(u)) {
            continue;
        }
        // Merge: the source's addresses become the destination's and the copy
        // goes. Rename and drop markers in every block, including blocks no
        // longer in the layout, so no reference to the zero-sized slot is
        // left.
        let addrs: SmallVec<[Inst; 8]> = f
            .blocks
            .iter()
            .flat_map(|block| block.insts.iter().copied())
            .filter(|&i| matches!(*f.inst(i), InstData::StackAddr { slot, .. } if slot == ss))
            .collect();
        for ii in addrs {
            if let InstData::StackAddr { slot, .. } = &mut f.insts[ii.index()] {
                *slot = sd;
            }
        }
        let insts = &f.insts;
        for block in &mut f.blocks {
            block.insts.retain(|&x| {
                !matches!(insts[x.index()], InstData::Lifetime { slot, .. } if slot == ss || slot == sd)
            });
        }
        f.blocks[b.index()].insts.retain(|&x| x != mc);
        f.slots[si] = StackSlotData { size: 0, align: 1 };
        return true;
    }
    false
}

/// Temporaries below this size are left to SROA, which keeps their fields in
/// registers.
const RETURN_SLOT_MIN: u32 = 32;

/// The function's `sret` pointer and how many bytes it may write there.
#[derive(Copy, Clone)]
struct ReturnSlot {
    ptr: Value,
    size: u32,
}

/// The return slot of `f`, if it is `noalias` and its size is known: until
/// `f` returns nothing else reads it, so `f` may write it early.
fn return_slot_of(f: &Function) -> Option<ReturnSlot> {
    let k = f.sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn)?;
    if !f.noalias_args.contains(&(k as u32)) {
        return None;
    }
    let size = f.deref_args.iter().find(|a| a.0 as usize == k)?.1;
    let ptr = *f.block_params(*f.layout.first()?).get(k)?;
    Some(ReturnSlot { ptr, size })
}

/// Is a copy from `sl` to `dl` one of a whole slot to the start of `ret`?
fn is_return_copy(f: &Function, ret: ReturnSlot, dl: &Loc, sl: &Loc) -> bool {
    let Base::Slot(ss) = sl.base else { return false };
    let size = f.slots[ss.index()].size;
    dl.base == Base::Val(ret.ptr)
        && dl.off == 0
        && sl.off == 0
        && sl.size == u64::from(size)
        && (RETURN_SLOT_MIN..=ret.size).contains(&size)
}

/// The slot that `i` copies whole to the start of `ret`, if it does.
fn return_copy_source(f: &Function, ret: ReturnSlot, i: Inst) -> Option<StackSlot> {
    let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(i) else { return None };
    let len = const_len(f, n)?;
    let sl = loc(f, s, 0, len);
    let Base::Slot(ss) = sl.base else { return None };
    is_return_copy(f, ret, &loc(f, d, 0, len), &sl).then_some(ss)
}

/// Builds a result in the caller's return slot instead of in a temporary
/// slot `S` that every path out copies whole to the `sret` pointer. `S` may
/// be written anywhere, in loops and on several branches, as long as its
/// address is not kept, and as long as nothing uses `S` once the return slot
/// has been touched, by one of the copies or by an access of its own.
/// Besides the copy this saves its store-forwarding stalls: the fields were
/// just written one by one, and the copy reads them back in vectors.
fn merge_into_return_slot(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    let Some(ret) = return_slot_of(f) else { return false };
    let ana = crate::util::analyses_rpo(f);
    let cfg = &ana.cfg;
    let mut cands: SmallVec<[StackSlot; 2]> = SmallVec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let Some(ss) = return_copy_source(f, ret, i)
                // The return slot is aligned for its type, which need not be
                // the slot's (a transmuted result). Plain accesses lose their
                // alignment flags below; a callee or an atomic relies on it,
                // which x86-64 forgives up to 8 bytes.
                && f.slots[ss.index()].align <= 8
                && !cands.contains(&ss)
            {
                cands.push(ss);
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    cands.retain(|ss| !alias.is_captured(*ss));

    // Where the return slot's address is used, copies from a candidate
    // included. An address that goes through a `select`, a block argument or
    // a call counts as used there: whatever it reaches runs later.
    let mut from_ret = BitSet::new(f.values.len());
    from_ret.insert(f.resolve(ret.ptr).index());
    let mut ret_uses: Vec<(Block, u32)> = Vec::new();
    let mut slot_uses: Vec<SmallVec<[(Block, u32); 16]>> = vec![SmallVec::new(); cands.len()];
    for &b in ana.rpo() {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            let arith = matches!(
                d,
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Unary { op: UnaryOp::NonNull, .. }
            );
            let address = arith || !d.is_pure() || matches!(d, InstData::Icmp { .. } | InstData::Select { .. });
            let mut uses_ret = false;
            let mut uses_slots: SmallVec<[usize; 2]> = SmallVec::new();
            // Adding two slot addresses yields an address of neither.
            let mut ambiguous = matches!(
                d,
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }
                    if matches!((alias.private_slot_of(f, *x), alias.private_slot_of(f, *y)), (Ok(Some(_)), Ok(Some(_))))
            );
            f.for_each_arg(i, |v| {
                uses_ret |= from_ret.contains(f.resolve(v).index());
                match alias.private_slot_of(f, v) {
                    Ok(Some(s)) => {
                        let Some(c) = cands.iter().position(|&x| x == s) else { return };
                        uses_slots.push(c);
                        if address && !arith && slot_uses[c].last() != Some(&(b, k as u32)) {
                            slot_uses[c].push((b, k as u32));
                        }
                    }
                    Ok(None) => {}
                    Err(()) => ambiguous |= address,
                }
            });
            if ambiguous {
                return false;
            }
            // The addresses must differ where one is compared, and where an
            // instruction other than the copy itself is given both: a copy
            // of a part of the slot, a call, their difference.
            if matches!(d, InstData::Icmp { .. }) || (uses_ret && return_copy_source(f, ret, i).is_none()) {
                for &c in &uses_slots {
                    cands[c] = StackSlot::INVALID;
                }
            }
            // Nor may anything that needs the slot's alignment have the address
            // where the return slot could have less of it.
            let any_alignment = cx.decls.x86_64
                || !address
                || arith
                || matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. });
            if !any_alignment {
                for &c in &uses_slots {
                    if cands[c].is_valid() && f.slots[cands[c].index()].align > 1 {
                        cands[c] = StackSlot::INVALID;
                    }
                }
            }
            if uses_ret {
                if arith {
                    from_ret.insert(f.first_result(i).index());
                } else {
                    ret_uses.push((b, k as u32));
                }
            }
        }
    }

    // Everything that can run after the return slot was touched.
    let mut after = BitSet::new(f.blocks.len());
    let mut work: Vec<Block> = ret_uses.iter().flat_map(|u| cfg.succs(u.0).iter().copied()).collect();
    while let Some(b) = work.pop() {
        if after.insert(b.index()) {
            work.extend(cfg.succs(b).iter().copied());
        }
    }
    let mut first_ret_use = vec![u32::MAX; f.blocks.len()];
    for &(b, k) in &ret_uses {
        let first = &mut first_ret_use[b.index()];
        *first = k.min(*first);
    }
    // (The copy itself is a use of both, at the same place.)
    let free = |c: usize| {
        cands[c].is_valid() && slot_uses[c].iter().all(|&(b, k)| !after.contains(b.index()) && k <= first_ret_use[b.index()])
    };
    // Two candidates could be live at once; a later run takes the next one.
    let Some(ss) = (0..cands.len()).find(|&c| free(c)).map(|c| cands[c]) else { return false };

    let ptr_ty = f.ptr_ty();
    let in_slot = |f: &Function, v: Value| alias.private_slot_of(f, v) == Ok(Some(ss));
    for b in f.layout.clone() {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for i in old {
            if return_copy_source(f, ret, i) == Some(ss) {
                continue;
            }
            match *f.inst(i) {
                InstData::Lifetime { slot, .. } if slot == ss => continue,
                InstData::Load { ty, flags, addr, offset } if in_slot(f, addr) => {
                    f.insts[i.index()] = InstData::Load { ty, flags: off_stack(flags), addr, offset };
                }
                InstData::Store { flags, value, addr, offset } if in_slot(f, addr) => {
                    f.insts[i.index()] = InstData::Store { flags: off_stack(flags), value, addr, offset };
                }
                _ => {}
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    // The addresses last: the facts above are about the slot's.
    for b in 0..f.blocks.len() {
        let old = std::mem::take(&mut f.blocks[b].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for i in old {
            if let InstData::StackAddr { slot, offset } = *f.inst(i)
                && slot == ss
            {
                let (ci, c) = make1(f, InstData::Iconst { ty: ptr_ty, imm: offset.into() }, ptr_ty);
                new.push(ci);
                f.insts[i.index()] = InstData::Binary { op: BinaryOp::Iadd, args: [ret.ptr, c] };
            }
            new.push(i);
        }
        f.blocks[b].insts = new;
    }
    f.slots[ss.index()] = StackSlotData { size: 0, align: 1 };
    true
}

/// The flags of an access to a slot that now goes to memory of the caller.
fn off_stack(flags: MemFlags) -> MemFlags {
    flags.without(MemFlags::STACK).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16)
}

/// Eliminate temporary `sret` return slots copied straight into another slot:
/// `call @f(sret = &ss, ...); memcpy(&ds + off, &ss, sizeof(ss))` becomes
/// `call @f(sret = &ds + off, ...)` when `ss` has no other non-lifetime uses,
/// `ds` is not passed to or escaped before `call`, and nothing touches `ds`'s
/// range between `call` and `memcpy` (or on any side / unwind exit).
fn elide_call_slots(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    for _ in 0..4 {
        if !elide_call_slots_scan(f, cx, !changed) {
            break;
        }
        changed = true;
    }
    changed
}

fn elide_call_slots_scan(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    let mut cands: Vec<(Block, u32, Inst)> = Vec::new();
    let mut has_sret_call = false;
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if !has_sret_call
                        && cx
                            .decls
                            .func(callee)
                            .sig
                            .params
                            .iter()
                            .any(|p| p.purpose == ArgPurpose::StructReturn)
                    {
                        has_sret_call = true;
                    }
                }
                InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } => {
                    if let Some(len) = const_len(f, n)
                        && let (Base::Slot(ss), 0) = crate::alias::decompose(f, s, 0)
                        && len == u64::from(f.slots[ss.index()].size)
                        && let (Base::Slot(ds), doff) = crate::alias::decompose(f, d, 0)
                        && ss != ds
                        && doff >= 0
                        && i32::try_from(doff).is_ok()
                        && (doff as u64).checked_add(len).is_some_and(|e| e <= u64::from(f.slots[ds.index()].size))
                        && (doff as u64).is_multiple_of(u64::from(f.slots[ss.index()].align.max(1)))
                    {
                        cands.push((b, k as u32, i));
                    }
                }
                _ => {}
            }
        }
    }
    if cands.is_empty() || !has_sret_call {
        return false;
    }

    let ana = crate::util::analyses_rpo(f);
    let (escaped, slot_of) = AliasInfo::shared_slots(f, untouched);
    let ns = f.slots.len();
    let mut is_src = BitSet::new(ns);
    let mut is_dst = BitSet::new(ns);
    for &(_, _, i) in &cands {
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(i) else { unreachable!() };
        let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0) else { continue };
        let (Base::Slot(ds), _) = crate::alias::decompose(f, d, 0) else { continue };
        is_src.insert(ss.index());
        if escaped.contains(ds.index()) {
            is_dst.insert(ds.index());
        }
    }

    let slot = |f: &Function, v: Value| slot_of.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
    let mut src_uses: Vec<SmallVec<[(Block, u32, Inst); 3]>> = vec![SmallVec::new(); ns];
    let mut src_too_many = BitSet::new(ns);
    let mut esc_sites: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match d {
                InstData::StackAddr { .. } | InstData::Iconst { .. } | InstData::Lifetime { .. } => continue,
                InstData::Binary { .. } | InstData::Unary { op: UnaryOp::NonNull, .. }
                    if slot(f, f.first_result(i)).is_valid() =>
                {
                    continue;
                }
                _ => {}
            }
            f.for_each_arg(i, |v| {
                let s = slot(f, v);
                if !s.is_valid() {
                    return;
                }
                if is_src.contains(s.index()) && src_uses[s.index()].last() != Some(&(b, k as u32, i)) {
                    if src_uses[s.index()].len() < 3 {
                        src_uses[s.index()].push((b, k as u32, i));
                    } else {
                        src_too_many.insert(s.index());
                    }
                }
                if is_dst.contains(s.index()) {
                    let address_only = match *d {
                        InstData::Load { .. } => true,
                        InstData::Store { value, .. } => slot(f, value) != s,
                        InstData::MemOp { args, .. } => slot(f, args[2]) != s,
                        _ => false,
                    };
                    if !address_only && esc_sites[s.index()].last() != Some(&(b, k as u32)) {
                        esc_sites[s.index()].push((b, k as u32));
                    }
                }
            });
        }
    }

    let cfg = &ana.cfg;
    let mut reach: Option<Option<(Vec<u32>, Vec<u32>)>> = None;
    let mut dirty = BitSet::new(ns);
    let mut removed: Vec<Inst> = Vec::new();
    let mut placed: rustc_hash::FxHashMap<Inst, SmallVec<[Inst; 2]>> = rustc_hash::FxHashMap::default();
    let mut rewrites: Vec<(Inst, usize, Value)> = Vec::new();
    let mut touched_blocks: Vec<Block> = Vec::new();
    let mut seen_blocks = BitSet::new(f.blocks.len());
    let mut unscope: SmallVec<[StackSlot; 2]> = SmallVec::new();

    'cand: for &(b, mpos, mc) in &cands {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { unreachable!() };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        let (Base::Slot(ss), Base::Slot(ds)) = (sl.base, dl.base) else { continue };
        if dirty.contains(ss.index()) || dirty.contains(ds.index()) || src_too_many.contains(ss.index()) {
            continue;
        }
        // `ss` must have exactly two non-lifetime users: the `sret` call and `mc`.
        let uses = &src_uses[ss.index()];
        if uses.len() != 2 {
            continue;
        }
        let (cb, cpos, call) = if uses[0].2 == mc {
            uses[1]
        } else if uses[1].2 == mc {
            uses[0]
        } else {
            continue;
        };
        let InstData::Call { callee, args } = *f.inst(call) else { continue };
        let params = &cx.decls.func(callee).sig.params;
        let Some(sret_idx) = params.iter().position(|p| p.purpose == ArgPurpose::StructReturn) else {
            continue;
        };
        let arg_list = f.list(args);
        if sret_idx >= arg_list.len() {
            continue;
        }
        if crate::alias::decompose(f, arg_list[sret_idx], 0) != (Base::Slot(ss), 0) {
            continue;
        }
        // Neither `ss` (in any other arg) nor `ds` (in any arg) may be passed to `call`.
        for (idx, &av) in arg_list.iter().enumerate() {
            let aslot = slot(f, av);
            if aslot == ds || (idx != sret_idx && aslot == ss) {
                continue 'cand;
            }
        }
        // Also ensure `mc` itself does not use `ss` as destination or length.
        if slot(f, d) == ss || slot(f, n) == ss {
            continue;
        }
        // Straight-line single-predecessor chain ending at `b`, containing `call` before `mc`.
        let mut chain: SmallVec<[Block; 8]> = SmallVec::new();
        chain.push(b);
        let mut cur = b;
        while let [p] = cfg.preds(cur) {
            if *p == b || chain.contains(p) || chain.len() > 64 {
                break;
            }
            chain.push(*p);
            cur = *p;
        }
        chain.reverse();
        let last = chain.len() - 1;
        let Some(first_ci) = chain.iter().position(|&c| c == cb) else { continue };
        if cb == b && cpos >= mpos {
            continue;
        }
        let head = chain[first_ci];
        // `ds` must not have escaped on any path that can reach `call`.
        let mut d_escaped = escaped.contains(ds.index());
        if d_escaped {
            let r = reach.get_or_insert_with(|| lowest_reachable(cfg, ana.rpo(), f.blocks.len()));
            if let Some((num, low)) = r {
                let head_num = num[head.index()];
                let after_copy = cfg.succs(b).iter().all(|s| low[s.index()] > head_num);
                d_escaped = !esc_sites[ds.index()].iter().all(|&(eb, ek)| match chain.iter().position(|&c| c == eb) {
                    Some(ci) if ci >= first_ci => ci == last && ek > mpos && after_copy,
                    _ => low[eb.index()] > head_num,
                });
            }
        }
        if d_escaped {
            continue;
        }
        // Nothing between `call` and `mc` may touch `dl`. When the only
        // destination marker in between is `lifetime_start` on a whole-slot
        // copy, hoist it before `call` so `lifetime_end` stays intact for
        // slot coloring.
        let whole_dst = dl.off == 0 && dl.size == u64::from(f.slots[ds.index()].size);
        let mut dst_starts: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut unscope_dst = false;
        for ci in first_ci..=last {
            let insts = f.block_insts(chain[ci]);
            let from = if ci == first_ci { cpos as usize + 1 } else { 0 };
            let to = if ci == last { mpos as usize } else { insts.len() };
            for &i in &insts[from..to] {
                if let InstData::Lifetime { kind, slot } = *f.inst(i)
                    && slot == ds
                {
                    if kind == LifetimeKind::Start && whole_dst {
                        dst_starts.push((chain[ci], i));
                    } else {
                        unscope_dst = true;
                    }
                }
                if touches_slot(f, i, ds, &dl, false) {
                    continue 'cand;
                }
            }
        }
        // Nor on any side exit (including `Invoke` unwind edges) leaving the
        // chain between `call` and `mc`.
        let mut work: SmallVec<[Block; 8]> = SmallVec::new();
        for ci in first_ci..last {
            for &s in cfg.succs(chain[ci]) {
                if s != chain[ci + 1] {
                    work.push(s);
                }
            }
        }
        if !work.is_empty() {
            seen_blocks.clear();
            let mut count = 0;
            while let Some(x) = work.pop() {
                if !seen_blocks.insert(x.index()) {
                    continue;
                }
                count += 1;
                if count > MERGE_SIDE_BLOCKS || esc_sites[ds.index()].iter().any(|s| s.0 == x) {
                    continue 'cand;
                }
                let insts = f.block_insts(x);
                let to = if x == head { cpos as usize } else { insts.len() };
                for &i in &insts[..to] {
                    if touches_slot(f, i, ds, &dl, false) {
                        continue 'cand;
                    }
                }
                if x != head {
                    work.extend(cfg.succs(x).iter().copied());
                }
            }
        }
        // Commit: direct `call` to write `sret` straight into `ds + dl.off`.
        let req_align = f.slots[ss.index()].align;
        if f.slots[ds.index()].align < req_align {
            f.slots[ds.index()].align = req_align;
        }
        if !unscope_dst && !dst_starts.is_empty() {
            let ls = f.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot: ds }, &[]);
            placed.entry(call).or_default().push(ls);
            for &(sb, si) in &dst_starts {
                removed.push(si);
                if !touched_blocks.contains(&sb) {
                    touched_blocks.push(sb);
                }
            }
        }
        let ptr_ty = f.ptr_ty();
        let (ni, nv) = make1(f, InstData::StackAddr { slot: ds, offset: dl.off as i32 }, ptr_ty);
        placed.entry(call).or_default().push(ni);
        rewrites.push((call, sret_idx, nv));
        removed.push(mc);
        dirty.insert(ss.index());
        dirty.insert(ds.index());
        if unscope_dst {
            unscope.push(ds);
        }
        if !touched_blocks.contains(&cb) {
            touched_blocks.push(cb);
        }
        if !touched_blocks.contains(&b) {
            touched_blocks.push(b);
        }
    }

    if removed.is_empty() {
        return false;
    }
    for (call, sret_idx, nv) in rewrites {
        crate::thread::clone_lists(f, call);
        if let InstData::Call { args, .. } = *f.inst(call) {
            f.pool[args.start as usize + sret_idx] = nv;
        }
    }
    for b in touched_blocks {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 4);
        for i in old {
            if removed.contains(&i) {
                continue;
            }
            if let Some(p) = placed.get(&i) {
                new.extend(p.iter().copied());
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    true
}

/// Entry block parameter with `ArgPurpose::StructReturn`, if `f` has one.
fn func_sret_param(f: &Function) -> Option<Value> {
    let entry = f.entry_block()?;
    let idx = f.sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn)?;
    let params = f.block_params(entry);
    (params.len() == f.sig.params.len()).then(|| f.resolve(params[idx]))
}

/// Computes the set of SSA values derived from `sret` solely via `NonNull` and
/// constant-offset `Iadd`/`Isub`. Returns `None` if `sret` escapes anywhere
/// (passed to a call/branch/select/return, stored as a value, dynamically
/// indexed, compared, or cast).
fn collect_sret_derived(f: &Function, sret: Value) -> Option<Vec<bool>> {
    let mut derived = vec![false; f.values.len()];
    derived[sret.index()] = true;
    let mut settled = false;
    for _ in 0..8 {
        let mut changed = false;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                        if derived[f.resolve(arg).index()] {
                            let r = f.first_result(i).index();
                            if !derived[r] {
                                derived[r] = true;
                                changed = true;
                            }
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                        let da = derived[f.resolve(a).index()];
                        let db = derived[f.resolve(b).index()];
                        if da && db {
                            return None;
                        }
                        if (da && iconst_of(f, b).is_some()) || (db && iconst_of(f, a).is_some()) {
                            let r = f.first_result(i).index();
                            if !derived[r] {
                                derived[r] = true;
                                changed = true;
                            }
                        } else if da || db {
                            return None;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
                        let da = derived[f.resolve(a).index()];
                        let db = derived[f.resolve(b).index()];
                        if db {
                            return None;
                        }
                        if da {
                            iconst_of(f, b)?;
                            let r = f.first_result(i).index();
                            if !derived[r] {
                                derived[r] = true;
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return None;
    }
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { .. }
                | InstData::Unary { op: UnaryOp::NonNull, .. }
                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
                InstData::Store { value, .. } => {
                    if derived[f.resolve(value).index()] {
                        return None;
                    }
                }
                InstData::MemOp { kind, args: [_, src, len] } => {
                    if derived[f.resolve(len).index()] {
                        return None;
                    }
                    if kind == MemOpKind::Set && derived[f.resolve(src).index()] {
                        return None;
                    }
                }
                _ => {
                    let mut esc = false;
                    f.for_each_arg(i, |v| esc |= derived[f.resolve(v).index()]);
                    if esc {
                        return None;
                    }
                }
            }
        }
    }
    Some(derived)
}

/// True if instruction `i` reads or writes `sret` at an offset overlapping
/// `[range_off, range_off + range_len)` (or at a non-constant offset).
fn sret_access_overlaps(f: &Function, i: Inst, derived: &[bool], sret: Value, range_off: i64, range_len: u64) -> bool {
    let range_end = match range_off.checked_add(i64::try_from(range_len).unwrap_or(i64::MAX)) {
        Some(e) => e,
        None => return true,
    };
    let overlaps = |o: i64, sz: u64| -> bool {
        let Ok(s) = i64::try_from(sz) else { return true };
        let Some(end) = o.checked_add(s) else { return true };
        o < range_end && range_off < end
    };
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => {
            if !derived[f.resolve(addr).index()] {
                return false;
            }
            match decompose(f, addr, offset as i64) {
                (Base::Val(v), o) if v == sret => overlaps(o, ty.bytes() as u64),
                _ => true,
            }
        }
        InstData::Store { value, addr, offset, .. } => {
            if !derived[f.resolve(addr).index()] {
                return false;
            }
            match decompose(f, addr, offset as i64) {
                (Base::Val(v), o) if v == sret => overlaps(o, f.value_type(value).bytes() as u64),
                _ => true,
            }
        }
        InstData::MemOp { kind, args: [d, s, n] } => {
            let td = derived[f.resolve(d).index()];
            let ts = kind != MemOpKind::Set && derived[f.resolve(s).index()];
            if !td && !ts {
                return false;
            }
            let Some(mlen) = const_len(f, n) else { return true };
            if td {
                match decompose(f, d, 0) {
                    (Base::Val(v), o) if v == sret => {
                        if overlaps(o, mlen) {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
            if ts {
                match decompose(f, s, 0) {
                    (Base::Val(v), o) if v == sret => {
                        if overlaps(o, mlen) {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
            false
        }
        InstData::Unary { op: UnaryOp::NonNull, .. }
        | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => false,
        _ => {
            let mut hit = false;
            f.for_each_arg(i, |v| hit |= derived[f.resolve(v).index()]);
            hit
        }
    }
}

/// Direct `sret` multi-exit slot merge: when a non-escaping write-only slot `ss`
/// is copied out to `(sret + off, len)` on every normal CFG path from any write
/// to `ss` (acyclic DAG, no local `Invoke`/`Trap`/`Return` before a copy-out, and
/// no writes or copy-outs reachable after a copy-out), and no other instruction in
/// `f` touches `sret` overlapping `[off, off + len)`, rewrite all writes to `ss`
/// directly to `sret + off` (stripping `STACK`/`ALIGNED`/`ALIGN16`) and delete
/// every copy-out. Plain `Call`s may unwind out of `f`; this relies on the
/// `StructReturn` `noalias` + `dead_on_unwind` contract (modelled explicitly as
/// `SretDeadOnUnwindRefines` in `wave27_memory_avx_memops_and_copies.lean` §4
/// `T4_3_merge_sret_multi_exit_sound`, `C4_2`, `C4_3`, `C4_4`).
fn merge_sret_slots(f: &mut Function) -> bool {
    let mut any = false;
    for _ in 0..4 {
        if !merge_sret_slots_once(f) {
            break;
        }
        any = true;
    }
    any
}

fn merge_sret_slots_once(f: &mut Function) -> bool {
    let Some(sret) = func_sret_param(f) else { return false };
    let Some(entry) = f.entry_block() else { return false };
    let Some(derived) = collect_sret_derived(f, sret) else { return false };
    let (escaped, slots) = AliasInfo::slots(f);
    let ns = f.slots.len();
    if escaped.count() == ns {
        return false;
    }
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    #[derive(Copy, Clone)]
    struct SretCopyOut {
        block: Block,
        pos: usize,
        inst: Inst,
        off: i64,
        len: u64,
    }
    let mut copy_outs: Vec<SmallVec<[SretCopyOut; 2]>> = vec![SmallVec::new(); ns];
    let mut writes: Vec<SmallVec<[(Block, usize, Inst); 8]>> = vec![SmallVec::new(); ns];
    let mut bad = BitSet::new(ns);
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            match *f.inst(i) {
                InstData::StackAddr { .. }
                | InstData::Lifetime { .. }
                | InstData::Unary { op: UnaryOp::NonNull, .. }
                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
                InstData::Load { addr, .. } => {
                    if let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::Store { flags, value, addr, .. } => {
                    if let Some(s) = slot_of(f, value) {
                        bad.insert(s.index());
                    }
                    if let Some(s) = slot_of(f, addr) {
                        if flags.contains(MemFlags::VOLATILE) {
                            bad.insert(s.index());
                        } else {
                            writes[s.index()].push((b, k, i));
                        }
                    }
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    if let Some(sl) = slot_of(f, n) {
                        bad.insert(sl.index());
                    }
                    if let Some(sd) = slot_of(f, d) {
                        if !matches!(kind, MemOpKind::Copy | MemOpKind::Set)
                            || const_len(f, n).is_none()
                            || (kind == MemOpKind::Copy
                                && (slot_of(f, s) == Some(sd) || derived[f.resolve(s).index()]))
                        {
                            bad.insert(sd.index());
                        } else {
                            writes[sd.index()].push((b, k, i));
                        }
                    }
                    if kind != MemOpKind::Set && let Some(ss) = slot_of(f, s) {
                        if kind == MemOpKind::Copy
                            && let Some(len) = const_len(f, n)
                            && decompose(f, s, 0) == (Base::Slot(ss), 0)
                            && let (Base::Val(v), off) = decompose(f, d, 0)
                            && v == sret
                            && off >= 0
                            && i32::try_from(off).is_ok()
                            && len <= u64::from(f.slots[ss.index()].size)
                        {
                            copy_outs[ss.index()].push(SretCopyOut { block: b, pos: k, inst: i, off, len });
                        } else {
                            bad.insert(ss.index());
                        }
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| {
                        if let Some(s) = slot_of(f, v) {
                            bad.insert(s.index());
                        }
                    });
                }
            }
        }
    }
    let ana = crate::util::analyses_rpo(f);
    let cfg = &ana.cfg;
    let nb = f.blocks.len();
    'slot: for si in 0..ns {
        if bad.contains(si) || copy_outs[si].is_empty() || writes[si].is_empty() {
            continue;
        }
        let ss = StackSlot(si as u32);
        let SretCopyOut { off, len, .. } = copy_outs[si][0];
        if !copy_outs[si].iter().all(|c| c.off == off && c.len == len) {
            continue;
        }
        // Every write to `ss` must lie strictly inside `[0, len)` with `i32` offset.
        for &(_, _, wi) in &writes[si] {
            let (woff, wlen) = match *f.inst(wi) {
                InstData::Store { value, addr, offset, .. } => {
                    let (Base::Slot(x), o) = decompose(f, addr, offset as i64) else { continue 'slot };
                    if x != ss {
                        continue 'slot;
                    }
                    (o, u64::from(f.value_type(value).bytes()))
                }
                InstData::MemOp { args: [d, _, n], .. } => {
                    let (Base::Slot(x), o) = decompose(f, d, 0) else { continue 'slot };
                    let Some(l) = const_len(f, n) else { continue 'slot };
                    if x != ss {
                        continue 'slot;
                    }
                    (o, l)
                }
                _ => continue 'slot,
            };
            if woff < 0 || i32::try_from(woff).is_err() || (woff as u64).checked_add(wlen).is_none_or(|e| e > len) {
                continue 'slot;
            }
        }
        // Map each block to its single `copy_out` position (reject multiple copy_outs in one block).
        let mut copy_pos = vec![usize::MAX; nb];
        for c in &copy_outs[si] {
            if copy_pos[c.block.index()] != usize::MAX {
                continue 'slot;
            }
            copy_pos[c.block.index()] = c.pos;
        }
        let mut first_write = vec![usize::MAX; nb];
        let mut write_blocks: SmallVec<[Block; 8]> = SmallVec::new();
        for &(wb, wk, _) in &writes[si] {
            if copy_pos[wb.index()] != usize::MAX && wk >= copy_pos[wb.index()] {
                continue 'slot;
            }
            if first_write[wb.index()] == usize::MAX {
                first_write[wb.index()] = wk;
                write_blocks.push(wb);
            } else if wk < first_write[wb.index()] {
                first_write[wb.index()] = wk;
            }
        }
        // No instruction anywhere in `f` (except `copy_outs[si]`) may touch `sret`
        // overlapping `[off, off + len)`.
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if copy_outs[si].iter().any(|c| c.inst == i) {
                    continue;
                }
                if sret_access_overlaps(f, i, &derived, sret, off, len) {
                    continue 'slot;
                }
            }
        }
        // No write to `ss` and no other `copy_out` may be reachable AFTER any `copy_out`.
        {
            let mut seen = vec![false; nb];
            let mut stack: SmallVec<[Block; 16]> = SmallVec::new();
            for c in &copy_outs[si] {
                for &succ in cfg.succs(c.block) {
                    if !seen[succ.index()] {
                        seen[succ.index()] = true;
                        stack.push(succ);
                    }
                }
            }
            let mut budget = 128usize;
            while let Some(u) = stack.pop() {
                if budget == 0 || first_write[u.index()] != usize::MAX || copy_pos[u.index()] != usize::MAX {
                    continue 'slot;
                }
                budget -= 1;
                for &succ in cfg.succs(u) {
                    if !seen[succ.index()] {
                        seen[succ.index()] = true;
                        stack.push(succ);
                    }
                }
            }
        }
        // Must-reach-`copy_out` DAG check (`T4_3_merge_sret_multi_exit_sound`, `C4_2`, `C4_4`):
        // from every block writing `ss`, every normal CFG path must hit a `copy_out`
        // without cycling, entering a local landing pad (`Invoke`), trapping, or
        // returning. Plain `Call`s may unwind out of `f`; under Rust's `StructReturn`
        // `noalias` + `dead_on_unwind` contract, unwinding leaves `sret` unobservable.
        let is_bad_mid = |i: Inst| {
            matches!(
                f.inst(i),
                InstData::Invoke { .. } | InstData::Trap { .. } | InstData::Return { .. }
            )
        };
        let mut state = vec![0u8; nb]; // 0 = unvisited, 1 = on stack, 2 = verified
        let mut visited = 0usize;
        fn dfs_must_copy(
            f: &Function,
            cfg: &forge_ir::analysis::Cfg,
            copy_pos: &[usize],
            is_bad_mid: &impl Fn(Inst) -> bool,
            state: &mut [u8],
            visited: &mut usize,
            u: Block,
        ) -> bool {
            let ui = u.index();
            if state[ui] == 2 {
                return true;
            }
            if state[ui] == 1 || *visited >= 64 {
                return false;
            }
            *visited += 1;
            state[ui] = 1;
            let insts = f.block_insts(u);
            if copy_pos[ui] != usize::MAX {
                if insts[..copy_pos[ui]].iter().any(|&i| is_bad_mid(i)) {
                    return false;
                }
                state[ui] = 2;
                return true;
            }
            if insts.iter().any(|&i| is_bad_mid(i)) {
                return false;
            }
            let succs = cfg.succs(u);
            if succs.is_empty() {
                return false;
            }
            for &s in succs {
                if !dfs_must_copy(f, cfg, copy_pos, is_bad_mid, state, visited, s) {
                    return false;
                }
            }
            state[ui] = 2;
            true
        }
        for &wb in &write_blocks {
            let wi = wb.index();
            let insts = f.block_insts(wb);
            if copy_pos[wi] != usize::MAX {
                if insts[first_write[wi] + 1..copy_pos[wi]].iter().any(|&i| is_bad_mid(i)) {
                    continue 'slot;
                }
                continue;
            }
            if insts[first_write[wi] + 1..].iter().any(|&i| is_bad_mid(i)) {
                continue 'slot;
            }
            let succs = cfg.succs(wb);
            if succs.is_empty() {
                continue 'slot;
            }
            state[wi] = 1;
            for &s in succs {
                if !dfs_must_copy(f, cfg, &copy_pos, &is_bad_mid, &mut state, &mut visited, s) {
                    continue 'slot;
                }
            }
            state[wi] = 2;
        }
        // Commit: materialize `sret + off` in `entry`, rewrite all writes to `ss`,
        // delete all `copy_outs[si]`, and drop lifetimes of `ss`.
        let ptr_ty = f.ptr_ty();
        let sret_off = if off == 0 {
            sret
        } else {
            let (ki, kv) = make1(f, InstData::Iconst { ty: ptr_ty, imm: off }, ptr_ty);
            let (pi, pv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [sret, kv] }, ptr_ty);
            let old = std::mem::take(&mut f.blocks[entry.index()].insts);
            let mut new = Vec::with_capacity(old.len() + 2);
            new.push(ki);
            new.push(pi);
            new.extend(old);
            f.blocks[entry.index()].insts = new;
            pv
        };
        let mut insert_before: rustc_hash::FxHashMap<Inst, SmallVec<[Inst; 2]>> = rustc_hash::FxHashMap::default();
        let mut touched_blocks: SmallVec<[Block; 8]> = SmallVec::new();
        for &(wb, _, wi) in &writes[si] {
            match *f.inst(wi) {
                InstData::Store { flags, value, addr, offset } => {
                    let (_, woff) = decompose(f, addr, offset as i64);
                    let flags = flags
                        .without(MemFlags::STACK)
                        .without(MemFlags::ALIGNED)
                        .without(MemFlags::ALIGN16);
                    f.insts[wi.index()] = InstData::Store { flags, value, addr: sret_off, offset: woff as i32 };
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    let (_, woff) = decompose(f, d, 0);
                    let dst_ptr = if woff == 0 {
                        sret_off
                    } else {
                        let (ki, kv) = make1(f, InstData::Iconst { ty: ptr_ty, imm: woff }, ptr_ty);
                        let (pi, pv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [sret_off, kv] }, ptr_ty);
                        let ent = insert_before.entry(wi).or_default();
                        ent.push(ki);
                        ent.push(pi);
                        if !touched_blocks.contains(&wb) {
                            touched_blocks.push(wb);
                        }
                        pv
                    };
                    f.insts[wi.index()] = InstData::MemOp { kind, args: [dst_ptr, s, n] };
                }
                _ => unreachable!(),
            }
        }
        let mut removed: SmallVec<[Inst; 4]> = SmallVec::new();
        for c in &copy_outs[si] {
            removed.push(c.inst);
            if !touched_blocks.contains(&c.block) {
                touched_blocks.push(c.block);
            }
        }
        for b in touched_blocks {
            let old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut new = Vec::with_capacity(old.len() + 4);
            for i in old {
                if removed.contains(&i) {
                    continue;
                }
                if let Some(ins) = insert_before.get(&i) {
                    new.extend(ins.iter().copied());
                }
                new.push(i);
            }
            f.blocks[b.index()].insts = new;
        }
        crate::util::drop_lifetimes_where(f, |s| s == ss);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const FILL: &str = r#"
data @out local data align 8 zero 80
func @fill(i64, i8, i64) -> i64 local {
  ss0 = slot 80 align 8
block0(out: i64, byte: i8, path: i64):
  tmp = stack_addr ss0
  middle = stack_addr ss0+8
  len = iconst.i64 64
  marker = iconst.i64 42
  store marker, tmp
  memset middle, byte, len
  brif path, block1, block2
block1:
  store marker, out+8
  jump block2
block2:
  old = load.i64 out+8
  store marker, tmp+8
  store marker, tmp+72
  size = iconst.i64 80
  memcpy out, tmp, size
  new = load.i64 out+8
  r = bxor old, new
  return r
}
func @drive(i8, i64) -> i64 export {
block0(byte: i8, path: i64):
  out = symbol_addr @out
  result = call @fill(out, byte, path)
  return result
}
"#;

    fn optimize(source: &str) -> (Module, Module, bool) {
        optimize_func(source, "fill")
    }

    fn optimize_func(source: &str, name: &str) -> (Module, Module, bool) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
        let id = optimized.decls.func_by_name(name).unwrap();
        let changed = crate::run_pass("memcpyopt", optimized.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized, changed)
    }

    fn optimize_func_attrs(
        source: &str,
        name: &str,
        setup: impl FnOnce(&Module, &crate::fnattr::Summaries),
    ) -> (Module, Module, bool) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let table = crate::fnattr::Summaries::new(&optimized.decls);
        setup(&optimized, &table);
        let cx = PassCtx {
            decls: &optimized.decls,
            level: crate::OptLevel::O2,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        let id = optimized.decls.func_by_name(name).unwrap();
        let changed = crate::run_pass("memcpyopt", optimized.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized, changed)
    }

    const LOOP_COPY: &str = r#"
func @loop_copy(i64) -> i64 local {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  five = iconst.i64 5
  eight = iconst.i64 8
  tmp = stack_addr ss0
  jump block1(zero)
block1(i: i64):
  off = imul i, eight
  addr = iadd tmp, off
  store i, addr
  next = iadd i, one
  more = icmp ult next, five
  brif more, block1(next), block2
block2:
  size = iconst.i64 256
  dst = stack_addr ss1
  src = stack_addr ss0
  memcpy dst, src, size
  a = load.i64 dst
  b = load.i64 dst+8
  r = iadd a, b
  return r
}
func @driver(i64) -> i64 export {
block0(seed: i64):
  r = call @loop_copy(seed)
  return r
}
"#;

    fn copies(m: &Module, name: &str) -> usize {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        f.layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. }))
            .count()
    }

    #[test]
    fn a_slot_built_in_a_loop_and_copied_out_is_one_slot() {
        let (original, optimized, changed) = optimize_func(LOOP_COPY, "loop_copy");
        assert!(changed);
        assert_eq!(copies(&optimized, "loop_copy"), 0, "the copy out of the loop-built slot goes");
        let f = optimized.body(optimized.decls.func_by_name("loop_copy").unwrap()).unwrap();
        assert_eq!(f.slots[0].size, 0, "the temporary slot takes no frame space");
        assert_eq!(f.slots[1].size, 256);
        // Every address that named the temporary now names the destination.
        assert!(f.layout_insts().all(|(_, i)| !matches!(f.inst(i), InstData::StackAddr { slot, .. } if slot.index() == 0)));
        let driver = original.decls.func_by_name("driver").unwrap();
        for seed in [0i64, 1, 0x7fff_ffff] {
            let args = [Val::i64(seed)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn a_loop_built_slot_read_after_the_copy_stays_separate() {
        let source = LOOP_COPY.replace(
            "  r = iadd a, b\n  return r",
            "  r = iadd a, b\n  old = load.i64 src\n  s = iadd r, old\n  return s",
        );
        let (_, optimized, _) = optimize_func(&source, "loop_copy");
        assert_eq!(copies(&optimized, "loop_copy"), 1, "the source is live after the copy");
    }

    const CYCLIC_COPY: &str = r#"
func @cyclic_copy(i64) -> i64 local {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  seven = iconst.i64 7
  nine = iconst.i64 9
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  size = iconst.i64 256
  jump block0b(zero)
block0b(j: i64):
  brif j, block0c, block0d
block0c:
  store seven, s
  jump block0d
block0d:
  nnext = iadd j, one
  nmore = icmp ult nnext, two
  brif nmore, block0b(nnext), block1(zero)
block1(i: i64):
  memcpy d, s, size
  result = load.i64 d
  store nine, d
  next = iadd i, one
  more = icmp ult next, two
  brif more, block1(next), block2(result)
block2(last: i64):
  return last
}
func @cyclic_driver(i64) -> i64 export {
block0(seed: i64):
  r = call @cyclic_copy(seed)
  return r
}
"#;

    #[test]
    fn a_copy_in_a_cycle_stays_separate() {
        let (original, optimized, _) = optimize_func(CYCLIC_COPY, "cyclic_copy");
        let driver = original.decls.func_by_name("cyclic_driver").unwrap();
        for seed in [0i64, 3] {
            let args = [Val::i64(seed)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert_eq!(before.result, Ok(vec![Val::i64(7)]));
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
        assert_eq!(copies(&optimized, "cyclic_copy"), 1, "the copy runs again every turn and restores D");
    }

    const IDENTITY: &str = r#"
func @identity(i64) -> i64 local {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  seven = iconst.i64 7
  zero = iconst.i64 0
  one = iconst.i64 1
  size = iconst.i64 256
  store seven, s
  memcpy d, s, size
  same = icmp eq s, d
  r = select same, one, zero
  return r
}
func @identity_driver(i64) -> i64 export {
block0(seed: i64):
  r = call @identity(seed)
  return r
}
"#;

    const SELECT_IDENTITY: &str = r#"
func @select_identity(i64) -> i64 local {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  seven = iconst.i64 7
  zero = iconst.i64 0
  one = iconst.i64 1
  size = iconst.i64 256
  store seven, s
  memcpy d, s, size
  t = icmp eq zero, zero
  sel = select t, s, d
  same = icmp eq sel, d
  r = select same, one, zero
  return r
}
func @select_driver(i64) -> i64 export {
block0(seed: i64):
  r = call @select_identity(seed)
  return r
}
"#;

    #[test]
    fn selecting_between_the_slots_keeps_them_separate() {
        let (original, optimized, _) = optimize_func(SELECT_IDENTITY, "select_identity");
        assert_eq!(copies(&optimized, "select_identity"), 1, "a selected address can be compared later");
        let driver = original.decls.func_by_name("select_driver").unwrap();
        let before = run_outcome(&original, driver, &[Val::i64(0)], 1000);
        assert_eq!(before.result, Ok(vec![Val::i64(0)]));
        check_refines(&before, &run_outcome(&optimized, driver, &[Val::i64(0)], 1000)).unwrap();
    }

    #[test]
    fn comparing_the_slots_keeps_them_separate() {
        let (original, optimized, _) = optimize_func(IDENTITY, "identity");
        assert_eq!(copies(&optimized, "identity"), 1, "merging would change the addresses' identity");
        let driver = original.decls.func_by_name("identity_driver").unwrap();
        let before = run_outcome(&original, driver, &[Val::i64(0)], 1000);
        assert_eq!(before.result, Ok(vec![Val::i64(0)]));
        check_refines(&before, &run_outcome(&optimized, driver, &[Val::i64(0)], 1000)).unwrap();
    }

    /// Builds 40 bytes in a temporary on two branches and in a loop, and
    /// copies them out on both ways to return, one of which then reads and
    /// writes the result. `HEAD`: the attributes of `@build`. `EARLY`, `LATE`:
    /// extra code before the branch and after the first copy.
    const RETURN_SLOT: &str = r#"
data @out local data align 16 zero 48
func @build(i64 sret, i64) local {
HEAD
  ss0 = slot 40 align ALIGN
block0(ret: i64, n: i64):
  tmp = stack_addr ss0
  third = stack_addr ss0+16
  size = iconst.i64 40
  zero = iconst.i64 0
  one = iconst.i64 1
  eight = iconst.i64 8
  three = iconst.i64 3
  store notrap aligned stack n, tmp
EARLY
  brif n, block1(zero), block3
block1(i: i64):
  off = imul i, eight
  at = iadd third, off
  store notrap aligned stack i, at
  next = iadd i, one
  more = icmp ult next, three
  brif more, block2, block4
block2:
  jump block1(next)
block3:
  store notrap aligned stack one, third
  memcpy ret, tmp, size
  return
block4:
  store notrap aligned stack eight, tmp+8
  memcpy ret, tmp, size
  first = load.i64 notrap ret
  sum = iadd first, one
  store notrap sum, ret
LATE
  return
}
func @drive(i64) -> i64 export {
block0(n: i64):
  out = symbol_addr @out
  call @build(out, n)
  r = load.i64 out
  return r
}
"#;

    fn return_slot_source(head: &str, align: u32, early: &str, late: &str) -> String {
        RETURN_SLOT
            .replace("HEAD", head)
            .replace("ALIGN", &align.to_string())
            .replace("EARLY", early)
            .replace("LATE", late)
    }

    /// The copies left in `@build`, checked to return what it returned.
    fn return_slot(head: &str, align: u32, early: &str, late: &str) -> usize {
        let source = return_slot_source(head, align, early, late);
        let (original, optimized, _) = optimize_func(&source, "build");
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 77] {
            let args = [Val::i64(n)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert_eq!(before.result, Ok(vec![Val::i64(if n == 0 { 0 } else { n + 1 })]));
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
        copies(&optimized, "build")
    }

    const RETURN_ATTRS: &str = "  deref_args 0 40\n  noalias_args 0";

    #[test]
    fn a_result_is_built_in_the_return_slot() {
        assert_eq!(return_slot(RETURN_ATTRS, 8, "", ""), 0, "both copies go");
        let (_, optimized, _) = optimize_func(&return_slot_source(RETURN_ATTRS, 8, "", ""), "build");
        let f = optimized.body(optimized.decls.func_by_name("build").unwrap()).unwrap();
        assert_eq!(f.slots[0].size, 0, "the temporary takes no frame space");
        for (_, i) in f.layout_insts() {
            if let InstData::Load { flags, .. } | InstData::Store { flags, .. } = *f.inst(i) {
                assert!(!flags.contains(MemFlags::STACK), "the caller's memory is not a slot of this function");
            }
        }
    }

    #[test]
    fn a_return_slot_that_is_not_ours_alone_is_written_at_the_copy() {
        for (what, head, align, early, late, left) in [
            ("may alias", "  deref_args 0 40", 8, "", "", 2),
            ("size not known", "  noalias_args 0", 8, "", "", 2),
            ("smaller than the temporary", "  deref_args 0 32\n  noalias_args 0", 8, "", "", 2),
            ("temporary more aligned", RETURN_ATTRS, 16, "", "", 2),
            ("written before the copy", RETURN_ATTRS, 8, "  store notrap one, ret+8", "", 2),
            (
                "temporary written after the copy",
                RETURN_ATTRS,
                8,
                "",
                "  store notrap zero, tmp\n  again = load.i64 tmp+8\n  store notrap again, ret+8",
                2,
            ),
            (
                "address of the temporary compared",
                RETURN_ATTRS,
                8,
                "  same = icmp eq tmp, ret\n  sv = uext.i64 same\n  store notrap sv, tmp+8",
                "",
                2,
            ),
            (
                "distance between the two taken",
                RETURN_ATTRS,
                8,
                "  far = isub tmp, ret\n  same = icmp eq far, zero\n  sv = uext.i64 same\n  store notrap sv, tmp+8",
                "",
                2,
            ),
        ] {
            assert_eq!(return_slot(head, align, early, late), left, "{what}");
        }
    }

    /// One way out copies the temporary whole, the other only a part of it,
    /// to another place of the return slot: in one slot that copy would
    /// overlap itself.
    #[test]
    fn a_partial_copy_out_keeps_the_temporary() {
        let source = return_slot_source(RETURN_ATTRS, 8, "", "").replace(
            "  store notrap aligned stack one, third\n  memcpy ret, tmp, size\n  return\n",
            "  store notrap aligned stack one, tmp+8\n  part = iconst.i64 32\n  at8 = iadd ret, eight\n  memcpy at8, tmp, part\n  store notrap zero, ret\n  return\n",
        );
        assert_eq!(source.matches("memcpy").count(), 2);
        let (original, optimized, _) = optimize_func(&source, "build");
        let f = optimized.body(optimized.decls.func_by_name("build").unwrap()).unwrap();
        assert_eq!(f.slots[0].size, 40, "the temporary stays");
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0i64, 5] {
            let before = run_outcome(&original, driver, &[Val::i64(n)], 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &[Val::i64(n)], 1000)).unwrap();
        }
    }

    /// A callee that gets the temporary's address may need its alignment,
    /// which the return slot need not have: only x86-64 does without.
    #[test]
    fn a_temporary_lent_to_a_call_is_the_return_slot_on_x86_64() {
        let callee = "func @touch(i64) local {\nblock0(p: i64):\n  x = load.i64 p\n  store x, p+8\n  return\n}\n";
        for (x86_64, align, left) in [(true, 8, 0), (false, 8, 2), (false, 1, 0)] {
            let source = format!("{callee}{}", return_slot_source(RETURN_ATTRS, align, "  call @touch(tmp)", ""));
            let mut original = parse_module(&source).unwrap();
            original.decls.x86_64 = x86_64;
            let mut optimized = original.clone();
            let table = crate::fnattr::Summaries::new(&optimized.decls);
            let touch = optimized.decls.func_by_name("touch").unwrap();
            table.set(touch, crate::fnattr::Summary { nocapture: 1, ..Default::default() });
            let cx = PassCtx {
                decls: &optimized.decls,
                level: crate::OptLevel::O2,
                attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
            };
            let build = optimized.decls.func_by_name("build").unwrap();
            crate::run_pass("memcpyopt", optimized.bodies[build.index()].as_mut().unwrap(), &cx);
            verify_module(&optimized).unwrap();
            assert_eq!(copies(&optimized, "build"), left, "x86_64: {x86_64}, align {align}");
            let driver = original.decls.func_by_name("drive").unwrap();
            for n in [0i64, 5] {
                let before = run_outcome(&original, driver, &[Val::i64(n)], 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &[Val::i64(n)], 1000)).unwrap();
            }
        }
    }

    const NOCAPTURE: &str = r#"
func @touch(i64) -> i64 local {
block0(p: i64):
  x = load.i64 p
  return x
}
func @nocap(i64) -> i64 local {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  seven = iconst.i64 7
  size = iconst.i64 256
  store seven, s
  touched = call @touch(s)
  memcpy d, s, size
  a = load.i64 d
  return a
}
func @nocap_driver(i64) -> i64 export {
block0(seed: i64):
  r = call @nocap(seed)
  return r
}
"#;

    #[test]
    fn only_a_nocapture_call_leaves_the_source_unkept() {
        let (original, optimized, _) = optimize_func_attrs(NOCAPTURE, "nocap", |m, table| {
            let touch = m.decls.func_by_name("touch").unwrap();
            table.set(
                touch,
                crate::fnattr::Summary {
                    no_write: true,
                    nocapture: 1,
                    readonly: 1,
                    ..Default::default()
                },
            );
        });
        assert_eq!(copies(&optimized, "nocap"), 0, "the source's address is not kept by the call");
        let driver = original.decls.func_by_name("nocap_driver").unwrap();
        for seed in [0i64, 2] {
            let args = [Val::i64(seed)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert_eq!(before.result, Ok(vec![Val::i64(7)]));
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
        let (_, opaque, _) = optimize_func(NOCAPTURE, "nocap");
        assert_eq!(copies(&opaque, "nocap"), 1, "an opaque call may keep the address");
    }

    #[test]
    fn lifetime_markers_do_not_block_the_merge() {
        let source = LOOP_COPY
            .replace("  tmp = stack_addr ss0", "  lifetime_start ss0\n  tmp = stack_addr ss0")
            .replace("  dst = stack_addr ss1", "  lifetime_start ss1\n  dst = stack_addr ss1")
            .replace("  r = iadd a, b", "  lifetime_end ss0\n  lifetime_end ss1\n  r = iadd a, b");
        let (original, optimized, _) = optimize_func(&source, "loop_copy");
        assert_eq!(copies(&optimized, "loop_copy"), 0);
        let driver = original.decls.func_by_name("driver").unwrap();
        for seed in [0i64, 1] {
            let args = [Val::i64(seed)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
    }

    fn attrs_with_touch(source: &str, name: &str) -> (Module, Module, bool) {
        optimize_func_attrs(source, name, |m, table| {
            let touch = m.decls.func_by_name("touch").unwrap();
            table.set(touch, crate::fnattr::Summary { no_write: true, nocapture: 1, readonly: 1, ..Default::default() });
        })
    }

    /// `LOOP_COPY` with lifetime markers on the chosen slots and a
    /// `nocapture` call on the destination (or a derived destination
    /// address) after the copy.
    fn scoped_loop_copy(src_scoped: bool, dst_scoped: bool, derived: bool) -> String {
        let mut s = LOOP_COPY.to_string();
        if src_scoped {
            s = s.replace("  tmp = stack_addr ss0", "  lifetime_start ss0\n  tmp = stack_addr ss0");
        }
        if dst_scoped {
            s = s.replace("  dst = stack_addr ss1", "  lifetime_start ss1\n  dst = stack_addr ss1");
        }
        let call = if derived {
            "  dp = iadd dst, eight\n  after = call @touch(dp)\n"
        } else {
            "  after = call @touch(dst)\n"
        };
        s = s.replace("  memcpy dst, src, size\n", &format!("  memcpy dst, src, size\n{call}"));
        let mut ends = String::new();
        if src_scoped {
            ends.push_str("  lifetime_end ss0\n");
        }
        if dst_scoped {
            ends.push_str("  lifetime_end ss1\n");
        }
        s = s.replace("  r = iadd a, b", &format!("{ends}  r = iadd a, b"));
        s.replace(
            "func @driver",
            "func @touch(i64) -> i64 local {\nblock0(p: i64):\n  x = load.i64 p\n  return x\n}\nfunc @driver",
        )
    }

    fn lifetime_slots(m: &Module, name: &str) -> Vec<(usize, LifetimeKind)> {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let mut markers = Vec::new();
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Lifetime { kind, slot } = *f.inst(i) {
                    markers.push((slot.index(), kind));
                }
            }
        }
        markers
    }

    /// Backend slot coloring keeps a scoped, call-exposed slot live from its
    /// markers, so a sequential scope's frame is reused. Merging drops them
    /// and makes the slot live from its `StackAddr` onward: skip when either
    /// operand is scoped and a call can see either address.
    #[test]
    fn scoped_copies_exposed_to_a_nocapture_call_stay_separate() {
        for (src_scoped, dst_scoped, derived) in
            [(true, true, false), (true, false, false), (false, true, false), (true, true, true)]
        {
            let source = scoped_loop_copy(src_scoped, dst_scoped, derived);
            let (original, optimized, _) = attrs_with_touch(&source, "loop_copy");
            let what = format!("src={src_scoped} dst={dst_scoped} derived={derived}");
            assert_eq!(copies(&optimized, "loop_copy"), 1, "the copy stays: {what}");
            let before_markers = lifetime_slots(&original, "loop_copy");
            assert!(!before_markers.is_empty(), "scoped case has markers: {what}");
            let after_markers = lifetime_slots(&optimized, "loop_copy");
            assert!(!after_markers.is_empty(), "markers stay: {what}");
            assert_eq!(after_markers, before_markers, "markers stay in order: {what}");
            let driver = original.decls.func_by_name("driver").unwrap();
            let args = [Val::i64(1)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert!(before.result.is_ok(), "{what}");
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
    }

    /// The same loop-built copy without markers still merges: the guard is
    /// only about scoped slots.
    #[test]
    fn unscoped_loop_copies_exposed_to_a_nocapture_call_still_merge() {
        for derived in [false, true] {
            let source = scoped_loop_copy(false, false, derived);
            let (original, optimized, _) = attrs_with_touch(&source, "loop_copy");
            assert_eq!(copies(&optimized, "loop_copy"), 0, "unscoped copy merges (derived={derived})");
            let driver = original.decls.func_by_name("driver").unwrap();
            let args = [Val::i64(1)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
    }

    const VOLATILE_COPY: &str = r#"
func @volatile_copy(i64) -> i64 local {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(seed: i64):
  s = stack_addr ss0
  d = stack_addr ss1
  seven = iconst.i64 7
  size = iconst.i64 256
  store volatile seven, s
  atomic_store seqcst seven, s
  memcpy d, s, size
  a = load.i64 d
  return a
}
func @volatile_driver(i64) -> i64 export {
block0(seed: i64):
  r = call @volatile_copy(seed)
  return r
}
"#;

    #[test]
    fn volatile_and_atomic_writes_before_the_copy_still_merge() {
        let (original, optimized, _) = optimize_func(VOLATILE_COPY, "volatile_copy");
        assert_eq!(copies(&optimized, "volatile_copy"), 0);
        let driver = original.decls.func_by_name("volatile_driver").unwrap();
        let before = run_outcome(&original, driver, &[Val::i64(0)], 1000);
        assert_eq!(before.result, Ok(vec![Val::i64(7)]));
        check_refines(&before, &run_outcome(&optimized, driver, &[Val::i64(0)], 1000)).unwrap();
    }

    #[test]
    fn unreachable_uses_do_not_block_the_merge() {
        let source = LOOP_COPY.replace(
            "  return r\n}\nfunc @driver",
            "  return r\nblock9:\n  dead_s = load.i64 src\n  dead_d = load.i64 dst\n  jump block9\n}\nfunc @driver",
        );
        let (original, optimized, _) = optimize_func(&source, "loop_copy");
        assert_eq!(copies(&optimized, "loop_copy"), 0);
        let driver = original.decls.func_by_name("driver").unwrap();
        let args = [Val::i64(1)];
        let before = run_outcome(&original, driver, &args, 1000);
        assert!(before.result.is_ok());
        check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
    }

    #[test]
    fn a_small_loop_built_copy_is_left_to_slot_coloring() {
        let source = LOOP_COPY
            .replace("slot 256", "slot 128")
            .replace("iconst.i64 256", "iconst.i64 128");
        let (_, optimized, _) = optimize_func(&source, "loop_copy");
        let f = optimized.body(optimized.decls.func_by_name("loop_copy").unwrap()).unwrap();
        assert_eq!(f.slots[0].size, 128, "the temporary keeps its slot below the threshold");
        assert_eq!(copies(&optimized, "loop_copy"), 1);
    }

    #[test]
    fn a_destination_read_before_the_copy_stays_separate() {
        let source = LOOP_COPY.replace(
            "  dst = stack_addr ss1\n",
            "  dst = stack_addr ss1\n  early = load.i64 dst\n",
        );
        let (_, optimized, _) = optimize_func(&source, "loop_copy");
        assert_eq!(copies(&optimized, "loop_copy"), 1, "the destination is live before the copy");
    }

    #[test]
    fn fill_moves_to_copy_after_destination_accesses() {
        let (original, optimized, changed) = optimize(FILL);
        assert!(changed);
        let id = optimized.decls.func_by_name("fill").unwrap();
        let f = optimized.body(id).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })));
        let (block, _) = f.layout_insts().find(|&(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })).unwrap();
        assert_eq!(block, Block::new(2));
        let driver = original.decls.func_by_name("drive").unwrap();
        for path in [0, 1] {
            for byte in [0, 0x6b, 0xff] {
                let args = [Val::new(Type::I8, byte), Val::i64(path)];
                let before = run_outcome(&original, driver, &args, 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn a_store_the_copy_leaves_behind_goes_and_the_slot_is_built_in_place() {
        // `[x; 64]` in its builder, next to the count of elements written.
        let builder = FILL
            .replace("middle = stack_addr ss0+8", "middle = stack_addr ss0")
            .replace("  store marker, tmp\n", "")
            .replace("  store marker, tmp+8\n", "")
            .replace("size = iconst.i64 80", "size = iconst.i64 64");
        let counts = |m: &Module| {
            let f = m.body(m.decls.func_by_name("fill").unwrap()).unwrap();
            let n = |op| f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count();
            (n("memset"), n("memcpy"), n("store"))
        };
        let same = |original: &Module, optimized: &Module| {
            let driver = original.decls.func_by_name("drive").unwrap();
            for path in [0, 1] {
                let args = [Val::new(Type::I8, 0x6b), Val::i64(path)];
                let before = run_outcome(original, driver, &args, 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(optimized, driver, &args, 1000)).unwrap();
            }
        };
        let (original, optimized, changed) = optimize(&builder);
        assert!(changed);
        // The fill writes `out`; the store to `tmp+72` is gone with the slot.
        assert_eq!(counts(&optimized), (1, 0, 1));
        same(&original, &optimized);
        // Stores only: the one in the copy moves, the other goes.
        let stores = builder.replace("  memset middle, byte, len\n", "  store marker, tmp+8\n");
        let (original, optimized, changed) = optimize(&stores);
        assert!(changed);
        assert_eq!(counts(&optimized), (0, 0, 2));
        same(&original, &optimized);
        // A store across the end of the copy, a load of what is left behind.
        for kept in [builder.replace("store marker, tmp+72", "store marker, tmp+60"), builder.replace("new = load.i64 out+8", "new = load.i64 tmp+72")] {
            let (original, optimized, _) = optimize(&kept);
            assert_eq!(counts(&optimized), (1, 1, 2));
            same(&original, &optimized);
        }
    }

    #[test]
    fn fill_keeps_copy_with_extra_reads_partial_ranges_or_ordered_accesses() {
        for (index, source) in [
            FILL.replace("old = load.i64 out+8", "old = load.i64 tmp+8"),
            FILL.replace("size = iconst.i64 80", "size = iconst.i64 60"),
            FILL.replace("  memset middle, byte, len\n", "").replace("block1:\n", "block1:\n  memset middle, byte, len\n"),
            FILL.replace("store marker, tmp+72", "store volatile marker, tmp+72"),
            FILL.replace("memcpy out, tmp, size", "memmove middle, tmp, len"),
        ].into_iter().enumerate() {
            let (original, optimized, _) = optimize(&source);
            let f = optimized.body(optimized.decls.func_by_name("fill").unwrap()).unwrap();
            let kind = if index == 4 { MemOpKind::Move } else { MemOpKind::Copy };
            assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: k, .. } if *k == kind)), "{f}");
            let driver = original.decls.func_by_name("drive").unwrap();
            let args = [Val::new(Type::I8, 0x6b), Val::i64(1)];
            let before = run_outcome(&original, driver, &args, 1000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn forwarding_stops_at_a_sync_barrier() {
        // Another thread may write `src` and release it to us: after the
        // acquire load (or a fence), `src` can read a newer value than the
        // copy made before it holds.
        for barrier in ["a = atomic_load.i64 acquire v0", "a = atomic_load.i64 seqcst v0", "fence acquire"] {
            let src = format!(r#"
func @f(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64):
  p = stack_addr ss0
  eight = iconst.i64 8
  memcpy p, v0, eight
  {barrier}
  v = load.i64 p
  r = iadd v, v1
  return r
}}
"#);
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_pass("memcpyopt", m.bodies[id.index()].as_mut().unwrap(), &cx);
            let f = m.body(id).unwrap();
            let slot = f.layout_insts().find_map(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. }).then_some(f.first_result(i))).unwrap();
            let load = f.layout_insts().find_map(|(_, i)| matches!(f.inst(i), InstData::Load { .. }).then_some(i)).unwrap();
            let InstData::Load { addr, .. } = *f.inst(load) else { unreachable!() };
            assert_eq!(f.resolve(addr), slot, "{barrier}: the load reads the copy, not its source:\n{f}");
        }
    }

    #[test]
    fn in_place_build_stops_at_a_sync_barrier() {
        // The copy into the slot cannot move past the acquire: the source may
        // hold a value another thread released to us after it.
        let src = r#"
func @f(i64) -> i64 local {
  ss0 = slot 8 align 8
block0(src: i64):
  p = stack_addr ss0
  eight = iconst.i64 8
  k = iconst.i64 1024
  out = iadd src, k
  memcpy p, src, eight
  a = atomic_load.i64 acquire src
  memcpy out, p, eight
  v = load.i64 out
  r = iadd v, a
  return r
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("memcpyopt", m.bodies[id.index()].as_mut().unwrap(), &cx);
        let f = m.body(id).unwrap();
        let order: Vec<Inst> = f.layout_insts().map(|(_, i)| i).collect();
        let copies: Vec<usize> = order.iter().enumerate().filter(|&(_, &i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })).map(|(k, _)| k).collect();
        let atomic = order.iter().position(|&i| matches!(f.inst(i), InstData::AtomicLoad { .. })).unwrap();
        assert_eq!(copies.len(), 2, "the copy into the slot stays before the acquire:\n{f}");
        assert!(copies[0] < atomic, "the copy into the slot stays before the acquire:\n{f}");
    }

    #[test]
    fn elide_call_slots_rewrites_sret_and_rejects_alias_or_unwind_touch() {
        let ok_src = r#"
func @make(i64 sret, i64) local {
block0(out: i64, x: i64):
  store x, out
  k1 = iconst.i64 1
  y = iadd x, k1
  store y, out+8
  return
}
func @caller(i64) -> i64 export {
  ss0 = slot 16 align 16
  ss1 = slot 32 align 8
block0(x: i64):
  tmp = stack_addr ss0
  call @make(tmp, x)
  dst = stack_addr ss1+16
  n = iconst.i64 16
  memcpy dst, tmp, n
  a = load.i64 dst
  b = load.i64 dst+8
  r = iadd a, b
  return r
}
"#;
        let orig = parse_module(ok_src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("caller").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("memcpyopt", opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        assert!(changed);
        let f = opt.body(id).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })), "{f}");
        assert!(f.slots[1].align >= 16, "destination alignment must absorb sret slot align: {:?}", f.slots[1]);
        for x in [0i64, 41, -7] {
            let args = [Val::i64(x)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&opt, id, &args, 500)).unwrap();
        }

        // Negative 1: destination slot is also passed as an argument to the sret call.
        let alias_src = r#"
decl @add_in(i64 sret, i64) import
func @caller_alias() -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0:
  tmp = stack_addr ss0
  dst = stack_addr ss1
  call @add_in(tmp, dst)
  n = iconst.i64 16
  memcpy dst, tmp, n
  v = load.i64 dst
  return v
}
"#;
        let mut ma = parse_module(alias_src).unwrap();
        verify_module(&ma).unwrap();
        let ida = ma.decls.func_by_name("caller_alias").unwrap();
        let cxa = PassCtx { decls: &ma.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("memcpyopt", ma.bodies[ida.index()].as_mut().unwrap(), &cxa);
        verify_module(&ma).unwrap();
        assert!(
            ma.body(ida).unwrap().layout_insts().any(|(_, i)| matches!(ma.body(ida).unwrap().inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })),
            "sret call taking &dst must not alias sret with &dst:\n{}",
            ma.body(ida).unwrap()
        );

        // Negative 2: unwind landing pad reads destination slot before memcpy.
        let unwind_src = r#"
unwind
decl @may_panic(i64 sret) import
decl @observe(i64) import
func @caller_unwind() -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0:
  dst = stack_addr ss1
  z = iconst.i64 42
  store z, dst
  tmp = stack_addr ss0
  call @may_panic(tmp)
  invoke block1, unwind block2
block1:
  n = iconst.i64 16
  memcpy dst, tmp, n
  v = load.i64 dst
  return v
block2: cold
  lp = landingpad
  old = load.i64 dst
  call @observe(old)
  trap 1
}
"#;
        let mut mu = parse_module(unwind_src).unwrap();
        verify_module(&mu).unwrap();
        let idu = mu.decls.func_by_name("caller_unwind").unwrap();
        let cxu = PassCtx { decls: &mu.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("memcpyopt", mu.bodies[idu.index()].as_mut().unwrap(), &cxu);
        verify_module(&mu).unwrap();
        assert!(
            mu.body(idu).unwrap().layout_insts().any(|(_, i)| matches!(mu.body(idu).unwrap().inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })),
            "unwind pad reading dst must block call-slot elision:\n{}",
            mu.body(idu).unwrap()
        );
    }

    #[test]
    fn elide_call_slots_invalidates_shared_alias_before_merge_slots() {
        use forge_interp::{check_refines, run_outcome, Val};
        // Running `cse` before `memcpyopt` populates shared alias facts.
        // After `elide_call_slots` redirects `@make` from `ss0` to `ss1`,
        // `merge_slots` must recompute slot facts so the subsequent copy out of
        // `ss1` into `ss2` is not wrongly deleted as an unwritten read.
        let src = r#"
data @gv local data align 8 zero 8
func @make(i64 sret, i64) local {
block0(out: i64, x: i64):
  store x, out
  k8 = iconst.i64 8
  p1 = iadd out, k8
  store x, p1
  return
}
func @caller(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
  ss2 = slot 8 align 8
block0(x: i64):
  s0 = stack_addr ss0
  s1 = stack_addr ss1
  s2 = stack_addr ss2
  call @make(s0, x)
  n16 = iconst.i64 16
  memcpy s1, s0, n16
  n8 = iconst.i64 8
  memcpy s2, s1, n8
  a = load.i64 s2
  gp = symbol_addr @gv
  g = load.i64 gp
  r = iadd a, g
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("caller").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["cse", "memcpyopt"], opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        for x in [0i64, 1, 41, -7, i64::MAX] {
            let args = [Val::i64(x)];
            let expected = run_outcome(&orig, id, &args, 1000);
            let actual = run_outcome(&opt, id, &args, 1000);
            check_refines(&expected, &actual).unwrap();
        }
    }

    #[test]
    fn push_join_copies_eliminates_reverse_self_copy_across_join() {
        let src = r#"
func @join_copy(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(cond: i64, x: i64):
  s0 = stack_addr ss0
  s1 = stack_addr ss1
  store x, s0
  one = iconst.i64 1
  x1 = iadd x, one
  store x1, s0+8
  store x, s0+16
  store x1, s0+24
  n32 = iconst.i64 32
  brif cond, block1, block2
block1:
  memcpy s1, s0, n32
  jump block3
block2:
  two = iconst.i64 2
  x2 = iadd x, two
  store x2, s1
  store x2, s1+8
  store x2, s1+16
  store x2, s1+24
  jump block3
block3:
  memcpy s0, s1, n32
  a = load.i64 s0
  b = load.i64 s0+8
  r = iadd a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("join_copy").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(opt.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&opt).unwrap();
        let copies = opt.body(id).unwrap().layout_insts().filter(|&(_, i)| matches!(opt.body(id).unwrap().inst(i), InstData::MemOp { .. })).count();
        assert!(copies <= 2, "reverse round-trip copy in block1 should be eliminated (got {copies}):
{}", opt.body(id).unwrap());
        for cond in [0i64, 1] {
            for x in [0i64, 10, -5] {
                let args = [Val::i64(cond), Val::i64(x)];
                check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&opt, id, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn merge_sret_copy_hoists_dst_lifetime_start_and_preserves_end() {
        let src = r#"
func @make_big(ptr sret, i64) local {
block0(out: ptr, x: i64):
  store x, out
  return
}
func @escape_big(ptr) local {
block0(p: ptr):
  v = load.i64 p
  one = iconst.i64 1
  nv = iadd v, one
  store nv, p
  return
}
func @seq_sret(i64) -> i64 export {
  ss0 = slot 128 align 8
  ss1 = slot 128 align 8
  ss2 = slot 128 align 8
  ss3 = slot 128 align 8
block0(x: i64):
  n128 = iconst.i64 128
  lifetime_start ss0
  p0 = stack_addr ss0
  call @make_big(p0, x)
  lifetime_start ss1
  p1 = stack_addr ss1
  memcpy p1, p0, n128
  lifetime_end ss0
  call @escape_big(p1)
  a = load.i64 p1
  lifetime_end ss1
  lifetime_start ss2
  p2 = stack_addr ss2
  call @make_big(p2, a)
  lifetime_start ss3
  p3 = stack_addr ss3
  memcpy p3, p2, n128
  lifetime_end ss2
  call @escape_big(p3)
  b = load.i64 p3
  lifetime_end ss3
  r = iadd a, b
  return r
}
"#;
        let (orig, opt, changed) = optimize_func(src, "seq_sret");
        assert!(changed);
        assert_eq!(copies(&opt, "seq_sret"), 0, "both sret copies should be elided");
        let markers = lifetime_slots(&opt, "seq_sret");
        assert!(markers.contains(&(1, LifetimeKind::Start)), "ss1 lifetime_start must be hoisted, not dropped: {markers:?}");
        assert!(markers.contains(&(1, LifetimeKind::End)), "ss1 lifetime_end must be preserved: {markers:?}");
        assert!(markers.contains(&(3, LifetimeKind::Start)), "ss3 lifetime_start must be hoisted, not dropped: {markers:?}");
        assert!(markers.contains(&(3, LifetimeKind::End)), "ss3 lifetime_end must be preserved: {markers:?}");
        let id = orig.decls.func_by_name("seq_sret").unwrap();
        for x in [0i64, 7, -3] {
            let args = [Val::i64(x)];
            let expected = run_outcome(&orig, id, &args, 1000);
            assert!(expected.result.is_ok());
            check_refines(&expected, &run_outcome(&opt, id, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn merge_slot_copy_hoists_dst_lifetime_start_and_preserves_end() {
        let src = r#"
func @escape_big(ptr) local {
block0(p: ptr):
  v = load.i64 p
  one = iconst.i64 1
  nv = iadd v, one
  store nv, p
  return
}
func @seq_copy(i64) -> i64 export {
  ss0 = slot 128 align 8
  ss1 = slot 128 align 8
block0(x: i64):
  n128 = iconst.i64 128
  lifetime_start ss0
  p0 = stack_addr ss0
  store x, p0
  lifetime_start ss1
  p1 = stack_addr ss1
  memcpy p1, p0, n128
  lifetime_end ss0
  call @escape_big(p1)
  a = load.i64 p1
  lifetime_end ss1
  return a
}
"#;
        let (orig, opt, changed) = optimize_func(src, "seq_copy");
        assert!(changed);
        assert_eq!(copies(&opt, "seq_copy"), 0, "slot copy should be elided");
        let markers = lifetime_slots(&opt, "seq_copy");
        assert!(markers.contains(&(1, LifetimeKind::Start)), "ss1 lifetime_start must be hoisted: {markers:?}");
        assert!(markers.contains(&(1, LifetimeKind::End)), "ss1 lifetime_end must be preserved: {markers:?}");
        let id = orig.decls.func_by_name("seq_copy").unwrap();
        for x in [0i64, 19, -4] {
            let args = [Val::i64(x)];
            let expected = run_outcome(&orig, id, &args, 1000);
            assert!(expected.result.is_ok());
            check_refines(&expected, &run_outcome(&opt, id, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn merge_sret_copy_with_partial_dst_falls_back_to_unscope_soundly() {
        let src = r#"
func @make_half(ptr sret, i64) local {
block0(out: ptr, x: i64):
  store x, out
  return
}
func @partial_sret(i64) -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 128 align 8
block0(x: i64):
  n64 = iconst.i64 64
  lifetime_start ss0
  p0 = stack_addr ss0
  call @make_half(p0, x)
  lifetime_start ss1
  p1 = stack_addr ss1
  memcpy p1, p0, n64
  lifetime_end ss0
  a = load.i64 p1
  lifetime_end ss1
  return a
}
"#;
        let (orig, opt, changed) = optimize_func(src, "partial_sret");
        assert!(changed);
        assert_eq!(copies(&opt, "partial_sret"), 0);
        // Partial-slot copy falls back to unscoping `ss1` instead of hoisting.
        let markers = lifetime_slots(&opt, "partial_sret");
        assert!(!markers.iter().any(|&(s, _)| s == 1), "partial dst should be unscoped: {markers:?}");
        let id = orig.decls.func_by_name("partial_sret").unwrap();
        for x in [0i64, 42, -9] {
            let args = [Val::i64(x)];
            let expected = run_outcome(&orig, id, &args, 1000);
            assert!(expected.result.is_ok());
            check_refines(&expected, &run_outcome(&opt, id, &args, 1000)).unwrap();
        }
    }

    #[test]
    fn wave27_merge_sret_multi_exit_and_guard() {
        // Positive (T4_3): multi-exit `sret + 8` copy-outs eliminate both memcpys and write directly to `sret + 8`.
        let pos = r#"
func @build_multi(ptr sret, i64, i64) local {
  ss0 = slot 32 align 8
block0(sret: ptr, cond: i64, x: i64):
  p = stack_addr ss0
  store aligned align16 x, p
  y = iadd x, x
  store aligned y, p+8
  brif cond, block1, block2
block1:
  t1 = iconst.i64 1
  store t1, sret
  k8 = iconst.i64 8
  d1 = iadd sret, k8
  n32 = iconst.i64 32
  memcpy d1, p, n32
  return
block2:
  t2 = iconst.i64 2
  store t2, sret
  k8b = iconst.i64 8
  d2 = iadd sret, k8b
  n32b = iconst.i64 32
  memcpy d2, p, n32b
  return
}
func @driver(i64, i64) -> i64 export {
  ss0 = slot 40 align 8
block0(cond: i64, x: i64):
  out = stack_addr ss0
  call @build_multi(out, cond, x)
  t = load.i64 out
  a = load.i64 out+8
  b = load.i64 out+16
  s1 = iadd t, a
  s2 = iadd s1, b
  return s2
}
"#;
        let (orig, opt, changed) = optimize_func(pos, "build_multi");
        assert!(changed);
        assert_eq!(copies(&opt, "build_multi"), 0, "multi-exit sret copies should be eliminated");
        let f_opt = opt.bodies[opt.decls.func_by_name("build_multi").unwrap().index()].as_ref().unwrap();
        for (_, i) in f_opt.layout_insts() {
            if let InstData::Store { flags, .. } = *f_opt.inst(i) {
                assert!(!flags.contains(MemFlags::ALIGN16), "rewritten sret store must strip ALIGN16:\n{f_opt}");
            }
        }
        let id = orig.decls.func_by_name("driver").unwrap();
        for cond in [0i64, 1] {
            for x in [0i64, 11, -5] {
                let exp = run_outcome(&orig, id, &[Val::i64(cond), Val::i64(x)], 1000);
                assert!(exp.result.is_ok());
                check_refines(&exp, &run_outcome(&opt, id, &[Val::i64(cond), Val::i64(x)], 1000)).unwrap();
            }
        }

        // Negative (C4_2): an exit that does NOT copy `ss0` to `sret` blocks `merge_sret_slots`.
        // Use two copying exits plus one non-copying exit so `build_in_place` (which only
        // handles single-copy-out slots by sinking) also stays out of the way.
        let neg = r#"
func @partial_exit(ptr sret, i64, i64, i64) local {
  ss0 = slot 32 align 8
block0(sret: ptr, c1: i64, c2: i64, x: i64):
  p = stack_addr ss0
  store x, p
  brif c1, block1, block2
block1:
  n32 = iconst.i64 32
  memcpy sret, p, n32
  return
block2:
  brif c2, block3, block4
block3:
  n32b = iconst.i64 32
  memcpy sret, p, n32b
  return
block4:
  return
}
"#;
        let (_, opt_neg, _) = optimize_func(neg, "partial_exit");
        assert_eq!(copies(&opt_neg, "partial_exit"), 2, "non-copying exit must block merge_sret_slots (C4_2)");

        // Negative (C4_3): a write to `ss0` reachable after `copy_out` blocks `merge_sret_slots`.
        let post_write = r#"
func @post_copy_write(ptr sret, i64, i64) local {
  ss0 = slot 32 align 8
block0(sret: ptr, x: i64, y: i64):
  p = stack_addr ss0
  store x, p
  n32 = iconst.i64 32
  memcpy sret, p, n32
  jump block1
block1:
  store y, p
  return
}
"#;
        let (_, opt_pw, _) = optimize_func(post_write, "post_copy_write");
        assert_eq!(copies(&opt_pw, "post_copy_write"), 1, "post-copy write must block merge_sret_slots (C4_3)");

        // Negative (back edge): a loop inside the write region, before any copy-out,
        // must block `merge_sret_slots`. Two copying exits keep `build_in_place` out of
        // the way, as in the positive case. Both the on-stack `state == 1` check and the
        // 64-visit budget refuse a cycle, so this test pins the outcome, not one guard
        // (a negative control dropping only `state == 1` still passes, via the budget).
        let looped = r#"
func @loop_before_copy(ptr sret, i64, i64, i64) local {
  ss0 = slot 32 align 8
block0(sret: ptr, c: i64, d: i64, x: i64):
  p = stack_addr ss0
  jump block1
block1:
  store x, p
  brif c, block1, block2
block2:
  brif d, block3, block4
block3:
  n32 = iconst.i64 32
  memcpy sret, p, n32
  return
block4:
  n32b = iconst.i64 32
  memcpy sret, p, n32b
  return
}
"#;
        let (_, opt_lp, _) = optimize_func(looped, "loop_before_copy");
        assert_eq!(copies(&opt_lp, "loop_before_copy"), 2, "a back edge before the copy-out must block merge_sret_slots");
    }

    #[test]
    fn prefilter_skips_non_candidates_and_keeps_forwarding_in_any_layout_order() {
        // Non-slot copy with no reader of destination: skipped cleanly.
        let plain_copy = r#"
func @plain_copy(i64, i64) export {
block0(dst: i64, src: i64):
  n = iconst.i64 32
  memcpy dst, src, n
  return
}
"#;
        let (_, _, changed) = optimize_func(plain_copy, "plain_copy");
        assert!(!changed);

        // Slot escaped in entry block and copied to unread pointer: skipped cleanly.
        let escaped_slot_copy = r#"
decl @init(i64) import
func @escaped_copy(i64) export {
  ss0 = slot 24 align 8
block0(out: i64):
  p = stack_addr ss0
  call @init(p)
  n = iconst.i64 24
  memcpy out, p, n
  return
}
"#;
        let (_, _, changed) = optimize_func(escaped_slot_copy, "escaped_copy");
        assert!(!changed);

        // No-slot copy followed by a load from its destination must still forward.
        let fwd_load = r#"
data @dst local data align 8 zero 32
data @src local data align 8 zero 32
func @fwd_load() -> i64 export {
block0:
  dst = symbol_addr @dst
  src = symbol_addr @src
  n = iconst.i64 32
  memcpy dst, src, n
  v = load.i64 dst+8
  return v
}
"#;
        let (_, opt, changed) = optimize_func(fwd_load, "fwd_load");
        assert!(changed);
        let id = opt.decls.func_by_name("fwd_load").unwrap();
        let f = opt.body(id).unwrap();
        let src_val = f
            .layout_insts()
            .find_map(|(_, i)| match *f.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Data(d), .. } if opt.decls.data(d).name == "src" => {
                    Some(f.first_result(i))
                }
                _ => None,
            })
            .unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { addr, offset: 8, .. } if f.resolve(addr) == src_val)),
            "load should forward to src+8:\n{f}"
        );

        // Copy-then-load where the successor block appears earlier in `f.layout`
        // must still be recognized by the prefilter and forwarded.
        let mut m_rev = parse_module(r#"
data @dst local data align 8 zero 32
data @src local data align 8 zero 32
func @rev_layout() -> i64 export {
block0:
  dst = symbol_addr @dst
  src = symbol_addr @src
  jump block2
block1:
  v = load.i64 dst+8
  return v
block2:
  n = iconst.i64 32
  memcpy dst, src, n
  jump block1
}
"#).unwrap();
        verify_module(&m_rev).unwrap();
        let id = m_rev.decls.func_by_name("rev_layout").unwrap();
        let cx = PassCtx { decls: &m_rev.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("memcpyopt", m_rev.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m_rev).unwrap();
        assert!(changed, "reverse-layout copy forwarding must not be skipped");

        // Copy-to-copy forwarding without slots must also pass the prefilter.
        let fwd_copy = r#"
data @a local data align 8 zero 32
data @b local data align 8 zero 32
data @c local data align 8 zero 32
func @fwd_copy() export {
block0:
  a = symbol_addr @a
  b = symbol_addr @b
  c = symbol_addr @c
  n = iconst.i64 32
  memcpy b, a, n
  memcpy c, b, n
  return
}
"#;
        let (_, opt_c, changed_c) = optimize_func(fwd_copy, "fwd_copy");
        assert!(changed_c, "no-slot copy-to-copy forwarding must not be skipped");
        let id_c = opt_c.decls.func_by_name("fwd_copy").unwrap();
        let f_c = opt_c.body(id_c).unwrap();
        let a_val = f_c
            .layout_insts()
            .find_map(|(_, i)| match *f_c.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Data(d), .. } if opt_c.decls.data(d).name == "a" => {
                    Some(f_c.first_result(i))
                }
                _ => None,
            })
            .unwrap();
        let reads_a = f_c
            .layout_insts()
            .filter(|&(_, i)| matches!(*f_c.inst(i), InstData::MemOp { kind: MemOpKind::Copy, args: [_, s, _] } if f_c.resolve(s) == a_val))
            .count();
        assert_eq!(reads_a, 2, "second copy should forward source to @a:\n{f_c}");
    }
}
