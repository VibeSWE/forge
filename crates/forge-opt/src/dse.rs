//! Dead store elimination.
//!
//! * Stores (and memsets/memcpys) into non-escaping stack slots that are
//!   never read anywhere are removed.
//! * Within a block, a store is removed when a later store in the same
//!   block fully overwrites its location with no possible read in between
//!   (calls/atomics read all escaped memory and may not return, so they
//!   block elimination of non-local stores).
//! * Several later stores can together overwrite a store or a memset,
//!   such as a whole-record store followed by two field stores, or the
//!   zeroing of a buffer whose every lane a vector loop then writes.
//! * Stores into non-escaping slots that are not read before the block
//!   returns or traps are removed.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, SharedAlias, loc};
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
    // Fast single-pass scan over live blocks to see which sub-passes can apply:
    // avoids 3 separate full-function walks on the 95%+ of calls that are no-ops.
    let resolved = crate::util::pipe_operands_resolved(f);
    let has_slots = !f.slots.is_empty();
    let entry = f.layout.first().copied();
    let mut may_half = false;
    let mut may_byte_merge = false;
    let mut may_storeback = false;
    let mut need_full = false;
    let mut written_slots = BitSet::new(f.slots.len());
    let mut exit_slots = BitSet::new(f.slots.len());
    let mut entry_read_after = BitSet::new(if has_slots { f.slots.len() } else { 0 });
    let mut later: SmallVec<[Loc; 32]> = SmallVec::new();
    // The stores `remove_checked_store_backs` may delete: `None` once there
    // are too many to look at, or when the scan ends before it sees them all.
    let mut const_stores: Option<SmallVec<[Inst; MAX_CONST_STORES]>> = Some(SmallVec::new());
    let materialize_first = |f: &Function, first_write: &mut Option<Inst>, later: &mut SmallVec<[Loc; 32]>| {
        if let Some(prev) = first_write.take() {
            let pl = match *f.inst(prev) {
                InstData::Store { addr: pa, value: pv, offset: po, .. } => {
                    loc(f, pa, i64::from(po), f.value_type(pv).bytes() as u64)
                }
                InstData::MemOp { args: [pd, _, pl], .. } => loc(f, pd, 0, memop_size(f, pl)),
                _ => unreachable!(),
            };
            if pl.size != u64::MAX && pl.base != Base::Unknown {
                later.push(pl);
            }
        }
    };
    'scan: for &b in &f.layout {
        let insts = f.block_insts(b);
        // What comes before the first write of the block says nothing about
        // any write: a read, a call or a lifetime only matters to the writes
        // above it.
        let writes = |&i: &Inst| matches!(f.inst(i), InstData::Store { .. } | InstData::MemOp { .. });
        let Some(top) = insts.iter().position(writes) else { continue };
        let is_entry = has_slots && Some(b) == entry;
        let exits = has_slots
            && matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
        let invoking = if cx.decls.unwind { f.invoking_call(b) } else { None };
        let mut half_lanes = 0u8;
        later.clear();
        let mut i8_trunc_stores = 0u32;
        // The block's last write, which nothing after it can overwrite: its
        // location is only worked out once an earlier write or read needs it.
        let mut first_write: Option<Inst> = None;
        for &i in insts[top..].iter().rev() {
            if Some(i) == invoking {
                later.clear();
                first_write = None;
            }
            let l = match *f.inst(i) {
                InstData::Store { flags, addr, value, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    if flags.contains(MemFlags::NOTRAP)
                        && let Some(stores) = &mut const_stores
                        && iconst_of(f, value).is_some()
                    {
                        if stores.len() < MAX_CONST_STORES {
                            stores.push(i);
                        } else {
                            const_stores = None;
                        }
                    }
                    let mut cached_l: Option<Loc> = None;
                    if !may_half || !may_storeback || (!may_byte_merge && !cx.decls.ptr_32) {
                        let mut v = if resolved { value } else { f.resolve(value) };
                        if !may_half
                            && let Some(&InstData::ExtractLane { lane: lane @ (0 | 1), shape, .. }) = f.value_inst_data(v)
                            && shape.bits() == 128
                            && shape.lane_bits() == 64
                        {
                            half_lanes |= 1 << lane;
                            if half_lanes == 3 {
                                may_half = true;
                            }
                        }
                        if !may_byte_merge
                            && !cx.decls.ptr_32
                            && f.value_type(v) == Type::I8
                            && flags.contains(MemFlags::NOTRAP)
                            && !flags.contains(MemFlags::READONLY)
                            && !flags.contains(MemFlags::SCOPED)
                            && matches!(f.value_inst_data(v), Some(InstData::Unary { op: UnaryOp::Trunc, .. }))
                        {
                            i8_trunc_stores += 1;
                            if i8_trunc_stores >= 2 {
                                may_byte_merge = true;
                            }
                        }
                        if !may_storeback {
                            while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
                                v = if resolved { arg } else { f.resolve(arg) };
                            }
                            if let Some(&InstData::Load { ty, flags: lf, addr: la, offset: lo }) = f.value_inst_data(v)
                                && !lf.contains(MemFlags::VOLATILE)
                                && ty == f.value_type(value)
                            {
                                let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
                                cached_l = Some(l);
                                if l.base != Base::Unknown && l == loc(f, la, i64::from(lo), ty.bytes() as u64) {
                                    may_storeback = true;
                                }
                            }
                        }
                    }
                    if need_full {
                        if may_half && may_storeback && (may_byte_merge || cx.decls.ptr_32) {
                            const_stores = None;
                            break 'scan;
                        }
                        continue;
                    }
                    if !has_slots && later.is_empty() && first_write.is_none() {
                        first_write = Some(i);
                        continue;
                    }
                    materialize_first(f, &mut first_write, &mut later);
                    cached_l.unwrap_or_else(|| loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64))
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    if need_full {
                        continue;
                    }
                    let size = memop_size(f, len);
                    let ld = if !has_slots && later.is_empty() && first_write.is_none() {
                        first_write = Some(i);
                        None
                    } else {
                        materialize_first(f, &mut first_write, &mut later);
                        Some(loc(f, dst, 0, size))
                    };
                    if let Some(l) = ld {
                        if let Base::Slot(slot) = l.base {
                            if !is_entry || !entry_read_after.contains(slot.index()) {
                                if exits {
                                    exit_slots.insert(slot.index());
                                }
                                written_slots.insert(slot.index());
                            }
                            if is_entry
                                && l.off == 0
                                && size != u64::MAX
                                && size >= u64::from(f.slots[slot.index()].size)
                            {
                                entry_read_after.remove(slot.index());
                            }
                        }
                        if fully_overwritten(&l, &later) {
                            need_full = true;
                            continue;
                        }
                        if l.size != u64::MAX && l.base != Base::Unknown {
                            if later.len() == 48 {
                                need_full = true;
                                continue;
                            }
                            later.push(l);
                        }
                    }
                    if kind != MemOpKind::Set {
                        if !later.is_empty() || first_write.is_some() {
                            materialize_first(f, &mut first_write, &mut later);
                            if !later.is_empty() {
                                let ls = loc(f, src, 0, size);
                                if ls.base != Base::Unknown {
                                    later.retain(|k| !(k.base == ls.base && k.overlaps(&ls, f.ptr_32)));
                                }
                            }
                        }
                        if is_entry && let Some(s) = direct_slot_of(f, src, resolved) {
                            entry_read_after.insert(s.index());
                        }
                    }
                    continue;
                }
                InstData::Load { ty, addr, offset, .. } => {
                    if !need_full {
                        if !later.is_empty() || first_write.is_some() {
                            materialize_first(f, &mut first_write, &mut later);
                            if !later.is_empty() {
                                let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
                                if l.base != Base::Unknown {
                                    later.retain(|k| !(k.base == l.base && k.overlaps(&l, f.ptr_32)));
                                }
                            }
                        }
                        if is_entry && let Some(s) = direct_slot_of(f, addr, resolved) {
                            entry_read_after.insert(s.index());
                        }
                    }
                    continue;
                }
                InstData::AtomicLoad { addr, ty, .. }
                | InstData::AtomicRmw { addr, ty, .. }
                | InstData::AtomicCas { addr, ty, .. } => {
                    if !need_full {
                        if !has_slots {
                            later.clear();
                            first_write = None;
                        } else if !later.is_empty() {
                            later.retain(|k| matches!(k.base, Base::Slot(_)));
                            if !later.is_empty() {
                                let l = loc(f, addr, 0, ty.bytes() as u64);
                                if l.base != Base::Unknown {
                                    later.retain(|k| !(k.base == l.base && k.overlaps(&l, f.ptr_32)));
                                }
                            }
                        }
                        if is_entry && let Some(s) = direct_slot_of(f, addr, resolved) {
                            entry_read_after.insert(s.index());
                        }
                    }
                    continue;
                }
                InstData::Fence { .. } | InstData::AtomicStore { .. } => {
                    if !need_full {
                        if !has_slots {
                            later.clear();
                            first_write = None;
                        } else if !later.is_empty() {
                            later.retain(|k| matches!(k.base, Base::Slot(_)));
                        }
                    }
                    continue;
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    if !need_full {
                        if (!later.is_empty() || first_write.is_some()) && (cx.attrs.is_none() || cx.call_may_unwind(f, i)) {
                            if !has_slots {
                                later.clear();
                                first_write = None;
                            } else if !later.is_empty() {
                                later.retain(|k| matches!(k.base, Base::Slot(_)));
                            }
                        }
                        if is_entry {
                            f.for_each_arg(i, |a| {
                                if let Some(s) = direct_slot_of(f, a, resolved) {
                                    entry_read_after.insert(s.index());
                                }
                            });
                        }
                    }
                    continue;
                }
                InstData::Lifetime { kind: LifetimeKind::End | LifetimeKind::Start, slot } => {
                    if is_entry && !need_full {
                        entry_read_after.remove(slot.index());
                    }
                    continue;
                }
                _ => continue,
            };
            if let Base::Slot(slot) = l.base {
                if !is_entry || !entry_read_after.contains(slot.index()) {
                    if exits {
                        exit_slots.insert(slot.index());
                    }
                    written_slots.insert(slot.index());
                }
                if is_entry && l.off == 0 && l.size >= u64::from(f.slots[slot.index()].size) {
                    entry_read_after.remove(slot.index());
                }
            }
            if fully_overwritten(&l, &later) {
                need_full = true;
                continue;
            }
            if l.size != u64::MAX && l.base != Base::Unknown {
                if later.len() == 48 {
                    need_full = true;
                } else {
                    later.push(l);
                }
            }
        }
    }
    let mut merged = if may_half { merge_half_stores(f) } else { false };
    if may_byte_merge {
        merged |= merge_shifted_byte_stores(f, cx);
    }
    if const_stores.as_ref().is_none_or(|s| !s.is_empty()) {
        merged |= remove_checked_store_backs(f, const_stores.as_deref());
    }
    if may_storeback {
        merged |= remove_store_backs(f, cx, !merged);
    }
    if merged {
        // Re-check whether full DSE is needed after half-store merging or store-back removal.
        written_slots.clear();
        exit_slots.clear();
        need_full = f.layout.iter().any(|&b| may_need_full_dse(f, b, &mut written_slots));
    }
    let mut slots = None;
    if !need_full {
        if written_slots.is_empty() && exit_slots.is_empty() {
            return merged;
        }
        // Only writes to globally unread, non-escaping slots (or private slots at exits) could be dead.
        let alias = AliasInfo::try_shared(f, !merged).unwrap_or_else(|| AliasInfo::slots_captured(f, cx));
        let multi_priv = f.layout.len() >= 2
            && f.slots.len() <= 512
            && written_slots.iter().any(|s| alias.is_private(Base::Slot(StackSlot::new(s))));
        if !multi_priv {
            let exit_hit = !exit_slots.is_empty()
                && exit_slots.iter().any(|s| alias.is_private(Base::Slot(StackSlot::new(s))))
                && may_have_dead_exit_write(f, cx, |s| alias.is_private(Base::Slot(s)), |v| alias.private_slot_of(f, v));
            if !exit_hit {
                if written_slots.iter().all(|s| alias.escaped.contains(s)) {
                    return merged;
                }
                let read = read_slots(f, &alias.slot_of);
                if written_slots.iter().all(|s| alias.escaped.contains(s) || read.contains(s)) {
                    return merged;
                }
            }
        }
        slots = Some(alias);
    }
    dse(f, cx, !merged, slots) | merged
}

/// How many stores of constants [`run`] hands to [`remove_checked_store_backs`]:
/// each check of a loaded integer is compared with all of them.
const MAX_CONST_STORES: usize = 16;

/// Below an equality check on a loaded integer, storing that same constant
/// back to the same location is redundant if no intervening operation can
/// change the memory. In particular, updating the payload of an already
/// checked tagged slot need not rewrite its tag. Follow only single-entry
/// edges, with a small traversal budget; a join or possible clobber ends the
/// fact. Never remove an access that can trap or is volatile.
///
/// `stores`: every store of a constant that may go, when the caller knows
/// them. A check of another constant or of another place is then no fact.
fn remove_checked_store_backs(f: &mut Function, stores: Option<&[Inst]>) -> bool {
    let written_back = |l: &Loc, k: (Type, u128)| {
        stores.is_none_or(|s| {
            s.iter().any(|&i| {
                matches!(*f.inst(i), InstData::Store { addr, offset, value, .. }
                    if iconst_of(f, value) == Some(k) && loc(f, addr, i64::from(offset), k.0.bytes() as u64) == *l)
            })
        })
    };
    let mut facts = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [a, c] }) = f.value_inst_data(f.resolve(cond)) else { continue };
        let dest = match cc {
            IntCC::Eq => then_dest.block,
            IntCC::Ne => else_dest.block,
            _ => continue,
        };
        let (v, k) = if let Some(k) = iconst_of(f, c) {
            (f.resolve(a), k)
        } else if let Some(k) = iconst_of(f, a) {
            (f.resolve(c), k)
        } else {
            continue;
        };
        let Some(li) = f.value_inst(v) else { continue };
        let InstData::Load { ty, flags, addr, offset } = *f.inst(li) else { continue };
        if !ty.is_int() || ty != k.0 || flags.contains(MemFlags::VOLATILE) {
            continue;
        }
        let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
        if l.base == Base::Unknown || !written_back(&l, k) || !f.block_insts(b).contains(&li) {
            continue;
        }
        facts.push((b, li, dest, l, k));
    }
    if facts.is_empty() {
        return false;
    }
    let mut pred = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| pred[d.block.index()] += 1);
        }
    }
    let Some(&entry) = f.layout.first() else { return false };
    let mut dead = rustc_hash::FxHashSet::default();
    for (b, li, dest, l, k) in facts {
        if pred[dest.index()] != 1 || dest == entry {
            continue;
        }
        // The comparison might use an older value if the block overwrote the
        // location after loading it. Check the tail of the load's own block.
        let preserves = |i: Inst| match *f.inst(i) {
            InstData::Store { flags, addr, offset, value } => {
                let w = loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64);
                !flags.contains(MemFlags::VOLATILE) && w.base == l.base && !w.overlaps(&l, f.ptr_32)
            }
            ref d => !d.writes_memory() && !d.is_sync_barrier(),
        };
        let Some(pos) = f.block_insts(b).iter().position(|&i| i == li) else { continue };
        if !f.block_insts(b)[pos + 1..].iter().copied().all(preserves) {
            continue;
        }
        let mut work = SmallVec::<[Block; 8]>::new();
        work.push(dest);
        let mut blocks = 0usize;
        let mut budget = 128usize;
        while let Some(blk) = work.pop() {
            blocks += 1;
            if blocks > 12 || budget == 0 {
                break;
            }
            let insts = f.block_insts(blk);
            budget = budget.saturating_sub(insts.len());
            let mut valid = true;
            for &i in insts {
                if let InstData::Store { flags, addr, offset, value } = *f.inst(i)
                    && !flags.contains(MemFlags::VOLATILE)
                    && flags.contains(MemFlags::NOTRAP)
                    && iconst_of(f, value) == Some(k)
                    && loc(f, addr, i64::from(offset), k.0.bytes() as u64) == l
                {
                    dead.insert(i);
                    continue;
                }
                if !preserves(i) {
                    valid = false;
                    break;
                }
            }
            if valid && let Some(t) = f.terminator(blk) {
                f.for_each_dest(t, |d| {
                    if pred[d.block.index()] == 1 && d.block != entry && d.block != b {
                        work.push(d.block);
                    }
                });
            }
        }
    }
    if dead.is_empty() {
        return false;
    }
    for &b in &f.layout {
        f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
    }
    true
}

/// `x = load p+k; ...; store x, p+k`: the store writes what is already
/// there when nothing in between may write `p+k`. A struct update
/// (`*p = S { a, ..*p }`) loads every field it keeps and stores it back:
/// for a struct of a few thousand function pointers that is as many loads
/// and stores (and spills) around the two fields that change.
///
/// The load and the store are in one block; the value may pass through
/// `nonnull`. Other threads cannot tell: a concurrent write of the place
/// would race with the load.
fn remove_store_backs(f: &mut Function, cx: &PassCtx, untouched: bool) -> bool {
    // The load in `b` that a store's value comes from, when it read the
    // place the store writes.
    let origin = |f: &Function, value: Value, addr: Value, offset: i32| -> Option<(Inst, Loc)> {
        let mut v = f.resolve(value);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = f.resolve(arg);
        }
        let li = f.value_inst(v)?;
        let InstData::Load { ty, flags, addr: la, offset: lo } = *f.inst(li) else { return None };
        if flags.contains(MemFlags::VOLATILE) || ty != f.value_type(value) {
            return None;
        }
        let l = loc(f, addr, i64::from(offset), ty.bytes() as u64);
        (l.base != Base::Unknown && l == loc(f, la, i64::from(lo), ty.bytes() as u64)).then_some((li, l))
    };
    let candidate = |f: &Function, i: Inst| match *f.inst(i) {
        InstData::Store { flags, value, addr, offset } if !flags.contains(MemFlags::VOLATILE) => origin(f, value, addr, offset),
        _ => None,
    };
    if !f.layout_insts().any(|(_, i)| candidate(f, i).is_some()) {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let alias = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
    drop(ana);
    let mut single_pred: Vec<Option<Block>> = vec![None; f.blocks.len()];
    let mut pred_cnt: Vec<u32> = vec![0; f.blocks.len()];
    let mut inst_block: Vec<Block> = vec![Block::INVALID; f.insts.len()];
    for &blk in &f.layout {
        for &i in f.block_insts(blk) {
            inst_block[i.index()] = blk;
        }
        if let Some(t) = f.terminator(blk) {
            f.for_each_dest(t, |bc| {
                let idx = bc.block.index();
                pred_cnt[idx] += 1;
                if pred_cnt[idx] == 1 {
                    single_pred[idx] = Some(blk);
                } else {
                    single_pred[idx] = None;
                }
            });
        }
    }
    let mut changed = false;
    // Loads whose place still holds what they read.
    let mut intact: rustc_hash::FxHashMap<Inst, Loc> = Default::default();
    let mut wanted: rustc_hash::FxHashSet<Inst> = Default::default();
    let mut chain: SmallVec<[Block; 4]> = SmallVec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        wanted.clear();
        wanted.extend(f.block_insts(b).iter().filter_map(|&i| candidate(f, i).map(|(load, _)| load)));
        if wanted.is_empty() {
            continue;
        }
        chain.clear();
        chain.push(b);
        let mut cur = b;
        for _ in 0..4 {
            let Some(p) = single_pred[cur.index()] else { break };
            if chain.contains(&p) {
                break;
            }
            chain.push(p);
            cur = p;
        }
        let earliest = (0..chain.len()).rev().find(|&k| {
            let blk = chain[k];
            wanted.iter().any(|&li| inst_block[li.index()] == blk)
        });
        let Some(earliest) = earliest else { continue };
        intact.clear();
        let mut dead: rustc_hash::FxHashSet<Inst> = Default::default();
        let mut budget = 1usize << 20;
        for &blk in chain[..=earliest].iter().rev() {
            let is_target = blk == b;
            for &i in f.block_insts(blk) {
                let written = match *f.inst(i) {
                    InstData::Load { ty, addr, offset, .. } => {
                        if wanted.contains(&i) {
                            intact.insert(i, loc(f, addr, i64::from(offset), ty.bytes() as u64));
                        }
                        continue;
                    }
                    InstData::Store { value, addr, offset, .. } => {
                        if is_target && candidate(f, i).is_some_and(|(load, _)| intact.contains_key(&load)) {
                            dead.insert(i);
                            continue;
                        }
                        Some(loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64))
                    }
                    InstData::MemOp { args: [dst, _, len], .. } => Some(loc(f, dst, 0, memop_size(f, len))),
                    InstData::Call { .. } | InstData::CallIndirect { .. } => {
                        if cx.attrs.is_some() {
                            intact.retain(|_, l| !alias.call_may_write(f, cx, i, l));
                        } else {
                            intact.retain(|_, l| alias.is_local(l.base));
                        }
                        continue;
                    }
                    ref d if d.writes_memory() || d.is_sync_barrier() => None,
                    _ => continue,
                };
                match written {
                    Some(w) if budget >= intact.len() => {
                        budget -= intact.len();
                        intact.retain(|_, l| !alias.may_alias_at(blk, i, l, &w));
                    }
                    _ => intact.clear(),
                }
            }
        }
        if !dead.is_empty() {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
            changed = true;
        }
    }
    changed
}

fn memop_size(f: &Function, len: Value) -> u64 {
    iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64)
}

/// Whether the writes in `later`, none of them read since, together write
/// every byte of `l`. The writes are kept apart (not merged into one range)
/// so that a read invalidates only those it may see.
fn fully_overwritten(l: &Loc, later: &[Loc]) -> bool {
    if later.iter().any(|k| k.covers(l)) {
        return true;
    }
    if l.base == Base::Unknown || !(2..=MAX_PARTIAL).contains(&l.size) || later.len() < 2 {
        return false;
    }
    // The byte ranges of `l` that each write covers, from its start.
    let mut parts: SmallVec<[(u64, u64); 16]> = SmallVec::new();
    for k in later {
        if k.base != l.base || k.size == u64::MAX {
            continue;
        }
        let start = i128::from(k.off) - i128::from(l.off);
        let end = (start + i128::from(k.size)).min(i128::from(l.size));
        let start = start.max(0);
        if start < end {
            parts.push((start as u64, end as u64));
        }
    }
    if parts.len() < 2 {
        return false;
    }
    parts.sort_unstable();
    let mut reached = 0;
    for (start, end) in parts {
        if start > reached {
            return false;
        }
        reached = reached.max(end);
    }
    reached == l.size
}

/// The largest store or memset that several writes may overwrite together.
const MAX_PARTIAL: u64 = 1024;

/// A possible overwrite or a slot write at an exit needs the full scan.
/// Otherwise record the slots whose writes still need a global read check.
fn may_need_full_dse(f: &Function, block: Block, written_slots: &mut BitSet) -> bool {
    // Ignoring intervening reads and unwind edges only adds possible overwrites.
    let mut later: SmallVec<[Loc; 16]> = SmallVec::new();
    let insts = f.block_insts(block);
    let exits = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
    for &i in insts.iter().rev() {
        let l = match *f.inst(i) {
            InstData::Store { flags, addr, value, offset } if !flags.contains(MemFlags::VOLATILE) => {
                loc(f, addr, i64::from(offset), f.value_type(value).bytes() as u64)
            }
            InstData::MemOp { args: [dst, _, len], .. } => {
                loc(f, dst, 0, memop_size(f, len))
            }
            _ => continue,
        };
        if let Base::Slot(slot) = l.base {
            if exits {
                return true;
            }
            written_slots.insert(slot.index());
        }
        if fully_overwritten(&l, &later) {
            return true;
        }
        if l.size != u64::MAX && l.base != Base::Unknown {
            // Bound this preliminary search. The full scan accounts for reads.
            if later.len() == later.inline_size() {
                return true;
            }
            later.push(l);
        }
    }
    false
}

/// True when `vec` is `target` or is built from `target` by a short chain of
/// `InsertLane` instructions whose written bytes never overlap the 64-bit half
/// `unchanged_half` (`0` = bytes `[0, 8)`, `1` = bytes `[8, 16)`).
fn insert_chain_preserves_half(f: &Function, mut vec: Value, target: Value, unchanged_half: u8) -> bool {
    let (h0, h1) = if unchanged_half == 0 { (0u32, 8u32) } else { (8u32, 16u32) };
    for _ in 0..16 {
        if vec == target {
            return true;
        }
        let Some(&InstData::InsertLane { shape, lane, args: [base, _] }) = f.value_inst_data(vec) else {
            return false;
        };
        if shape.bits() != 128 {
            return false;
        }
        let w = shape.lane_bits() / 8;
        let b0 = u32::from(lane) * w;
        let b1 = b0 + w;
        if b0 < h1 && h0 < b1 {
            return false;
        }
        vec = f.resolve(base);
    }
    vec == target
}

/// `store lane0(v0), p; store lane1(v1), p+8` (64-bit lanes) is `store v, p`
/// when `v0 == v1`, or when one of `v0` / `v1` is built from the other by
/// `InsertLane` instructions that leave the other 64-bit half unchanged (for
/// example after `instcombine` rewrites `extractlane.i64x2(insertlane.i32x4(base, x, 0), 1)`
/// to `extractlane.i64x2(base, 1)`). Nothing between the two stores may touch
/// memory.
fn merge_half_stores(f: &mut Function) -> bool {
    if !f.insts.iter().any(|i| matches!(i, InstData::ExtractLane { lane: 0, shape, .. } if shape.bits() == 128 && shape.lane_bits() == 64)) {
        return false;
    }
    let half = |f: &Function, v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::ExtractLane { shape, lane, arg }) if shape.bits() == 128 && shape.lane_bits() == 64 => Some((f.resolve(arg), lane)),
        _ => None,
    };
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        // (position, vector, address, offset, flags) of a store of lane 0.
        let mut first: Option<(usize, Value, Value, i32, MemFlags)> = None;
        let mut dead: SmallVec<[usize; 2]> = SmallVec::new();
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            if let InstData::Store { flags, value, addr, offset } = d
                && !flags.contains(MemFlags::VOLATILE)
                && let Some((v, lane)) = half(f, value)
            {
                let addr = f.resolve(addr);
                if lane == 1
                    && let Some((k0, v0, a0, o0, fl0)) = first
                    && a0 == addr
                    && o0.checked_add(8) == Some(offset)
                    && let Some(merged) = if insert_chain_preserves_half(f, v0, v, 1) {
                        Some(v0)
                    } else if insert_chain_preserves_half(f, v, v0, 0) {
                        Some(v)
                    } else {
                        None
                    }
                {
                    let flags = MemFlags(flags.0 & fl0.0).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
                    f.insts[i.index()] = InstData::Store { flags, value: merged, addr, offset: o0 };
                    dead.push(k0);
                    first = None;
                    continue;
                }
                first = (lane == 0).then_some((k, v, addr, offset, flags));
                continue;
            }
            if d.reads_memory() || d.writes_memory() || d.is_call() || !d.is_pure() {
                first = None;
            }
        }
        if !dead.is_empty() {
            let mut k = 0;
            f.blocks[b.index()].insts.retain(|_| {
                k += 1;
                !dead.contains(&(k - 1))
            });
            changed = true;
        }
    }
    changed
}

/// Match `trunc.i8(x)`, `trunc.i8(x & c)` (where `c & 0xff == 0xff`),
/// `trunc.i8(ushr/sshr(x, 8*k))`, or `trunc.i8(ushr/sshr(x, 8*k) & c)` where
/// `x` is an `i16`/`i32`/`i64` integer and `8*k + 8 <= width(x)`.
/// Returns `(resolved_src, src_bytes, byte_lane)`.
fn match_byte_lane(f: &Function, v: Value) -> Option<(Value, u8, u8)> {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I8 {
        return None;
    }
    let &InstData::Unary { op: UnaryOp::Trunc, arg, .. } = f.value_inst_data(v)? else {
        return None;
    };
    let mut inner = f.resolve(arg);
    if let Some(&InstData::Binary { op: BinaryOp::Band, args: [a0, a1] }) = f.value_inst_data(inner) {
        let a0 = f.resolve(a0);
        let a1 = f.resolve(a1);
        if f.iconst_value(a1).is_some_and(|c| (c & 0xff) == 0xff) {
            inner = a0;
        } else if f.iconst_value(a0).is_some_and(|c| (c & 0xff) == 0xff) {
            inner = a1;
        }
    }
    let int_bytes = |ty: Type| -> Option<u8> {
        match ty {
            Type::I16 => Some(2),
            Type::I32 => Some(4),
            Type::I64 => Some(8),
            _ => None,
        }
    };
    if let Some(&InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, sh] }) = f.value_inst_data(inner) {
        let x = f.resolve(x);
        let src_bytes = int_bytes(f.value_type(x))?;
        let imm = f.iconst_value(f.resolve(sh))?;
        let bits = u64::from(src_bytes) * 8;
        let sh_amt = (imm as u64) & (bits - 1);
        if sh_amt % 8 == 0 && sh_amt + 8 <= bits {
            return Some((x, src_bytes, (sh_amt / 8) as u8));
        }
        return None;
    }
    let src_bytes = int_bytes(f.value_type(inner))?;
    Some((inner, src_bytes, 0))
}

/// Wave 25.2 (`wave25_regalloc_store_bmi1.lean` T9–T17): coalesce contiguous
/// `notrap` `i8` byte stores of shifted slices of a single integer `x` into
/// one little-endian or big-endian `i16`/`i32`/`i64` store (inserting `trunc`
/// before `bswap` when `width(x) > 8*N`).
fn merge_shifted_byte_stores(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.decls.ptr_32 {
        return false;
    }
    let in_single_object = |f: &Function, addr: Value, min_off: i32, width: usize| -> bool {
        match crate::alias::decompose(f, addr, i64::from(min_off)) {
            (Base::Slot(slot), off) => {
                off >= 0
                    && off
                        .checked_add(width as i64)
                        .is_some_and(|end| (end as u64) <= u64::from(f.slots[slot.index()].size))
            }
            (Base::Sym(Symbol::Data(id)) | Base::Tls(id), off) => {
                let d = &cx.decls.datas[id.index()];
                d.linkage == Linkage::Import
                    || (off >= 0
                        && off
                            .checked_add(width as i64)
                            .is_some_and(|end| (end as u64) <= d.bytes.len() as u64))
            }
            (Base::Sym(Symbol::Func(_)) | Base::Unknown, _) => false,
            // Pointer value (`Base::Val`): under Rust / Forge IR's single-object pointer
            // provenance contract (identical to `merge_half_stores` and `slp.rs:254`),
            // contiguous `NOTRAP` offsets derived from a single SSA pointer lie within one
            // allocated object.
            (Base::Val(_), _) => true,
        }
    };
    #[derive(Copy, Clone)]
    struct ByteStore {
        pos: usize,
        inst: Inst,
        src: Value,
        src_bytes: u8,
        lane: u8,
        addr: Value,
        offset: i32,
        flags: MemFlags,
    }
    struct MergePlan {
        last_pos: usize,
        last_inst: Inst,
        dead_pos: SmallVec<[usize; 7]>,
        src: Value,
        src_bytes: u8,
        width: u8,
        is_be: bool,
        addr: Value,
        base_off: i32,
        flags: MemFlags,
    }
    let flush_run = |f: &Function, run: &[ByteStore], plans: &mut SmallVec<[MergePlan; 4]>| {
        let mut i = 0usize;
        while i < run.len() {
            let src_bytes = run[i].src_bytes as usize;
            let mut matched = false;
            for n in [8usize, 4, 2] {
                if n > src_bytes || i + n > run.len() {
                    continue;
                }
                let seg = &run[i..i + n];
                let min_off = seg.iter().map(|s| s.offset).min().unwrap();
                if min_off.checked_add((n - 1) as i32).is_none() {
                    continue;
                }
                if !in_single_object(f, seg[0].addr, min_off, n) {
                    continue;
                }
                let mut seen: u8 = 0;
                let mut lanes = [0u8; 8];
                let mut contig = true;
                for s in seg {
                    let Some(delta) = s.offset.checked_sub(min_off) else {
                        contig = false;
                        break;
                    };
                    if delta < 0 || (delta as usize) >= n {
                        contig = false;
                        break;
                    }
                    let j = delta as usize;
                    let bit = 1u8 << j;
                    if (seen & bit) != 0 {
                        contig = false;
                        break;
                    }
                    seen |= bit;
                    lanes[j] = s.lane;
                }
                if !contig || seen != ((1u16 << n) - 1) as u8 {
                    continue;
                }
                let is_le = (0..n).all(|j| lanes[j] as usize == j);
                let is_be = !is_le && (0..n).all(|j| lanes[j] as usize == n - 1 - j);
                if !is_le && !is_be {
                    continue;
                }
                let mut flags = seg[0].flags;
                for s in &seg[1..] {
                    flags = flags.common(s.flags);
                }
                flags = flags.widened();
                let mut dead_pos = SmallVec::new();
                for s in &seg[..n - 1] {
                    dead_pos.push(s.pos);
                }
                let last = seg[n - 1];
                plans.push(MergePlan {
                    last_pos: last.pos,
                    last_inst: last.inst,
                    dead_pos,
                    src: last.src,
                    src_bytes: last.src_bytes,
                    width: n as u8,
                    is_be,
                    addr: last.addr,
                    base_off: min_off,
                    flags,
                });
                i += n;
                matched = true;
                break;
            }
            if !matched {
                i += 1;
            }
        }
    };

    let mut changed = false;
    let mut run: SmallVec<[ByteStore; 16]> = SmallVec::new();
    let mut plans: SmallVec<[MergePlan; 4]> = SmallVec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        run.clear();
        plans.clear();
        let n_insts = f.block_insts(b).len();
        for k in 0..n_insts {
            let inst = f.block_insts(b)[k];
            let d = *f.inst(inst);
            if let InstData::Store { flags, value, addr, offset } = d {
                if flags.contains(MemFlags::NOTRAP)
                    && !flags.contains(MemFlags::VOLATILE)
                    && !flags.contains(MemFlags::READONLY)
                    && !flags.contains(MemFlags::SCOPED)
                    && let Some((src, src_bytes, lane)) = match_byte_lane(f, value)
                {
                    let addr = f.resolve(addr);
                    if !run.is_empty() && (run[0].addr != addr || run[0].src != src || run.len() >= 64) {
                        flush_run(f, &run, &mut plans);
                        run.clear();
                    }
                    run.push(ByteStore { pos: k, inst, src, src_bytes, lane, addr, offset, flags });
                    continue;
                }
                if !run.is_empty() {
                    flush_run(f, &run, &mut plans);
                    run.clear();
                }
                continue;
            }
            if !run.is_empty() && (d.reads_memory() || d.writes_memory() || d.is_call() || !d.is_pure()) {
                flush_run(f, &run, &mut plans);
                run.clear();
            }
        }
        if !run.is_empty() {
            flush_run(f, &run, &mut plans);
            run.clear();
        }
        if plans.is_empty() {
            continue;
        }
        let mut dead = vec![false; n_insts];
        let mut prefix_insts: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); n_insts];
        for p in &plans {
            for &dp in &p.dead_pos {
                dead[dp] = true;
            }
            let wide_ty = match p.width {
                2 => Type::I16,
                4 => Type::I32,
                8 => Type::I64,
                _ => unreachable!(),
            };
            let mut val = p.src;
            if p.src_bytes > p.width {
                let ti = f.make_inst(InstData::Unary { op: UnaryOp::Trunc, ty: wide_ty, arg: val }, &[wide_ty]);
                f.copy_loc(p.last_inst, ti);
                val = f.first_result(ti);
                prefix_insts[p.last_pos].push(ti);
            }
            if p.is_be {
                let bi_inst = f.make_inst(InstData::Unary { op: UnaryOp::Bswap, ty: wide_ty, arg: val }, &[wide_ty]);
                f.copy_loc(p.last_inst, bi_inst);
                val = f.first_result(bi_inst);
                prefix_insts[p.last_pos].push(bi_inst);
            }
            f.insts[p.last_inst.index()] = InstData::Store {
                flags: p.flags,
                value: val,
                addr: p.addr,
                offset: p.base_off,
            };
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new_insts = Vec::with_capacity(old.len());
        for (k, inst) in old.into_iter().enumerate() {
            if dead[k] {
                continue;
            }
            new_insts.extend_from_slice(&prefix_insts[k]);
            new_insts.push(inst);
        }
        f.blocks[b.index()].insts = new_insts;
        changed = true;
    }
    changed
}

/// `untouched`: the pass has not changed the function so far.
/// `slots`: what the pre-scan knows of the slots, unless it found a potential
/// intra-block overwrite (or cap). The other alias facts then only matter to
/// a block with a dead write, and few functions have one.
fn dse(f: &mut Function, cx: &PassCtx, untouched: bool, slots: Option<SharedAlias>) -> bool {
    let need_intra = slots.is_none();
    let ana = crate::util::analyses_rpo(f);
    let alias = slots.unwrap_or_else(|| AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched));
    let nslots = f.slots.len();
    let local_slot = |l: &Loc| match l.base {
        Base::Slot(s) if !alias.escaped.contains(s.index()) => Some(s),
        _ => None,
    };
    // Slots only this function's accesses and the calls they are passed to
    // can reach (a call that gets the address counts as a read below).
    let private_slot = |l: &Loc| match l.base {
        Base::Slot(s) if alias.is_private(l.base) => Some(s),
        _ => None,
    };
    let read = read_slots(f, &alias.slot_of);

    // Cross-block backward liveness for private stack slots: a write to a
    // private slot is dead if no path from it can read the slot before it is
    // fully overwritten, its lifetime ends, or the function exits.
    // Precompute per-block (gen, kill) transfer functions in a single pass so
    // the backward fixpoint runs purely on flat bitset words without re-walking
    // instructions or cloning BitSets. Also track which blocks can actually
    // contain a dead write when `!need_intra`, so clean blocks are skipped.
    let words = nslots.div_ceil(64);
    let do_liveness = nslots > 0 && nslots <= 512 && f.layout.len() >= 2
        && (0..nslots).any(|si| alias.is_private(Base::Slot(StackSlot::new(si))));
    let nb = f.blocks.len();
    let mut must_visit = BitSet::new(nb);
    let mut needs_live_out_w: Vec<u64> = Vec::new();
    let live_out_words: Vec<u64> = if do_liveness {
        let cfg = &ana.cfg;
        let rpo = ana.rpo();
        let total = nb * words;
        let mut gen_w = vec![0u64; total];
        let mut kill_w = vec![0u64; total];
        if !need_intra {
            needs_live_out_w = vec![0u64; total];
        }
        let last_mask = if nslots % 64 == 0 { u64::MAX } else { (1u64 << (nslots % 64)) - 1 };

        let mark_gen_slot = |slot: Result<Option<StackSlot>, ()>, g: &mut [u64], k: &mut [u64]| match slot {
            Ok(Some(s)) => {
                let idx = s.index();
                let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                g[w] |= bit;
                k[w] &= !bit;
            }
            Ok(None) => {}
            Err(()) => {
                for (wi, (gw, kw)) in g.iter_mut().zip(k.iter_mut()).enumerate() {
                    *gw = if wi + 1 == words { last_mask } else { u64::MAX };
                    *kw = 0;
                }
            }
        };
        let mark_gen_read = |l: &Loc, g: &mut [u64], k: &mut [u64]| {
            let slot = match l.base {
                Base::Slot(s) => Ok(Some(s)),
                Base::Unknown => Err(()),
                Base::Val(v) => alias.private_slot_of(f, v),
                _ => Ok(None),
            };
            mark_gen_slot(slot, g, k);
        };
        let mark_kill_slot = |idx: usize, g: &mut [u64], k: &mut [u64]| {
            let (w, bit) = (idx / 64, 1u64 << (idx % 64));
            g[w] &= !bit;
            k[w] |= bit;
        };

        for &b in rpo {
            let bi = b.index();
            let base = bi * words;
            let g = &mut gen_w[base..base + words];
            let k = &mut kill_w[base..base + words];
            let nl = if !need_intra { Some(&mut needs_live_out_w[base..base + words]) } else { None };
            let mut nl = nl;
            for &i in f.block_insts(b).iter().rev() {
                match *f.inst(i) {
                    InstData::Lifetime { kind: LifetimeKind::End | LifetimeKind::Start, slot } => {
                        if alias.is_private(Base::Slot(slot)) {
                            mark_kill_slot(slot.index(), g, k);
                        }
                    }
                    InstData::Store { flags, value, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                        let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                        if let Some(nl_s) = nl.as_deref_mut() {
                            if local_slot(&l).is_some_and(|s| !read.contains(s.index())) {
                                must_visit.insert(bi);
                            }
                            if let Some(s) = private_slot(&l) {
                                let idx = s.index();
                                let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                                if k[w] & bit != 0 {
                                    must_visit.insert(bi);
                                } else if g[w] & bit == 0 {
                                    nl_s[w] |= bit;
                                }
                            }
                        }
                        if let Some(s) = private_slot(&l)
                            && l.off == 0
                            && l.size >= f.slots[s.index()].size as u64
                        {
                            mark_kill_slot(s.index(), g, k);
                        }
                    }
                    InstData::MemOp { kind, args: [dst, src, len] } => {
                        let size = memop_size(f, len);
                        let ld = loc(f, dst, 0, size);
                        if let Some(nl_s) = nl.as_deref_mut() {
                            if local_slot(&ld).is_some_and(|s| !read.contains(s.index())) {
                                must_visit.insert(bi);
                            }
                            if let Some(s) = private_slot(&ld) {
                                let idx = s.index();
                                let (w, bit) = (idx / 64, 1u64 << (idx % 64));
                                if k[w] & bit != 0 {
                                    must_visit.insert(bi);
                                } else if g[w] & bit == 0 {
                                    nl_s[w] |= bit;
                                }
                            }
                        }
                        if let Some(s) = private_slot(&ld)
                            && ld.off == 0
                            && size != u64::MAX
                            && size >= f.slots[s.index()].size as u64
                        {
                            mark_kill_slot(s.index(), g, k);
                        }
                        if kind != MemOpKind::Set {
                            let ls = loc(f, src, 0, size);
                            mark_gen_read(&ls, g, k);
                        }
                    }
                    InstData::Load { ty, addr, offset, .. } => {
                        let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                        mark_gen_read(&l, g, k);
                    }
                    InstData::AtomicLoad { addr, ty, .. }
                    | InstData::AtomicRmw { addr, ty, .. }
                    | InstData::AtomicCas { addr, ty, .. } => {
                        let l = loc(f, addr, 0, ty.bytes() as u64);
                        mark_gen_read(&l, g, k);
                    }
                    InstData::Call { .. } | InstData::CallIndirect { .. } => {
                        f.for_each_arg(i, |a| {
                            mark_gen_slot(alias.private_slot_of(f, a), g, k);
                        });
                    }
                    _ => {}
                }
            }
        }

        let mut live_in = vec![0u64; total];
        let mut live_out = vec![0u64; total];
        let mut converged = false;
        if words == 1 {
            for _ in 0..64 {
                let mut fp_changed = false;
                for &b in rpo.iter().rev() {
                    let bi = b.index();
                    let mut out = 0u64;
                    for &succ in cfg.succs(b) {
                        out |= live_in[succ.index()];
                    }
                    live_out[bi] = out;
                    let new_in = (out & !kill_w[bi]) | gen_w[bi];
                    if new_in != live_in[bi] {
                        live_in[bi] = new_in;
                        fp_changed = true;
                    }
                }
                if !fp_changed {
                    converged = true;
                    break;
                }
            }
        } else {
            for _ in 0..64 {
                let mut fp_changed = false;
                for &b in rpo.iter().rev() {
                    let base = b.index() * words;
                    let succs = cfg.succs(b);
                    for w in 0..words {
                        let mut out = 0u64;
                        for &succ in succs {
                            out |= live_in[succ.index() * words + w];
                        }
                        live_out[base + w] = out;
                        let new_in = (out & !kill_w[base + w]) | gen_w[base + w];
                        if new_in != live_in[base + w] {
                            live_in[base + w] = new_in;
                            fp_changed = true;
                        }
                    }
                }
                if !fp_changed {
                    converged = true;
                    break;
                }
            }
        }
        if converged { live_out } else { Vec::new() }
    } else {
        Vec::new()
    };
    let do_liveness = !live_out_words.is_empty();
    let skip_clean_blocks = !need_intra && do_liveness && ana.rpo().len() == f.layout.len();
    let clean = |b: Block| {
        let base = b.index() * words;
        skip_clean_blocks
            && !must_visit.contains(b.index())
            && (0..words).all(|w| (needs_live_out_w[base + w] & !live_out_words[base + w]) == 0)
    };
    if f.layout.iter().all(|&b| clean(b)) {
        return false;
    }
    let all_facts;
    let alias: &AliasInfo = if need_intra {
        &alias
    } else {
        all_facts = AliasInfo::shared_recycled(f, ana.rpo(), cx, untouched);
        &all_facts
    };
    drop(ana);

    let mut changed = false;
    let mut killed: SmallVec<[Loc; MAX_KILLED]> = SmallVec::new();
    let mut read_after = BitSet::new(nslots);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if clean(b) {
            continue;
        }
        killed.clear();
        let insts = f.block_insts(b);
        let exit_dead = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. }));
        let has_liveness = do_liveness || exit_dead;
        read_after.clear();
        if do_liveness {
            let base = b.index() * words;
            for wi in 0..words {
                let mut bits = live_out_words[base + wi];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    read_after.insert(wi * 64 + tz);
                    bits &= bits - 1;
                }
            }
        }
        let mut dead: SmallVec<[Inst; 4]> = SmallVec::new();
        let invoking = f.invoking_call(b);
        for &i in insts.iter().rev() {
            if Some(i) == invoking {
                // The unwind edge leaves here: what was stored before the
                // call is what the landing pad sees.
                killed.clear();
            }
            match *f.inst(i) {
                InstData::Lifetime { kind: LifetimeKind::End | LifetimeKind::Start, slot } => {
                    if alias.is_private(Base::Slot(slot)) {
                        read_after.remove(slot.index());
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    if flags.contains(MemFlags::VOLATILE) {
                        continue;
                    }
                    let never_read = local_slot(&l).is_some_and(|s| !read.contains(s.index()));
                    let dead_after = has_liveness && private_slot(&l).is_some_and(|s| !read_after.contains(s.index()));
                    if never_read || dead_after || fully_overwritten(&l, &killed) {
                        dead.push(i);
                    } else {
                        if let Some(s) = private_slot(&l)
                            && l.off == 0
                            && l.size >= f.slots[s.index()].size as u64
                        {
                            read_after.remove(s.index());
                        }
                        if l.base != Base::Unknown && killed.len() < MAX_KILLED {
                            killed.push(l);
                        }
                    }
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    killed.retain(|k| !alias.may_alias_at(b, i, k, &l));
                    mark_read(f, alias, &l, &mut read_after, nslots);
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    // Backward scan: the write (dst) happens after the read (src).
                    let size = memop_size(f, len);
                    let ld = loc(f, dst, 0, size);
                    let never_read = local_slot(&ld).is_some_and(|s| !read.contains(s.index()));
                    let dead_after = has_liveness && private_slot(&ld).is_some_and(|s| !read_after.contains(s.index()));
                    if never_read || dead_after || fully_overwritten(&ld, &killed) {
                        dead.push(i);
                    } else {
                        if let Some(s) = private_slot(&ld)
                            && ld.off == 0
                            && size != u64::MAX
                            && size >= f.slots[s.index()].size as u64
                        {
                            read_after.remove(s.index());
                        }
                        if size != u64::MAX && ld.base != Base::Unknown && killed.len() < MAX_KILLED {
                            killed.push(ld);
                        }
                    }
                    if kind != MemOpKind::Set {
                        let ls = loc(f, src, 0, size);
                        killed.retain(|k| !alias.may_alias_at(b, i, k, &ls));
                        mark_read(f, alias, &ls, &mut read_after, nslots);
                    }
                }
                InstData::AtomicLoad { addr, ty, .. } => {
                    let l = loc(f, addr, 0, ty.bytes() as u64);
                    mark_read(f, alias, &l, &mut read_after, nslots);
                    // Even a non-escaping slot can be read atomically. A
                    // later overwrite cannot kill the value this load sees.
                    killed.retain(|k| alias.is_local(k.base) && !alias.may_alias_at(b, i, k, &l));
                }
                InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => {
                    let l = loc(f, addr, 0, ty.bytes() as u64);
                    mark_read(f, alias, &l, &mut read_after, nslots);
                    killed.retain(|k| alias.is_local(k.base) && !alias.may_alias_at(b, i, k, &l));
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() => {
                    // A store the call cannot read stays overwritten by the
                    // later one (if the call does not return, nothing reads
                    // it at all).
                    // A call that unwinds out of the function leaves the
                    // caller-visible memory to the callers' landing pads.
                    let unwinds = cx.call_may_unwind(f, i);
                    killed.retain(|k| !alias.call_may_read(f, cx, i, k) && (!unwinds || alias.is_local(k.base)));
                    f.for_each_arg(i, |a| {
                        mark_slot(alias.private_slot_of(f, a), &mut read_after, nslots);
                    });
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    killed.retain(|k| alias.is_local(k.base));
                    f.for_each_arg(i, |a| {
                        mark_slot(alias.private_slot_of(f, a), &mut read_after, nslots);
                    });
                }
                InstData::Fence { .. } | InstData::AtomicStore { .. } => {
                    killed.retain(|k| alias.is_local(k.base));
                }
                _ => {}
            }
        }
        if !dead.is_empty() {
            f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
            changed = true;
        }
    }
    changed
}

/// Whether `dse` may find a write to a private slot at the end of a block
/// that returns or traps that nothing after it in the block reads
/// (`dead_at_exit`). `private` and `slot_read` may answer for more slots
/// and see fewer reads than the alias facts `dse` uses: this only says no
/// when `dse` finds none.
fn may_have_dead_exit_write(
    f: &Function,
    cx: &PassCtx,
    private: impl Fn(StackSlot) -> bool,
    slot_read: impl Fn(Value) -> Result<Option<StackSlot>, ()>,
) -> bool {
    let nslots = f.slots.len();
    let mut read_after = BitSet::new(nslots);
    let mark = |l: &Loc, read_after: &mut BitSet| {
        let slot = match l.base {
            Base::Slot(s) => Ok(Some(s)),
            Base::Unknown => Err(()),
            Base::Val(v) => slot_read(v),
            _ => Ok(None),
        };
        mark_slot(slot, read_after, nslots);
    };
    let dead = |l: &Loc, read_after: &BitSet| matches!(l.base, Base::Slot(s) if private(s) && !read_after.contains(s.index()));
    for &b in &f.layout {
        let insts = f.block_insts(b);
        if !matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Return { .. } | InstData::Trap { .. })) {
            continue;
        }
        read_after.clear();
        for &i in insts.iter().rev() {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) {
                        continue;
                    }
                    if dead(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), &read_after) {
                        return true;
                    }
                }
                InstData::Load { ty, addr, offset, .. } => mark(&loc(f, addr, offset as i64, ty.bytes() as u64), &mut read_after),
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    let size = memop_size(f, len);
                    if dead(&loc(f, dst, 0, size), &read_after) {
                        return true;
                    }
                    if kind != MemOpKind::Set {
                        mark(&loc(f, src, 0, size), &mut read_after);
                    }
                }
                InstData::AtomicLoad { addr, ty, .. } | InstData::AtomicRmw { addr, ty, .. } | InstData::AtomicCas { addr, ty, .. } => {
                    mark(&loc(f, addr, 0, ty.bytes() as u64), &mut read_after);
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() => {
                    f.for_each_arg(i, |a| mark_slot(slot_read(a), &mut read_after, nslots));
                }
                _ => {}
            }
        }
    }
    false
}

/// The later writes `dse` remembers in a block: as many as the 16-byte
/// stores of a 512-byte memset.
const MAX_KILLED: usize = 32;

/// Slots read anywhere, including through deeply derived addresses.
fn read_slots(f: &Function, slots: &[StackSlot]) -> BitSet {
    let mut read = BitSet::new(f.slots.len());
    if f.slots.is_empty() {
        return read;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let a = match *f.inst(i) {
                InstData::Load { addr, .. }
                | InstData::AtomicLoad { addr, .. }
                | InstData::AtomicRmw { addr, .. }
                | InstData::AtomicCas { addr, .. } => addr,
                InstData::MemOp { kind, args: [_, src, _] } if kind != MemOpKind::Set => src,
                _ => continue,
            };
            let v = if resolved { a } else { f.resolve(a) };
            let s = slots.get(v.index()).copied().unwrap_or(StackSlot::INVALID);
            if s.is_valid() {
                read.insert(s.index());
            }
        }
    }
    read
}

fn mark_read(f: &Function, alias: &AliasInfo, l: &Loc, read_after: &mut BitSet, nslots: usize) {
    let slot = match l.base {
        Base::Slot(s) => Ok(Some(s)),
        Base::Unknown => Err(()),
        Base::Val(v) => alias.private_slot_of(f, v),
        _ => Ok(None),
    };
    mark_slot(slot, read_after, nslots);
}

fn mark_slot(slot: Result<Option<StackSlot>, ()>, read_after: &mut BitSet, nslots: usize) {
    match slot {
        Ok(Some(s)) => {
            read_after.insert(s.index());
        }
        Ok(None) => {}
        // Could read any slot.
        Err(()) => (0..nslots).for_each(|i| {
            read_after.insert(i);
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_store_is_dead_only_if_later_writes_cover_all_unread_bytes() {
        for (high_offset, intervening, wide_flags, escape, expected) in [
            (4, "", "", "", 2),
            (5, "", "", "", 3),
            (4, "v5 = load.i32 volatile v2+4", "", "", 3),
            (4, "", "volatile", "", 3),
            // Escaped, but nothing can read the slot between the stores.
            (4, "", "", "call @escape(v2)", 2),
            (4, "call @escape(v2)", "", "", 3),
        ] {
            let src = format!(r#"
decl @escape(i64) import
func @f(i32, i32) -> i64 export {{
  ss0 = slot 16 align 8
block0(v0: i32, v1: i32):
  v2 = stack_addr ss0
  {escape}
  v3 = iconst.i64 0x123456789abcdef
  store {wide_flags} v3, v2
  store v0, v2
  {intervening}
  store v1, v2+{high_offset}
  jump block1
block1:
  v4 = load.i64 v2
  return v4
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let changed = run(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
            assert_eq!(stores, expected, "{src}");
            assert_eq!(changed, expected == 2, "{src}");
        }
    }

    /// `memset(out, 0, 64)` before four 16-byte stores to `out`: the zeroing
    /// of a cipher's output block that a vector loop then writes whole.
    #[test]
    fn memset_through_an_argument_dies_under_stores_that_cover_it() {
        for (offsets, between, dead) in [
            ([0, 16, 32, 48], "", true),
            ([48, 0, 32, 16], "", true),
            // A gap at 40..48.
            ([0, 16, 24, 48], "", false),
            // The loop reads what the memset wrote.
            ([0, 16, 32, 48], "v9 = load.i32 v0+20", false),
            ([0, 16, 32, 48], "v9 = load.i32 v1", false),
            ([0, 16, 32, 48], "call @escape(v1)", false),
        ] {
            let [a, b, c, d] = offsets;
            let src = format!(r#"
decl @escape(i64) import
func @f(i64, i64, v128) export {{
block0(v0: i64, v1: i64, v2: v128):
  v3 = iconst.i8 0
  v4 = iconst.i64 64
  memset v0, v3, v4
  {between}
  store v2, v0+{a}
  store v2, v0+{b}
  store v2, v0+{c}
  store v2, v0+{d}
  return
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            run(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let memsets = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::MemOp { .. })).count();
            assert_eq!(memsets == 0, dead, "{src}");
        }
    }

    #[test]
    fn removes_store_back_across_single_pred_chain() {
        let src_ok = r#"
func @f(i64, i64) -> i64 export {
block0(p: i64, cond: i64):
  v = load.i64 p+8
  brif cond, block1, block2
block1:
  store v, p+8
  return v
block2:
  z = iconst.i64 0
  return z
}
"#;
        let mut m = forge_ir::parse::parse_module(src_ok).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(f, &cx));
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
        let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores, 0, "redundant store-back across single-pred edge should be removed:
{f}");

        let src_clobber = r#"
func @g(i64, i64, i64) -> i64 export {
block0(p: i64, q: i64, cond: i64):
  v = load.i64 p+8
  store cond, q+8
  brif cond, block1, block2
block1:
  store v, p+8
  return v
block2:
  z = iconst.i64 0
  return z
}
"#;
        let mut m2 = forge_ir::parse::parse_module(src_clobber).unwrap();
        let f2 = m2.bodies.iter_mut().flatten().next().unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O3, attrs: None };
        run(f2, &cx2);
        forge_ir::verify::verify_function(f2, Some(&m2.decls)).unwrap();
        let stores2 = f2.layout_insts().filter(|&(_, i)| matches!(f2.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores2, 2, "may-alias intervening store must prevent store-back removal:
{f2}");
    }

    #[test]
    fn cross_block_dse_eliminates_dead_slot_copy_and_preserves_live_path() {
        let src_dead = r#"
func @dead_copy(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(src: i64, cond: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  n = iconst.i64 32
  memcpy p0, src, n
  brif cond, block1, block2
block1:
  memcpy p1, p0, n
  v = load.i64 p1
  lifetime_end ss0
  return v
block2:
  lifetime_end ss0
  z = iconst.i64 0
  return z
}
"#;
        // On block2 ss0 is dead; on block1 ss0 is read, so memcpy p0, src must stay.
        let mut m_live = forge_ir::parse::parse_module(src_dead).unwrap();
        let f_live = m_live.bodies.iter_mut().flatten().next().unwrap();
        let cx_live = PassCtx { decls: &m_live.decls, level: crate::OptLevel::O3, attrs: None };
        run(f_live, &cx_live);
        forge_ir::verify::verify_function(f_live, Some(&m_live.decls)).unwrap();
        let copies_live = f_live.layout_insts().filter(|&(_, i)| matches!(f_live.inst(i), InstData::MemOp { .. })).count();
        assert_eq!(copies_live, 2, "live read in one branch must keep memcpy:
{f_live}");

        // When neither branch reads ss0 before lifetime_end / overwrite, memcpy dies.
        let src_both_dead = r#"
func @both_dead(i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(src: i64, cond: i64):
  p0 = stack_addr ss0
  n = iconst.i64 32
  memcpy p0, src, n
  brif cond, block1, block2
block1:
  memcpy p0, src, n
  v = load.i64 p0
  return v
block2:
  lifetime_end ss0
  z = iconst.i64 0
  return z
}
"#;
        let mut m_dead = forge_ir::parse::parse_module(src_both_dead).unwrap();
        let f_dead = m_dead.bodies.iter_mut().flatten().next().unwrap();
        let cx_dead = PassCtx { decls: &m_dead.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(f_dead, &cx_dead));
        forge_ir::verify::verify_function(f_dead, Some(&m_dead.decls)).unwrap();
        let copies_dead = f_dead.layout_insts().filter(|&(_, i)| matches!(f_dead.inst(i), InstData::MemOp { .. })).count();
        assert_eq!(copies_dead, 1, "first memcpy overwritten in block1 and dead in block2 must be removed:
{f_dead}");
    }

    #[test]
    fn merge_half_stores_through_disjoint_insertlane_chain() {
        // Case 1 (ChaCha20 impl_avx2 counter writeback): lane 0 is extracted
        // from a vector updated in i32 lanes 0 and 1, while instcombine
        // simplified lane 1's extract back to the base vector. Both stores
        // still write the exact 16 bytes of the updated vector and must merge
        // into a single 16-byte vector store.
        let src_lo = r#"
func @merge_lo(i64, i32, i32) export {
block0(p: i64, lo: i32, hi: i32):
  base = load.v128 notrap p+32
  u1 = insertlane.i32x4 base, hi, 1
  u2 = insertlane.i32x4 u1, lo, 0
  h0 = extractlane.i64x2 u2, 0
  store notrap aligned h0, p+32
  h1 = extractlane.i64x2 base, 1
  store notrap aligned h1, p+40
  return
}
"#;
        let mut m_lo = forge_ir::parse::parse_module(src_lo).unwrap();
        let f_lo = m_lo.bodies.iter_mut().flatten().next().unwrap();
        let cx_lo = PassCtx { decls: &m_lo.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(f_lo, &cx_lo));
        forge_ir::verify::verify_function(f_lo, Some(&m_lo.decls)).unwrap();
        let stores_lo: Vec<_> = f_lo
            .layout_insts()
            .filter_map(|(_, i)| match *f_lo.inst(i) {
                InstData::Store { value, offset, .. } => Some((f_lo.value_type(value), offset)),
                _ => None,
            })
            .collect();
        assert_eq!(stores_lo, vec![(Type::V128, 32)], "low-half insert chain must merge into one v128 store:\n{f_lo}");

        // Case 2 (symmetric): lane 1 is extracted from a vector updated only in
        // i32 lanes 2 and 3, while lane 0 is extracted from the base vector.
        let src_hi = r#"
func @merge_hi(i64, i32, i32) export {
block0(p: i64, a: i32, b: i32):
  base = load.v128 notrap p+32
  u1 = insertlane.i32x4 base, a, 2
  u2 = insertlane.i32x4 u1, b, 3
  h0 = extractlane.i64x2 base, 0
  store notrap aligned h0, p+32
  h1 = extractlane.i64x2 u2, 1
  store notrap aligned h1, p+40
  return
}
"#;
        let mut m_hi = forge_ir::parse::parse_module(src_hi).unwrap();
        let f_hi = m_hi.bodies.iter_mut().flatten().next().unwrap();
        let cx_hi = PassCtx { decls: &m_hi.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(f_hi, &cx_hi));
        forge_ir::verify::verify_function(f_hi, Some(&m_hi.decls)).unwrap();
        let stores_hi: Vec<_> = f_hi
            .layout_insts()
            .filter_map(|(_, i)| match *f_hi.inst(i) {
                InstData::Store { value, offset, .. } => Some((f_hi.value_type(value), offset)),
                _ => None,
            })
            .collect();
        assert_eq!(stores_hi, vec![(Type::V128, 32)], "high-half insert chain must merge into one v128 store:\n{f_hi}");

        // Negative case: v0 modifies a lane in the high half (lane 2) so
        // extractlane(v0, 1) != extractlane(base, 1). Must NOT merge.
        let src_overlap = r#"
func @no_merge_overlap(i64, i32, i32) export {
block0(p: i64, a: i32, b: i32):
  base = load.v128 notrap p+32
  u1 = insertlane.i32x4 base, a, 2
  u2 = insertlane.i32x4 u1, b, 0
  h0 = extractlane.i64x2 u2, 0
  store notrap aligned h0, p+32
  h1 = extractlane.i64x2 base, 1
  store notrap aligned h1, p+40
  return
}
"#;
        let mut m_ov = forge_ir::parse::parse_module(src_overlap).unwrap();
        let f_ov = m_ov.bodies.iter_mut().flatten().next().unwrap();
        let cx_ov = PassCtx { decls: &m_ov.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(!run(f_ov, &cx_ov));
        forge_ir::verify::verify_function(f_ov, Some(&m_ov.decls)).unwrap();
        let stores_ov: Vec<_> = f_ov
            .layout_insts()
            .filter_map(|(_, i)| match *f_ov.inst(i) {
                InstData::Store { value, offset, .. } => Some((f_ov.value_type(value), offset)),
                _ => None,
            })
            .collect();
        assert_eq!(
            stores_ov,
            vec![(Type::I64, 32), (Type::I64, 40)],
            "overlapping insertlane in untouched half must prevent half-store merge:\n{f_ov}"
        );

        // Negative case 2: v0 and v1 diverge from a shared base (different
        // branches modifying different halves); neither vector holds both halves.
        let src_diverge = r#"
func @no_merge_diverge(i64, i32, i32) export {
block0(p: i64, a: i32, b: i32):
  base = load.v128 notrap p+32
  u0 = insertlane.i32x4 base, a, 0
  u1 = insertlane.i32x4 base, b, 2
  h0 = extractlane.i64x2 u0, 0
  store notrap aligned h0, p+32
  h1 = extractlane.i64x2 u1, 1
  store notrap aligned h1, p+40
  return
}
"#;
        let mut m_div = forge_ir::parse::parse_module(src_diverge).unwrap();
        let f_div = m_div.bodies.iter_mut().flatten().next().unwrap();
        let cx_div = PassCtx { decls: &m_div.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(!run(f_div, &cx_div));
        forge_ir::verify::verify_function(f_div, Some(&m_div.decls)).unwrap();
        let stores_div: Vec<_> = f_div
            .layout_insts()
            .filter_map(|(_, i)| match *f_div.inst(i) {
                InstData::Store { value, offset, .. } => Some((f_div.value_type(value), offset)),
                _ => None,
            })
            .collect();
        assert_eq!(
            stores_div,
            vec![(Type::I64, 32), (Type::I64, 40)],
            "divergent insertlane chains must not merge:\n{f_div}"
        );

        // End-to-end pipeline case: `instcombine` rewrites
        // `extractlane.i64x2(u2, 1)` back to `extractlane.i64x2(base, 1)`
        // before `dse::merge_half_stores` runs; full O3 must still emit a
        // single 16-byte `v128` store and preserve exact semantics.
        let src_e2e = r#"
func @writeback(i64, i32, i32) export {
block0(p: i64, lo: i32, hi: i32):
  base = load.v128 notrap p+32
  u1 = insertlane.i32x4 base, hi, 1
  u2 = insertlane.i32x4 u1, lo, 0
  h0 = extractlane.i64x2 u2, 0
  store notrap aligned h0, p+32
  h1 = extractlane.i64x2 u2, 1
  store notrap aligned h1, p+40
  return
}
func @harness(i32, i32) -> i64 export {
  ss0 = slot 48 align 16
block0(lo: i32, hi: i32):
  p = stack_addr ss0
  init = vconst 0x1122334455667788, 0x99aabbccddeeff01
  store notrap init, p+32
  call @writeback(p, lo, hi)
  a = load.i64 notrap p+32
  b = load.i64 notrap p+40
  r = bxor a, b
  return r
}
"#;
        let orig_e2e = forge_ir::parse::parse_module(src_e2e).unwrap();
        forge_ir::verify::verify_module(&orig_e2e).unwrap();
        let mut opt_e2e = orig_e2e.clone();
        crate::inline::optimize_module_with_inlining(&mut opt_e2e, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&opt_e2e).unwrap();
        let wb_id = opt_e2e.decls.func_by_name("writeback").unwrap();
        let wb = opt_e2e.body(wb_id).unwrap();
        let wb_stores: Vec<_> = wb
            .layout_insts()
            .filter_map(|(_, i)| match *wb.inst(i) {
                InstData::Store { value, offset, .. } => Some((wb.value_type(value), offset)),
                _ => None,
            })
            .collect();
        assert_eq!(
            wb_stores,
            vec![(Type::V128, 32)],
            "full O3 pipeline must keep a single v128 store after instcombine simplifies extractlane:\n{wb}"
        );
        let args = [forge_interp::Val::i32(0x1234_5678), forge_interp::Val::i32(0x9abc_def0u32 as i32)];
        let want = forge_interp::run_outcome(&orig_e2e, orig_e2e.decls.func_by_name("harness").unwrap(), &args, 10_000);
        let got = forge_interp::run_outcome(&opt_e2e, opt_e2e.decls.func_by_name("harness").unwrap(), &args, 10_000);
        forge_interp::check_refines(&want, &got).unwrap();
    }

    #[test]
    fn merge_shifted_byte_stores_wave25_and_guards() {
        let store_types = |f: &Function| -> Vec<(Type, i32, MemFlags)> {
            f.layout_insts()
                .filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Store { flags, value, offset, .. } => Some((f.value_type(value), offset, flags)),
                    _ => None,
                })
                .collect()
        };

        // 1. i64 LE (arrow_row::fixed::encode_not_null::<f64> pattern: 8 byte stores -> 1 i64 store,
        //    with interleaved pure ops, sshr, and band 0xff).
        let src_i64_le = r#"
func @enc_le64(i64, i64) export {
block0(p: i64, x: i64):
  m = iconst.i64 255
  x0 = band x, m
  b0 = trunc.i8 x0
  store notrap aligned b0, p+1
  k8 = iconst.i64 8
  s1 = ushr x, k8
  b1 = trunc.i8 s1
  store notrap b1, p+2
  k16 = iconst.i64 16
  s2 = sshr x, k16
  b2 = trunc.i8 s2
  store notrap b2, p+3
  k24 = iconst.i64 24
  s3 = ushr x, k24
  s3m = band s3, m
  b3 = trunc.i8 s3m
  store notrap b3, p+4
  k32 = iconst.i64 32
  s4 = ushr x, k32
  b4 = trunc.i8 s4
  store notrap b4, p+5
  k40 = iconst.i64 40
  s5 = sshr x, k40
  b5 = trunc.i8 s5
  store notrap b5, p+6
  k48 = iconst.i64 48
  s6 = ushr x, k48
  b6 = trunc.i8 s6
  store notrap b6, p+7
  k56 = iconst.i64 56
  s7 = ushr x, k56
  b7 = trunc.i8 s7
  store notrap b7, p+8
  return
}
func @harness(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(x: i64):
  p = stack_addr ss0
  call @enc_le64(p, x)
  r = load.i64 notrap p+1
  return r
}
"#;
        let orig_le64 = forge_ir::parse::parse_module(src_i64_le).unwrap();
        let mut opt_le64 = orig_le64.clone();
        {
            let decls = &opt_le64.decls;
            let f = opt_le64.bodies[0].as_mut().unwrap();
            let cx = PassCtx { decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(f, &cx));
            forge_ir::verify::verify_function(f, Some(decls)).unwrap();
            let st = store_types(f);
            assert_eq!(st.len(), 1, "expected 1 merged i64 store:\n{f}");
            assert_eq!((st[0].0, st[0].1), (Type::I64, 1));
            assert!(st[0].2.contains(MemFlags::NOTRAP) && !st[0].2.contains(MemFlags::ALIGNED));
        }
        let args = [forge_interp::Val::i64(0x8172_6354_4536_2718u64 as i64)];
        let want = forge_interp::run_outcome(&orig_le64, orig_le64.decls.func_by_name("harness").unwrap(), &args, 10_000);
        let got = forge_interp::run_outcome(&opt_le64, opt_le64.decls.func_by_name("harness").unwrap(), &args, 10_000);
        forge_interp::check_refines(&want, &got).unwrap();

        // 2. i64 BE, i32 LE/BE, i16 LE/BE, and wider i64 -> i32 BE (must trunc BEFORE bswap!).
        let src_combos = r#"
func @enc_be64(i64, i64) export {
block0(p: i64, x: i64):
  k56 = iconst.i64 56
  s7 = ushr x, k56
  b7 = trunc.i8 s7
  store notrap b7, p+0
  k48 = iconst.i64 48
  s6 = ushr x, k48
  b6 = trunc.i8 s6
  store notrap b6, p+1
  k40 = iconst.i64 40
  s5 = ushr x, k40
  b5 = trunc.i8 s5
  store notrap b5, p+2
  k32 = iconst.i64 32
  s4 = ushr x, k32
  b4 = trunc.i8 s4
  store notrap b4, p+3
  k24 = iconst.i64 24
  s3 = ushr x, k24
  b3 = trunc.i8 s3
  store notrap b3, p+4
  k16 = iconst.i64 16
  s2 = ushr x, k16
  b2 = trunc.i8 s2
  store notrap b2, p+5
  k8 = iconst.i64 8
  s1 = ushr x, k8
  b1 = trunc.i8 s1
  store notrap b1, p+6
  b0 = trunc.i8 x
  store notrap b0, p+7
  return
}
func @enc_wide64_to_be32(i64, i64) export {
block0(p: i64, x: i64):
  k24 = iconst.i64 24
  s3 = ushr x, k24
  b3 = trunc.i8 s3
  store notrap b3, p+8
  k16 = iconst.i64 16
  s2 = ushr x, k16
  b2 = trunc.i8 s2
  store notrap b2, p+9
  k8 = iconst.i64 8
  s1 = ushr x, k8
  b1 = trunc.i8 s1
  store notrap b1, p+10
  b0 = trunc.i8 x
  store notrap b0, p+11
  return
}
func @enc_le16_be16(i64, i16, i16) export {
block0(p: i64, a: i16, b: i16):
  k8 = iconst.i16 8
  a1 = ushr a, k8
  ab1 = trunc.i8 a1
  store notrap ab1, p+13
  ab0 = trunc.i8 a
  store notrap ab0, p+12
  b1 = ushr b, k8
  bb1 = trunc.i8 b1
  store notrap bb1, p+14
  bb0 = trunc.i8 b
  store notrap bb0, p+15
  return
}
func @harness(i64, i16, i16) -> i64 export {
  ss0 = slot 16 align 8
block0(x: i64, a: i16, b: i16):
  p = stack_addr ss0
  call @enc_be64(p, x)
  call @enc_wide64_to_be32(p, x)
  call @enc_le16_be16(p, a, b)
  lo = load.i64 notrap p+0
  hi = load.i64 notrap p+8
  r = bxor lo, hi
  return r
}
"#;
        let orig_c = forge_ir::parse::parse_module(src_combos).unwrap();
        let mut opt_c = orig_c.clone();
        for fi in 0..3 {
            let decls = &opt_c.decls;
            let f = opt_c.bodies[fi].as_mut().unwrap();
            let cx = PassCtx { decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(f, &cx), "func {fi} must merge");
            forge_ir::verify::verify_function(f, Some(decls)).unwrap();
        }
        assert_eq!(store_types(opt_c.bodies[0].as_ref().unwrap()).len(), 1);
        assert_eq!(store_types(opt_c.bodies[0].as_ref().unwrap())[0].0, Type::I64);
        assert_eq!(store_types(opt_c.bodies[1].as_ref().unwrap()).len(), 1);
        assert_eq!(store_types(opt_c.bodies[1].as_ref().unwrap())[0].0, Type::I32);
        let st16 = store_types(opt_c.bodies[2].as_ref().unwrap());
        assert_eq!(st16.len(), 2);
        assert_eq!((st16[0].0, st16[0].1), (Type::I16, 12));
        assert_eq!((st16[1].0, st16[1].1), (Type::I16, 14));
        let args_c = [
            forge_interp::Val::i64(0x1122_3344_5566_7788u64 as i64),
            forge_interp::Val::i16(0x1234),
            forge_interp::Val::i16(0x5678),
        ];
        let want_c = forge_interp::run_outcome(&orig_c, orig_c.decls.func_by_name("harness").unwrap(), &args_c, 10_000);
        let got_c = forge_interp::run_outcome(&opt_c, opt_c.decls.func_by_name("harness").unwrap(), &args_c, 10_000);
        forge_interp::check_refines(&want_c, &got_c).unwrap();

        // 3. Negative guards: missing notrap, volatile, readonly, scoped, ptr_32,
        //    intervening aliasing load, and i32::MAX offset overflow must NOT merge.
        let neg_cases = [
            // Missing notrap on second store
            "func @no_notrap(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap b0, p+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store b1, p+1\n  return\n}\n",
            // Volatile store
            "func @no_vol(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap volatile b0, p+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+1\n  return\n}\n",
            // Readonly / scoped store flags
            "func @no_ro(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap readonly b0, p+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+1\n  return\n}\n",
            "func @no_scoped(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap scoped b0, p+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+1\n  return\n}\n",
            // Intervening load barrier
            "func @no_barrier(i64, i64, i16) -> i8 export {\nblock0(p: i64, q: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap b0, p+0\n  v = load.i8 notrap q+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+1\n  return v\n}\n",
            // i32::MAX offset overflow
            "func @no_ovf(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap b0, p+2147483647\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+-2147483648\n  return\n}\n",
            // Duplicate offset
            "func @no_dup(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap b0, p+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+0\n  return\n}\n",
            // Masked non-byte-aligned shift (20 mod 16 = 4)
            "func @no_shift(i64, i16) export {\nblock0(p: i64, x: i16):\n  b0 = trunc.i8 x\n  store notrap b0, p+0\n  k20 = iconst.i16 20\n  s1 = ushr x, k20\n  b1 = trunc.i8 s1\n  store notrap b1, p+1\n  return\n}\n",
        ];
        for src in neg_cases {
            let mut m = forge_ir::parse::parse_module(src).unwrap();
            let f = m.bodies[0].as_mut().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            if src.contains("@no_dup") {
                // Full DSE may eliminate the dead first store at p+0, but must never widen to i16!
                let _ = run(f, &cx);
                assert!(store_types(f).iter().all(|(ty, _, _)| *ty == Type::I8), "duplicate offset must not widen:\n{f}");
            } else {
                assert!(!run(f, &cx), "negative case must not merge:\n{src}");
                assert_eq!(store_types(f).len(), 2);
            }
        }

        // Cross-object StackSlot guard: two adjacent 1-byte stack slots; p = stack_addr ss0;
        // storing at p+0 and p+1 must NOT widen into a 2-byte store (would trap StackProvenance!).
        let src_cross_slot = r#"
func @no_cross_slot(i16) -> i8 export {
  ss0 = slot 1 align 1
  ss1 = slot 1 align 1
block0(x: i16):
  p = stack_addr ss0
  q = stack_addr ss1
  b0 = trunc.i8 x
  store notrap b0, p+0
  k8 = iconst.i16 8
  s1 = ushr x, k8
  b1 = trunc.i8 s1
  store notrap b1, p+1
  r0 = load.i8 notrap p+0
  r1 = load.i8 notrap q+0
  r = iadd r0, r1
  return r
}
"#;
        let orig_cs = forge_ir::parse::parse_module(src_cross_slot).unwrap();
        let mut opt_cs = orig_cs.clone();
        {
            let decls = &opt_cs.decls;
            let f = opt_cs.bodies[0].as_mut().unwrap();
            let cx = PassCtx { decls, level: crate::OptLevel::O3, attrs: None };
            assert!(!run(f, &cx), "cross-slot byte stores must not widen past slot size:\n{f}");
            assert!(store_types(f).iter().all(|(ty, _, _)| *ty == Type::I8));
        }
        let args_cs = [forge_interp::Val::i16(0x1234)];
        let want_cs = forge_interp::run_outcome(&orig_cs, orig_cs.decls.func_by_name("no_cross_slot").unwrap(), &args_cs, 10_000);
        let got_cs = forge_interp::run_outcome(&opt_cs, opt_cs.decls.func_by_name("no_cross_slot").unwrap(), &args_cs, 10_000);
        forge_interp::check_refines(&want_cs, &got_cs).unwrap();

        // Masked byte-aligned shift (24 mod 16 = 8): valid and must refine!
        let src_masked_sh = r#"
func @masked_sh(i64, i16) export {
block0(p: i64, x: i16):
  b0 = trunc.i8 x
  store notrap b0, p+0
  k24 = iconst.i16 24
  s1 = ushr x, k24
  b1 = trunc.i8 s1
  store notrap b1, p+1
  return
}
func @harness(i16) -> i16 export {
  ss0 = slot 4 align 2
block0(x: i16):
  p = stack_addr ss0
  call @masked_sh(p, x)
  r = load.i16 notrap p+0
  return r
}
"#;
        let orig_ms = forge_ir::parse::parse_module(src_masked_sh).unwrap();
        let mut opt_ms = orig_ms.clone();
        {
            let decls = &opt_ms.decls;
            let f = opt_ms.bodies[0].as_mut().unwrap();
            let cx = PassCtx { decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(f, &cx), "24 mod 16 = 8 must merge:\n{f}");
            assert_eq!(store_types(f).len(), 1);
            assert_eq!(store_types(f)[0].0, Type::I16);
        }
        let want_ms = forge_interp::run_outcome(&orig_ms, orig_ms.decls.func_by_name("harness").unwrap(), &args_cs, 10_000);
        let got_ms = forge_interp::run_outcome(&opt_ms, opt_ms.decls.func_by_name("harness").unwrap(), &args_cs, 10_000);
        forge_interp::check_refines(&want_ms, &got_ms).unwrap();

        // ptr_32 guard: must reject even when all flags & offsets are valid.
        let src_p32 = "func @p32(i32, i16) export {\nblock0(p: i32, x: i16):\n  b0 = trunc.i8 x\n  store notrap b0, p+0\n  k8 = iconst.i16 8\n  s1 = ushr x, k8\n  b1 = trunc.i8 s1\n  store notrap b1, p+1\n  return\n}\n";
        let mut m_p32 = forge_ir::parse::parse_module(src_p32).unwrap();
        m_p32.decls.ptr_32 = true;
        let f_p32 = m_p32.bodies[0].as_mut().unwrap();
        let cx_p32 = PassCtx { decls: &m_p32.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(!run(f_p32, &cx_p32), "ptr_32 must not merge shifted byte stores");
        assert_eq!(store_types(f_p32).len(), 2);
    }

    #[test]
    fn prefilter_skips_live_rmw_and_entry_slot_uses_while_keeping_dead_eliminations() {
        // Store -> load -> store to the same address is not an overwrite.
        let rmw = r#"
func @rmw(i64, i64, i64) -> i64 export {
block0(p: i64, a: i64, b: i64):
  store a, p
  v = load.i64 p
  store b, p
  return v
}
"#;
        let mut m = forge_ir::parse::parse_module(rmw).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O1, attrs: None };
        assert!(!run(f, &cx));
        let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores, 2);

        // Store -> call -> store with opaque call is not an overwrite.
        let call_between = r#"
decl @use_ptr(i64) import
func @call_between(i64, i64, i64) export {
block0(p: i64, a: i64, b: i64):
  store a, p
  call @use_ptr(p)
  store b, p
  return
}
"#;
        let mut m2 = forge_ir::parse::parse_module(call_between).unwrap();
        let f2 = m2.bodies.iter_mut().flatten().next().unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O1, attrs: None };
        assert!(!run(f2, &cx2));
        let stores2 = f2.layout_insts().filter(|&(_, i)| matches!(f2.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores2, 2);

        // Entry-block slot written then passed to call is live; skipped cleanly.
        let entry_call = r#"
decl @consume(i64) import
func @entry_call(i64) export {
  ss0 = slot 16 align 8
block0(x: i64):
  p = stack_addr ss0
  store x, p
  call @consume(p)
  return
}
"#;
        let mut m3 = forge_ir::parse::parse_module(entry_call).unwrap();
        let f3 = m3.bodies.iter_mut().flatten().next().unwrap();
        let cx3 = PassCtx { decls: &m3.decls, level: crate::OptLevel::O1, attrs: None };
        assert!(!run(f3, &cx3));
        let stores3 = f3.layout_insts().filter(|&(_, i)| matches!(f3.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores3, 1);

        // Entry-block slot written BEFORE and AFTER a nocapture call: the
        // trailing write before return must still be eliminated.
        let dead_after_nocapture = r#"
func @peek(i64) -> i64 local {
block0(p: i64):
  v = load.i64 p
  return v
}
func @dead_after_call(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(x: i64, y: i64):
  p = stack_addr ss0
  store x, p
  r = call @peek(p)
  store y, p
  return r
}
"#;
        let mut m4 = forge_ir::parse::parse_module(dead_after_nocapture).unwrap();
        let table = crate::fnattr::solve_module(&m4.bodies, &m4.decls).unwrap();
        let id = m4.decls.func_by_name("dead_after_call").unwrap();
        let cx4 = PassCtx {
            decls: &m4.decls,
            level: crate::OptLevel::O2,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        assert!(run(m4.bodies[id.index()].as_mut().unwrap(), &cx4));
        forge_ir::verify::verify_module(&m4).unwrap();
        let f4 = m4.body(id).unwrap();
        let stores4 = f4.layout_insts().filter(|&(_, i)| matches!(f4.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores4, 1, "trailing store after nocapture call must be removed:\n{f4}");
    }

    #[test]
    fn fallback_eliminates_cross_block_store_to_slot_passed_to_nocapture_callee() {
        // `memcpyopt` finds no candidate (the copy reads `ss0`, whose address
        // goes to a call in the entry block) and leaves no shared alias facts,
        // so `dse` takes its slot walk fallback. `ss0` escapes into `@peek`,
        // which does not capture it: the store in block1 is dead, block3
        // overwrites all of `ss0` before reading it.
        let src = r#"
func @peek(i64) -> i64 local {
block0(p: i64):
  v = load.i64 p
  return v
}
func @f(i64, i64, i64, i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(d: i64, x: i64, y: i64, z: i64, c: i64):
  p = stack_addr ss0
  store x, p
  r = call @peek(p)
  n = iconst.i64 8
  memcpy d, p, n
  brif c, block1, block2
block1:
  store y, p
  jump block3
block2:
  jump block3
block3:
  store z, p
  v = load.i64 p
  s = iadd v, r
  return s
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O2,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::alias::share(true);
        assert!(!crate::memcpyopt::run(f, &cx));
        assert!(AliasInfo::try_shared(f, true).is_none(), "memcpyopt must return before computing alias facts");
        let changed = run(f, &cx);
        crate::alias::share(false);
        assert!(changed, "dse must remove the dead store in block1:\n{f}");
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let b1 = f.layout[1];
        assert!(
            !f.block_insts(b1).iter().any(|&i| matches!(f.inst(i), InstData::Store { .. })),
            "store to ss0 in block1 is overwritten in block3 before any read:\n{f}"
        );
        let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
        assert_eq!(stores, 2, "the entry store read by @peek and the block3 store read by the load stay:\n{f}");
    }
    #[test]
    fn checked_storeback_removes_redundant_integer_tag_only_on_proven_edge() {
        for (cmp, same, instr, middle, other_pred, flags, expected) in [
            ("eq", true, "", "", false, "notrap", 0),
            ("ne", true, "", "", false, "notrap", 0),
            ("eq", true, "store v3, v0+8", "", false, "notrap", 1),
            ("eq", true, "", "store v3, v0", false, "notrap", 2),
            ("eq", true, "store v3, v1", "", false, "notrap", 2),
            ("eq", true, "call @clobber(v0)", "", false, "notrap", 1),
            ("eq", true, "", "", true, "notrap", 1),
            ("eq", false, "", "", false, "notrap", 1),
            ("eq", true, "", "", false, "volatile notrap", 1),
            ("eq", true, "", "", false, "", 1),
        ] {
            let edges = if cmp == "eq" { "block1, block3" } else { "block3, block1" };
            let second = if other_pred { "block1" } else { "block4" };
            let (constant, flag) = (if same { "v2" } else { "v3" }, if flags.is_empty() { String::new() } else { format!(" {flags}") });
            let src = format!(r#"
decl @clobber(i64) import
func @f(i64, i64) export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 2
  v3 = iconst.i64 3
  v4 = load.i64 v0
  {middle}
  v5 = icmp {cmp} v4, v2
  brif v5, {edges}
block1:
  {instr}
  jump block2
block2:
  store{flag} {constant}, v0
  return
block3:
  jump {second}
block4:
  return
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            remove_checked_store_backs(f, None);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let stores = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
            assert_eq!(stores, expected, "{src}\n{f}");
        }
    }

    /// Stores through the first parameter of `@f` that [`run`] leaves.
    fn stores_left_through_first_param(src: &str) -> usize {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        run(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies.iter().flatten().next().unwrap();
        let p = f.block_params(f.layout[0])[0];
        f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Store { addr, .. } if f.resolve(addr) == p)).count()
    }

    /// The scan of [`run`] hands over the stores of constants it saw, up to
    /// [`MAX_CONST_STORES`]: with more, or when it stopped early, every check
    /// is followed.
    #[test]
    fn checked_storeback_goes_whatever_else_the_function_stores() {
        for others in [0, 1, MAX_CONST_STORES - 1, MAX_CONST_STORES, 3 * MAX_CONST_STORES] {
            let fill: String = (0..others).map(|n| format!("  store notrap v3, v1+{}\n", 8 * n)).collect();
            for (above, below) in [(fill.as_str(), ""), ("", fill.as_str())] {
                for (written, at, left) in [("v2", "v0", 0), ("v3", "v0", 1), ("v2", "v0+8", 1)] {
                    let src = format!(
                        "func @f(i64, i64) export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 2
  v3 = iconst.i64 3
{above}  v4 = load.i64 v0
  v5 = icmp eq v4, v2
  brif v5, block1, block2
block1:
  store notrap {written}, {at}
  jump block2
block2:
{below}  return
}}
"
                    );
                    assert_eq!(stores_left_through_first_param(&src), left, "{src}");
                }
            }
        }
        // Two halves, a value stored back and a dead store end the scan in
        // the first block, before the store of a constant in the second one.
        let src = "func @f(i64, i64, v128) export {
block0(v0: i64, v1: i64, v2: v128):
  v3 = iconst.i64 2
  store v3, v1+64
  v4 = extractlane.i64x2 v2, 0
  v5 = extractlane.i64x2 v2, 1
  store v4, v1
  store v5, v1+8
  v6 = load.i64 v1+16
  store v6, v1+16
  store v1, v1+24
  store v0, v1+24
  v7 = load.i64 v0
  v8 = icmp eq v7, v3
  brif v8, block1, block2
block1:
  store notrap v3, v0
  jump block2
block2:
  return
}
";
        assert_eq!(stores_left_through_first_param(src), 0);
    }

    /// On random functions, the slot facts alone lead [`dse`] to the blocks
    /// all the facts lead it to, and [`run`] removes what a walk of every
    /// block does, with the facts of a preceding pass at hand or not.
    #[test]
    fn slot_facts_alone_miss_no_dead_store() {
        use forge_interp::progen::Rng;
        let mut removed = [0; 3];
        for seed in 0..3000 {
            let mut r = Rng::new(seed);
            let blocks = 1 + r.below(6);
            // Reads of a slot after its lifetime: `run` may keep the stores.
            let dead_reads = r.chance(1, 3);
            let mut src = String::from(
                "decl @keep(i64) import
func @peek(i64) -> i64 local {
block0(p: i64):
  v = load.i64 p
  return v
}
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(x: i64, y: i64):
  s0 = stack_addr ss0
  s1 = stack_addr ss1
  n = iconst.i64 16
  byte = iconst.i8 1
  at = iadd s0, x
",
            );
            for b in 0..blocks {
                if b > 0 {
                    src += &format!("block{b}(q{b}: i64):\n");
                }
                let any = format!("q{b}");
                let slots = ["s0", "s1", "s0", "s1", "s0", "s1", "y", "at", if b > 0 { &any } else { "s1" }];
                for k in 0..r.below(5) {
                    let (p, q) = (*r.pick(&slots), *r.pick(&slots));
                    let (off, slot) = (8 * r.below(2), r.below(2));
                    src += &match r.below(16) {
                        0..=6 => format!("  store x, {p}+{off}\n"),
                        7 | 8 => format!("  l{b}_{k} = load.i64 {p}+{off}\n"),
                        9 | 10 => format!("  memcpy {p}, {q}, n\n"),
                        11 => format!("  memset {p}, byte, n\n"),
                        12 | 13 => format!("  c{b}_{k} = call @peek({p})\n"),
                        14 if r.chance(1, 4) => format!("  call @keep({p})\n"),
                        15 if dead_reads => format!("  lifetime_end ss{slot}\n"),
                        _ => format!("  store y, {q}+{off}\n"),
                    };
                }
                let mut dest = || format!("block{}({})", 1 + r.below(blocks.max(2) - 1), *r.pick(&slots));
                src += &match if b + 1 == blocks { 0 } else { (seed + b) % 7 } {
                    0 => "  lifetime_end ss0\n  return x\n".to_string(),
                    1 => "  trap\n".to_string(),
                    2 | 3 => format!("  jump {}\n", dest()),
                    _ => format!("  brif x, {}, {}\n", dest(), dest()),
                };
            }
            src += "}\n";
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
            let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
            let attrs = r.chance(3, 4).then_some(crate::fnattr::AttrView { table: &table, hidden: None });
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs };
            let f = m.bodies[m.decls.func_by_name("f").unwrap().index()].as_mut().unwrap();
            let [with_slots, with_all] = [false, true].map(|all| {
                let mut f = f.clone();
                let facts = if all {
                    AliasInfo::shared_recycled(&f, analyses_rpo(&f).rpo(), &cx, false)
                } else {
                    AliasInfo::slots_captured(&f, &cx)
                };
                removed[2] += usize::from(dse(&mut f, &cx, false, Some(facts)));
                f.to_string()
            });
            assert_eq!(with_slots, with_all, "seed {seed}:\n{src}");
            if dead_reads {
                continue;
            }
            let mut every_block = f.clone();
            merge_half_stores(&mut every_block);
            remove_checked_store_backs(&mut every_block, None);
            remove_store_backs(&mut every_block, &cx, false);
            dse(&mut every_block, &cx, false, None);
            let shared = seed % 2 == 0;
            crate::alias::share(true);
            if shared {
                AliasInfo::shared_recycled(f, analyses_rpo(f).rpo(), &cx, true);
            }
            let changed = run(f, &cx);
            crate::alias::share(false);
            assert_eq!(f.to_string(), every_block.to_string(), "seed {seed}, shared {shared}:\n{src}");
            removed[usize::from(shared)] += usize::from(changed);
        }
        assert!(removed.iter().all(|&n| n > 300), "{removed:?}");
    }

    /// On random chains of checks, [`run`] removes every store that following
    /// all the checks finds.
    #[test]
    fn recorded_stores_miss_no_checked_storeback() {
        use forge_interp::progen::Rng;
        let mut found = 0;
        for seed in 0..2000 {
            let mut r = Rng::new(seed);
            let blocks = 3 + r.below(8);
            let mut src = String::from("func @f(i64, i64) export {\n");
            let mut next = 0;
            for b in 0..blocks {
                src += &if b == 0 { "block0(p: i64, q: i64):\n".to_string() } else { format!("block{b}:\n") };
                for _ in 0..r.below(3) {
                    let (k, at) = (r.below(2), ["p", "p", "p+8", "p+8", "q", "p+4"][r.below(6) as usize]);
                    src += &format!("  k{next} = iconst.i64 {k}\n  store {}k{next}, {at}\n", if r.chance(7, 8) { "notrap " } else { "" });
                    next += 1;
                }
                if b + 1 == blocks {
                    src += "  return\n";
                } else if r.chance(3, 4) {
                    let (t, e) = (b + 1 + r.below(blocks - b - 1), b + 1 + r.below(blocks - b - 1));
                    let (cc, k, at) = (["eq", "ne", "eq", "ult"][r.below(4) as usize], r.below(2), ["p", "p+8"][r.below(2) as usize]);
                    let args = if r.chance(1, 2) { format!("k{next}, l{next}") } else { format!("l{next}, k{next}") };
                    src += &format!("  l{next} = load.i64 {at}\n  k{next} = iconst.i64 {k}\n  c{next} = icmp {cc} {args}\n");
                    src += &format!("  brif c{next}, block{t}, block{e}\n");
                    next += 1;
                } else {
                    src += &format!("  jump block{}\n", b + 1);
                }
            }
            src += "}\n";
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let mut every_check = f.clone();
            remove_checked_store_backs(&mut every_check, None);
            let left: rustc_hash::FxHashSet<Inst> = every_check.layout_insts().map(|(_, i)| i).collect();
            let gone: Vec<Inst> = f.layout_insts().map(|(_, i)| i).filter(|i| !left.contains(i)).collect();
            found += gone.len();
            run(f, &cx);
            assert!(!f.layout_insts().any(|(_, i)| gone.contains(&i)), "{src}\n{f}");
        }
        assert!(found > 100, "{found} stores");
    }
}
