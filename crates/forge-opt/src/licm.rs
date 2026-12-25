//! Loop-invariant code motion.
//!
//! Gives every natural loop with an outside predecessor a preheader (a block
//! outside the loop whose only successor is the header; created when missing;
//! a loop entered by an unwind edge keeps its landing pad as the target),
//! then hoists, from the innermost loops outwards, every instruction whose
//! operands are all defined outside the loop and which can execute
//! speculatively:
//! * pure instructions (constants themselves stay put: they are copied into
//!   the preheader when a hoisted instruction needs them);
//! * division/remainder by a nonzero constant, except signed division/remainder by -1;
//! * non-volatile loads marked both `readonly` and `notrap`;
//! * other non-volatile loads when nothing in the loop may write their
//!   bytes (no aliasing store or copy, no call that may touch them) and
//!   reading them in the preheader cannot fault: they are already read
//!   before the loop with no call in between (e.g. a partition's pivot,
//!   with the scratch buffer it writes being a different `noalias` slice),
//!   or they read an argument's dereferenceable bytes
//!   ([`Function::deref_args`] or [`Function::ro_args`]: `self.table`'s pointer
//!   in a loop over `&mut self` that only writes the table's elements);
//! * one in-bounds scalar load from a private stack slot in the header of
//!   a loop whose calls cannot write its bytes (the slot never escapes, so
//!   a call cannot reach it);
//! * on x86-64, one invariant pointer-sized load guaranteed on the first
//!   trip of a read-only, call-free outermost loop, when the result can
//!   replace its address in the set of values live around the loop.

use forge_ir::analysis::{Cfg, LoopInfo};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::pgo::PGO_COUNT_UNKNOWN;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let regrouped = cx.level >= crate::OptLevel::O2 && crate::reassoc::loop_operands(f, cx.decls.x86_64);
    licm(f, cx) | regrouped
}

fn hoistable(f: &Function, d: &InstData) -> bool {
    match *d {
        InstData::Iconst { .. } | InstData::Fconst { .. } => false,
        InstData::Binary { op, args: [_, b] } if op.can_trap() => match iconst_of(f, b) {
            Some((ty, k)) => k != 0 && (!matches!(op, BinaryOp::Sdiv | BinaryOp::Srem) || sext(ty, k) != -1),
            None => false,
        },
        InstData::Load { flags, .. } => {
            flags.contains(MemFlags::READONLY) && flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE)
        }
        // Hoisting a thread-local address makes every function pay for it up
        // front, even when its uses are cold; it is pure for CSE, not LICM.
        InstData::TlsAddr { .. } => false,
        _ => d.is_pure(),
    }
}

/// Scalar operations that take at most a short integer instruction sequence
/// without an expensive division, multiplication, or memory access.
fn cheap_scalar_calc(d: &InstData) -> bool {
    matches!(d,
        InstData::Icmp { .. }
        | InstData::Binary {
            op: BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd | BinaryOp::Isub
                | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
            ..
        }
        | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. }
    )
}

/// A profiled arm that runs on at least half of the loop's iterations is
/// worth the usual LICM profitability tradeoff. Without block counts use the
/// conservative structural rule for speculative motion.
fn profile_hot_arm(f: &Function, h: Block, b: Block) -> bool {
    match (f.pgo_block_counts.get(h.index()), f.pgo_block_counts.get(b.index())) {
        (Some(&header), Some(&arm)) if header != 0 && header != PGO_COUNT_UNKNOWN && arm != PGO_COUNT_UNKNOWN => {
            arm >= header.div_ceil(2)
        }
        _ => false,
    }
}

/// Follow only address arithmetic and a nonnull annotation, not arbitrary
/// computations or loads, to identify a vector group using this metadata.
fn probe_address_uses(f: &Function, addr: Value, metadata: Value, depth: u8) -> bool {
    let addr = f.resolve(addr);
    if addr == metadata {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match f.value_inst_data(addr) {
        Some(InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => probe_address_uses(f, *arg, metadata, depth - 1),
        Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args }) => {
            args.iter().any(|&v| probe_address_uses(f, v, metadata, depth - 1))
        }
        _ => false,
    }
}

/// True if executing `d` is guaranteed to transfer control normally to the next
/// instruction without trapping, unwinding, diverging, or synchronizing.
pub(crate) fn transfer_safe_inst(f: &Function, cx: &PassCtx, d: &InstData) -> bool {
    match *d {
        InstData::Binary { op, args: [_, b] } if op.can_trap() => {
            iconst_of(f, b).is_some_and(|(ty, k)| k != 0 && (!matches!(op, BinaryOp::Sdiv | BinaryOp::Srem) || sext(ty, k) != -1))
        }
        InstData::Load { flags, .. } | InstData::Store { flags, .. } => {
            flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE)
        }
        InstData::Call { callee, .. } => {
            is_pure_backend_intrinsic(cx.decls.func(callee)) || is_pure_math_libcall(cx.decls, callee)
        }
        // A lifetime marker neither traps nor leaves.
        InstData::Lifetime { .. } => true,
        // See `hoistable`: a thread-local lookup may call the runtime and
        // should stay on the path that uses it.
        InstData::TlsAddr { .. } => false,
        _ => d.is_pure(),
    }
}

/// True if executing `d` is transfer-safe AND performs no memory writes or
/// lifetime clobbers (so a potentially trapping load after `d` can still be
/// hoisted ahead of `d` without reordering a fault past a store).
pub(crate) fn transfer_no_write_inst(f: &Function, cx: &PassCtx, d: &InstData) -> bool {
    transfer_safe_inst(f, cx, d) && !d.writes_memory() && !matches!(*d, InstData::Lifetime { .. })
}

/// Marks every block in `blocks` (a loop's blocks in RPO, starting at its
/// header `blocks[0]`) that is guaranteed to be entered on the first iteration
/// before any loop exit, backedge/inner cycle, trap, unwind, call, or sync
/// barrier. Also marks `must_exec_no_write` for the prefix of those blocks
/// reached before any memory write or lifetime marker.
pub(crate) fn compute_must_exec(
    f: &Function,
    cx: &PassCtx,
    blocks: &[Block],
    block_pos: &mut [usize],
    must_exec: &mut BitSet,
    must_exec_no_write: &mut BitSet,
) {
    must_exec.clear();
    must_exec_no_write.clear();
    let m = blocks.len();
    if m == 0 {
        return;
    }
    for (idx, &b) in blocks.iter().enumerate() {
        block_pos[b.index()] = idx;
    }
    let mut reach = SmallVec::<[bool; 16]>::from_elem(false, m);
    reach[0] = true;
    let mut max_jump = 0usize;
    let mut seen_write = false;
    for (idx, &b) in blocks.iter().enumerate() {
        if !reach[idx] {
            continue;
        }
        if max_jump <= idx {
            must_exec.insert(b.index());
            if !seen_write {
                must_exec_no_write.insert(b.index());
            }
        }
        let insts = f.block_insts(b);
        let Some((&term, body)) = insts.split_last() else {
            break;
        };
        let safe_term = matches!(*f.inst(term), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. });
        if !safe_term || !body.iter().all(|&i| transfer_safe_inst(f, cx, f.inst(i))) {
            // Execution may stop inside `b`, so no strictly later block is
            // guaranteed to be reached before stopping.
            break;
        }
        if !seen_write && !body.iter().all(|&i| transfer_no_write_inst(f, cx, f.inst(i))) {
            seen_write = true;
        }
        f.for_each_dest(term, |bc| {
            let sp = block_pos[bc.block.index()];
            if sp < m && sp > idx {
                reach[sp] = true;
                max_jump = max_jump.max(sp);
            } else {
                // Loop exit or backedge/cycle edge.
                max_jump = m;
            }
        });
        if max_jump >= m {
            break;
        }
    }
    for &b in blocks {
        block_pos[b.index()] = usize::MAX;
    }
}

/// Ensures every loop with an outside predecessor has a preheader, except
/// one entered by an unwind edge (its landing pad must stay the target).
/// Returns true if blocks were created.
fn make_preheaders(f: &mut Function, cfg: &Cfg, li: &LoopInfo) -> bool {
    let mut created = false;
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut new_before: FxHashMap<Block, Block> = FxHashMap::default();
    for l in &li.loops {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        // An unwind edge must target its landing pad directly: codegen records
        // that block as the pad address, and the pad reads the state the
        // unwinder set up for it. A landing pad is entered only through its
        // invoke, so a loop entered that way gets no preheader.
        if outside
            .iter()
            .any(|&p| f.terminator(p).is_some_and(|t| matches!(f.inst(t), InstData::Invoke { unwind, .. } if unwind.block == h)))
        {
            continue;
        }
        if outside.len() == 1 {
            let p = outside[0];
            if let Some(t) = f.terminator(p)
                && matches!(f.inst(t), InstData::Jump { .. })
            {
                continue;
            }
        }
        if outside.is_empty() {
            continue;
        }
        // Create a preheader with the header's param types.
        let ph = f.create_block();
        let tys: SmallVec<[Type; 4]> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(ph, t)).collect();
        for &p in &outside {
            let t = f.terminator(p).unwrap();
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    edge_mut(f, t, e).block = ph;
                }
            }
        }
        let dest = f.block_call(h, &params);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(ph, j);
        new_before.insert(h, ph);
        created = true;
    }
    if created {
        let mut layout = Vec::with_capacity(f.layout.len() + new_before.len());
        for &b in &f.layout {
            if let Some(&ph) = new_before.get(&b) {
                layout.push(ph);
            }
            layout.push(b);
        }
        f.layout = layout;
        crate::util::pipe_fast_mark_cfg_dirty();
    }
    created
}

pub fn licm(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let removed = remove_unreachable_blocks(f);
    let mut ana = crate::util::analyses_loops(f);
    if ana.li().loops.is_empty() {
        return removed;
    }
    let mut changed = removed;
    if make_preheaders(f, &ana.cfg, ana.li()) {
        changed = true;
        ana = crate::util::analyses_loops(f);
    }
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock = inst_blocks(f);
    // Entry params with their dereferenceable bytes.
    let deref: SmallVec<[(Value, i64); 4]> = match f.entry_block() {
        Some(e) => {
            let params = f.block_params(e);
            f.deref_args.iter().chain(&f.ro_args).filter_map(|&(i, n)| params.get(i as usize).map(|&p| (p, n as i64))).collect()
        }
        None => SmallVec::new(),
    };
    // Lazily computed only when a loop actually has a hoistable pure math call.
    let mut has_fp_env: Option<bool> = None;
    let mut alias: Option<crate::alias::AliasInfo> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut must_exec = BitSet::new(f.blocks.len());
    let mut must_exec_no_write = BitSet::new(f.blocks.len());
    let mut block_pos = vec![usize::MAX; f.blocks.len()];
    // Innermost loops first (headers of inner loops come later in RPO).
    for l in li.loops.iter().rev() {
        let outermost = l.parent.is_none();
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        if outside.len() != 1 {
            continue;
        }
        let ph = outside[0];
        // A preheader only jumps to its header. A loop that kept an outside
        // invoke edge (see make_preheaders) has none: hoisting into the
        // invoke block would also run on the unwinding path.
        if !matches!(f.terminator(ph).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
            continue;
        }
        let invariant = |f: &Function, iblock: &[Block], v: Value| -> bool {
            match f.value_def(v) {
                ValueDef::Param(b, _) => !in_loop.contains(b.index()),
                ValueDef::Result(i, _) => {
                    let b = iblock.get(i.index()).copied().unwrap_or(Block::INVALID);
                    !b.is_valid() || !in_loop.contains(b.index())
                }
                ValueDef::Alias(_) => unreachable!(),
            }
        };
        // Memory the loop may write (for hoisting plain loads).
        let mut writes: SmallVec<[(crate::alias::Loc, Block, Inst); 8]> = SmallVec::new();
        let mut opaque = false;
        let mut sync = false;
        let mut has_call = false;
        let mut has_non_math_call = false;
        // Restrict the pressure-neutral header-load case further than
        // regular LICM: even relaxed atomics, volatile reads and TLS
        // resolution may be observable barriers to this optimization.
        let mut header_load_barrier = false;
        // Calls that may write memory: each load is asked about them (a
        // callee cannot reach what only a `noalias` argument it was not
        // handed points to: the `&mut W` behind a `&mut &mut W`).
        let mut calls: SmallVec<[Inst; 8]> = SmallVec::new();
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                let d = *f.inst(i);
                header_load_barrier |= matches!(d, InstData::AtomicLoad { .. } | InstData::TlsAddr { .. })
                    || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::VOLATILE));
                match d {
                    InstData::Store { addr, offset, value, .. } => {
                        if !opaque && writes.len() <= 64 {
                            writes.push((crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), b, i));
                        }
                    }
                    InstData::MemOp { args: [d, _, n], .. } => {
                        if !opaque && writes.len() <= 64 {
                            let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                            writes.push((crate::alias::loc(f, d, 0, len), b, i));
                        }
                    }
                    // A lifetime marker clobbers its slot, and only it.
                    InstData::Lifetime { slot, .. } => {
                        if !opaque && writes.len() <= 64 {
                            let size = u64::from(f.slots[slot.index()].size);
                            writes.push((crate::alias::Loc { base: crate::alias::Base::Slot(slot), off: 0, size }, b, i));
                        }
                    }
                    ref d @ (InstData::Call { .. } | InstData::CallIndirect { .. }) => {
                        has_call = true;
                        match *d {
                            InstData::Call { callee, .. }
                                if is_pure_math_libcall(cx.decls, callee)
                                    || is_pure_backend_intrinsic(cx.decls.func(callee)) => {}
                            _ => has_non_math_call = true,
                        }
                        if crate::fnattr::inst_clobbers(cx, d) {
                            calls.push(i);
                        }
                    }
                    // Writes, and acquire loads / fences that may make other
                    // threads' writes visible.
                    ref d if d.is_sync_barrier() => {
                        sync = true;
                        opaque = true;
                    }
                    ref d if d.writes_memory() => opaque = true,
                    _ => {}
                }
            }
        }
        let mut blocks: SmallVec<[Block; 16]> = l.blocks.iter().copied().filter(|b| dt.is_reachable(*b)).collect();
        blocks.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
        compute_must_exec(f, cx, &blocks, &mut block_pos, &mut must_exec, &mut must_exec_no_write);
        // A `readonly notrap` load cannot fault where it is, which may be
        // only because a test before it found its pointer valid (a vtable
        // entry behind `Option<&dyn T>`, `None` passing a null vtable) or
        // because an earlier call may unwind/diverge before reaching it.
        // It moves to the preheader only when execution of the loop header is
        // guaranteed to reach it on the first turn before any exit, backedge,
        // trap, call, or sync barrier, or when it reads the function's own
        // arguments (`scoped`, for the whole call) or in-bounds constant/stack data.
        let anywhere = |f: &Function, i: Inst, guaranteed: bool| -> bool {
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return true };
            if flags.contains(MemFlags::SCOPED) || (!sync && guaranteed) {
                return true;
            }
            let (base, off) = crate::alias::decompose(f, addr, offset as i64);
            let size = i64::from(ty.bytes());
            match base {
                crate::alias::Base::Slot(s) => {
                    let slot = &f.slots[s.index()];
                    let aligned = (!flags.contains(MemFlags::ALIGNED) || (slot.align >= ty.bytes() && off % size == 0)) && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && off % 16 == 0));
                    aligned && off >= 0 && off <= i64::from(slot.size) - size
                }
                crate::alias::Base::Sym(Symbol::Data(id)) => {
                    let d = cx.decls.data(id);
                    let aligned = (!flags.contains(MemFlags::ALIGNED) || (d.align >= ty.bytes() && off % size == 0)) && (!flags.contains(MemFlags::ALIGN16) || (d.align >= 16 && off % 16 == 0));
                    // Exclude imports and weak definitions: a weak symbol may
                    // be overridden at link time by a smaller definition.
                    !matches!(d.linkage, Linkage::Import | Linkage::WeakImport | Linkage::Weak)
                        && aligned
                        && off >= 0
                        && off <= d.bytes.len() as i64 - size
                }
                _ => false,
            }
        };
        // A wide dispatch in a lookup loop executes only one arm. Hoisting
        // every arm's field loads adds work even on a one-iteration hit and
        // keeps all variants live together, increasing register pressure.
        let mut dispatch_arms = Vec::new();
        for &block in &l.blocks {
            if let Some(term) = f.terminator(block)
                && let InstData::Switch { table, .. } = *f.inst(term)
                && f.switches[table.index()].cases.len() >= 3
            {
                let mut successors = f.successors(block);
                successors.sort_unstable();
                successors.dedup();
                if successors.len() >= 4 {
                    dispatch_arms.extend(successors.into_iter().filter(|s| in_loop.contains(s.index()) && cfg.preds(*s).len() == 1));
                }
            }
        }
        // On x86-64 and AArch64, hoisting many inexpensive scalar expressions from a
        // large conditional loop with calls makes the results compete for
        // the few callee-saved registers throughout the loop. Recompute
        // cheap expressions only on paths that actually use them instead.
        let pressure_sensitive = (cx.decls.x86_64 || (cx.decls.aarch64 && !f.ptr_32))
            && cx.level == crate::OptLevel::O3
            && f.opt_size == OptSize::None
            && has_call
            && blocks.len() >= 32;
        let latches: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
        let mut hoisted: Vec<Inst> = Vec::new();
        let mut const_copies: FxHashMap<Value, Value> = FxHashMap::default();
        let mut hoisted_set = BitSet::new(f.insts.len());
        // Keep at most one additional stack value live around a loop and
        // avoid adding liveness across a call.
        let mut stack_hoisted = false;
        let mut guaranteed_hoisted = 0usize;
        let mut header_load_hoisted = false;
        for &b in &blocks {
            // A header exit can skip the body entirely, but a block dominating
            // every latch runs on every completed trip. This only affects cost.
            let every_trip = pressure_sensitive && !latches.is_empty() && latches.iter().all(|&t| dt.dominates(b, t));
            let n = f.blocks[b.index()].insts.len();
            let mut prefix_safe = must_exec.contains(b.index());
            let mut prefix_no_write = must_exec_no_write.contains(b.index());
            for k in 0..n.saturating_sub(1) {
                let i = f.blocks[b.index()].insts[k];
                let d = *f.inst(i);
                let guaranteed = prefix_safe;
                let no_prior_write = prefix_no_write;
                prefix_safe &= transfer_safe_inst(f, cx, &d);
                prefix_no_write &= transfer_no_write_inst(f, cx, &d);
                let is_load = matches!(d, InstData::Load { .. });
                let mut header_load = false;
                if is_load && dispatch_arms.iter().any(|&arm| dt.dominates(arm, b)) && !guaranteed {
                    continue;
                }
                let mut used_guaranteed_load = false;
                if pressure_sensitive && !guaranteed && !every_trip && cheap_scalar_calc(&d) && !profile_hot_arm(f, h, b) {
                    continue;
                }
                let stack_proof = if hoistable(f, &d) && anywhere(f, i, guaranteed) {
                    false
                } else if let InstData::Call { callee, .. } = d
                    && guaranteed
                    && !sync
                    && !has_non_math_call
                    && is_pure_math_libcall(cx.decls, callee)
                    && !(k + 2 == n && matches!(f.inst(f.blocks[b.index()].insts[k + 1]), InstData::Invoke { .. }))
                    && !*has_fp_env.get_or_insert_with(|| {
                        f.layout_insts().any(|(_, ii)| {
                            matches!(*f.inst(ii), InstData::Call { callee: c, .. } if is_fp_env_or_errno_call(cx.decls, c))
                        })
                    })
                {
                    false
                } else if let InstData::Load { ty, flags, addr, offset } = d {
                    if flags.contains(MemFlags::VOLATILE) || opaque || writes.len() > 64 || calls.len() > 16 {
                        continue;
                    }
                    if !invariant(f, &iblock, addr) && const_of(f, addr).is_none() {
                        continue;
                    }
                    let l = crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64);
                    // Reject loads that obviously overlap a same-base write or fail the
                    // speculation / slot-alignment checks before computing full AliasInfo.
                    if writes.iter().any(|&(w, _, _)| w.base == l.base && w.base != crate::alias::Base::Unknown && w.overlaps(&l, f.ptr_32)) {
                        continue;
                    }
                    let in_arg = matches!(l.base, crate::alias::Base::Val(v) if !ty.is_vector()
                        && deref.iter().any(|&(p, n)| p == v && l.off >= 0 && l.off <= n - ty.bytes() as i64));
                    let in_slot_notrap = matches!(l.base, crate::alias::Base::Slot(s) if !ty.is_vector()
                        && flags.contains(MemFlags::NOTRAP)
                        && !has_call
                        && {
                            let slot = &f.slots[s.index()];
                            let size = i64::from(ty.bytes());
                            let aligned = (!flags.contains(MemFlags::ALIGNED)
                                || (slot.align >= ty.bytes() && l.off % size == 0))
                                && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && l.off % 16 == 0));
                            size <= 8 && aligned && l.off >= 0 && l.off <= i64::from(slot.size) - size
                        });
                    // Guaranteed must-exec non-slot scalar load: safe to hoist
                    // when `notrap` or no write precedes it on iteration 0
                    // (`wave16_upstream_licm_guard_polyiv_runroll.lean` T1-T6).
                    let guaranteed_load = guaranteed
                        && !ty.is_vector()
                        && !matches!(l.base, crate::alias::Base::Slot(_))
                        && (flags.contains(MemFlags::NOTRAP) || no_prior_write)
                        && (!has_non_math_call || guaranteed_hoisted < 2);
                    let need_stack_proof = if in_arg || in_slot_notrap || guaranteed_load || crate::ifconv::loaded_before_in(f, cfg, dt, i, ph) {
                        used_guaranteed_load = guaranteed_load && !in_arg && !in_slot_notrap;
                        false
                    } else if cx.decls.x86_64
                        && cx.level == crate::OptLevel::O3
                        && f.opt_size == OptSize::None
                        && outermost
                        && b == h
                        && guaranteed
                        && !header_load_hoisted
                        && !has_call
                        && !sync
                        && !header_load_barrier
                        && writes.is_empty()
                        && ty == Type::I64
                        && flags.contains(MemFlags::NOTRAP)
                        && {
                            // Focus on group probes: removing a metadata
                            // dereference from the vector-load critical path
                            // avoids repeatedly serializing the next group.
                            // Ordinary scalar search loops can instead lose
                            // from changed register assignment and layout.
                            let result = f.first_result(i);
                            f.block_insts(h).iter().skip(k + 1).any(|&j| {
                                matches!(*f.inst(j), InstData::Load { ty, addr, .. } if ty.is_vector()
                                    && probe_address_uses(f, addr, result, 3))
                            })
                        }
                        && {
                            // The preheader edge always reaches this load
                            // before any operation that could stop execution.
                            // The loop has no writes, calls, sync or opaque
                            // accesses, so repeated non-volatile loads read
                            // one value. Avoid adding register pressure: the
                            // address has no other uses except in blocks
                            // dominating the preheader. Its live-through-loop
                            // register can instead hold this pointer-sized
                            // result (e.g. the metadata of a hash probe).
                            let addr = f.resolve(addr);
                            matches!(f.value_def(addr), ValueDef::Result(..))
                                && f.layout_insts().all(|(ub, ui)| {
                                    if ui == i || dt.dominates(ub, ph) {
                                        return true;
                                    }
                                    let mut uses_addr = false;
                                    f.for_each_arg(ui, |v| uses_addr |= f.resolve(v) == addr);
                                    !uses_addr
                                })
                        }
                    {
                        header_load = true;
                        false
                    } else {
                        if b != h || stack_hoisted || !calls.is_empty() {
                            continue;
                        }
                        let crate::alias::Base::Slot(s) = l.base else { continue };
                        let slot = &f.slots[s.index()];
                        let size = i64::from(ty.bytes());
                        let aligned = (!flags.contains(MemFlags::ALIGNED)
                            || (slot.align >= ty.bytes() && l.off % size == 0))
                            && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && l.off % 16 == 0));
                        if size > 8 || !aligned || l.off < 0 || l.off > i64::from(slot.size) - size {
                            continue;
                        }
                        true
                    };
                    if !writes.is_empty() || !calls.is_empty() {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if writes.iter().any(|&(w, wb, wi)| a.may_alias_at(wb, wi, &w, &l)) || calls.iter().any(|&c| a.call_may_write(f, cx, c, &l)) {
                            continue;
                        }
                        if need_stack_proof && !a.is_private(l.base) {
                            continue;
                        }
                    } else if need_stack_proof {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if !a.is_private(l.base) {
                            continue;
                        }
                    }
                    need_stack_proof
                } else {
                    continue;
                };
                let mut ok = true;
                let mut consts: SmallVec<[Value; 2]> = SmallVec::new();
                f.for_each_arg(i, |v| {
                    if invariant(f, &iblock, v) {
                        return;
                    }
                    if const_of(f, v).is_some() {
                        consts.push(v);
                    } else {
                        ok = false;
                    }
                });
                if !ok {
                    continue;
                }
                // Copy in-loop constants into the preheader.
                for c in consts {
                    if const_copies.contains_key(&c) {
                        continue;
                    }
                    let cd = *f.value_inst_data(c).unwrap();
                    let ty = f.value_type(c);
                    let (ci, cv) = make1(f, cd, ty);
                    if iblock.len() <= ci.index() {
                        iblock.resize(ci.index() + 1, Block::INVALID);
                    }
                    iblock[ci.index()] = ph;
                    hoisted.push(ci);
                    const_copies.insert(c, cv);
                }
                if !const_copies.is_empty() {
                    if f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    f.map_args(i, |v| const_copies.get(&v).copied().unwrap_or(v));
                }
                // A load moved ahead of a loop's exits or traps loses any
                // promise about the validity of a Rust bool at that point.
                if is_load && (stack_proof || !guaranteed) {
                    crate::util::drop_speculation_unsafe_flags(f, &[i]);
                } else if is_load && !f.ro_slice_loads.is_empty() {
                    // Even a guaranteed-in-loop load may never execute if the
                    // loop runs 0 times, so drop any slice-load witness on it.
                    let mut kept = std::mem::take(&mut f.ro_slice_loads);
                    kept.retain(|&(p, l, _)| {
                        let hit = |v: Value| {
                            let rv = f.resolve(v);
                            matches!(f.values[rv.index()].def, ValueDef::Result(d, 0) if d == i)
                        };
                        !hit(p) && !hit(l)
                    });
                    f.ro_slice_loads = kept;
                }
                iblock[i.index()] = ph;
                hoisted_set.insert(i.index());
                hoisted.push(i);
                stack_hoisted |= stack_proof;
                if used_guaranteed_load {
                    guaranteed_hoisted += 1;
                }
                header_load_hoisted |= header_load;
            }
        }
        // Wave 17.2: Split `load(select(c, pa, pb))` into `select(c, load pa, load pb)`
        // when BOTH arms are invariant, non-aliasing, and preheader-dereferenceable,
        // then hoist single-use pure ops over invariant `select`s (`op(select(c, a, b))`
        // -> `select(c, op(a), op(b))`; `wave17_devirt_select_licm_avx_inttof.lean` T6–T12).
        if !f.blocks[h.index()].cold && !opaque && writes.len() <= 64 && calls.len() <= 16 {
            let mut split_loads = 0usize;
            for &b in &blocks {
                if split_loads >= 2 {
                    break;
                }
                let n = f.blocks[b.index()].insts.len();
                for k in 0..n.saturating_sub(1) {
                    if split_loads >= 2 {
                        break;
                    }
                    let i = f.blocks[b.index()].insts[k];
                    if hoisted_set.contains(i.index()) {
                        continue;
                    }
                    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { continue };
                    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
                        continue;
                    }
                    let ValueDef::Result(si, 0) = f.value_def(f.resolve(addr)) else { continue };
                    let sb = iblock.get(si.index()).copied().unwrap_or(Block::INVALID);
                    if !sb.is_valid() || !in_loop.contains(sb.index()) {
                        continue;
                    }
                    let InstData::Select { cond, args: [pa, pb] } = *f.inst(si) else { continue };
                    let (pa, pb) = (f.resolve(pa), f.resolve(pb));
                    if pa == pb || !invariant(f, &iblock, pa) || !invariant(f, &iblock, pb) {
                        continue;
                    }
                    let arm_safe = |ptr: Value| -> Option<crate::alias::Loc> {
                        let loc = crate::alias::loc(f, ptr, offset as i64, ty.bytes() as u64);
                        let in_arg = matches!(loc.base, crate::alias::Base::Val(v)
                            if deref.iter().any(|&(p, n)| p == v && loc.off >= 0 && loc.off <= n - ty.bytes() as i64));
                        let in_slot = matches!(loc.base, crate::alias::Base::Slot(s)
                            if flags.contains(MemFlags::NOTRAP) && !has_call && {
                                let slot = &f.slots[s.index()];
                                let size = i64::from(ty.bytes());
                                let aligned = (!flags.contains(MemFlags::ALIGNED) || (slot.align >= ty.bytes() && loc.off % size == 0))
                                    && (!flags.contains(MemFlags::ALIGN16) || (slot.align >= 16 && loc.off % 16 == 0));
                                size <= 8 && aligned && loc.off >= 0 && loc.off <= i64::from(slot.size) - size
                            });
                        (in_arg || in_slot).then_some(loc)
                    };
                    let (Some(la_loc), Some(lb_loc)) = (arm_safe(pa), arm_safe(pb)) else { continue };
                    let mut overlaps = false;
                    for loc in [&la_loc, &lb_loc] {
                        if writes.iter().any(|&(w, _, _)| w.base == loc.base && w.base != crate::alias::Base::Unknown && w.overlaps(loc, f.ptr_32)) {
                            overlaps = true;
                            break;
                        }
                    }
                    if overlaps {
                        continue;
                    }
                    if !writes.is_empty() || !calls.is_empty() {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if [&la_loc, &lb_loc].iter().any(|loc| {
                            writes.iter().any(|&(w, wb, wi)| a.may_alias_at(wb, wi, &w, loc))
                                || calls.iter().any(|&c| a.call_may_write(f, cx, c, loc))
                        }) {
                            continue;
                        }
                    }
                    let (la_i, va) = make1(f, InstData::Load { ty, flags, addr: pa, offset }, ty);
                    let (lb_i, vb) = make1(f, InstData::Load { ty, flags, addr: pb, offset }, ty);
                    // Both loads are speculative (untaken arm may hold arbitrary bit pattern).
                    crate::util::drop_speculation_unsafe_flags(f, &[la_i, lb_i]);
                    if iblock.len() <= lb_i.index() {
                        iblock.resize(lb_i.index() + 1, Block::INVALID);
                    }
                    iblock[la_i.index()] = ph;
                    iblock[lb_i.index()] = ph;
                    hoisted.push(la_i);
                    hoisted.push(lb_i);
                    f.insts[i.index()] = InstData::Select { cond, args: [va, vb] };
                    split_loads += 1;
                }
            }
            // Hoist single-use non-trapping pure ops over invariant `select`s (`OptSize::None`).
            if f.opt_size == OptSize::None && !has_non_math_call {
                let mut select_ops_hoisted = 0usize;
                for &b in &blocks {
                    if select_ops_hoisted >= 2 {
                        break;
                    }
                    let n = f.blocks[b.index()].insts.len();
                    for k in 0..n.saturating_sub(1) {
                        if select_ops_hoisted >= 2 {
                            break;
                        }
                        let i = f.blocks[b.index()].insts[k];
                        if hoisted_set.contains(i.index()) || f.num_results(i) != 1 {
                            continue;
                        }
                        let d = *f.inst(i);
                        let is_pure_op = match d {
                            InstData::Unary { .. } => d.is_pure(),
                            InstData::Binary { op, .. } => d.is_pure() && !op.can_trap(),
                            _ => false,
                        };
                        if !is_pure_op {
                            continue;
                        }
                        let inv_or_const = |f: &Function, iblock: &[Block], v: Value| {
                            invariant(f, iblock, v) || const_of(f, v).is_some()
                        };
                        let inv_select = |f: &Function, iblock: &[Block], v: Value| -> Option<(Value, Value, Value, Value)> {
                            let vr = f.resolve(v);
                            let ValueDef::Result(si, 0) = f.value_def(vr) else { return None };
                            let sb = iblock.get(si.index()).copied().unwrap_or(Block::INVALID);
                            if !sb.is_valid() || !in_loop.contains(sb.index()) {
                                return None;
                            }
                            let InstData::Select { cond, args: [sa, sb_v] } = *f.inst(si) else { return None };
                            let (sa, sb_v) = (f.resolve(sa), f.resolve(sb_v));
                            (inv_or_const(f, iblock, sa) && inv_or_const(f, iblock, sb_v))
                                .then_some((vr, cond, sa, sb_v))
                        };
                        let plan: Option<(Value, Value, InstData, InstData, usize)> = match d {
                            InstData::Unary { op, ty, arg } => inv_select(f, &iblock, arg).map(|(sv, cond, sa, sb_v)| {
                                (sv, cond, InstData::Unary { op, ty, arg: sa }, InstData::Unary { op, ty, arg: sb_v }, 1)
                            }),
                            InstData::Binary { op, args: [x, y] } => {
                                let (xr, yr) = (f.resolve(x), f.resolve(y));
                                if xr == yr {
                                    inv_select(f, &iblock, xr).map(|(sv, cond, sa, sb_v)| {
                                        (sv, cond, InstData::Binary { op, args: [sa, sa] }, InstData::Binary { op, args: [sb_v, sb_v] }, 2)
                                    })
                                } else if let Some((sv, cond, sa, sb_v)) = inv_select(f, &iblock, xr)
                                    && inv_or_const(f, &iblock, yr)
                                {
                                    Some((sv, cond, InstData::Binary { op, args: [sa, yr] }, InstData::Binary { op, args: [sb_v, yr] }, 1))
                                } else if let Some((sv, cond, sa, sb_v)) = inv_select(f, &iblock, yr)
                                    && inv_or_const(f, &iblock, xr)
                                {
                                    Some((sv, cond, InstData::Binary { op, args: [xr, sa] }, InstData::Binary { op, args: [xr, sb_v] }, 1))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        let Some((sv, cond, da, db, expected_uses)) = plan else { continue };
                        // Only distribute when `sv` is used exclusively by `i` across the whole function.
                        let mut total_uses = 0usize;
                        for (_, ui) in f.layout_insts() {
                            f.for_each_arg(ui, |a| {
                                if f.resolve(a) == sv {
                                    total_uses += 1;
                                }
                            });
                            if total_uses > expected_uses {
                                break;
                            }
                        }
                        if total_uses != expected_uses {
                            continue;
                        }
                        // Copy any in-loop constant operands into the preheader.
                        let copy_const = |f: &mut Function, iblock: &mut Vec<Block>, hoisted: &mut Vec<Inst>, const_copies: &mut FxHashMap<Value, Value>, v: Value| -> Value {
                            if invariant(f, iblock, v) {
                                return v;
                            }
                            if let Some(&cv) = const_copies.get(&v) {
                                return cv;
                            }
                            let cd = *f.value_inst_data(v).unwrap();
                            let ty = f.value_type(v);
                            let (ci, cv) = make1(f, cd, ty);
                            if iblock.len() <= ci.index() {
                                iblock.resize(ci.index() + 1, Block::INVALID);
                            }
                            iblock[ci.index()] = ph;
                            hoisted.push(ci);
                            const_copies.insert(v, cv);
                            cv
                        };
                        let rty = f.value_type(f.first_result(i));
                        let (ia, va) = make1(f, da, rty);
                        let (ib, vb) = make1(f, db, rty);
                        let mut fix_args = |inst_id: Inst| {
                            let args: SmallVec<[Value; 2]> = f.inst_args(inst_id).iter().copied().collect();
                            let mapped: SmallVec<[Value; 2]> = args
                                .iter()
                                .map(|&a| copy_const(f, &mut iblock, &mut hoisted, &mut const_copies, a))
                                .collect();
                            let mut idx = 0;
                            f.map_args(inst_id, |_| {
                                idx += 1;
                                mapped[idx - 1]
                            });
                        };
                        fix_args(ia);
                        fix_args(ib);
                        if iblock.len() <= ib.index() {
                            iblock.resize(ib.index() + 1, Block::INVALID);
                        }
                        iblock[ia.index()] = ph;
                        iblock[ib.index()] = ph;
                        hoisted.push(ia);
                        hoisted.push(ib);
                        f.insts[i.index()] = InstData::Select { cond, args: [va, vb] };
                        select_ops_hoisted += 1;
                    }
                }
            }
        }
        if hoisted.is_empty() {
            continue;
        }
        changed = true;
        for &b in &blocks {
            f.blocks[b.index()].insts.retain(|i| !hoisted_set.contains(i.index()));
        }
        let insts = &mut f.blocks[ph.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(hoisted);
        insts.push(term);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four conditional arms, each with a chain of blocks, model a large
    /// dispatcher. Calls make values live over the loop particularly costly.
    fn dispatch_loop(chain: u32, calls: bool) -> String {
        let latch = 3 + 4 * chain;
        let exit = latch + 1;
        let mut src = format!(r#"
decl @use(i64, i64) import
func @f(i64, i64, i64) -> i64 export {{
block0(flags: i64, key: i64, end: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  done = icmp eq i, end
  brif done, block{exit}, block2
block2:
  three = iconst.i64 3
  kind = band i, three
  switch kind, block3 [1: block{}, 2: block{}, 3: block{}]
"#, 3 + chain, 3 + 2 * chain, 3 + 3 * chain);
        for arm in 0..4 {
            let start = 3 + arm * chain;
            src.push_str(&format!("block{start}:\n  mask{arm} = iconst.i64 {}\n  bit{arm} = band flags, mask{arm}\n  expensive{arm} = imul key, mask{arm}\n", 1 << (arm+4)));
            if calls {
                src.push_str(&format!("  call @use(bit{arm}, expensive{arm})\n"));
            }
            for step in 1..chain {
                let next = start + step;
                src.push_str(&format!("  jump block{next}\nblock{next}:\n"));
            }
            src.push_str(&format!("  jump block{latch}\n"));
        }
        src.push_str(&format!("block{latch}:\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\nblock{exit}:\n  return i\n}}\n"));
        src
    }

    #[test]
    fn large_while_loop_hoists_only_scalars_shared_by_both_latches() {
        // The header can exit immediately. On each trip the body computes
        // the key, then takes one of two backedges with its own mask.
        let mut src = String::from(r#"
decl @use(i64, i64) import
func @f(i64, i64, i64) -> i64 export {
block0(flags: i64, seed: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero)
block1(i: i64):
  more = icmp ult i, n
  brif more, block2, block33
block2:
  key = bxor flags, seed
  next = iadd i, one
  first = icmp ult i, seed
  brif first, block3, block32
"#);
        // Reach the 32-block pressure threshold.
        for b in 3..31 {
            src.push_str(&format!("block{b}:\n  jump block{}\n", b + 1));
        }
        src.push_str(r#"
block31:
  a = band flags, seed
  call @use(key, a)
  jump block1(next)
block32:
  b = bor flags, seed
  call @use(key, b)
  jump block1(next)
block33:
  return i
}
"#);
        for x86 in [true, false] {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.x86_64 = x86;
            m.decls.aarch64 = !x86;
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let has = |block, op| f.block_insts(f.layout[block]).iter().any(|&i| {
                matches!(f.inst(i), InstData::Binary { op: o, .. } if *o == op)
            });
            assert!(has(0, BinaryOp::Bxor), "{f}");
            assert!(has(31, BinaryOp::Band), "{f}");
            assert!(has(32, BinaryOp::Bor), "{f}");
        }
    }

    #[test]
    fn unknown_profile_counts_never_make_an_arm_hot() {
        use crate::pgo::PGO_COUNT_MAX;
        let mut f = Function::default();
        let h = f.append_block();
        let b = f.append_block();
        for (header, arm) in [
            (100, PGO_COUNT_UNKNOWN),
            (PGO_COUNT_UNKNOWN, PGO_COUNT_MAX),
            (PGO_COUNT_UNKNOWN, PGO_COUNT_UNKNOWN),
        ] {
            f.pgo_block_counts = vec![header, arm];
            assert!(!profile_hot_arm(&f, h, b), "header={header}, arm={arm}");
        }
    }

    #[test]
    fn aarch64_dispatch_pressure_respects_profile_and_call_thresholds() {
        use forge_interp::{Val, check_refines, run_outcome};
        for (chain, calls, header, arm, hoist) in [
            (7, true, 0, 0, true), // 31 blocks
            (8, false, 0, 0, true),
            (8, true, 0, 0, false),
            (8, true, 101, 50, false),
            (8, true, 101, 51, true),
            (8, true, 100, 50, true),
        ] {
            let mut m = forge_ir::parse::parse_module(&dispatch_loop(chain, calls)).unwrap();
            m.decls.x86_64 = false;
            m.decls.aarch64 = true;
            let orig = m.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_block_counts.resize(f.blocks.len(), arm);
            f.pgo_block_counts[f.layout[1].index()] = header;
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let count = |op| f.block_insts(f.entry_block().unwrap()).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { op: o, .. } if *o == op)).count();
            assert_eq!(count(BinaryOp::Band), if hoist { 4 } else { 0 }, "{f}");
            assert_eq!(count(BinaryOp::Imul), 4);
            for n in [0, 1, 4, 17] {
                let args = [Val::i64(0x50), Val::i64(-7), Val::i64(n)];
                let before = run_outcome(&orig, id, &args, 10000);
                assert!(before.result.is_ok(), "{:?}", before.result);
                check_refines(&before, &run_outcome(&m, id, &args, 10000)).unwrap();
            }
        }
    }

    #[test]
    fn large_x86_call_loop_leaves_cheap_speculation_in_its_arms() {
        for (chain, calls, x86, level, opt_size, hot_profile, expect_hoisted) in [
            (9, true, true, crate::OptLevel::O3, OptSize::None, false, false),
            (9, true, true, crate::OptLevel::O3, OptSize::None, true, true),
            (9, true, true, crate::OptLevel::O2, OptSize::None, false, true),
            (9, true, true, crate::OptLevel::O3, OptSize::Size, false, true),
            (9, true, false, crate::OptLevel::O3, OptSize::None, false, true),
            (3, true, true, crate::OptLevel::O3, OptSize::None, false, true),
            (9, false, true, crate::OptLevel::O3, OptSize::None, false, true),
        ] {
            let mut m = forge_ir::parse::parse_module(&dispatch_loop(chain, calls)).unwrap();
            m.decls.x86_64 = x86;
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            f.opt_size = opt_size;
            if hot_profile {
                f.pgo_block_counts.resize(f.blocks.len(), 1000);
            }
            let cx = PassCtx { decls: &m.decls, level, attrs: None };
            assert!(licm(f, &cx));
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let entry = f.entry_block().unwrap();
            let count = |op| f.block_insts(entry).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { op: o, .. } if *o == op)).count();
            assert_eq!(count(BinaryOp::Band), if expect_hoisted { 4 } else { 0 }, "{f}");
            assert_eq!(count(BinaryOp::Imul), 4, "{f}");
        }
    }

    #[test]
    fn invariant_probe_metadata_load_replaces_its_base_only_on_entering_the_loop() {
        // Model the SymbolMap hash probe: the entry reads the next field,
        // which is not a proof that base itself is readable. The second
        // pointer load was the first instruction of every outer iteration,
        // even for a one-iteration lookup. It can move to the explicit
        // preheader, but must not move above the zero-trip entry guard.
        // Any load that is sure to run first may move there, whatever reads it;
        // relaxed and volatile loads in the loop order nothing against it.
        for (flags, prefix, body, end, conditional, group, expected) in [
            ("notrap aligned", "", "", "return final_val", false, true, true),
            ("notrap aligned", "", "", "return final_val", false, false, true),
            ("notrap aligned volatile", "", "", "return final_val", false, true, false),
            ("aligned", "", "", "return final_val", false, true, true),
            ("notrap aligned", "fault = load.i64 obj+16", "", "return final_val", false, true, false),
            ("notrap aligned", "", "store result, obj+16", "return final_val", false, true, false),
            ("notrap aligned", "", "call @touch(i)", "return final_val", false, true, false),
            ("notrap aligned", "", "fence acquire", "return final_val", false, true, false),
            ("notrap aligned", "", "q = atomic_load.i64 relaxed obj", "return final_val", false, true, true),
            ("notrap aligned", "", "q = load.i64 volatile notrap obj+16", "return final_val", false, true, true),
            ("notrap aligned", "", "", "return base", false, true, true),
            ("notrap aligned", "", "", "return final_val", true, true, false),
        ] {
            // In the conditional form, a zero bypasses the load, so it is
            // not guaranteed even when the loop is entered.
            let group_load = if group { "group = load.v128 notrap ptr" } else { "" };
            let probe = format!("  {prefix}\n  ptr = load.i64 {flags} base\n  {group_load}\n  val = load.i64 notrap ptr\n  jump block3(val)\n");
            let header = if conditional {
                format!("block2(i: i64):\n  brif i, block6, block3(zero)\nblock6:\n{probe}")
            } else {
                format!("block2(i: i64):\n{probe}")
            };
            let src = format!(r#"
decl @touch(i64) import
func @f(i64, i64) -> i64 export {{
block0(obj: i64, n: i64):
  base = load.i64 notrap obj
  zero = iconst.i64 0
  brif n, block1, block5
block1:
  len = load.i64 notrap aligned base+8
  jump block2(zero)
{header}
block3(result: i64):
  {body}
  one = iconst.i64 1
  next = iadd i, one
  done = icmp uge next, len
  brif done, block4(result), block2(next)
block4(final_val: i64):
  {end}
block5:
  return zero
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e}: {src}"));
            forge_ir::verify::verify_module(&m).unwrap();
            m.decls.x86_64 = true;
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            // Use the actual SSA value's definition to identify the one
            // load rather than other valid motion performed by LICM.
            let entry = f.entry_block().unwrap();
            let load = f.layout_insts().find_map(|(_, i)| {
                if let InstData::Load { offset: 0, addr, .. } = *f.inst(i)
                    && f.value_inst(addr).is_some_and(|d| matches!(f.inst(d), InstData::Load { .. }))
                    && f.block_insts(entry).iter().any(|&d| f.value_inst(addr) == Some(d))
                {
                    Some(i)
                } else {
                    None
                }
            }).unwrap();
            let preheader = f.layout[1];
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            assert_eq!(f.block_insts(preheader).contains(&load), expected, "{src}
{f}");
            assert!(!f.block_insts(entry).contains(&load), "zero-trip path must not read the table base: {f}");
        }
    }

    #[test]
    fn plain_stack_load_hoisting_checks_clobbers_bounds_and_pressure() {
        for (offset, store_offset, flags, escape, in_loop_call, expected) in [
            (8, 12, "", "", "", vec![8]),
            (8, 10, "", "", "", vec![16]),
            (8, 12, "volatile", "", "", vec![16]),
            (9, 4, "aligned", "", "", vec![16]),
            (22, 12, "", "", "", vec![16]),
            (8, 12, "", "call @escape(v2)", "", vec![]),
            (8, 12, "", "", "call @work()", vec![]),
        ] {
            let src = format!(r#"
decl @escape(i64) import
decl @work() import
func @f(i64, i32) -> i32, i32 export {{
  ss0 = slot 24 align 8
block0(v0: i64, v1: i32):
  v2 = stack_addr ss0
  store v1, v2+8
  store v1, v2+16
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = load.i32 {flags} v2+{offset}
  v6 = load.i32 v2+16
  v7 = icmp eq v4, v0
  brif v7, block3, block2
block2:
  {in_loop_call}
  store v5, v2+{store_offset}
  v8 = iconst.i64 1
  v9 = iadd v4, v8
  jump block1(v9)
block3:
  {escape}
  return v5, v6
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let hoisted: Vec<_> = f.block_insts(f.entry_block().unwrap()).iter().filter_map(|&i| match f.inst(i) {
                InstData::Load { offset, .. } => Some(*offset),
                _ => None,
            }).collect();
            assert_eq!(hoisted, expected, "{src}");
        }
    }

    /// A `bool` load that only runs when the tag says the byte is a `bool`
    /// loses that promise when it is hoisted to the preheader: there the
    /// byte can hold any other variant's value (here 2).
    #[test]
    fn a_hoisted_conditional_bool_load_drops_its_range() {
        let mut module = forge_ir::parse::parse_module(r#"
func @f(i64, i64) -> i64 export {
  ro_args 0 3
  deref_args 0 3
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp eq v3, v1
  brif v4, block4, block2
block2:
  v5 = load.i8 notrap readonly scoped v0
  v6 = iconst.i8 7
  v7 = icmp eq v5, v6
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  brif v7, block3, block1(v9)
block3:
  v10 = load.i8 notrap readonly scoped bool v0+2
  v11 = iconst.i8 0
  v12 = icmp ne v10, v11
  brif v12, block4, block1(v9)
block4:
  v13 = uext.i64 v10
  return v13
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &module.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(licm(f, &cx));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        let text = forge_ir::print::function_to_string(f, None);
        let preheader = text.split("block1(").next().unwrap();
        assert!(preheader.contains("v0+2"), "the load is hoisted:\n{text}");
        assert!(!preheader.contains("bool"), "{text}");
    }

    /// A plain load after an `acquire` (or stronger) atomic load or a fence
    /// in a wait loop reads data another thread published: hoisting it
    /// above the barrier reads it before the flag says it is ready. A
    /// `relaxed` load synchronizes with nothing, so the load still moves.
    #[test]
    fn plain_loads_stay_below_acquire_loads_and_fences() {
        for (barrier, hoisted) in [
            ("v2 = atomic_load.i8 acquire v1", false),
            ("v2 = atomic_load.i8 seqcst v1", false),
            ("fence acquire", false),
            ("fence seqcst", false),
            ("v2 = atomic_load.i8 relaxed v1", true),
            ("", true),
        ] {
            let src = format!(r#"
func @f(i64, i64) -> i64 export {{
  deref_args 0 8
block0(v0: i64, v1: i64):
  jump block1
block1:
  {barrier}
  v3 = load.i64 v0
  v4 = iconst.i64 0
  v5 = icmp ne v3, v4
  brif v5, block2, block1
block2:
  return v3
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let in_entry = f.block_insts(f.entry_block().unwrap()).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. }));
            assert_eq!(in_entry, hoisted, "{}", forge_ir::print::function_to_string(f, None));
        }
    }

    /// A `readonly notrap` load may be safe only because an acquire load
    /// or fence in the loop saw its pointer published: it stays in the
    /// loop even when its block dominates the exits.
    #[test]
    fn readonly_notrap_loads_stay_below_sync_barriers() {
        for (barrier, hoisted) in [
            ("v2 = atomic_load.i8 acquire v1", false),
            ("fence acquire", false),
            ("", true),
        ] {
            let src = format!(r#"
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  jump block1
block1:
  {barrier}
  v3 = load.i64 notrap readonly v0
  v4 = iconst.i64 0
  v5 = icmp ne v3, v4
  brif v5, block2, block1
block2:
  return v3
}}
"#);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let in_entry = f.block_insts(f.entry_block().unwrap()).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. }));
            assert_eq!(in_entry, hoisted, "{}", forge_ir::print::function_to_string(f, None));
        }
    }

    /// LTO inlining a `&mut self` method turns `self` (`World`) into a local
    /// `StackSlot` (`ss0`) alongside an inner local array (`weights`, `ss1`).
    /// Even when `ss0` is passed to external calls before/after the loop and
    /// `ss1` is dynamically indexed (and escaped), invariant `notrap` loads
    /// from `ss0` hoist cleanly out of the loop body.
    #[test]
    fn lto_disjoint_stack_slot_hoists_world_vec_header_past_weights_store() {
        let src = r#"
decl @init_world(i64) import
decl @pick_weight(i64) import
decl @finish_world(i64) import
func @f(i64) -> i64 export {
  ss0 = slot 256 align 8
  ss1 = slot 16 align 2
block0(n: i64):
  world = stack_addr ss0
  weights = stack_addr ss1
  call @init_world(world)
  z = iconst.i64 0
  jump block1(z, z)
block1(j: i64, acc: i64):
  c = icmp ult j, n
  brif c, block2, block3
block2:
  ptr = load.i64 notrap stack world+152
  len = load.i64 notrap stack world+160
  k1 = iconst.i64 1
  off = ishl j, k1
  waddr = iadd weights, off
  wval = trunc.i16 len
  store wval, waddr
  s = iadd ptr, len
  nacc = iadd acc, s
  jn = iadd j, k1
  jump block1(jn, nacc)
block3:
  call @pick_weight(weights)
  call @finish_world(world)
  return acc
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(licm(f, &cx));
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
        let entry_offsets: Vec<_> = f
            .block_insts(f.entry_block().unwrap())
            .iter()
            .filter_map(|&i| match f.inst(i) {
                InstData::Load { offset, .. } => Some(*offset),
                _ => None,
            })
            .collect();
        assert_eq!(entry_offsets, vec![152, 160], "{}", forge_ir::print::function_to_string(f, None));
    }

    /// A call that cannot write memory does not stop a private stack slot's
    /// invariant load from hoisting: the slot's address never escapes, so
    /// the call cannot reach it.
    #[test]
    fn private_stack_load_hoists_across_a_read_only_call() {
        let src = r#"
data @g local data align 8 zero 8
func @reader(i64) -> i64 local {
block0(v0: i64):
  p = symbol_addr @g
  x = load.i64 p
  return x
}
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  sa = stack_addr ss0
  v = iconst.i64 7
  store v, sa
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  w = load.i64 sa
  c = icmp ult i, v0
  brif c, block2, block3
block2:
  r = call @reader(v0)
  s = iadd w, r
  acc2 = iadd acc, s
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, acc2)
block3:
  return acc
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        assert!(licm(f, &cx));
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
        let entry_loads = f
            .block_insts(f.entry_block().unwrap())
            .iter()
            .filter(|&&i| matches!(f.inst(i), InstData::Load { .. }))
            .count();
        assert_eq!(entry_loads, 1, "{}", forge_ir::print::function_to_string(f, None));
    }

    /// A `readonly notrap` load inside an infinite loop (no normal exiting
    /// blocks), behind a conditional branch, after a call that may unwind or
    /// diverge, or after an inner loop must not be hoisted to the preheader.
    /// Guaranteed loads before any call/exit/branch (including past a pure
    /// diamond merge) and in-bounds defined rodata loads still hoist.
    #[test]
    fn readonly_notrap_loads_require_guaranteed_execution_or_proven_bounds() {
        let cases: &[(&str, &str, bool)] = &[
            (
                "infinite_loop_guarded_vtable_after_call",
                r#"
decl @maybe_stop() import
decl @sink(i64) import
func @f(i64, i64) export {
block0(v0: i64, v1: i64):
  jump block1
block1:
  call @maybe_stop()
  brif v0, block2, block1
block2:
  v2 = load.i64 notrap aligned readonly v1+24
  call @sink(v2)
  jump block1
}
"#,
                false,
            ),
            (
                "infinite_loop_conditional_without_call",
                r#"
func @f(i64, i64) export {
block0(v0: i64, v1: i64):
  jump block1
block1:
  brif v0, block2, block1
block2:
  v2 = load.i64 notrap readonly v1
  brif v2, block1, block1
}
"#,
                false,
            ),
            (
                "exiting_loop_load_after_call_in_header",
                r#"
decl @maybe_stop() import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  jump block1
block1:
  call @maybe_stop()
  v2 = load.i64 notrap readonly v1
  brif v0, block2, block1
block2:
  return v2
}
"#,
                false,
            ),
            (
                "load_after_inner_loop_that_may_diverge",
                r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  jump block1
block1:
  jump block2
block2:
  brif v0, block2, block3
block3:
  v2 = load.i64 notrap readonly v1
  brif v2, block4, block1
block4:
  return v2
}
"#,
                false,
            ),
            (
                "conditional_out_of_bounds_rodata_and_import_data_stay",
                r#"
data @small local rodata align 8 = "\01\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
block0(v0: i64):
  p = symbol_addr @small
  jump block1
block1:
  brif v0, block2, block3
block2:
  v1 = load.i64 notrap readonly p+8
  brif v1, block1, block3
block3:
  z = iconst.i64 0
  return z
}
"#,
                false,
            ),
            (
                "header_load_before_call_hoists",
                r#"
decl @maybe_stop() import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  jump block1
block1:
  v2 = load.i64 notrap readonly v1
  call @maybe_stop()
  brif v0, block2, block1
block2:
  return v2
}
"#,
                true,
            ),
            (
                "pure_diamond_merge_load_hoists",
                r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  jump block1
block1:
  brif v0, block2, block3
block2:
  k1 = iconst.i64 1
  jump block4(k1)
block3:
  k2 = iconst.i64 2
  jump block4(k2)
block4(v2: i64):
  v3 = load.i64 notrap readonly v1
  v4 = iadd v2, v3
  brif v4, block5, block1
block5:
  return v4
}
"#,
                true,
            ),
            (
                "conditional_weak_data_stays",
                r#"
data @tbl weak rodata align 8 = "\2a\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
block0(v0: i64):
  p = symbol_addr @tbl
  jump block1
block1:
  brif v0, block2, block3
block2:
  v1 = load.i64 notrap aligned readonly p
  brif v1, block1, block3
block3:
  z = iconst.i64 0
  return z
}
"#,
                false,
            ),
            (
                "conditional_in_bounds_defined_rodata_hoists",
                r#"
data @tbl local rodata align 8 = "\2a\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
block0(v0: i64):
  p = symbol_addr @tbl
  jump block1
block1:
  brif v0, block2, block3
block2:
  v1 = load.i64 notrap aligned readonly p
  brif v1, block1, block3
block3:
  z = iconst.i64 0
  return z
}
"#,
                true,
            ),
        ];

        for &(name, src, expect_hoisted) in cases {
            let mut m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let in_entry = f.block_insts(f.entry_block().unwrap()).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. }));
            assert_eq!(in_entry, expect_hoisted, "{name}:\n{}", forge_ir::print::function_to_string(f, None));
        }
    }

    /// An unwind edge must target its landing pad directly: codegen records
    /// that block as the pad address, and the pad reads the state the
    /// unwinder set up for it. A preheader in between puts another block,
    /// and the instructions LICM hoists into it, on the unwinding path.
    #[test]
    fn an_unwind_edge_keeps_its_landing_pad() {
        let mut m = forge_ir::parse::parse_module(
            r#"
decl @g() import
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  sp = stack_addr ss0
  store notrap v0, sp
  call @g()
  invoke block4, unwind block1
block1:
  pad = landingpad
  v = load.i64 notrap readonly sp
  brif v, block2, block3
block2:
  jump block1
block3:
  return v
block4:
  return v0
}
"#,
        )
        .unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        licm(f, &cx);
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
        let text = forge_ir::print::function_to_string(f, None);
        let unwind = f
            .layout_insts()
            .find_map(|(_, i)| match f.inst(i) {
                InstData::Invoke { unwind, .. } => Some(unwind.block),
                _ => None,
            })
            .unwrap();
        assert!(
            f.block_insts(unwind).iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)),
            "the unwind edge no longer targets its landing pad:\n{text}"
        );
        // The load is only known to be readable inside the loop, so it stays.
        assert!(
            f.block_insts(unwind).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. })),
            "the load left the loop:\n{text}"
        );
    }

    #[test]
    fn pure_math_libcall_hoists_only_when_guaranteed_and_clean() {
        let cases: &[(&str, &str, bool)] = &[
            (
                "guaranteed invariant tanf hoists to preheader",
                r#"
decl @tanf(f32) -> f32 import nounwind
func @f(f32, i64) -> f32 export {
block0(x: f32, n: i64):
  z = iconst.i64 0
  acc0 = fconst.f32 0x0
  jump block1(z, acc0)
block1(i: i64, acc: f32):
  g = call @tanf(x)
  acc1 = fadd acc, g
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, acc1), block2(acc1)
block2(res: f32):
  return res
}
"#,
                true,
            ),
            (
                "conditional tanf is not speculated out of loop",
                r#"
decl @tanf(f32) -> f32 import nounwind
func @f(f32, i64, i8) -> f32 export {
block0(x: f32, n: i64, cond: i8):
  z = iconst.i64 0
  acc0 = fconst.f32 0x0
  jump block1(z, acc0)
block1(i: i64, acc: f32):
  brif cond, block2, block3(acc)
block2:
  g = call @tanf(x)
  acc1 = fadd acc, g
  jump block3(acc1)
block3(acc2: f32):
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, acc2), block4(acc2)
block4(res: f32):
  return res
}
"#,
                false,
            ),
            (
                "loop with external call does not hoist tanf",
                r#"
decl @tanf(f32) -> f32 import nounwind
decl @bar() import nounwind
func @f(f32, i64) -> f32 export {
block0(x: f32, n: i64):
  z = iconst.i64 0
  acc0 = fconst.f32 0x0
  jump block1(z, acc0)
block1(i: i64, acc: f32):
  g = call @tanf(x)
  call @bar()
  acc1 = fadd acc, g
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, acc1), block2(acc1)
block2(res: f32):
  return res
}
"#,
                false,
            ),
            (
                "function touching fesetround does not hoist tanf",
                r#"
decl @tanf(f32) -> f32 import nounwind
decl @fesetround(i32) -> i32 import nounwind
func @f(f32, i64) -> f32 export {
block0(x: f32, n: i64):
  m = iconst.i32 0
  _r = call @fesetround(m)
  z = iconst.i64 0
  acc0 = fconst.f32 0x0
  jump block1(z, acc0)
block1(i: i64, acc: f32):
  g = call @tanf(x)
  acc1 = fadd acc, g
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, acc1), block2(acc1)
block2(res: f32):
  return res
}
"#,
                false,
            ),
        ];

        for &(name, src, expect_hoisted) in cases {
            let mut m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            forge_ir::verify::verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            licm(f, &cx);
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let entry = f.entry_block().unwrap();
            let in_entry = f.block_insts(entry).iter().any(|&i| {
                matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == "tanf")
            });
            assert_eq!(in_entry, expect_hoisted, "{name}:\n{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        }
    }

    #[test]
    fn guaranteed_non_slot_load_hoists_only_when_notrap_or_no_prior_write() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Case 1: Rotated loop with `notrap` non-slot load + `imul`: both hoist.
        let src_notrap = r#"
data @vals local rodata align 8 = "0700000000000000"
func @kernel(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  x = load.i64 notrap aligned p
  sq = imul x, x
  acc2 = iadd acc, sq
  one = iconst.i64 1
  i2 = iadd i, one
  go = icmp ult i2, n
  brif go, block1(i2, acc2), block2(acc2)
block2(res: i64):
  return res
}
func @drive(i64) -> i64 export {
block0(n: i64):
  p = symbol_addr @vals
  r = call @kernel(p, n)
  return r
}
"#;
        let orig = forge_ir::parse::parse_module(src_notrap).unwrap();
        let mut opt = orig.clone();
        let kid = opt.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(licm(opt.bodies[kid.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&opt).unwrap();
        let kf = opt.bodies[kid.index()].as_ref().unwrap();
        let entry = kf.entry_block().unwrap();
        assert!(kf.block_insts(entry).iter().any(|&i| matches!(*kf.inst(i), InstData::Load { .. })), "{kf}");
        assert!(kf.block_insts(entry).iter().any(|&i| matches!(*kf.inst(i), InstData::Binary { op: BinaryOp::Imul, .. })), "{kf}");
        let did = orig.decls.func_by_name("drive").unwrap();
        for n in [1i64, 2, 5] {
            check_refines(&run_outcome(&orig, did, &[Val::i64(n)], 10_000), &run_outcome(&opt, did, &[Val::i64(n)], 10_000))
                .unwrap_or_else(|e| panic!("notrap n={n}: {e}"));
        }

        // Case 2: Potentially trapping load (no `notrap`) AFTER a disjoint store
        // MUST NOT hoist (would reorder fault ahead of store; Lean T4).
        let src_trap_after_store = r#"
func @f(i64, i64, i64) -> i64 export {
  noalias_args 0 1
block0(p: i64, q: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  store i, q
  x = load.i64 p
  acc2 = iadd acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  go = icmp ult i2, n
  brif go, block1(i2, acc2), block2(acc2)
block2(res: i64):
  return res
}
"#;
        let mut m2 = forge_ir::parse::parse_module(src_trap_after_store).unwrap();
        let id2 = m2.decls.func_by_name("f").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O3, attrs: None };
        licm(m2.bodies[id2.index()].as_mut().unwrap(), &cx2);
        forge_ir::verify::verify_module(&m2).unwrap();
        let f2 = m2.bodies[id2.index()].as_ref().unwrap();
        assert!(
            !f2.block_insts(f2.entry_block().unwrap()).iter().any(|&i| matches!(*f2.inst(i), InstData::Load { .. })),
            "trapping load after store must not hoist:\n{f2}"
        );
    }

    #[test]
    fn select_load_and_pure_op_hoist_only_when_both_arms_preheader_safe() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Case 1: Both arms are `deref_args` -> split `load(select)` and hoist `imul(s, s)`.
        let src_ok = r#"
data @a_val local rodata align 8 = "0700000000000000"
data @b_val local rodata align 8 = "0b00000000000000"
func @join_same(i64, i64, i64) -> i64 export {
  ro_args 0 8 1 8
  deref_args 0 8 1 8
  noalias_args 0 1
block0(a: i64, b: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ugt n, i
  brif go, block2, block3
block2:
  one = iconst.i64 1
  i2 = iadd i, one
  mask = iconst.i64 3
  rem = band i, mask
  p = select rem, b, a
  x = load.i64 notrap aligned p
  sq = imul x, x
  t = iadd i, sq
  acc2 = bxor acc, t
  jump block1(i2, acc2)
block3:
  return acc
}
func @drive(i64) -> i64 export {
block0(n: i64):
  a = symbol_addr @a_val
  b = symbol_addr @b_val
  r = call @join_same(a, b, n)
  return r
}
"#;
        let orig = forge_ir::parse::parse_module(src_ok).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("join_same").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(licm(opt.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&opt).unwrap();
        let f = opt.bodies[id.index()].as_ref().unwrap();
        let entry = f.entry_block().unwrap();
        let entry_loads = f.block_insts(entry).iter().filter(|&&i| matches!(*f.inst(i), InstData::Load { .. })).count();
        let entry_muls = f.block_insts(entry).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Imul, .. })).count();
        assert_eq!((entry_loads, entry_muls), (2, 2), "both loads and both imuls must hoist to entry:\n{f}");
        let did = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 2, 5, 10] {
            check_refines(&run_outcome(&orig, did, &[Val::i64(n)], 20_000), &run_outcome(&opt, did, &[Val::i64(n)], 20_000))
                .unwrap_or_else(|e| panic!("n={n}: {e}"));
        }

        // Case 2 (Lean T7): Second pointer NOT in `deref_args` (may be null) -> MUST NOT split!
        let src_unsafe = src_ok.replace("ro_args 0 8 1 8\n  deref_args 0 8 1 8", "ro_args 0 8\n  deref_args 0 8");
        let mut m2 = forge_ir::parse::parse_module(&src_unsafe).unwrap();
        let id2 = m2.decls.func_by_name("join_same").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O3, attrs: None };
        licm(m2.bodies[id2.index()].as_mut().unwrap(), &cx2);
        forge_ir::verify::verify_module(&m2).unwrap();
        let f2 = m2.bodies[id2.index()].as_ref().unwrap();
        assert!(
            !f2.block_insts(f2.entry_block().unwrap()).iter().any(|&i| matches!(*f2.inst(i), InstData::Load { .. })),
            "must not speculatively load non-deref select arm:\n{f2}"
        );
    }
}
