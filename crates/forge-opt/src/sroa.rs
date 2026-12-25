//! Scalar replacement of aggregates + mem2reg.
//!
//! A stack slot is promoted when its address is only used by non-volatile
//! loads and stores (through constant offsets), or as a `memcpy`/`memmove`/
//! `memset` operand with a small constant length; if the address escapes
//! (passed to a call, stored, used as a block argument, ...), the blocks
//! reachable from the escaping uses keep memory semantics and everything else
//! is still promoted: on every edge entering that escaped region the promoted
//! fields are stored back to the slot (within a bounded budget). Memory
//! operations touching
//! such slots are first expanded into loads/stores, chunked along the field
//! boundaries of the slots involved. Accesses are then partitioned into
//! fields: identical `(offset, size)` accesses form a field of that type
//! (int/float punning via `bitcast`); overlapping accesses of different sizes
//! form an integer field (≤ 8 bytes) accessed with shifts/masks
//! (little-endian). An overlap too wide to represent stays in memory.
//! Each representable field becomes an SSA variable: block params are
//! placed at the iterated dominance frontier of its stores, pruned by
//! liveness, and uses are renamed in one dominator-tree walk. Reads of
//! never-written bytes produce zero.

use std::collections::VecDeque;

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    // Only a copy from a data symbol (whole, or a store of a piece loaded
    // from one) can initialize a slot to constant data. Other copies need
    // no whole-function constant-copy analysis.
    let c = f.layout_insts().any(|(_, i)| crate::slotfwd::is_const_copy_candidate(f, i)) && crate::slotfwd::const_copies(f, cx);
    let a = crate::slotfwd::run(f, cx);
    let mut changed = sroa_with_cx(f, cx) | a | c;
    // The markers of the slots promoted away: barriers to the passes until
    // `compact`, and nothing to scope.
    if changed {
        crate::util::drop_unreferenced_lifetimes(f);
    }
    // Promote enum discriminant loads on remaining slots (including `Result`/`Option`
    // temporaries exposed after inlining) into block-param phis so the following
    // `jump_thread` + `memcpyopt` passes can fold them away.
    if !f.slots.is_empty() && crate::tagphi::run(f, cx) {
        changed = true;
    }
    changed
}

const MAX_MEMOP_EXPAND: u64 = 128;
/// Fixed-size `MemOp::Copy`/`Move`/`Set` touching a `Type::V256`-accessed slot
/// (such as 4-way AVX2 ChaCha20's 256-byte `8 x v256` state) expand up to this
/// many bytes (at most 8 `v256` loads + 8 `v256` stores).
const MAX_V256_MEMOP_EXPAND: u64 = 256;
/// A copy or move of `MAX_MEMOP_EXPAND < len <= MAX_V256_MEMOP_EXPAND`
/// bytes between two promotable slots without `Type::V256` accesses is
/// expanded when it runs in a loop and the fields of both slots cut it into
/// at most this many loads (and as many stores): a state of words passed by
/// value from one temporary to the next (the 4-block ChaCha state of
/// `rand_chacha`'s portable backend, 32 x `i64`, copied in and out of every
/// double round), not a byte buffer. Outside a loop such a copy is a move
/// of a large value (`syn`'s `Expr` from one temporary to the next): as
/// pieces it would only go through 32 registers on its way to memory (and
/// their spills), where the whole copy is a few 32-byte vector moves.
const MAX_WIDE_COPY_PIECES: usize = 32;
/// Copies and fills of up to this many bytes are expanded on wasm32 even
/// for slots that are only copied (see [`expand_memops`]): one `i64` load
/// and store.
const WASM_MEMOP_INLINE: u128 = 8;
/// Field stores on the edges entering escaped regions (accesses x edges,
/// over the slots promoted outside their escaped region) a function may
/// have, in all and per instruction, before the slots that need more than
/// `MAX_SLOT_STORE_BACKS` stay in memory.
const MAX_STORE_BACKS: usize = 4096;
const MAX_STORE_BACKS_PER_INST: usize = 16;

/// Block params are indexed by `u16`: each promoted variable may add one
/// param to a join block, so the promoted variables of a function plus the
/// params a block already has must stay within the `u16::MAX + 1` indices
/// `u16` can address. Past that, the remaining slots stay in memory.
fn fits_param_budget(existing_max: usize, promoted: usize, new: usize) -> bool {
    const MAX_PARAMS: usize = u16::MAX as usize + 1;
    existing_max
        .checked_add(promoted)
        .and_then(|n| n.checked_add(new))
        .is_some_and(|n| n <= MAX_PARAMS)
}

const MAX_SLOT_STORE_BACKS: usize = 32;
/// Field stores on the unwind edges entering a slot's escaped region (the
/// same bound, over the edges that lead to cleanup code) a slot may need
/// before it stays in memory, whatever the function's budget. A local
/// that the cleanup code drops through a call escapes there only: with
/// `n` calls that may unwind while it is live, promoting it stores every
/// field on `n` edges, in code that runs when a panic unwinds, and keeps
/// the fields alive up to each of those calls. carnet's perf bench had
/// 111 000 stores in its cleanup code, a fifth of it: with this limit
/// its `__text` is 5.2% smaller for as many instructions retired, and
/// syn's with `panic=unwind` 5.7% smaller for 0.6% more. Below the limit
/// are the `String`s and `Vec`s that nine or ten calls may unwind past
/// (three fields, 27 to 30 stores): promoted, their drop on the normal
/// path folds, and with a limit of 24 carnet's code is 2.8% larger than
/// with 32. Nothing changes without `panic=unwind`.
const MAX_PAD_STORE_BACKS: usize = 32;

/// Field stores on the edges into escaped regions a function has before
/// the edges that store the same share them (see [`insert_store_backs`]).
/// Many slots that are each below the limits above add up.
const MAX_PRIVATE_STORE_BACKS: usize = 32;

/// Profitability caps for promoting a slot across `nocapture` call sync sites.
///
/// A `readonly` sync only needs pre-call stores (0 reloads), whereas a writing
/// (`!readonly`) sync needs both pre-call stores and post-call reloads of every
/// field (`2 * fields.len()` ops per call) and extends live ranges across calls.
/// Slots that exceed these limits fall back to ordinary escaped-region handling.
const MAX_RO_SYNC_FIELDS: usize = 4;
const MAX_RO_SYNC_OPS: usize = 16;
const MAX_RW_SYNC_FIELDS: usize = 4;
const MAX_RW_SYNC_OPS: usize = 8;

#[derive(Copy, Clone, Debug)]
struct Access {
    inst: Inst,
    block: Block,
    off: i64,
    ty: Type,
    store: bool,
    order: u32,
}

/// A call that may touch a slot without capturing its address (`nocapture`).
#[derive(Copy, Clone)]
struct SyncUse {
    inst: Inst,
    block: Block,
    order: u32,
    readonly: bool,
}

#[derive(Default)]
struct SlotUses {
    /// Not promotable at all (volatile or out-of-bounds accesses).
    bad: bool,
    /// Saw a volatile `v128` load on this slot (e.g. `black_box` of a float aggregate).
    volatile_v128_load: bool,
    /// Saw a volatile access other than a `v128` load, or an out-of-bounds access.
    other_bad: bool,
    /// Blocks where the address escapes. Everything reachable from them
    /// (the "escaped region") keeps using memory; the rest is promoted and
    /// the values are stored back on edges entering the escaped region.
    escapes: SmallVec<[Block; 2]>,
    /// Calls that may touch the slot but do not keep its address
    /// (`nocapture`): the fields are stored before the call and, unless
    /// `readonly`, read back after it, instead of keeping the whole reachable
    /// region in memory.
    syncs: Vec<SyncUse>,
    accesses: SmallVec<[Access; 4]>,
    memops: Vec<(Inst, Block)>,
    lifetimes: SmallVec<[(Inst, Block, u32); 2]>,
}

impl SlotUses {
    fn escape(&mut self, b: Block) {
        if !self.escapes.contains(&b) {
            self.escapes.push(b);
        }
    }

    /// True when no external code can observe the slot's address, read it,
    /// or write it.
    fn private(&self) -> bool {
        self.escapes.is_empty() && self.syncs.is_empty()
    }
}

struct Analysis {
    slots: Vec<SlotUses>,
    /// (slot, offset) each derived address value points to.
    derived: Vec<(StackSlot, i64)>,
    /// Non-bad slots that have a `Type::V256` access (or are transitively
    /// connected to one via a `<= MAX_V256_MEMOP_EXPAND` copy/move).
    v256_slots: BitSet,
    /// Whether an operand seen is an alias (every operand of the reachable
    /// instructions goes through [`Analysis::derived`]).
    alias_args: std::cell::Cell<bool>,
}

impl Analysis {
    #[inline(always)]
    fn derived(&self, f: &Function, v: Value) -> Option<(StackSlot, i64)> {
        self.derived_of::<false>(f, v)
    }

    #[inline(always)]
    fn derived_of<const RESOLVED: bool>(&self, f: &Function, v: Value) -> Option<(StackSlot, i64)> {
        let r = if RESOLVED {
            v
        } else {
            let r = f.resolve(v);
            if r != v {
                self.alias_args.set(true);
            }
            r
        };
        let d = self.derived[r.index()];
        d.0.is_valid().then_some(d)
    }
}

fn analyze(f: &Function, rpo: &[Block], derived: Vec<(StackSlot, i64)>, cx: Option<&PassCtx>) -> Analysis {
    if crate::util::pipe_operands_resolved(f) {
        analyze_inner::<true>(f, rpo, derived, cx)
    } else {
        analyze_inner::<false>(f, rpo, derived, cx)
    }
}

fn analyze_inner<const RESOLVED: bool>(f: &Function, rpo: &[Block], mut derived: Vec<(StackSlot, i64)>, cx: Option<&PassCtx>) -> Analysis {
    derived.clear();
    derived.resize(f.values.len(), (StackSlot::INVALID, 0));
    let mut a = Analysis {
        slots: (0..f.slots.len()).map(|_| SlotUses::default()).collect(),
        derived,
        v256_slots: BitSet::new(f.slots.len()),
        alias_args: std::cell::Cell::new(false),
    };
    let has_invoke = f.has_invoke();
    let entry = rpo.first().copied().unwrap_or(Block::INVALID);
    let mut has_der = false;
    let mut order = 0u32;
    // Values with a use other than a truthiness position (see
    // `for_each_non_truth_arg`), computed when a slot address first flows
    // into a block param or a select arm.
    let mut non_truth: Option<BitSet> = None;
    let truth_only = |non_truth: &mut Option<BitSet>, v: Value| -> bool {
        let nt = non_truth.get_or_insert_with(|| {
            let mut nt = BitSet::new(f.values.len());
            for &b in rpo {
                for &i in f.block_insts(b) {
                    crate::util::for_each_non_truth_arg(f, i, |v| {
                        nt.insert(f.resolve(v).index());
                    });
                }
            }
            nt
        });
        f.resolve(v) == v && !nt.contains(v.index())
    };
    // `v` is not a slot address, or one whose truth no slot placement
    // changes (`in_slot_bounds`): the only kind a truth test may read
    // without the slot escaping.
    let truth_addr = |a: &Analysis, v: Value| a.derived_of::<RESOLVED>(f, v).is_none_or(|(s, o)| in_slot_bounds(f, s, o));
    for &b in rpo {
        let insts = f.block_insts(b);
        for (idx, &i) in insts.iter().enumerate() {
            order += 1;
            let bad = |a: &mut Analysis, v: Value| {
                if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                    a.slots[s.index()].escape(b);
                }
            };
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. } => {}
                InstData::StackAddr { slot, offset } => {
                    a.derived[f.first_result(i).index()] = (slot, offset as i64);
                    has_der = true;
                }
                InstData::Lifetime { slot, .. } => {
                    a.slots[slot.index()].lifetimes.push((i, b, order));
                }
                _ if RESOLVED && !has_der => {}
                // `nonnull(addr)` is the same address.
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    if let Some(d) = a.derived_of::<RESOLVED>(f, arg) {
                        a.derived[f.first_result(i).index()] = d;
                    }
                }
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                    let r = f.first_result(i);
                    let (dx, dy) = (a.derived_of::<RESOLVED>(f, x), a.derived_of::<RESOLVED>(f, y));
                    let norm = |off: i64| if f.ptr_32 { i64::from(off as i32) } else { off };
                    match (dx, dy) {
                        (None, None) => {}
                        (Some((s, o)), None) if let Some((_, k)) = iconst_of(f, y) => {
                            let k = k as u64 as i64;
                            let off = if op == BinaryOp::Iadd { o.wrapping_add(k) } else { o.wrapping_sub(k) };
                            a.derived[r.index()] = (s, norm(off));
                        }
                        (None, Some((s, o))) if op == BinaryOp::Iadd && let Some((_, k)) = iconst_of(f, x) => {
                            a.derived[r.index()] = (s, norm(o.wrapping_add(k as u64 as i64)));
                        }
                        _ => {
                            for (s, _) in [dx, dy].into_iter().flatten() {
                                a.slots[s.index()].escape(b);
                            }
                        }
                    }
                }
                InstData::Load { ty, flags, addr, offset } => {
                    if let Some((s, o)) = a.derived_of::<RESOLVED>(f, addr) {
                        let su = &mut a.slots[s.index()];
                        if flags.contains(MemFlags::VOLATILE) {
                            su.bad = true;
                            if ty == Type::V128 {
                                su.volatile_v128_load = true;
                            } else {
                                su.other_bad = true;
                            }
                        } else {
                            su.accesses.push(Access { inst: i, block: b, off: o.wrapping_add(offset as i64), ty, store: false, order });
                        }
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    bad(&mut a, value);
                    if let Some((s, o)) = a.derived_of::<RESOLVED>(f, addr) {
                        let ty = f.value_type(value);
                        let su = &mut a.slots[s.index()];
                        if flags.contains(MemFlags::VOLATILE) {
                            su.bad = true;
                            su.other_bad = true;
                        } else {
                            su.accesses.push(Access { inst: i, block: b, off: o.wrapping_add(offset as i64), ty, store: true, order });
                        }
                    }
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    bad(&mut a, len);
                    let small = iconst_of(f, len).is_some_and(|(_, k)| k as u64 <= MAX_V256_MEMOP_EXPAND);
                    let mut sides: SmallVec<[Value; 2]> = SmallVec::new();
                    sides.push(dst);
                    if kind != MemOpKind::Set {
                        sides.push(src);
                    } else {
                        bad(&mut a, src);
                    }
                    for v in sides {
                        if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                            let su = &mut a.slots[s.index()];
                            if small {
                                if !su.memops.iter().any(|&(m, _)| m == i) {
                                    su.memops.push((i, b));
                                }
                            } else {
                                su.escape(b);
                            }
                        }
                    }
                }
                InstData::Call { callee, args } => {
                    if cx.is_none() {
                        for &v in f.list(args) {
                            bad(&mut a, v);
                        }
                    } else {
                        let mut summary: Option<Option<crate::fnattr::Summary>> = None;
                        let mut invoking: Option<bool> = None;
                        for (k, &v) in f.list(args).iter().enumerate() {
                            if let Some((s, off)) = a.derived_of::<RESOLVED>(f, v) {
                                let su = &mut a.slots[s.index()];
                                if su.bad {
                                    su.escape(b);
                                    continue;
                                }
                                if su.escapes.contains(&entry) {
                                    continue;
                                }
                                let sum = *summary.get_or_insert_with(|| cx.and_then(|cx| crate::fnattr::summary_of(cx, callee)));
                                let inv = has_invoke && *invoking.get_or_insert_with(|| invoke_normal_at(f, insts, idx).is_some());
                                if let Some(sum) = sum
                                    && sum.arg_nocapture(k)
                                    && (!sum.arg_null_tested(k) || off == 0)
                                    && (!inv || sum.arg_readonly(k))
                                {
                                    let ro = sum.arg_readonly(k);
                                    if let Some(prev) = su.syncs.last_mut().filter(|x| x.inst == i) {
                                        prev.readonly &= ro;
                                    } else {
                                        su.syncs.push(SyncUse { inst: i, block: b, order, readonly: ro });
                                    }
                                } else {
                                    su.escape(b);
                                }
                            }
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } => {
                    bad(&mut a, callee);
                    let mut nocapture: Option<u32> = None;
                    let mut invoking: Option<bool> = None;
                    for (k, &v) in f.list(args).iter().enumerate() {
                        if let Some((s, off)) = a.derived_of::<RESOLVED>(f, v) {
                            let su = &mut a.slots[s.index()];
                            if su.bad {
                                su.escape(b);
                                continue;
                            }
                            if su.escapes.contains(&entry) {
                                continue;
                            }
                            let nc = *nocapture.get_or_insert_with(|| crate::fnattr::abi_nocapture(&f.sigs[sig.index()]));
                            let inv = has_invoke && *invoking.get_or_insert_with(|| invoke_normal_at(f, insts, idx).is_some());
                            if !inv && off == 0 && k < crate::fnattr::MAX_ARGS && nc >> k & 1 != 0 {
                                if !su.syncs.last().is_some_and(|x| x.inst == i) {
                                    su.syncs.push(SyncUse { inst: i, block: b, order, readonly: false });
                                }
                            } else {
                                su.escape(b);
                            }
                        }
                    }
                }
                InstData::Unary { arg, .. } => bad(&mut a, arg),
                // A slot address `0 <= off <= size` into its slot, compared
                // with null, tested by `brif` or `select`, or merged into a
                // block param or select result that is itself only tested so,
                // reads no memory and leaves the address nowhere else: it is
                // nonzero wherever the slot lands (the alignment relaxation
                // below may move it), so every test sees what it saw before
                // promotion (Lean `sroa_truth_sim`, `sroa_frame_sim`;
                // `sroa_needs_bound`, `sroa_needs_no_store`, `sroa_needs_no_call`,
                // `sroa_needs_no_opq`, `sroa_needs_truth_only_carrier` and
                // `sroa_needs_truth_position` show why each other use still
                // escapes).
                InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] }
                    if [x, y].into_iter().any(|v| iconst_of(f, f.resolve(v)).is_some_and(|(_, k)| k == 0)) =>
                {
                    for v in [x, y] {
                        if !truth_addr(&a, v) {
                            bad(&mut a, v);
                        }
                    }
                }
                InstData::Binary { args: [x, y], .. }
                | InstData::Icmp { args: [x, y], .. }
                | InstData::Fcmp { args: [x, y], .. } => {
                    bad(&mut a, x);
                    bad(&mut a, y);
                }
                InstData::Select { cond, args: [x, y] } => {
                    if !truth_addr(&a, cond) {
                        bad(&mut a, cond);
                    }
                    let r = f.first_result(i);
                    for v in [x, y] {
                        if a.derived_of::<RESOLVED>(f, v).is_some() && !(truth_addr(&a, v) && truth_only(&mut non_truth, r)) {
                            bad(&mut a, v);
                        }
                    }
                }
                InstData::Brif { .. } | InstData::Jump { .. } | InstData::Switch { .. } => {
                    match *f.inst(i) {
                        InstData::Switch { arg, .. } => bad(&mut a, arg),
                        InstData::Brif { cond, .. } if !truth_addr(&a, cond) => bad(&mut a, cond),
                        _ => {}
                    }
                    let mut esc: SmallVec<[StackSlot; 2]> = SmallVec::new();
                    f.for_each_dest(i, |bc| {
                        let ps = f.block_params(bc.block);
                        for (k, &v) in f.list(bc.args).iter().enumerate() {
                            if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v)
                                && !(truth_addr(&a, v)
                                    && ps.get(k).is_some_and(|&p| bc.block != entry && truth_only(&mut non_truth, p)))
                            {
                                esc.push(s);
                            }
                        }
                    });
                    for s in esc {
                        a.slots[s.index()].escape(b);
                    }
                }
                _ => f.for_each_arg(i, |v| {
                    if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                        a.slots[s.index()].escape(b);
                    }
                }),
            }
        }
    }
    // Out-of-bounds accesses: leave such slots alone.
    // Also defer wide slots (`>= 32` bytes) in feature-blocked helpers until
    // they are inlined into a feature-unlocking caller (or finalized standalone).
    let defer_wide = crate::util::defer_wide_slots();
    let mut has_wide_memop = false;
    let mut has_any_v256 = false;
    for (si, su) in a.slots.iter_mut().enumerate() {
        let size = f.slots[si].size as i64;
        if (defer_wide && size >= 32)
            || su.accesses.iter().any(|x| x.off < 0 || x.off > size - x.ty.bytes() as i64)
        {
            su.bad = true;
            su.other_bad = true;
            continue;
        }
        if su.accesses.iter().any(|x| x.ty == Type::V256) {
            a.v256_slots.insert(si);
            has_any_v256 = true;
        }
        if !has_wide_memop && !su.memops.is_empty() {
            has_wide_memop = su.memops.iter().any(|&(m, _)| {
                matches!(*f.inst(m), InstData::MemOp { args: [_, _, len], .. }
                    if iconst_of(f, len).is_some_and(|(_, k)| k as u64 > 64))
            });
        }
    }
    if has_any_v256 {
        // Propagate `v256_slots` across fixed-size Copy/Move edges between
        // non-bad slots so intermediate 256-byte state buffers expand as V256.
        let mut copy_edges: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        for (si, su) in a.slots.iter().enumerate() {
            if su.bad {
                continue;
            }
            for &(m, _) in &su.memops {
                if let InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, _] } = *f.inst(m)
                    && let Some((ds, _)) = a.derived_of::<RESOLVED>(f, dst)
                    && let Some((ss, _)) = a.derived_of::<RESOLVED>(f, src)
                    && ds != ss
                    && ds.index() == si
                    && !a.slots[ss.index()].bad
                {
                    copy_edges.push((ds.index(), ss.index()));
                }
            }
        }
        if !copy_edges.is_empty() {
            loop {
                let mut added = false;
                for &(ds, ss) in &copy_edges {
                    let dv = a.v256_slots.contains(ds);
                    let sv = a.v256_slots.contains(ss);
                    if dv && !sv {
                        a.v256_slots.insert(ss);
                        added = true;
                    } else if sv && !dv {
                        a.v256_slots.insert(ds);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        }
    }
    if has_wide_memop {
        // Only keep `128 < len <= 256` memops when at least one side touches a
        // `v256_slots` member (and constant byte for `Set`). Everything else
        // escapes as before so non-AVX functions never gain `V256` ops.
        let derived_v256 = |a: &Analysis, v: Value| -> bool {
            a.derived_of::<RESOLVED>(f, v)
                .is_some_and(|(s, _)| !a.slots[s.index()].bad && a.v256_slots.contains(s.index()))
        };
        let mut drop_ops: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        let mut loops: Option<std::rc::Rc<crate::util::Analyses>> = None;
        for (si, su) in a.slots.iter().enumerate() {
            if su.bad || su.memops.is_empty() {
                continue;
            }
            for (mi, &(m, mb)) in su.memops.iter().enumerate() {
                let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(m) else { continue };
                let Some((_, k)) = iconst_of(f, len) else { continue };
                let len_u64 = k as u64;
                if len_u64 <= MAX_MEMOP_EXPAND {
                    // A large (> 64 B) scalar-only slot with > 8 distinct fields
                    // copied to/from external memory inside a loop would expand
                    // vector memcpy into scalar loads/stores and turn all fields
                    // into loop-carried GPR phis that spill heavily.
                    if len_u64 > 64
                        && matches!(kind, MemOpKind::Copy | MemOpKind::Move)
                        && !a.v256_slots.contains(si)
                        && !su.accesses.iter().any(|x| x.ty.is_vector())
                    {
                        let both_promotable = [dst, src].into_iter().all(|v| {
                            a.derived_of::<RESOLVED>(f, v)
                                .is_some_and(|(ds, _)| !a.slots[ds.index()].bad)
                        });
                        if !both_promotable
                            && loops
                                .get_or_insert_with(|| crate::util::analyses_loops(f))
                                .li()
                                .block_loop[mb.index()]
                                .is_some()
                        {
                            let mut offs: SmallVec<[i64; 16]> = SmallVec::new();
                            for acc in &su.accesses {
                                if !offs.contains(&acc.off) {
                                    offs.push(acc.off);
                                    if offs.len() > 8 {
                                        break;
                                    }
                                }
                            }
                            if offs.len() > 8 {
                                drop_ops.push((si, mi));
                            }
                        }
                    }
                    continue;
                }
                let ok = match kind {
                    MemOpKind::Set => iconst_of(f, f.resolve(src)).is_some() && derived_v256(&a, dst),
                    MemOpKind::Copy | MemOpKind::Move => {
                        derived_v256(&a, dst)
                            || derived_v256(&a, src)
                            || wide_copy_pieces(&a, [dst, src].map(|v| a.derived_of::<RESOLVED>(f, v)), k as u64)
                                .is_some_and(|n| n <= MAX_WIDE_COPY_PIECES)
                                && loops
                                    .get_or_insert_with(|| crate::util::analyses_loops(f))
                                    .li()
                                    .block_loop[mb.index()]
                                    .is_some()
                    }
                };
                if !ok {
                    drop_ops.push((si, mi));
                }
            }
        }
        for &(si, mi) in drop_ops.iter().rev() {
            let (_, b) = a.slots[si].memops.remove(mi);
            a.slots[si].escape(b);
        }
    }
    a
}

/// The loads a copy of `len` bytes between the two promotable slots at
/// `sides` expands into (see [`expand_memops`]): cut at every field
/// boundary either slot has inside the copy, each piece moved in 8-, 4-,
/// 2- and 1-byte chunks. `None` when a side is not a promotable slot.
fn wide_copy_pieces(a: &Analysis, sides: [Option<(StackSlot, i64)>; 2], len: u64) -> Option<usize> {
    let len = i64::try_from(len).ok()?;
    let mut cuts: Vec<i64> = vec![0, len];
    for side in sides {
        let (s, o) = side?;
        let su = &a.slots[s.index()];
        if su.bad {
            return None;
        }
        for acc in &su.accesses {
            let rel = acc.off.wrapping_sub(o);
            for p in [rel, rel.wrapping_add(acc.ty.bytes() as i64)] {
                if p > 0 && p < len {
                    cuts.push(p);
                }
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    Some(cuts.windows(2).map(|w| (w[1] - w[0]) as usize).map(|n| n / 8 + (n % 8).count_ones() as usize).sum())
}

/// Caches forward closures for escape roots shared by multiple slots.
struct Reach {
    /// Index in `sets` of each block's set, or `u32::MAX`.
    of: Vec<u32>,
    sets: Vec<BitSet>,
    /// Words the kept sets may take in all.
    budget: usize,
    work: VecDeque<Block>,
}

impl Reach {
    fn new(nb: usize) -> Reach {
        Reach { of: vec![u32::MAX; nb], sets: Vec::new(), budget: 1 << 18, work: VecDeque::new() }
    }

    fn known(&self, b: Block) -> Option<usize> {
        let k = self.of[b.index()];
        (k != u32::MAX).then_some(k as usize)
    }

    /// Adds the closures of any cached roots and caches shared roots while
    /// the budget permits. Walks the remaining roots together.
    fn add(&mut self, cfg: &Cfg, roots: &[Block], escape_counts: &[u8], m: &mut BitSet) {
        let words = self.of.len().div_ceil(64);
        for &b in roots {
            if m.contains(b.index()) {
                continue;
            }
            if let Some(k) = self.known(b) {
                m.union_with(&self.sets[k]);
            } else if escape_counts[b.index()] >= 2 && words <= self.budget {
                self.budget -= words;
                let mut closure = BitSet::new(self.of.len());
                self.search(cfg, &[b], &mut closure);
                m.union_with(&closure);
                self.of[b.index()] = self.sets.len() as u32;
                self.sets.push(closure);
            }
        }
        self.search(cfg, roots, m);
    }

    /// Extends an already forward-closed set from all unmarked roots.
    /// Marking blocks when queued keeps converging paths from rewalking them.
    fn search(&mut self, cfg: &Cfg, roots: &[Block], m: &mut BitSet) {
        for &b in roots {
            if m.insert(b.index()) {
                self.work.push_back(b);
            }
        }
        while let Some(x) = self.work.pop_front() {
            for &s in cfg.succs(x) {
                if !m.contains(s.index()) {
                    if let Some(k) = self.known(s) {
                        m.union_with(&self.sets[k]);
                    } else {
                        m.insert(s.index());
                        self.work.push_back(s);
                    }
                }
            }
        }
    }
}

/// Blocks reachable from the slot's escape points (where memory semantics
/// must be kept). `None` if the slot never escapes.
fn escaped_region(f: &Function, cfg: &Cfg, su: &SlotUses, escape_counts: &[u8], reach: &mut Reach) -> Option<BitSet> {
    if su.escapes.is_empty() {
        return None;
    }
    let mut m = BitSet::new(f.blocks.len());
    reach.add(cfg, &su.escapes, escape_counts, &mut m);
    Some(m)
}

/// Falls back from `nocapture` syncs to ordinary escapes on `su`.
fn demote_syncs_to_escapes(su: &mut SlotUses) {
    for sync in su.syncs.drain(..) {
        if !su.escapes.contains(&sync.block) {
            su.escapes.push(sync.block);
        }
    }
}

/// Demotes `nocapture` syncs that cannot be profitable regardless of later
/// access splitting (e.g. `sret`/out-param slots with no direct caller stores
/// or slots exceeding the static sync-count caps), so `restrict` can take its
/// entry-escape fast path and skip unnecessary analysis work.
fn prefilter_hopeless_syncs(f: &Function, an: &mut Analysis) {
    for si in 0..an.slots.len() {
        let (bad, has_escapes, sync_len, rw_syncs, has_accesses, has_memops) = {
            let su = &an.slots[si];
            if su.bad || !su.escapes.is_empty() || su.syncs.is_empty() {
                continue;
            }
            (
                su.bad,
                !su.escapes.is_empty(),
                su.syncs.len(),
                su.syncs.iter().filter(|s| !s.readonly).count(),
                !su.accesses.is_empty(),
                !su.memops.is_empty(),
            )
        };
        if bad || has_escapes {
            continue;
        }
        if !has_accesses && !has_memops {
            demote_syncs_to_escapes(&mut an.slots[si]);
            continue;
        }
        let ro_syncs = sync_len - rw_syncs;
        let ops_per_field = ro_syncs + 2 * rw_syncs;
        let max_fields = if rw_syncs > 0 {
            MAX_RW_SYNC_FIELDS.min(MAX_RW_SYNC_OPS / ops_per_field)
        } else {
            MAX_RO_SYNC_FIELDS.min(MAX_RO_SYNC_OPS / ops_per_field)
        };
        if max_fields == 0 {
            demote_syncs_to_escapes(&mut an.slots[si]);
            continue;
        }
        if rw_syncs > 0 {
            let has_store = an.slots[si].accesses.iter().any(|a| a.store)
                || (has_memops && an.slots[si].memops.iter().any(|&(m, _)| {
                    matches!(*f.inst(m), InstData::MemOp { args: [dst, ..], .. }
                        if an.derived_of::<false>(f, dst).is_some_and(|(s, _)| s.index() == si))
                }));
            if !has_store {
                demote_syncs_to_escapes(&mut an.slots[si]);
                continue;
            }
        }
        // Demote before `expand_memops` whenever the slot already exceeds the
        // sync field cap (via direct accesses or a bulk MemOp wider than
        // `max_fields` max-width chunks). Otherwise `expand_memops` would
        // scalarize large struct copies (e.g. 160B points across `nocapture`
        // calls) that `filter_unprofitable_syncs` immediately demotes later.
        let max_chunk: u64 = if an.v256_slots.contains(si) {
            32
        } else if !f.ptr_32 && rw_syncs == 0 {
            16
        } else {
            8
        };
        let memop_exceeds = has_memops
            && an.slots[si].memops.iter().any(|&(m, _)| {
                matches!(*f.inst(m), InstData::MemOp { args: [_, _, len_v], .. }
                    if iconst_of(f, len_v).is_some_and(|(_, len)| len > (max_fields as u128) * u128::from(max_chunk)))
            });
        if memop_exceeds || (has_accesses && partition(&an.slots[si].accesses, true).0.len() > max_fields) {
            demote_syncs_to_escapes(&mut an.slots[si]);
        }
    }
}

/// Loop-depth weight for a block when comparing direct scalar accesses saved
/// against `nocapture` sync memory operations emitted.
#[inline]
fn sync_block_weight(f: &Function, li: &forge_ir::analysis::LoopInfo, b: Block) -> u64 {
    let depth = li.loop_depth(b).min(4);
    let w = 1u64 << (depth * 3);
    if f.blocks[b.index()].cold { (w >> 3).max(1) } else { w }
}

/// A single writing call can be much colder than its enclosing loop. Recognize
/// a counter reaching a limit, with both operands read from the same private
/// aggregate. The bypass and the call must rejoin at the increment. Equality
/// alone (e.g. testing a flag) is not evidence of an infrequent update.
fn profitable_growth_sync(
    f: &Function,
    analyses: &Analyses,
    su: &SlotUses,
    fields: &[Field],
    map: &AccessFields,
) -> bool {
    let [sync] = su.syncs.as_slice() else { return false };
    let cfg = &analyses.cfg;
    let li = analyses.li();
    let side = sync.block;
    let [guard] = *cfg.preds(side) else { return false };
    let Some(lp) = li.block_loop[side.index()] else { return false };
    let in_loop = |b: Block| li.block_loop[b.index()] == Some(lp);
    let header = li.loops[lp as usize].header;
    if !su.escapes.is_empty() || !matches!(f.inst(sync.inst), InstData::Call { .. })
        || !in_loop(guard) || side == header
        || f.block_insts(side).len() > 8
        || map.len() != su.accesses.len()
        || map.iter().any(|&(idx, field, _)| {
            let ty = su.accesses[idx].ty;
            !matches!(ty, Type::I32 | Type::I64) || fields[field].ty != ty
        })
    {
        return false;
    }
    let Some(InstData::Brif { cond, then_dest, else_dest }) = f.terminator(guard).map(|i| f.inst(i)) else { return false };
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(*cond)) else { return false };
    let bypass = match cc {
        IntCC::Eq if then_dest.block == side => else_dest,
        IntCC::Ne if else_dest.block == side => then_dest,
        _ => return false,
    };
    let join = bypass.block;
    if !in_loop(join) || join == header || cfg.preds(join).len() != 2
        || !matches!(f.terminator(side).map(|i| f.inst(i)), Some(InstData::Jump { dest }) if dest.block == join)
    {
        return false;
    }
    let load_offset = |b, v| {
        let inst = f.value_inst(f.resolve(v))?;
        su.accesses.iter().find(|a| a.block == b && !a.store && a.inst == inst).map(|a| a.off)
    };
    let (Some(a), Some(b)) = (load_offset(guard, x), load_offset(guard, y)) else { return false };
    if a == b {
        return false;
    }
    // Only the counter is written directly in this loop. In particular a
    // freshly reset limit could make the equality true on every iteration.
    let mut stores = su.accesses.iter().filter(|a| {
        a.store && (in_loop(a.block) || (li.loop_depth(a.block) > li.loop_depth(side) && analyses.dt().dominates(header, a.block)))
    });
    let Some(store) = stores.next() else { return false };
    if stores.next().is_some() || store.block != join || (store.off != a && store.off != b) {
        return false;
    }
    let InstData::Store { value, .. } = *f.inst(store.inst) else { return false };
    let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [u, v] }) = f.value_inst_data(f.resolve(value)) else { return false };
    let count = match (iconst_of(f, u), iconst_of(f, v)) {
        (Some((_, 1)), None) => v,
        (None, Some((_, 1))) => u,
        _ => return false,
    };
    // After forwarding, the fast edge can pass the old count directly
    // while the call edge passes a reload.
    let incoming = f.block_params(join).iter().position(|&p| p == f.resolve(count))
        .and_then(|k| load_offset(guard, f.list(bypass.args)[k]));
    if incoming.or_else(|| load_offset(join, count)) != Some(store.off) {
        return false;
    }
    // Charge half a sync per turn, even for an explicitly cold arm. Count
    // only hot accesses in this loop, excluding the call arm and setup.
    // Require a hot read of every field and the increment store. Repeated
    // loads of the same field cannot pay for syncing unused fields.
    let mut read = 0u32;
    for &(idx, field, _) in map {
        let a = su.accesses[idx];
        if !a.store && in_loop(a.block) && !f.blocks[a.block.index()].cold
            && (a.block == guard || analyses.dt().dominates(join, a.block))
        {
            read |= 1 << field;
        }
    }
    if f.blocks[join.index()].cold || read.count_ones() as usize != fields.len() {
        return false;
    }

    // Leave ordinary loops to promote. Only pay for the wider sync if
    // promote::memory_insts would reject the enclosing loop (e.g. an
    // unrelated atomic access). Even an unrelated callback can force
    // spills of all four live values on every outer iteration.
    let mut outer = &li.loops[lp as usize];
    while let Some(parent) = outer.parent {
        outer = &li.loops[parent as usize];
    }
    let mut budget = 256usize;
    let mut blocked = false;
    for &block in &outer.blocks {
        let insts = f.block_insts(block);
        if insts.len() > budget {
            return false;
        }
        budget -= insts.len();
        for &i in insts {
            match f.inst(i) {
                InstData::Call { .. } if i == sync.inst => {}
                InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Invoke { .. } => return false,
                InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. } | InstData::Lifetime { .. } => {}
                d => blocked |= d.reads_memory() || d.writes_memory(),
            }
        }
    }
    blocked
}

/// Checks each synced slot against the field-count, static sync-op, and
/// loop-depth-weighted profitability caps. Unprofitable slots demote their
/// `syncs` into `escapes` and fall back to standard escaped-region handling.
fn filter_unprofitable_syncs(
    f: &Function,
    cfg: &Cfg,
    entry: Block,
    an: &mut Analysis,
    regions: &mut [Option<BitSet>],
    reach: &mut Option<Reach>,
) {
    if !an.slots.iter().any(|su| !su.bad && !su.syncs.is_empty() && su.memops.is_empty() && !su.accesses.is_empty()) {
        return;
    }
    let mut loops = None;
    let mut demoted: SmallVec<[usize; 4]> = SmallVec::new();
    for (si, su) in an.slots.iter_mut().enumerate() {
        if su.bad || su.syncs.is_empty() || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        let mut sync_plan: SmallVec<[SyncUse; 4]> = SmallVec::new();
        for &sync in &su.syncs {
            if regions[si].as_ref().is_some_and(|m| m.contains(sync.block.index())) {
                continue;
            }
            sync_plan.push(sync);
        }
        if sync_plan.is_empty() {
            continue;
        }
        let (fields, map) = partition(&su.accesses, true);
        if fields.is_empty() {
            demote_syncs_to_escapes(su);
            demoted.push(si);
            continue;
        }
        let nfields = fields.len();
        let rw_syncs = sync_plan.iter().filter(|s| !s.readonly).count();
        let ro_syncs = sync_plan.len() - rw_syncs;
        let static_ops = nfields.saturating_mul(ro_syncs + 2 * rw_syncs);
        let static_ok = if rw_syncs > 0 {
            let has_store = map.iter().any(|&(idx, _, _)| su.accesses[idx].store);
            has_store && nfields <= MAX_RW_SYNC_FIELDS && static_ops <= MAX_RW_SYNC_OPS
        } else {
            nfields <= MAX_RO_SYNC_FIELDS && static_ops <= MAX_RO_SYNC_OPS
        };
        if !static_ok {
            demote_syncs_to_escapes(su);
            demoted.push(si);
            continue;
        }
        // Fast path avoiding LoopInfo construction when weights are trivial:
        // - all accesses and syncs in a single block (weights cancel out),
        // - all syncs in `entry` (weight 1) and `static_ops < map.len()`,
        // - all accesses in `entry` (weight 1) and `static_ops >= map.len()`.
        let first_blk = sync_plan[0].block;
        let same_block = sync_plan.iter().all(|s| s.block == first_blk)
            && map.iter().all(|&(idx, _, _)| su.accesses[idx].block == first_blk);
        if same_block {
            if static_ops >= map.len() {
                demote_syncs_to_escapes(su);
                demoted.push(si);
            }
            continue;
        }
        if static_ops < map.len() && sync_plan.iter().all(|s| s.block == entry) {
            continue;
        }
        if static_ops >= map.len() && map.iter().all(|&(idx, _, _)| su.accesses[idx].block == entry) {
            demote_syncs_to_escapes(su);
            demoted.push(si);
            continue;
        }
        let analyses = loops.get_or_insert_with(|| crate::util::analyses_loops(f));
        let li = analyses.li();
        let mut acc_weight = 0u64;
        for &(idx, _, _) in &map {
            acc_weight = acc_weight.saturating_add(sync_block_weight(f, li, su.accesses[idx].block));
        }
        let mut sync_weight = 0u64;
        for &sync in &sync_plan {
            let ops = if sync.readonly { nfields } else { 2 * nfields } as u64;
            sync_weight = sync_weight.saturating_add(ops.saturating_mul(sync_block_weight(f, li, sync.block)));
        }
        // The weights charge a call in a loop for every turn. A wider
        // aggregate that only grows now and then may still pay.
        if sync_weight >= acc_weight
            && !(rw_syncs > 0 && nfields > 2 && profitable_growth_sync(f, analyses, su, &fields, &map))
        {
            demote_syncs_to_escapes(su);
            demoted.push(si);
        }
    }
    if demoted.is_empty() {
        return;
    }
    // Update `regions` only for the demoted slots without recomputing BFS for
    // already-restricted slots in large functions.
    let mut escape_counts: Option<Vec<u8>> = None;
    for si in demoted {
        let su = &mut an.slots[si];
        if su.escapes.contains(&entry)
            || (su.escapes.len() == 1 && su.accesses.iter().all(|a| a.block == su.escapes[0]))
        {
            su.accesses.clear();
            su.lifetimes.clear();
            regions[si] = None;
            continue;
        }
        let reach = reach.get_or_insert_with(|| Reach::new(f.blocks.len()));
        let counts = escape_counts.get_or_insert_with(|| vec![0u8; f.blocks.len()]);
        let r = escaped_region(f, cfg, su, counts, reach);
        if let Some(m) = &r {
            su.accesses.retain(|a| !m.contains(a.block.index()));
            su.lifetimes.retain(|&mut (_, b, _)| !m.contains(b.index()));
        }
        regions[si] = r;
    }
}

/// Restricts each slot to the accesses outside its escaped region.
fn restrict(f: &Function, cfg: &Cfg, entry: Block, an: &mut Analysis, reach: &mut Option<Reach>) -> Vec<Option<BitSet>> {
    prefilter_hopeless_syncs(f, an);
    if !an.slots.iter().any(|su| !su.bad && !su.escapes.is_empty() && (!su.accesses.is_empty() || !su.memops.is_empty())) {
        return vec![None; an.slots.len()];
    }
    let mut regions = vec![None; an.slots.len()];
    // Fast path: slots that escape in the entry block (everything is escaped)
    // or only have accesses in their single escape block need no BFS at all.
    let mut need_bfs = false;
    for su in an.slots.iter_mut() {
        if su.bad || su.escapes.is_empty() || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        if su.escapes.contains(&entry)
            || (su.escapes.len() == 1
                && su.accesses.iter().all(|a| a.block == su.escapes[0])
                && su.memops.iter().all(|&(_, b)| b == su.escapes[0]))
        {
            su.accesses.clear();
            su.memops.clear();
            su.lifetimes.clear();
        } else {
            need_bfs = true;
        }
    }
    if !need_bfs {
        return regions;
    }
    let reach = reach.get_or_insert_with(|| Reach::new(f.blocks.len()));
    let mut escape_counts = vec![0u8; f.blocks.len()];
    for su in &an.slots {
        if su.bad || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        for &b in &su.escapes {
            let count = &mut escape_counts[b.index()];
            *count = count.saturating_add(1);
        }
    }
    for (su, reg) in an.slots.iter_mut().zip(regions.iter_mut()) {
        if su.bad || su.escapes.is_empty() || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        let r = escaped_region(f, cfg, su, &escape_counts, reach);
        if let Some(m) = &r {
            su.accesses.retain(|a| !m.contains(a.block.index()));
            su.memops.retain(|&(_, b)| !m.contains(b.index()));
            su.lifetimes.retain(|&mut (_, b, _)| !m.contains(b.index()));
        }
        *reg = r;
    }
    regions
}

pub fn sroa(f: &mut Function) -> bool {
    sroa_inner(f, None)
}

fn sroa_with_cx(f: &mut Function, cx: &PassCtx) -> bool {
    sroa_inner(f, Some(cx))
}

fn sroa_inner(f: &mut Function, cx: Option<&PassCtx>) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    // Store-back edges must not turn a shared landingpad's unwind
    // predecessors into ordinary jumps: a later pad split would lose
    // their exception pointer. Capture it on private pads first.
    let split = forge_ir::unwind::needs_unwind_split(f) && forge_ir::unwind::split_unwind_edges(f);
    if split {
        crate::util::pipe_fast_mark_cfg_dirty();
    }
    // Start with RPO+CFG only; build the dominator tree lazily only when a
    // slot actually turns out to be promotable.
    let mut ana = crate::util::analyses_rpo(f);
    let pruned = ana.rpo().len() != f.layout.len();
    if pruned {
        let mut live = BitSet::new(f.blocks.len());
        for &b in ana.rpo() {
            live.insert(b.index());
        }
        f.layout.retain(|b| live.contains(b.index()));
        crate::util::pipe_fast_mark_cfg_dirty();
        ana = crate::util::analyses_rpo(f);
    }
    let removed = pruned || split;
    let cfg = &ana.cfg;
    let rpo = ana.rpo();
    let entry = rpo.first().copied().unwrap_or(Block::INVALID);
    let mut kept_derived = DERIVED_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut an = analyze(f, rpo, kept_derived, cx);
    // Local slots seen only through ordinary loads, stores and fixed-size
    // byte copies need at most the alignment of the widest native load.
    // Keep the declared alignment wherever the address itself is observable.
    // A private slot's address reaches at most null tests, and only at
    // offsets `0..=size` (`truth_addr` in `analyze_inner`), which no
    // placement turns into null (Lean `sroa_frame_sim`).
    let mut relaxed = false;
    for (slot, uses) in f.slots.iter_mut().zip(&an.slots) {
        let max_align = match uses.accesses.iter().map(|x| x.ty.bytes()).max() {
            Some(64) => 64,
            Some(32) => 32,
            _ => 16,
        };
        if slot.align > max_align && !uses.bad && uses.private() {
            slot.align = max_align;
            relaxed = true;
        }
    }
    let mut reach: Option<Reach> = None;
    let mut regions = restrict(f, cfg, entry, &mut an, &mut reach);
    if an.slots.iter().all(|s| s.bad || (s.accesses.is_empty() && s.memops.is_empty())) {
        kept_derived = an.derived;
        if kept_derived.capacity() <= (1 << 16) {
            let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
        }
        return removed || relaxed;
    }
    let mut ir_changed = removed;
    let x86_64 = cx.is_some_and(|c| c.decls.x86_64);
    if an.slots.iter().any(|s| !s.bad && !s.memops.is_empty()) && expand_memops(f, &an, x86_64) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived, cx);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    for _ in 0..8 {
        let mut any = false;
        // Widest first: a 256-bit half of a `V512` copy is not a `V256` value
        // of its own, and a 128-bit half of a `V256` copy is not a `V128` one.
        for vt in [Type::V512, Type::V256, Type::V128] {
            if coalesce_wide_copies(f, &an, vt) {
                crate::dce::dce(f);
                any = true;
                an = analyze(f, rpo, an.derived, cx);
                regions = restrict(f, cfg, entry, &mut an, &mut reach);
            }
        }
        if !any {
            break;
        }
        ir_changed = true;
    }
    if split_wide_copies(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived, cx);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_wide_const_stores(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived, cx);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_overlapping_words(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived, cx);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_i128_halves(f, &an) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived, cx);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    filter_unprofitable_syncs(f, cfg, entry, &mut an, &mut regions, &mut reach);
    if !an.slots.iter().all(|s| s.bad || s.accesses.is_empty()) {
        let dom_ana = crate::util::analyses_dom(f);
        ir_changed |= promote(f, &an, &dom_ana.cfg, dom_ana.dt(), &regions);
    }
    kept_derived = an.derived;
    if kept_derived.capacity() <= (1 << 16) {
        let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
    }
    if ir_changed {
        crate::dce::dce(f);
    }
    ir_changed || relaxed
}

// ------------------------------------------------------------ memop expansion

/// Expands small constant-length memory operations touching promotable slots
/// into loads and stores.
///
/// On wasm32 (32-bit addresses) `memory.copy` and `memory.fill` are one
/// instruction each, where the expansion is a load and a store per word: a
/// copy longer than [`WASM_MEMOP_INLINE`] bytes is expanded only for a slot
/// whose fields are read or written one by one, which promotion then turns
/// into values. A slot only ever copied in and out keeps its bulk copies.
fn expand_memops(f: &mut Function, an: &Analysis, x86_64: bool) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for su in &an.slots {
        if !su.bad {
            for &(i, _) in &su.memops {
                todo.insert(i.index());
            }
        }
    }
    if f.ptr_32 {
        let fields = |i: Inst, v: Value| {
            an.derived(f, v).is_some_and(|(s, _)| {
                let su = &an.slots[s.index()];
                !su.bad && !su.accesses.is_empty() && su.memops.iter().any(|&(m, _)| m == i)
            })
        };
        for su in &an.slots {
            for &(i, _) in &su.memops {
                let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(i) else { continue };
                let long = iconst_of(f, len).is_none_or(|(_, k)| k > WASM_MEMOP_INLINE);
                if long && !fields(i, dst) && (kind == MemOpKind::Set || !fields(i, src)) {
                    todo.remove(i.index());
                }
            }
        }
    }
    if todo.is_empty() {
        return false;
    }
    // Track promotable slots that cannot safely use V128 chunking:
    // - slots in a slot-to-slot MemOp chain reaching a scalar access or
    //   misaligned MemOp offset (so chained MemOps never produce conflicting
    //   16-byte vs narrower cuts on a shared slot);
    // - slots touched by a dynamic `memset` (which cannot use V128 constants)
    //   or a non-readonly `nocapture` sync (avoiding wide-reload STLF stalls);
    // - slots copied from an escaped slot with narrow (< 8B) stores (<= 64B),
    //   preserving narrow cuts and avoiding STLF stalls.
    let mut v128_blocked = BitSet::new(f.slots.len());
    if !f.ptr_32 {
        let mut s2s_edges: Vec<(usize, usize)> = Vec::new();
        let mut has_scalar = BitSet::new(f.slots.len());
        for (si, su) in an.slots.iter().enumerate() {
            if !su.bad && su.accesses.iter().any(|a| !a.ty.is_vector()) {
                has_scalar.insert(si);
            }
            if !su.bad && su.syncs.iter().any(|s| !s.readonly) {
                v128_blocked.insert(si);
            }
        }
        let mut s2s_slot = BitSet::new(f.slots.len());
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if !todo.contains(i.index()) {
                    continue;
                }
                let InstData::MemOp { kind, args: [dst, src, len_v] } = *f.inst(i) else { continue };
                let d_slot = an.derived(f, dst).filter(|&(s, _)| !an.slots[s.index()].bad && an.slots[s.index()].memops.iter().any(|&(m, _)| m == i));
                if kind == MemOpKind::Set {
                    if iconst_of(f, f.resolve(src)).is_none()
                        && let Some((ds, _)) = d_slot
                    {
                        v128_blocked.insert(ds.index());
                    }
                    continue;
                }
                let s_slot = an.derived(f, src).filter(|&(s, _)| !an.slots[s.index()].bad && an.slots[s.index()].memops.iter().any(|&(m, _)| m == i));
                if let (Some((ds, doff)), Some((ss, soff))) = (d_slot, s_slot) {
                    s2s_slot.insert(ds.index());
                    s2s_slot.insert(ss.index());
                    s2s_edges.push((ds.index(), ss.index()));
                    if doff != soff {
                        v128_blocked.insert(ds.index());
                        v128_blocked.insert(ss.index());
                    }
                } else if let Some((ds, _)) = d_slot
                    && let Some((_, len_u)) = iconst_of(f, len_v)
                    && len_u <= 64
                    && let Some((es, eo)) = an.derived(f, src)
                    && (an.slots[es.index()].bad || !an.slots[es.index()].memops.iter().any(|&(m, _)| m == i))
                    && an.slots[es.index()].accesses.iter().any(|acc| {
                        let w = i64::from(acc.ty.bytes());
                        if !acc.store || w <= 0 || w >= 8 {
                            return false;
                        }
                        let rel = acc.off.wrapping_sub(eo);
                        rel >= 0 && rel.checked_add(w).is_some_and(|e| e <= len_u as i64)
                    })
                {
                    v128_blocked.insert(ds.index());
                }
            }
        }
        for si in 0..f.slots.len() {
            if has_scalar.contains(si) && s2s_slot.contains(si) {
                v128_blocked.insert(si);
            }
        }
        let mut prop = true;
        while prop {
            prop = false;
            for &(a, b) in &s2s_edges {
                if v128_blocked.contains(a) && !v128_blocked.contains(b) {
                    v128_blocked.insert(b);
                    prop = true;
                } else if v128_blocked.contains(b) && !v128_blocked.contains(a) {
                    v128_blocked.insert(a);
                    prop = true;
                }
            }
        }
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            if todo.contains(i.index())
                && let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(i) {
                    let len = iconst_of(f, len).unwrap().1 as u64;
                    let set_const = if kind == MemOpKind::Set {
                        iconst_of(f, f.resolve(src)).map(|(_, k)| k as u8)
                    } else {
                        None
                    };
                    // Breakpoints from the field layouts of the slots involved.
                    let mut cuts: Vec<i64> = vec![0, len as i64];
                    // Starts of the vector ranges a slot accesses as one vector.
                    let mut vecs: SmallVec<[(i64, Type); 2]> = SmallVec::new();
                    let mut allow_v256 = false;
                    let min_v128 = if x86_64 { 16 } else { 32 };
                    let mut allow_v128 = !f.ptr_32 && len >= min_v128 && (kind != MemOpKind::Set || set_const.is_some());
                    let mut add_cuts = |v: Value| {
                        if let Some((s, o)) = an.derived(f, v) {
                            // A slot that stays in memory here (not
                            // promotable, or this copy is in its escaped
                            // region) has no fields to cut along: the copy
                            // of a buffer filled byte by byte would move
                            // as that many byte loads.
                            let su = &an.slots[s.index()];
                            if su.bad || !su.memops.iter().any(|&(m, _)| m == i) {
                                return;
                            }
                            if v128_blocked.contains(s.index()) {
                                allow_v128 = false;
                            }
                            if an.v256_slots.contains(s.index()) && (kind != MemOpKind::Set || set_const.is_some()) {
                                allow_v256 = true;
                            }
                            // Align cuts with any other MemOp touching this slot.
                            for &(mi, _) in &su.memops {
                                if mi == i {
                                    continue;
                                }
                                if let InstData::MemOp { kind: mk, args: [md, ms, mlen] } = *f.inst(mi)
                                    && let Some((_, mlen_v)) = iconst_of(f, mlen)
                                {
                                    for mv in if mk == MemOpKind::Set { [Some(md), None] } else { [Some(md), Some(ms)] }.into_iter().flatten() {
                                        if let Some((mslot, moff)) = an.derived(f, mv)
                                            && mslot == s
                                        {
                                            let rel = moff.wrapping_sub(o);
                                            for p in [rel, rel.wrapping_add(mlen_v as i64)] {
                                                if p > 0 && p < len as i64 {
                                                    cuts.push(p);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for acc in &su.accesses {
                                // Both offsets are exact modulo the address
                                // width (see `analyze`): their difference, the
                                // access's position in the copy, is too.
                                let rel = acc.off.wrapping_sub(o);
                                if acc.ty.is_vector() && (kind != MemOpKind::Set || set_const.is_some()) {
                                    vecs.push((rel, acc.ty));
                                }
                                for p in [rel, rel.wrapping_add(acc.ty.bytes() as i64)] {
                                    if p > 0 && p < len as i64 {
                                        cuts.push(p);
                                    }
                                }
                            }
                        }
                    };
                    add_cuts(dst);
                    if kind != MemOpKind::Set {
                        add_cuts(src);
                        // If `src` is an escaped stack slot written with only a
                        // few narrow (< 8 byte) store fields inside the copied
                        // range (e.g. a struct's `bool`/`u8` tag next to
                        // uninitialized padding written on a fast path before a
                        // merge and copy, as opposed to a byte-array buffer),
                        // align the copy cuts to those stores so we neither
                        // trigger a store-to-load forwarding stall (narrow store
                        // followed by 8-byte load) nor block dead-padding DCE.
                        if len <= 64
                            && let Some((s, o)) = an.derived(f, src)
                            && (an.slots[s.index()].bad || !an.slots[s.index()].memops.iter().any(|&(m, _)| m == i))
                        {
                            let su = &an.slots[s.index()];
                            let mut narrow: SmallVec<[(i64, i64); 4]> = SmallVec::new();
                            let mut too_many = false;
                            for acc in &su.accesses {
                                if !acc.store {
                                    continue;
                                }
                                let w = i64::from(acc.ty.bytes());
                                if w <= 0 || w >= 8 {
                                    continue;
                                }
                                let rel = acc.off.wrapping_sub(o);
                                if rel < 0 || rel.checked_add(w).is_none_or(|e| e > len as i64) {
                                    continue;
                                }
                                let span = (rel, rel + w);
                                if !narrow.contains(&span) {
                                    if narrow.len() >= 4 {
                                        too_many = true;
                                        break;
                                    }
                                    narrow.push(span);
                                }
                            }
                            if !too_many {
                                let dst_slot = an.derived(f, dst).and_then(|(ds, doff)| {
                                    let dsu = &an.slots[ds.index()];
                                    (!dsu.bad && dsu.memops.iter().any(|&(m, _)| m == i)).then_some((dsu, doff))
                                });
                                for (lo, hi) in narrow {
                                    // Never cut inside or partially across an
                                    // existing access on `dst` (e.g. an `i32`
                                    // load at `+1..+5` or an `i64` load at
                                    // `+0..+8` of a packed `Option<[u8; 4]>`):
                                    // cutting across it forces SROA to reassemble
                                    // the scalar with shifts/ORs.
                                    let splits_dst = dst_slot.is_some_and(|(dsu, doff)| {
                                        dsu.accesses.iter().any(|acc| {
                                            let dlo = acc.off.wrapping_sub(doff);
                                            let dhi = dlo.wrapping_add(i64::from(acc.ty.bytes()));
                                            dlo < hi && lo < dhi && (dlo != lo || dhi != hi)
                                        })
                                    });
                                    if splits_dst {
                                        continue;
                                    }
                                    for p in [lo, hi] {
                                        if p > 0 && p < len as i64 {
                                            cuts.push(p);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    cuts.sort_unstable();
                    cuts.dedup();
                    let mut chunks: Vec<(i64, Type)> = Vec::new();
                    for w in cuts.windows(2) {
                        let (mut p, end) = (w[0], w[1]);
                        // A vector moves as one value: the slot then has a
                        // single vector field, where narrower stores followed
                        // by a vector load would keep it in memory (and defeat
                        // store-to-load forwarding).
                        if let Some(&(_, vty)) = vecs.iter().find(|&&(off, ty)| off == p && end - p == i64::from(ty.bytes())) {
                            chunks.push((p, vty));
                            continue;
                        }
                        while p < end {
                            let rem = end - p;
                            if allow_v256 && rem >= 32 {
                                chunks.push((p, Type::V256));
                                p += 32;
                                continue;
                            }
                            if allow_v128 && rem >= 16 {
                                chunks.push((p, Type::V128));
                                p += 16;
                                continue;
                            }
                            let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= rem).unwrap();
                            chunks.push((p, Type::int(sz as u32 * 8).unwrap()));
                            p += sz;
                        }
                    }
                    let fl = MemFlags::trusted();
                    // A chunk starts at a cut, which follows a field
                    // boundary, and an operand's base is any pointer: it is
                    // `aligned` only where the base is a stack slot access
                    // that leaves the sum a multiple of the chunk's width.
                    let aligned = |der: Option<(StackSlot, i64)>, off: i64, ty: Type| {
                        der.is_some_and(|(s, o)| {
                            f.slots[s.index()].align >= ty.bytes()
                                && o.checked_add(off).is_some_and(|x| x % i64::from(ty.bytes()) == 0)
                        })
                    };
                    let dst_der = an.derived(f, dst);
                    let dst_aligned: Vec<bool> = chunks.iter().map(|&(off, ty)| aligned(dst_der, off, ty)).collect();
                    let src_aligned: Vec<bool> = if kind == MemOpKind::Set {
                        Vec::new()
                    } else {
                        let src_der = an.derived(f, src);
                        chunks.iter().map(|&(off, ty)| aligned(src_der, off, ty)).collect()
                    };
                    let flag = |aligned: bool| if aligned { fl } else { MemFlags::NOTRAP };
                    match kind {
                        MemOpKind::Set => {
                            let byte = f.resolve(src);
                            let cb = set_const;
                            for (k, &(off, ty)) in chunks.iter().enumerate() {
                                let splat = |n: u32| (0..n).fold(0u128, |acc, _| (acc << 8) | 1);
                                let v = match (ty, cb) {
                                    (Type::V128, Some(k)) => {
                                        let (ci, cv) = make_vconst(f, splat(16) * k as u128);
                                        out.push(ci);
                                        cv
                                    }
                                    (Type::V256, Some(k)) => {
                                        let (ci, cv) = make_vconst(f, splat(16) * k as u128);
                                        out.push(ci);
                                        let (vi, vv) = make1(f, InstData::VConcat { args: [cv, cv] }, Type::V256);
                                        out.push(vi);
                                        vv
                                    }
                                    (Type::V512, Some(k)) => {
                                        let (ci, cv) = make_vconst(f, splat(16) * k as u128);
                                        out.push(ci);
                                        let (hi, hv) = make1(f, InstData::VConcat { args: [cv, cv] }, Type::V256);
                                        out.push(hi);
                                        let (vi, vv) = make1(f, InstData::VConcat { args: [hv, hv] }, Type::V512);
                                        out.push(vi);
                                        vv
                                    }
                                    (_, Some(k)) => {
                                        let (ci, cv) = make_const(f, ty, splat(ty.bytes()) * k as u128).unwrap();
                                        out.push(ci);
                                        cv
                                    }
                                    (_, None) => {
                                        if ty == Type::I8 {
                                            byte
                                        } else {
                                            let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty, arg: byte }, ty);
                                            out.push(ei);
                                            let (ci, cv) = make_const(f, ty, splat(ty.bytes())).unwrap();
                                            out.push(ci);
                                            let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [ev, cv] }, ty);
                                            out.push(mi);
                                            mv
                                        }
                                    }
                                };
                                let si = f.make_inst(InstData::Store { flags: flag(dst_aligned[k]), value: v, addr: dst, offset: off as i32 }, &[]);
                                out.push(si);
                            }
                        }
                        MemOpKind::Copy | MemOpKind::Move => {
                            let mut vals = Vec::with_capacity(chunks.len());
                            for (k, &(off, ty)) in chunks.iter().enumerate() {
                                let (li, lv) = make1(f, InstData::Load { ty, flags: flag(src_aligned[k]), addr: src, offset: off as i32 }, ty);
                                out.push(li);
                                vals.push(lv);
                            }
                            for (k, &(off, _)) in chunks.iter().enumerate() {
                                let si = f.make_inst(InstData::Store { flags: flag(dst_aligned[k]), value: vals[k], addr: dst, offset: off as i32 }, &[]);
                                out.push(si);
                            }
                        }
                    }
                    changed = true;
                    continue;
                }
            out.push(i);
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

/// Coalesces contiguous copies of a whole `vt` vector (`V256`: 4x 64-bit,
/// 2x 128-bit, or 8x 32-bit load/store pairs; `V512`: the same chunks, twice
/// as many, or 2x 256-bit) where at least one side touches a stack slot range
/// that already has a `vt` access in this function.
///
/// Helpers without `#[target_feature(enable = "avx")]` (such as
/// `__m256i::as_i8x32`, `ptr::write_unaligned::<__m256d>`, or generic SIMD
/// wrappers) must lower 32-byte copies as scalar chunks when compiled on their
/// own. Once inlined into an AVX/AVX2/FMA caller, those scalar copies create
/// mixed `V256` + scalar accesses on the intermediate `sret`/`byref` slots and
/// block SROA. Re-widening them here only when a `V256` access already exists
/// in the function preserves soundness for non-AVX functions and lets SROA
/// promote every intermediate `__m256*` slot into SSA `ymm` registers.
///
/// `V512` is the same story one size up: `_mm512_loadu_si512` is
/// `ptr::read_unaligned::<__m512i>`, which, compiled without AVX512F, copies
/// its 64 bytes as 8x `i64`. A `V512` access exists only in a function that
/// may use `zmm` registers (an AVX512F body, or the `__m512` ABI of one), so
/// the rewrite never brings 512-bit operations into any other function.
fn coalesce_wide_copies(f: &mut Function, an: &Analysis, vt: Type) -> bool {
    debug_assert!(matches!(vt, Type::V128 | Type::V256 | Type::V512));
    // The vector's width in bytes, and the mask of all its bytes.
    let w = i64::from(vt.bytes());
    let full: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    // A chunk is a scalar or narrower vector part of one copy.
    let narrow = |bytes: u32| bytes < w as u32 && matches!(bytes, 4 | 8 | 16 | 32);
    let mut v256_ranges: SmallVec<[(StackSlot, i64); 8]> = SmallVec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad {
            continue;
        }
        let slot = StackSlot::new(si);
        for acc in &su.accesses {
            if acc.ty == vt && !v256_ranges.contains(&(slot, acc.off)) {
                v256_ranges.push((slot, acc.off));
            }
        }
    }
    if v256_ranges.is_empty() {
        return false;
    }

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum AddrBase {
        Slot(StackSlot),
        Val(Value),
    }

    let ptr_32 = f.ptr_32;
    let norm_off = |off: i64| if ptr_32 { i64::from(off as i32) } else { off };
    let norm_addr = |f: &Function, addr: Value, offset: i32| -> (AddrBase, i64) {
        if let Some((slot, off)) = an.derived(f, addr) {
            return (AddrBase::Slot(slot), norm_off(off.wrapping_add(i64::from(offset))));
        }
        let mut cur = f.resolve(addr);
        let mut off = i64::from(offset);
        for _ in 0..8 {
            match f.value_inst_data(cur) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => cur = f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    if let Some((_, k)) = iconst_of(f, y) {
                        off = off.wrapping_add(k as u64 as i64);
                        cur = f.resolve(x);
                    } else if let Some((_, k)) = iconst_of(f, x) {
                        off = off.wrapping_add(k as u64 as i64);
                        cur = f.resolve(y);
                    } else {
                        break;
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                    if let Some((_, k)) = iconst_of(f, y) {
                        off = off.wrapping_sub(k as u64 as i64);
                        cur = f.resolve(x);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        (AddrBase::Val(cur), norm_off(off))
    };

    let ranges_disjoint = |a_off: i64, a_len: i64, b_off: i64, b_len: i64| -> bool {
        if a_len <= 0 || b_len <= 0 {
            return true;
        }
        let distance = |from: i64, to: i64| {
            let d = to.wrapping_sub(from);
            if ptr_32 { u64::from(d as u32) } else { d as u64 }
        };
        distance(a_off, b_off) >= a_len as u64 && distance(b_off, a_off) >= b_len as u64
    };
    let disjoint_ranges = |a_base: AddrBase, a_off: i64, a_len: i64, b_base: AddrBase, b_off: i64, b_len: i64| -> bool {
        match (a_base, b_base) {
            (AddrBase::Slot(s1), AddrBase::Slot(s2)) => s1 != s2 || ranges_disjoint(a_off, a_len, b_off, b_len),
            (AddrBase::Slot(s), AddrBase::Val(_)) | (AddrBase::Val(_), AddrBase::Slot(s)) => {
                an.slots[s.index()].private()
            }
            (AddrBase::Val(v1), AddrBase::Val(v2)) => v1 == v2 && ranges_disjoint(a_off, a_len, b_off, b_len),
        }
    };

    let find_v256_base = |base: AddrBase, off: i64, stride: i64| -> Option<i64> {
        let AddrBase::Slot(s) = base else { return None };
        v256_ranges
            .iter()
            .find(|&&(vs, voff)| vs == s && off >= voff && off + stride <= voff + w)
            .map(|&(_, voff)| voff)
    };
    // For `V128`, only widen a copy touching a promotable stack slot if every
    // existing access overlapping `[off, off + 16)` on that slot stays
    // promotable as a `V128` field (whole 16-byte access or aligned 4/8-byte
    // lane). Otherwise (e.g. byte-filled `[u8; 16]`), keeping two `i64` copies
    // lets SROA promote the slot as two `i64` fields instead of leaving it on
    // the stack.
    let v128_slot_promotable = |base: AddrBase, off: i64| -> bool {
        if vt != Type::V128 {
            return true;
        }
        let AddrBase::Slot(s) = base else { return true };
        let su = &an.slots[s.index()];
        if su.bad {
            return true;
        }
        su.accesses.iter().all(|acc| {
            let a_end = acc.off + i64::from(acc.ty.bytes());
            if a_end <= off || acc.off >= off + 16 {
                return true;
            }
            (acc.off == off && acc.ty.bytes() == 16)
                || (acc.off >= off && a_end <= off + 16 && lane_shape(acc.ty, acc.off - off).is_some())
        })
    };

    struct Chunk {
        load_pos: usize,
        store_pos: usize,
        ty: Type,
        src_base: AddrBase,
        src_off: i64,
        dst_base: AddrBase,
        dst_off: i64,
        load_flags: MemFlags,
        store_flags: MemFlags,
        src_addr: Value,
        src_inst_off: i32,
        dst_addr: Value,
        dst_inst_off: i32,
        can_copy_src: bool,
        v256_origin: Option<(Value, i64)>,
    }

    enum PlanSrc {
        Direct(Value),
        Copy { src_addr: Value, src_off: i32, load_flags: MemFlags },
    }

    struct Plan {
        store_first: usize,
        store_last: usize,
        store_positions: SmallVec<[usize; 8]>,
        src: PlanSrc,
        dst_addr: Value,
        dst_off: i32,
        store_flags: MemFlags,
    }

    const MAX_WINDOW: usize = 64;
    let entry = f.entry_block().unwrap_or(Block::INVALID);
    // Track whether a non-escaping stack slot is written only in `entry`
    // (immutable everywhere else in `f`), for O(1) freshness checks on
    // CSE-deduplicated / hoisted copies from a loop-invariant vector slot.
    let slot_only_written_in_entry = |s: StackSlot| -> bool {
        let su = &an.slots[s.index()];
        !su.bad
            && su.private()
            && su.memops.is_empty()
            && su.accesses.iter().all(|a| !a.store || a.block == entry)
    };
    let mut load_pos_of: Vec<(Block, usize)> = vec![(Block::INVALID, 0); f.insts.len()];
    // For each narrow load (`4`/`8`/`16` bytes), if its address lies inside a
    // live non-volatile `store.v256` / `load.v256` at the load's position in
    // its block, record `(v256_value, byte_offset_within_v256)`. Because the
    // `V256` value dominates the load which dominates any store consuming the
    // loaded value, lanes split across different slots holding the same `V256`
    // (e.g. after CSE/slotfwd in `blake3::avx2::hash8`) still coalesce directly
    // into `store.v256 v256_value, dst`.
    let mut load_v256_origin: Vec<Option<(Value, i64)>> = vec![None; f.insts.len()];
    let mut live_v256: SmallVec<[(AddrBase, i64, Value); 16]> = SmallVec::new();
    for &b in &f.layout {
        live_v256.clear();
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match *d {
                InstData::Load { ty, flags, addr, offset } => {
                    if !flags.contains(MemFlags::VOLATILE) {
                        if narrow(ty.bytes()) {
                            load_pos_of[i.index()] = (b, pos);
                            let (lb, lo) = norm_addr(f, addr, offset);
                            let len = i64::from(ty.bytes());
                            if let Some(&(_, v_off, v_val)) = live_v256
                                .iter()
                                .rev()
                                .find(|&&(eb, eo, _)| eb == lb && lo >= eo && lo.checked_add(len).is_some_and(|end| end <= eo + w))
                            {
                                load_v256_origin[i.index()] = Some((v_val, lo - v_off));
                            }
                        } else if ty == vt {
                            let (lb, lo) = norm_addr(f, addr, offset);
                            let v_val = f.resolve(f.first_result(i));
                            if f.value_type(v_val) == vt && lo.checked_add(w).is_some() {
                                live_v256.retain(|&mut (eb, eo, _)| !(eb == lb && eo == lo));
                                if live_v256.len() >= 64 {
                                    live_v256.remove(0);
                                }
                                live_v256.push((lb, lo, v_val));
                            }
                        }
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let (sb, so) = norm_addr(f, addr, offset);
                    let slen = i64::from(f.value_type(value).bytes());
                    live_v256.retain(|&mut (eb, eo, _)| disjoint_ranges(sb, so, slen, eb, eo, w));
                    let v_val = f.resolve(value);
                    if !flags.contains(MemFlags::VOLATILE) && f.value_type(v_val) == vt && so.checked_add(w).is_some() {
                        if live_v256.len() >= 64 {
                            live_v256.remove(0);
                        }
                        live_v256.push((sb, so, v_val));
                    }
                }
                InstData::MemOp { args: [mdst, _, mlen], .. } => {
                    let (mb, mo) = norm_addr(f, mdst, 0);
                    if let Some((_, k)) = iconst_of(f, mlen)
                        && let Ok(mlen_i64) = i64::try_from(k)
                    {
                        live_v256.retain(|&mut (eb, eo, _)| disjoint_ranges(mb, mo, mlen_i64, eb, eo, w));
                    } else {
                        live_v256.retain(|&mut (eb, _, _)| match (mb, eb) {
                            (AddrBase::Slot(s1), AddrBase::Slot(s2)) => s1 != s2,
                            (AddrBase::Slot(s), AddrBase::Val(_)) | (AddrBase::Val(_), AddrBase::Slot(s)) => {
                                an.slots[s.index()].private()
                            }
                            _ => false,
                        });
                    }
                }
                _ if d.writes_memory() || d.is_sync_barrier() => {
                    live_v256.retain(|&mut (eb, _, _)| matches!(eb, AddrBase::Slot(s) if an.slots[s.index()].private()));
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    let mut chunks: Vec<Chunk> = Vec::new();

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b);
        if insts.len() < 2 {
            continue;
        }
        chunks.clear();
        for (pos, &i) in insts.iter().enumerate() {
            let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(i) else {
                continue;
            };
            if sf.contains(MemFlags::VOLATILE) {
                continue;
            }
            let val = f.resolve(value);
            let Some(li) = f.value_inst(val) else { continue };
            let (lb, lp) = load_pos_of[li.index()];
            if !lb.is_valid() {
                continue;
            }
            let InstData::Load { ty, flags: lf, addr: la, offset: lo } = *f.inst(li) else {
                continue;
            };
            if f.value_type(val) != ty || !narrow(ty.bytes()) {
                continue;
            }
            let (src_base, src_off) = norm_addr(f, la, lo);
            // Allow source loads either earlier in `b`, from a non-escaping
            // slot written only in `entry` (immutable everywhere else, and not
            // overwritten after `li`'s live index in `entry`), or from any
            // dominating `readonly` load (e.g. `&self.v1` in `memchr`).
            let same_block = lb == b && lp < pos;
            let entry_immutable = lb != b
                && matches!(src_base, AddrBase::Slot(s) if slot_only_written_in_entry(s))
                && (lb != entry
                    || f.block_insts(entry).iter().position(|&x| x == li).is_some_and(|cur_lp| {
                        // `entry` may already have been rewritten above, so look up `li`'s live index.
                        !f.block_insts(entry)[cur_lp + 1..].iter().any(|&ei| match *f.inst(ei) {
                            InstData::Store { addr, offset, value, .. } => {
                                let (eb, eo) = norm_addr(f, addr, offset);
                                !disjoint_ranges(eb, eo, i64::from(f.value_type(value).bytes()), src_base, src_off, i64::from(ty.bytes()))
                            }
                            InstData::Call { .. } | InstData::CallIndirect { .. } => false,
                            _ => f.inst(ei).writes_memory(),
                        })
                    }));
            let readonly_dom = lb != b && lf.contains(MemFlags::READONLY);
            let can_copy_src = same_block || entry_immutable || readonly_dom;
            let v256_origin = load_v256_origin[li.index()];
            if !can_copy_src && v256_origin.is_none() {
                continue;
            }
            let (dst_base, dst_off) = norm_addr(f, sa, so);
            chunks.push(Chunk {
                load_pos: if same_block { lp } else { usize::MAX },
                store_pos: pos,
                ty,
                src_base,
                src_off,
                dst_base,
                dst_off,
                load_flags: lf,
                store_flags: sf,
                src_addr: la,
                src_inst_off: lo,
                dst_addr: sa,
                dst_inst_off: so,
                can_copy_src,
                v256_origin,
            });
        }
        if chunks.len() < 2 {
            continue;
        }
        let mut used_chunk = vec![false; chunks.len()];
        let mut plans: Vec<Plan> = Vec::new();
        for ci in 0..chunks.len() {
            if used_chunk[ci] {
                continue;
            }
            let c0 = &chunks[ci];
            // Direct `V256` provenance path: if contiguous chunks covering all
            // 32 bytes of `dst` all come from matching byte offsets of the same
            // SSA `V256` value (even across different source slots), emit a
            // single `store.v256 v_val, dst` directly.
            if let Some((v_val, lane_off0)) = c0.v256_origin
                && let Some(min_dst) = Some(c0.dst_off.wrapping_sub(lane_off0)).filter(|d| d.checked_add(w).is_some())
                && v128_slot_promotable(c0.dst_base, min_dst)
            {
                let byte_mask = |off: i64, len: u32| -> u64 { ((1u64 << len) - 1) << (off as u32) };
                let mut covered = byte_mask(lane_off0, c0.ty.bytes());
                let mut selected: SmallVec<[usize; 8]> = SmallVec::from_slice(&[ci]);
                let mut lane0_chunk = (lane_off0 == 0).then_some(ci);
                for cj in (ci + 1)..chunks.len() {
                    if covered == full {
                        break;
                    }
                    if used_chunk[cj] {
                        continue;
                    }
                    let c = &chunks[cj];
                    if c.store_pos.saturating_sub(c0.store_pos) > MAX_WINDOW {
                        break;
                    }
                    let Some((cv, clane)) = c.v256_origin else { continue };
                    if cv != v_val || c.dst_base != c0.dst_base || c.dst_off != min_dst.wrapping_add(clane) {
                        continue;
                    }
                    let m = byte_mask(clane, c.ty.bytes());
                    if covered & m != 0 {
                        continue;
                    }
                    covered |= m;
                    selected.push(cj);
                    if clane == 0 {
                        lane0_chunk = Some(cj);
                    }
                }
                if covered == full
                    && let Some(l0_idx) = lane0_chunk
                {
                    let mut store_first = usize::MAX;
                    let mut store_last = 0usize;
                    let mut store_positions: SmallVec<[usize; 8]> = SmallVec::new();
                    let mut store_flags = MemFlags::default();
                    for (k, &idx) in selected.iter().enumerate() {
                        let c = &chunks[idx];
                        store_first = store_first.min(c.store_pos);
                        store_last = store_last.max(c.store_pos);
                        store_positions.push(c.store_pos);
                        store_flags = if k == 0 { c.store_flags } else { store_flags.common(c.store_flags) };
                    }
                    if store_last - store_first <= MAX_WINDOW
                        && !plans.iter().any(|p| !(store_last < p.store_first || store_first > p.store_last))
                    {
                        let mut safe = true;
                        for (pos, &inst) in insts.iter().enumerate().take(store_last + 1).skip(store_first) {
                            if store_positions.contains(&pos) {
                                continue;
                            }
                            let d = f.inst(inst);
                            if d.is_pure() {
                                continue;
                            }
                            match *d {
                                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                                    let (lb, lo) = norm_addr(f, addr, offset);
                                    if disjoint_ranges(lb, lo, i64::from(ty.bytes()), c0.dst_base, min_dst, w) {
                                        continue;
                                    }
                                }
                                InstData::Store { flags, value, addr, offset }
                                    if !flags.contains(MemFlags::VOLATILE)
                                        && store_flags.contains(MemFlags::NOTRAP)
                                        && flags.contains(MemFlags::NOTRAP) =>
                                {
                                    let (sb, so) = norm_addr(f, addr, offset);
                                    if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), c0.dst_base, min_dst, w) {
                                        continue;
                                    }
                                }
                                _ => {}
                            }
                            safe = false;
                            break;
                        }
                        if safe {
                            for &idx in &selected {
                                used_chunk[idx] = true;
                            }
                            let base_chunk = &chunks[l0_idx];
                            plans.push(Plan {
                                store_first,
                                store_last,
                                store_positions,
                                src: PlanSrc::Direct(v_val),
                                dst_addr: base_chunk.dst_addr,
                                dst_off: base_chunk.dst_inst_off,
                                store_flags: store_flags.widened(),
                            });
                            continue;
                        }
                    }
                }
            }
            if !c0.can_copy_src {
                continue;
            }
            let stride = i64::from(c0.ty.bytes());
            let count = (w / stride) as usize;
            let delta = c0.dst_off.wrapping_sub(c0.src_off);
            let min_src = if let Some(s_base) = find_v256_base(c0.src_base, c0.src_off, stride) {
                s_base
            } else if let Some(d_base) = find_v256_base(c0.dst_base, c0.dst_off, stride) {
                d_base.wrapping_sub(delta)
            } else {
                continue;
            };
            let min_dst = min_src.wrapping_add(delta);
            if min_src.checked_add(w).is_none() || min_dst.checked_add(w).is_none() {
                continue;
            }
            if !v128_slot_promotable(c0.src_base, min_src) || !v128_slot_promotable(c0.dst_base, min_dst) {
                continue;
            }
            if (c0.src_off - min_src) % stride != 0 {
                continue;
            }
            let mut lanes: [Option<usize>; 16] = [None; 16];
            let l0 = ((c0.src_off - min_src) / stride) as usize;
            if l0 >= count {
                continue;
            }
            lanes[l0] = Some(ci);
            let mut found = 1usize;
            for cj in (ci + 1)..chunks.len() {
                if found == count {
                    break;
                }
                if used_chunk[cj] {
                    continue;
                }
                let c = &chunks[cj];
                if !c.can_copy_src {
                    continue;
                }
                if c.store_pos.saturating_sub(c0.store_pos) > MAX_WINDOW {
                    break;
                }
                if c.ty != c0.ty
                    || c.src_base != c0.src_base
                    || c.dst_base != c0.dst_base
                    || c.dst_off.wrapping_sub(c.src_off) != delta
                    || c.src_off < min_src
                    || c.src_off >= min_src + w
                    || (c.src_off - min_src) % stride != 0
                {
                    continue;
                }
                let lane = ((c.src_off - min_src) / stride) as usize;
                if lanes[lane].is_none() {
                    lanes[lane] = Some(cj);
                    found += 1;
                }
            }
            if found != count {
                continue;
            }
            let mut store_first = usize::MAX;
            let mut store_last = 0usize;
            let mut min_load = usize::MAX;
            let mut max_load = 0usize;
            let mut any_same_block_load = false;
            let mut store_positions: SmallVec<[usize; 8]> = SmallVec::new();
            let mut load_positions: SmallVec<[usize; 8]> = SmallVec::new();
            let mut load_flags = MemFlags::default();
            let mut store_flags = MemFlags::default();
            for (k, slot) in lanes[..count].iter().enumerate() {
                let c = &chunks[slot.unwrap()];
                store_first = store_first.min(c.store_pos);
                store_last = store_last.max(c.store_pos);
                store_positions.push(c.store_pos);
                if c.load_pos != usize::MAX {
                    any_same_block_load = true;
                    min_load = min_load.min(c.load_pos);
                    max_load = max_load.max(c.load_pos);
                    load_positions.push(c.load_pos);
                }
                if k == 0 {
                    load_flags = c.load_flags;
                    store_flags = c.store_flags;
                } else {
                    load_flags = load_flags.common(c.load_flags);
                    store_flags = store_flags.common(c.store_flags);
                }
            }
            if store_last - store_first > MAX_WINDOW {
                continue;
            }
            if any_same_block_load
                && max_load > store_first
                && !disjoint_ranges(c0.src_base, min_src, w, c0.dst_base, min_dst, w)
            {
                continue;
            }
            // 1. Verify no intervening instruction between `store_first` and
            // `store_last` can observe or modify `dst`.
            let mut safe = true;
            for (pos, &inst) in insts.iter().enumerate().take(store_last + 1).skip(store_first) {
                if store_positions.contains(&pos) || load_positions.contains(&pos) {
                    continue;
                }
                let d = f.inst(inst);
                if d.is_pure() {
                    continue;
                }
                match *d {
                    InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                        let (lb, lo) = norm_addr(f, addr, offset);
                        if disjoint_ranges(lb, lo, i64::from(ty.bytes()), c0.dst_base, min_dst, w) {
                            continue;
                        }
                    }
                    InstData::Store { flags, value, addr, offset }
                        if !flags.contains(MemFlags::VOLATILE)
                            && store_flags.contains(MemFlags::NOTRAP)
                            && flags.contains(MemFlags::NOTRAP) =>
                    {
                        let (sb, so) = norm_addr(f, addr, offset);
                        if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), c0.dst_base, min_dst, w) {
                            continue;
                        }
                    }
                    _ => {}
                }
                safe = false;
                break;
            }
            if !safe {
                continue;
            }
            // 2. Verify nothing between `min_load` and `store_last` writes to
            // `src` (or synchronizes with another thread when `src` is not a
            // private stack slot) so loading `src` at `store_last` reads the
            // exact same bytes.
            if any_same_block_load {
                let src_private = matches!(c0.src_base, AddrBase::Slot(s) if an.slots[s.index()].private());
                let src_entry_const = matches!(c0.src_base, AddrBase::Slot(s) if b != entry && slot_only_written_in_entry(s));
                let src_readonly = load_flags.contains(MemFlags::READONLY);
                if !src_entry_const {
                    for (pos, &inst) in insts.iter().enumerate().take(store_last + 1).skip(min_load + 1) {
                        if store_positions.contains(&pos) {
                            continue;
                        }
                        let d = f.inst(inst);
                        if !src_private && d.is_sync_barrier() {
                            safe = false;
                            break;
                        }
                        if src_readonly || !d.writes_memory() {
                            continue;
                        }
                        match *d {
                            InstData::Store { value, addr, offset, .. } => {
                                let (sb, so) = norm_addr(f, addr, offset);
                                if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), c0.src_base, min_src, w) {
                                    continue;
                                }
                            }
                            InstData::Call { .. } | InstData::CallIndirect { .. } if src_private => {
                                // A non-escaping stack slot cannot be written by any call.
                                continue;
                            }
                            InstData::MemOp { args: [mdst, _, _], .. } if src_private => {
                                let (mb, _) = norm_addr(f, mdst, 0);
                                if mb != c0.src_base {
                                    continue;
                                }
                            }
                            _ => {}
                        }
                        safe = false;
                        break;
                    }
                }
            }
            if !safe {
                continue;
            }
            // Reject overlapping store windows in the same block.
            if plans.iter().any(|p| !(store_last < p.store_first || store_first > p.store_last)) {
                continue;
            }
            for slot in &lanes[..count] {
                used_chunk[slot.unwrap()] = true;
            }
            let base_chunk = &chunks[lanes[0].unwrap()];
            plans.push(Plan {
                store_first,
                store_last,
                store_positions,
                src: PlanSrc::Copy {
                    src_addr: base_chunk.src_addr,
                    src_off: base_chunk.src_inst_off,
                    load_flags: load_flags.widened(),
                },
                dst_addr: base_chunk.dst_addr,
                dst_off: base_chunk.dst_inst_off,
                store_flags: store_flags.widened(),
            });
        }
        if plans.is_empty() {
            continue;
        }
        let mut remove = vec![false; insts.len()];
        let mut emit_at: Vec<Option<usize>> = vec![None; insts.len()];
        for (pi, p) in plans.iter().enumerate() {
            for &pos in &p.store_positions {
                remove[pos] = true;
            }
            emit_at[p.store_last] = Some(pi);
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for (pos, i) in old.into_iter().enumerate() {
            if let Some(pi) = emit_at[pos] {
                let p = &plans[pi];
                let lv = match p.src {
                    PlanSrc::Direct(v) => v,
                    PlanSrc::Copy { src_addr, src_off, load_flags } => {
                        let (li, lv) = make1(
                            f,
                            InstData::Load { ty: vt, flags: load_flags, addr: src_addr, offset: src_off },
                            vt,
                        );
                        out.push(li);
                        lv
                    }
                };
                let si = f.make_inst(
                    InstData::Store { flags: p.store_flags, value: lv, addr: p.dst_addr, offset: p.dst_off },
                    &[],
                );
                out.push(si);
            } else if !remove[pos] {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
        changed = true;
    }

    // Also coalesce constant initializations of the whole vector (4x i64 or
    // 8x i32 constant stores for 32 bytes, e.g. from `_mm256_setr_epi8` /
    // constant shuffle masks; twice that for 64 bytes, e.g. `_mm512_set_epi64`)
    // into a `vt`-accessed stack slot so SROA promotes the constant to an SSA
    // vector and LICM can hoist it out of loops.
    struct ConstStore {
        pos: usize,
        ty: Type,
        slot: StackSlot,
        off: i64,
        bits: u64,
        flags: MemFlags,
        addr: Value,
        inst_off: i32,
    }
    struct ConstPlan {
        first: usize,
        last: usize,
        positions: SmallVec<[usize; 8]>,
        /// The constant's 16-byte parts, low first (`w / 16` of them).
        parts: [u128; 4],
        addr: Value,
        off: i32,
        flags: MemFlags,
    }
    let min_cstores = (w / 8) as usize;
    let mut cstores: Vec<ConstStore> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b);
        if insts.len() < min_cstores {
            continue;
        }
        cstores.clear();
        for (pos, &i) in insts.iter().enumerate() {
            let InstData::Store { flags, value, addr, offset } = *f.inst(i) else {
                continue;
            };
            if flags.contains(MemFlags::VOLATILE) {
                continue;
            }
            let ty = f.value_type(value);
            if !(matches!(ty, Type::I64 | Type::I32 | Type::F64 | Type::F32)
                || (w == 16 && matches!(ty, Type::I16 | Type::I8)))
            {
                continue;
            }
            let Some((_, bits)) = const_of(f, value) else { continue };
            let (AddrBase::Slot(slot), off) = norm_addr(f, addr, offset) else {
                continue;
            };
            if find_v256_base(AddrBase::Slot(slot), off, i64::from(ty.bytes())).is_none() {
                continue;
            }
            cstores.push(ConstStore {
                pos,
                ty,
                slot,
                off,
                bits: bits as u64,
                flags,
                addr,
                inst_off: offset,
            });
        }
        if cstores.len() < min_cstores {
            continue;
        }
        let mut used_cs = vec![false; cstores.len()];
        let mut cplans: Vec<ConstPlan> = Vec::new();
        for ci in 0..cstores.len() {
            if used_cs[ci] {
                continue;
            }
            let c0 = &cstores[ci];
            let stride = i64::from(c0.ty.bytes());
            let count = (w / stride) as usize;
            let Some(voff) = find_v256_base(AddrBase::Slot(c0.slot), c0.off, stride) else {
                continue;
            };
            if (c0.off - voff) % stride != 0 {
                continue;
            }
            let mut lanes: [Option<usize>; 16] = [None; 16];
            let l0 = ((c0.off - voff) / stride) as usize;
            lanes[l0] = Some(ci);
            let mut found = 1usize;
            for cj in (ci + 1)..cstores.len() {
                if found == count {
                    break;
                }
                if used_cs[cj] {
                    continue;
                }
                let c = &cstores[cj];
                if c.pos.saturating_sub(c0.pos) > MAX_WINDOW {
                    break;
                }
                if c.ty != c0.ty
                    || c.slot != c0.slot
                    || c.off < voff
                    || c.off >= voff + w
                    || (c.off - voff) % stride != 0
                {
                    continue;
                }
                let lane = ((c.off - voff) / stride) as usize;
                if lanes[lane].is_none() {
                    lanes[lane] = Some(cj);
                    found += 1;
                }
            }
            if found != count {
                continue;
            }
            let mut first = usize::MAX;
            let mut last = 0usize;
            let mut positions: SmallVec<[usize; 8]> = SmallVec::new();
            let mut flags = MemFlags::default();
            let mut bytes = [0u8; 64];
            for (k, slot_idx) in lanes[..count].iter().enumerate() {
                let c = &cstores[slot_idx.unwrap()];
                first = first.min(c.pos);
                last = last.max(c.pos);
                positions.push(c.pos);
                flags = if k == 0 { c.flags } else { flags.common(c.flags) };
                let start = k * (stride as usize);
                let raw = c.bits.to_le_bytes();
                bytes[start..start + (stride as usize)].copy_from_slice(&raw[..stride as usize]);
            }
            if last - first > MAX_WINDOW {
                continue;
            }
            let mut safe = true;
            for (pos, &inst) in insts.iter().enumerate().take(last + 1).skip(first) {
                if positions.contains(&pos) {
                    continue;
                }
                let d = f.inst(inst);
                if d.is_pure() {
                    continue;
                }
                match *d {
                    InstData::Load { ty, flags: lf, addr, offset } if !lf.contains(MemFlags::VOLATILE) => {
                        let (lb, lo) = norm_addr(f, addr, offset);
                        if disjoint_ranges(lb, lo, i64::from(ty.bytes()), AddrBase::Slot(c0.slot), voff, w) {
                            continue;
                        }
                    }
                    InstData::Store { flags: sf, value, addr, offset }
                        if !sf.contains(MemFlags::VOLATILE)
                            && flags.contains(MemFlags::NOTRAP)
                            && sf.contains(MemFlags::NOTRAP) =>
                    {
                        let (sb, so) = norm_addr(f, addr, offset);
                        if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), AddrBase::Slot(c0.slot), voff, w) {
                            continue;
                        }
                    }
                    _ => {}
                }
                safe = false;
                break;
            }
            if !safe || cplans.iter().any(|p| !(last < p.first || first > p.last)) {
                continue;
            }
            for slot_idx in &lanes[..count] {
                used_cs[slot_idx.unwrap()] = true;
            }
            let base = &cstores[lanes[0].unwrap()];
            let parts: [u128; 4] = std::array::from_fn(|k| u128::from_le_bytes(bytes[16 * k..16 * (k + 1)].try_into().unwrap()));
            cplans.push(ConstPlan {
                first,
                last,
                positions,
                parts,
                addr: base.addr,
                off: base.inst_off,
                flags: flags.widened(),
            });
        }
        if cplans.is_empty() {
            continue;
        }
        let mut remove = vec![false; insts.len()];
        let mut emit_at: Vec<Option<usize>> = vec![None; insts.len()];
        for (pi, p) in cplans.iter().enumerate() {
            for &pos in &p.positions {
                remove[pos] = true;
            }
            emit_at[p.last] = Some(pi);
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for (pos, i) in old.into_iter().enumerate() {
            if let Some(pi) = emit_at[pos] {
                let p = &cplans[pi];
                // One `vconst` per distinct 16-byte part, then `vconcat`s up
                // to the whole width (equal halves share one value).
                let mut made: SmallVec<[(u128, Value); 4]> = SmallVec::new();
                let mut level: SmallVec<[Value; 4]> = SmallVec::new();
                for &bits in &p.parts[..(w / 16) as usize] {
                    let v = if let Some(&(_, v)) = made.iter().find(|&&(b, _)| b == bits) {
                        v
                    } else {
                        let (ci, cv) = make_vconst(f, bits);
                        out.push(ci);
                        made.push((bits, cv));
                        cv
                    };
                    level.push(v);
                }
                let mut ty = Type::V256;
                while level.len() > 1 {
                    let mut next: SmallVec<[Value; 4]> = SmallVec::new();
                    let mut pairs: SmallVec<[([Value; 2], Value); 2]> = SmallVec::new();
                    for pair in level.chunks(2) {
                        let args = [pair[0], pair[1]];
                        let v = if let Some(&(_, v)) = pairs.iter().find(|(a, _)| *a == args) {
                            v
                        } else {
                            let (ci, cv) = make1(f, InstData::VConcat { args }, ty);
                            out.push(ci);
                            pairs.push((args, cv));
                            cv
                        };
                        next.push(v);
                    }
                    level = next;
                    ty = Type::V512;
                }
                debug_assert_eq!(f.value_type(level[0]), vt);
                let si = f.make_inst(
                    InstData::Store { flags: p.flags, value: level[0], addr: p.addr, offset: p.off },
                    &[],
                );
                out.push(si);
            } else if !remove[pos] {
                out.push(i);
            }
        }
        f.blocks[b.index()].insts = out;
        changed = true;
    }

    // A whole vector written in parts: one store of the parts joined. SROA
    // promotes a slot only where every access is the whole vector.
    // - `V512` in 16- or 32-byte vector parts (`_mm512_castsi128_si512`
    //   stores its `__m128i` and three zero quarters): `vconcat`s. (SROA
    //   promotes the 16-byte halves of a `V256` itself.)
    // - Every lane the same 4- or 8-byte scalar (`u64x4::splat(x)` built
    //   as `[x; 4]` in memory): a `splat`. Left as it was, the vector load
    //   waits for the scalar stores to reach the cache: a store-forwarding
    //   stall at each use.
    {
        struct Part {
            pos: usize,
            slot: StackSlot,
            off: i64,
            bytes: i64,
            value: Value,
            ty: Type,
            flags: MemFlags,
            addr: Value,
            inst_off: i32,
        }
        enum Join {
            /// Part indices by quarter of the vector (a 32-byte part fills two).
            Quarters([usize; 4]),
            Splat(Value, VecShape),
        }
        struct Joined {
            first: usize,
            last: usize,
            /// The part that starts the vector: its address is the store's.
            base: usize,
            parts: SmallVec<[usize; 16]>,
            join: Join,
            flags: MemFlags,
        }
        let lane_shape = |ty: Type| -> Option<VecShape> {
            Some(match (ty, w) {
                (Type::I8, 16) => VecShape::I8x16,
                (Type::I16, 16) => VecShape::I16x8,
                (Type::I32, 16) => VecShape::I32x4,
                (Type::I64, 16) => VecShape::I64x2,
                (Type::F32, 16) => VecShape::F32x4,
                (Type::F64, 16) => VecShape::F64x2,
                (Type::I32, 32) => VecShape::I32x8,
                (Type::I64, 32) => VecShape::I64x4,
                (Type::F32, 32) => VecShape::F32x8,
                (Type::F64, 32) => VecShape::F64x4,
                (Type::I32, 64) => VecShape::I32x16,
                (Type::I64, 64) => VecShape::I64x8,
                (Type::F32, 64) => VecShape::F32x16,
                (Type::F64, 64) => VecShape::F64x8,
                _ => return None,
            })
        };
        let mut parts: Vec<Part> = Vec::new();
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let insts = f.block_insts(b);
            parts.clear();
            for (pos, &i) in insts.iter().enumerate() {
                let InstData::Store { flags, value, addr, offset } = *f.inst(i) else { continue };
                let ty = f.value_type(value);
                let vector = vt == Type::V512 && matches!(ty, Type::V128 | Type::V256);
                if flags.contains(MemFlags::VOLATILE) || !(vector || lane_shape(ty).is_some()) {
                    continue;
                }
                let (AddrBase::Slot(slot), off) = norm_addr(f, addr, offset) else { continue };
                let bytes = i64::from(ty.bytes());
                if find_v256_base(AddrBase::Slot(slot), off, bytes).is_none() {
                    continue;
                }
                parts.push(Part { pos, slot, off, bytes, value, ty, flags, addr, inst_off: offset });
            }
            if parts.len() < 2 {
                continue;
            }
            let mut used = vec![false; parts.len()];
            let mut plans: Vec<Joined> = Vec::new();
            for pi in 0..parts.len() {
                if used[pi] {
                    continue;
                }
                let p0 = &parts[pi];
                let Some(voff) = find_v256_base(AddrBase::Slot(p0.slot), p0.off, p0.bytes) else { continue };
                let mut covered = 0u64;
                let mut selected: SmallVec<[usize; 16]> = SmallVec::new();
                let mut ok = true;
                for (pj, p) in parts.iter().enumerate().skip(pi) {
                    if used[pj] || p.slot != p0.slot || p.off < voff || p.off >= voff + w {
                        continue;
                    }
                    if p.pos.saturating_sub(p0.pos) > MAX_WINDOW {
                        break;
                    }
                    let rel = p.off - voff;
                    // A part straddling a lane of its own size, or a byte
                    // written twice: not a plain tiling.
                    let mask = (u64::MAX >> (64 - p.bytes)) << rel;
                    if rel % p.bytes != 0 || rel + p.bytes > w || covered & mask != 0 {
                        ok = false;
                        break;
                    }
                    covered |= mask;
                    selected.push(pj);
                    if covered == full {
                        break;
                    }
                }
                if !ok || covered != full {
                    continue;
                }
                let first_part = &parts[selected[0]];
                let join = if selected.iter().all(|&k| parts[k].ty.is_vector()) {
                    let mut quarters = [usize::MAX; 4];
                    for &k in &selected {
                        let rel = parts[k].off - voff;
                        quarters[(rel / 16) as usize..((rel + parts[k].bytes) / 16) as usize].fill(k);
                    }
                    Join::Quarters(quarters)
                } else if let Some(shape) = lane_shape(first_part.ty)
                    && selected.iter().all(|&k| parts[k].ty == first_part.ty && f.resolve(parts[k].value) == f.resolve(first_part.value))
                {
                    Join::Splat(first_part.value, shape)
                } else {
                    continue;
                };
                let base = *selected.iter().find(|&&k| parts[k].off == voff).unwrap();
                let first = first_part.pos;
                let last = parts[*selected.last().unwrap()].pos;
                let positions: SmallVec<[usize; 16]> = selected.iter().map(|&k| parts[k].pos).collect();
                let mut flags = first_part.flags;
                for &k in &selected[1..] {
                    flags = flags.common(parts[k].flags);
                }
                // Nothing in between may see the range half-written, nor
                // write it: pure instructions, and loads and stores of other
                // bytes, can be passed (stores only when neither can trap).
                let mut safe = true;
                for (pos, &inst) in insts.iter().enumerate().take(last + 1).skip(first) {
                    if positions.contains(&pos) {
                        continue;
                    }
                    let d = f.inst(inst);
                    if d.is_pure() {
                        continue;
                    }
                    match *d {
                        InstData::Load { ty, flags: lf, addr, offset } if !lf.contains(MemFlags::VOLATILE) => {
                            let (lb, lo) = norm_addr(f, addr, offset);
                            if disjoint_ranges(lb, lo, i64::from(ty.bytes()), AddrBase::Slot(p0.slot), voff, w) {
                                continue;
                            }
                        }
                        InstData::Store { flags: sf, value, addr, offset }
                            if !sf.contains(MemFlags::VOLATILE) && sf.contains(MemFlags::NOTRAP) && flags.contains(MemFlags::NOTRAP) =>
                        {
                            let (sb, so) = norm_addr(f, addr, offset);
                            if disjoint_ranges(sb, so, i64::from(f.value_type(value).bytes()), AddrBase::Slot(p0.slot), voff, w) {
                                continue;
                            }
                        }
                        _ => {}
                    }
                    safe = false;
                    break;
                }
                if !safe || plans.iter().any(|p| !(last < p.first || first > p.last)) {
                    continue;
                }
                for &k in &selected {
                    used[k] = true;
                }
                plans.push(Joined { first, last, base, parts: selected, join, flags: flags.widened() });
            }
            if plans.is_empty() {
                continue;
            }
            let mut remove = vec![false; insts.len()];
            let mut emit_at: Vec<Option<usize>> = vec![None; insts.len()];
            for (pi, p) in plans.iter().enumerate() {
                for &k in &p.parts {
                    remove[parts[k].pos] = true;
                }
                emit_at[p.last] = Some(pi);
            }
            let old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut out = Vec::with_capacity(old.len());
            for (pos, i) in old.into_iter().enumerate() {
                if let Some(pi) = emit_at[pos] {
                    let value = match plans[pi].join {
                        Join::Quarters(q) => {
                            let mut half = |out: &mut Vec<Inst>, lo: usize| -> Value {
                                let (a, b) = (&parts[q[lo]], &parts[q[lo + 1]]);
                                if a.bytes == 32 {
                                    return a.value;
                                }
                                let (ci, cv) = make1(f, InstData::VConcat { args: [a.value, b.value] }, Type::V256);
                                out.push(ci);
                                cv
                            };
                            let lo = half(&mut out, 0);
                            let hi = half(&mut out, 2);
                            let (ci, cv) = make1(f, InstData::VConcat { args: [lo, hi] }, Type::V512);
                            out.push(ci);
                            cv
                        }
                        Join::Splat(arg, shape) => {
                            let (ci, cv) = make1(f, InstData::Splat { shape, arg }, vt);
                            out.push(ci);
                            cv
                        }
                    };
                    let base = &parts[plans[pi].base];
                    let si = f.make_inst(InstData::Store { flags: plans[pi].flags, value, addr: base.addr, offset: base.inst_off }, &[]);
                    out.push(si);
                } else if !remove[pos] {
                    out.push(i);
                }
            }
            f.blocks[b.index()].insts = out;
            changed = true;
        }
    }
    changed
}

/// Splits wide constant stores (such as `store.v128 0` or `store.i64 0`
/// initializing a local array like `[0u16; 8]`) along the narrower field
/// boundaries of a private, non-escaped stack slot so `partition` promotes each
/// element to an independent SSA variable without shift/mask merging or
/// exceeding the 8-byte overlap limit.
fn split_wide_const_stores(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let const_bits_of = |f: &Function, v: Value, ty: Type| -> Option<u128> {
        let v = f.resolve(v);
        match *f.value_inst_data(v)? {
            InstData::Iconst { imm, .. } if ty.is_int() && ty.bytes() > 1 => Some(mask(ty, imm as i128 as u128)),
            InstData::Vconst { bits } if ty == Type::V128 => Some(u128::from(bits[0]) | (u128::from(bits[1]) << 64)),
            _ => None,
        }
    };
    type StoreSplit = (Inst, u128, Vec<(i64, Type)>);
    let mut plan: Vec<StoreSplit> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128 || su.accesses.len() < 2 {
            continue;
        }
        let slot_size = i64::from(f.slots[si].size);
        for a in &su.accesses {
            if !a.store || a.ty.bytes() <= 1 {
                continue;
            }
            let len = i64::from(a.ty.bytes());
            if a.off < 0 || a.off + len > slot_size {
                continue;
            }
            let InstData::Store { value, offset, .. } = *f.inst(a.inst) else { continue };
            if offset.checked_add(len as i32).is_none() {
                continue;
            }
            let Some(bits) = const_bits_of(f, value, a.ty) else { continue };
            let mut cuts: SmallVec<[i64; 16]> = SmallVec::from_slice(&[0, len]);
            for b in &su.accesses {
                let b_len = i64::from(b.ty.bytes());
                if b.off + b_len <= a.off || b.off >= a.off + len {
                    continue;
                }
                for p in [b.off - a.off, b.off + b_len - a.off] {
                    if p > 0 && p < len {
                        cuts.push(p);
                    }
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            if cuts.len() <= 2 {
                continue;
            }
            let mut chunks: Vec<(i64, Type)> = Vec::new();
            for w in cuts.windows(2) {
                let (mut p, end) = (w[0], w[1]);
                while p < end {
                    let rem = end - p;
                    let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= rem).unwrap();
                    chunks.push((p, Type::int(sz as u32 * 8).unwrap()));
                    p += sz;
                }
            }
            if chunks.len() > 1 {
                plan.push((a.inst, bits, chunks));
            }
        }
    }
    if plan.is_empty() {
        return false;
    }
    let mut todo = BitSet::new(f.insts.len());
    for &(i, _, _) in &plan {
        todo.insert(i.index());
    }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            if !todo.contains(i.index()) {
                out.push(i);
                continue;
            }
            let &(_, bits, ref chunks) = plan.iter().find(|&&(pi, _, _)| pi == i).unwrap();
            let InstData::Store { flags, addr, offset, .. } = *f.inst(i) else { unreachable!() };
            let flags = flags.widened();
            for &(rel, ty) in chunks {
                let part = mask(ty, bits >> (rel as u32 * 8));
                let (ci, cv) = make_const(f, ty, part).unwrap();
                out.push(ci);
                let si = f.make_inst(InstData::Store { flags, value: cv, addr, offset: offset + rel as i32 }, &[]);
                out.push(si);
            }
        }
        f.blocks[b.index()].insts = out;
    }
    true
}

/// Where a wide integer access `a` of a slot is cut by the narrower
/// accesses overlapping it (relative to `a`, with `0` and its size).
/// `None` unless one of those accesses is `oftener` than `a`.
fn narrower_cuts(su: &SlotUses, a: &Access, oftener: impl Fn(Inst) -> bool) -> Option<SmallVec<[i64; 8]>> {
    let len = i64::from(a.ty.bytes());
    let mut cuts: SmallVec<[i64; 8]> = SmallVec::from_slice(&[0, len]);
    let mut hot = false;
    for b in &su.accesses {
        let b_len = i64::from(b.ty.bytes());
        if b_len >= len || b.off + b_len <= a.off || b.off >= a.off + len {
            continue;
        }
        cuts.extend([(b.off - a.off).max(0), (b.off + b_len - a.off).min(len)]);
        hot |= oftener(b.inst);
    }
    hot.then_some(cuts)
}

/// A copy's pieces: (offset relative to the copy, type).
type Pieces = SmallVec<[(i64, Type); 8]>;

/// The pieces a copy is split into at `cuts`: naturally aligned integer
/// chunks. Bytes no narrower access covers (padding) are pieces of their
/// own: joined to a field, they would make it wider, merged into with a
/// mask at each of its stores.
fn copy_pieces(mut cuts: SmallVec<[i64; 8]>) -> Pieces {
    cuts.sort_unstable();
    cuts.dedup();
    let mut pieces = SmallVec::new();
    for w in cuts.windows(2) {
        let (mut p, end) = (w[0], w[1]);
        while p < end {
            let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= end - p && p % s == 0).unwrap();
            pieces.push((p, Type::int(sz as u32 * 8).unwrap()));
            p += sz;
        }
    }
    pieces
}

/// A wide integer copy between a slot and other memory, either way
/// (`t = load.i64 p; store t, ss+8` or `t = load.i64 ss+8; store t, p`, `t`
/// used by nothing else), where other accesses read or write narrower parts
/// of the range: `let mut l = *local_vars;` and `*local_vars = l;` move
/// `miniz_oxide`'s `LocalVars { bit_buf: u64, num_bits: u32, dist: u32,
/// counter: u32, num_extra: u8 }` a word at a time, which would make
/// `num_bits` and `dist` one 64-bit field reached with shifts and masks on
/// every access in the decoding loop. The copy is split at the narrower
/// accesses' edges instead (as [`expand_memops`] splits a `memcpy`): the
/// same bytes move, loaded where the load was and stored where the store
/// was, and each field keeps its own width.
///
/// That pays where a narrower access runs in a loop the copy is not in
/// (the fields of the decoding loop, copied in before it and out after).
/// A copy run as often as the fields stays whole; a slot-to-slot copy
/// outside loops is split only when neither side has memops, escaped
/// regions, or overlapping loop-interior accesses at least as wide as the
/// copy (leaving `ppv_lite86`'s word-wide copies from `rand_chacha`'s
/// 32-word state to [`expand_memops`]).
fn f32_half_types(su: &SlotUses, a: &Access) -> Option<[Type; 2]> {
    if a.ty != Type::I64 {
        return None;
    }
    let mut halves: [Option<Type>; 2] = [None; 2];
    let mut has_f32 = false;
    for b in &su.accesses {
        let b_len = i64::from(b.ty.bytes());
        if b_len >= 8 || b.off + b_len <= a.off || b.off >= a.off + 8 {
            continue;
        }
        let rel = b.off - a.off;
        if b_len != 4 || (rel != 0 && rel != 4) {
            return None;
        }
        let h = (rel / 4) as usize;
        match (halves[h], b.ty) {
            (None, Type::F32) => {
                halves[h] = Some(Type::F32);
                has_f32 = true;
            }
            (None, Type::I32) => {
                halves[h] = Some(Type::I32);
            }
            (Some(t), ty) if t == ty => {}
            _ => return None,
        }
    }
    has_f32.then(|| [halves[0].unwrap_or(Type::I32), halves[1].unwrap_or(Type::I32)])
}

fn split_wide_copies(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let mut ana = None;
    let mut iblock: Option<Vec<Block>> = None;
    // (load, store, cuts, optional F32/I32 half types for 8-byte float-pair copies).
    type Plan = (Inst, Inst, SmallVec<[i64; 8]>, Option<[Type; 2]>);
    let mut plans: Vec<Plan> = Vec::new();
    let mut uses: Option<Vec<u32>> = None;
    let mut store_of: Option<std::collections::HashMap<Value, Inst>> = None;
    // Whether an access asked for the loops.
    let mut loops = false;
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128 || su.accesses.len() < 2 {
            continue;
        }
        // Only narrower accesses cut a copy: most slots have none.
        let narrowest = su.accesses.iter().map(|a| a.ty.bytes()).min();
        let has_f32 = su.accesses.iter().any(|a| a.ty == Type::F32);
        for a in &su.accesses {
            if !matches!(a.ty, Type::I16 | Type::I32 | Type::I64) {
                continue;
            }
            let f32_halves = if has_f32 { f32_half_types(su, a) } else { None };
            let cuts = if f32_halves.is_some() {
                SmallVec::from_slice(&[0, 4, 8])
            } else {
                loops = true;
                if Some(a.ty.bytes()) <= narrowest {
                    continue;
                }
                let li = ana.get_or_insert_with(|| analyses_loops(f)).li();
                if li.loops.is_empty() {
                    continue;
                }
                let iblock = iblock.get_or_insert_with(|| inst_blocks(f));
                let block_of = |i: Inst| iblock.get(i.index()).copied().filter(|b| b.is_valid());
                let Some(at) = block_of(a.inst) else { continue };
                let oftener = |i: Inst| {
                    block_of(i).and_then(|b| li.block_loop[b.index()]).is_some_and(|k| !li.loops[k as usize].blocks.contains(&at))
                };
                let Some(cuts) = narrower_cuts(su, a, oftener) else { continue };
                cuts
            };
            let uses = uses.get_or_insert_with(|| use_counts(f));
            let pair = if a.store {
                let InstData::Store { flags, value, .. } = *f.inst(a.inst) else { continue };
                let v = f.resolve(value);
                match f.value_inst(v) {
                    Some(l) if !flags.contains(MemFlags::VOLATILE)
                        && uses[v.index()] == 1
                        && matches!(*f.inst(l), InstData::Load { ty, flags, .. } if ty == a.ty && !flags.contains(MemFlags::VOLATILE)) =>
                    {
                        (l, a.inst)
                    }
                    _ => continue,
                }
            } else {
                let InstData::Load { flags, .. } = *f.inst(a.inst) else { continue };
                let r = f.first_result(a.inst);
                if flags.contains(MemFlags::VOLATILE) || uses[r.index()] != 1 {
                    continue;
                }
                let store_of = store_of.get_or_insert_with(|| {
                    let mut m = std::collections::HashMap::new();
                    for (_, i) in f.layout_insts() {
                        if let InstData::Store { flags, value, .. } = *f.inst(i)
                            && !flags.contains(MemFlags::VOLATILE)
                        {
                            m.insert(f.resolve(value), i);
                        }
                    }
                    m
                });
                match store_of.get(&r) {
                    Some(&st) => (a.inst, st),
                    None => continue,
                }
            };
            match plans.iter_mut().find(|p| p.0 == pair.0) {
                Some(p) => {
                    p.2.extend(cuts);
                    if let Some(ht) = f32_halves {
                        p.3 = match p.3 {
                            None => Some(ht),
                            Some([a0, a1]) => Some([
                                if a0 == Type::F32 || ht[0] == Type::F32 { Type::F32 } else { Type::I32 },
                                if a1 == Type::F32 || ht[1] == Type::F32 { Type::F32 } else { Type::I32 },
                            ]),
                        };
                    }
                }
                None => plans.push((pair.0, pair.1, cuts, f32_halves)),
            }
        }
    }
    if plans.is_empty() {
        return false;
    }
    // `has_loop_wide` below reads them, asked for by any access.
    if loops && !ana.get_or_insert_with(|| analyses_loops(f)).li().loops.is_empty() {
        iblock.get_or_insert_with(|| inst_blocks(f));
    }
    // Pieces per plan; a copy that stays whole is dropped.
    let mut todo: Vec<(Inst, Inst, Pieces)> = Vec::new();
    for (l, st, cuts, f32_halves) in plans {
        let mut pieces = copy_pieces(cuts);
        if let Some([t0, t1]) = f32_halves
            && pieces.as_slice() == [(0, Type::I32), (4, Type::I32)]
        {
            pieces[0].1 = t0;
            pieces[1].1 = t1;
        }
        let (InstData::Load { addr: la, offset: lo, .. }, InstData::Store { addr: sa, offset: so, .. }) = (*f.inst(l), *f.inst(st)) else { continue };
        // Between two slots, keep the copy whole when either side has memops
        // (`expand_memops` cuts a `memcpy` by its wide copies), aliases the
        // same slot, or cannot be promoted cleanly. Otherwise (e.g. a copy
        // through a temporary slot at loop exit), splitting avoids forcing the
        // loop-hot slot into a wider packed integer PHI.
        if pieces.len() <= 1 {
            continue;
        }
        if let (Some((ls, lo_base)), Some((ss, so_base))) = (an.derived(f, la), an.derived(f, sa)) {
            let lsu = &an.slots[ls.index()];
            let ssu = &an.slots[ss.index()];
            let copy_len = pieces.last().map_or(0, |&(p, ty)| p + i64::from(ty.bytes()));
            let has_loop_wide = |su: &SlotUses, base_off: i64| {
                let Some(li) = ana.as_ref().map(|a| a.li()) else { return false };
                su.accesses.iter().any(|acc| {
                    let alen = i64::from(acc.ty.bytes());
                    alen >= copy_len
                        && acc.off + alen > base_off
                        && acc.off < base_off + copy_len
                        && iblock
                            .as_ref()
                            .and_then(|ib| ib.get(acc.inst.index()).copied())
                            .filter(|b| b.is_valid())
                            .and_then(|b| li.block_loop[b.index()])
                            .is_some()
                })
            };
            let ssu_v128_volatile =
                f32_halves.is_some() && ssu.volatile_v128_load && !ssu.other_bad && ssu.private();
            if ls == ss
                || lsu.bad
                || (ssu.bad && !ssu_v128_volatile)
                || !lsu.memops.is_empty()
                || !ssu.memops.is_empty()
                || regions[ls.index()].is_some()
                || regions[ss.index()].is_some()
                || (!ssu_v128_volatile && has_loop_wide(lsu, lo_base + i64::from(lo)))
                || (!ssu_v128_volatile && has_loop_wide(ssu, so_base + i64::from(so)))
            {
                continue;
            }
        }
        let last = pieces.last().map_or(0, |&(p, _)| p as i32);
        if pieces.len() > 1 && lo.checked_add(last).is_some() && so.checked_add(last).is_some() {
            todo.push((l, st, pieces));
        }
    }
    if todo.is_empty() {
        return false;
    }
    // The narrower loads go where the load was and the stores where the
    // store was; make every piece first (the store's block may come
    // before the load's in the layout).
    let mut at: std::collections::HashMap<Inst, Vec<Inst>> = std::collections::HashMap::new();
    for (l, st, pieces) in todo {
        let InstData::Load { flags: lf, addr: la, offset: lo, .. } = *f.inst(l) else { unreachable!() };
        let InstData::Store { flags: sf, addr: sa, offset: so, .. } = *f.inst(st) else { unreachable!() };
        // Each piece sits at a multiple of its width from the start of the
        // wider access: an aligned access stays aligned, while `ALIGN16` only
        // survives shifts that are multiples of 16 bytes.
        let (lf, sf) = (lf.without(MemFlags::BOOL), sf.without(MemFlags::BOOL));
        let mut loads = Vec::with_capacity(pieces.len());
        let mut stores = Vec::with_capacity(pieces.len());
        for &(p, ty) in &pieces {
            let (li, lv) = make1(f, InstData::Load { ty, flags: lf.shifted(p), addr: la, offset: lo + p as i32 }, ty);
            loads.push(li);
            stores.push(f.make_inst(InstData::Store { flags: sf.shifted(p), value: lv, addr: sa, offset: so + p as i32 }, &[]));
        }
        at.insert(l, loads);
        at.insert(st, stores);
    }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| at.contains_key(i)) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            match at.get(&i) {
                Some(new) => out.extend_from_slice(new),
                None => out.push(i),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    true
}

/// An enum's views can contain 64-bit accesses at offsets 0, 4, 8, ... .
/// Their overlap connects the entire record, exceeding the integer field
/// limit. Split only accesses crossing an eight-byte boundary into words;
/// aligned accesses keep their original width. Restrict
/// this to local slots: no wider stores are introduced on escape edges.
fn split_overlapping_words(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128 {
            continue;
        }
        let (_, map) = partition(&su.accesses, !su.syncs.is_empty());
        if map.len() == su.accesses.len() {
            continue;
        }
        let mut promoted = vec![false; su.accesses.len()];
        for &(ai, _, _) in &map {
            promoted[ai] = true;
        }
        // Only split unaligned `i64` accesses inside an unpromoted overlap
        // group when every other access in that group stays within a single
        // 8-byte chunk — otherwise splitting cannot break the group into
        // promotable <=8-byte fields (e.g., an `i128` or `v128` still spans
        // across the boundary).
        let accs = &su.accesses;
        let mut idx: Vec<usize> = (0..accs.len()).collect();
        idx.sort_by_key(|&i| (accs[i].off, accs[i].ty.bytes()));
        let mut i = 0;
        while i < idx.len() {
            let mut end = accs[idx[i]].off + i64::from(accs[idx[i]].ty.bytes());
            let mut j = i + 1;
            while j < idx.len() && accs[idx[j]].off < end {
                end = end.max(accs[idx[j]].off + i64::from(accs[idx[j]].ty.bytes()));
                j += 1;
            }
            let group = &idx[i..j];
            i = j;
            if group.iter().all(|&ai| promoted[ai]) {
                continue;
            }
            let is_split = |a: &Access| {
                a.ty == Type::I64
                    && a.off.rem_euclid(8) == 4
                    && matches!(*f.inst(a.inst), InstData::Load { offset, .. } | InstData::Store { offset, .. } if offset.checked_add(4).is_some())
            };
            let breakable = group.iter().all(|&ai| {
                let a = &accs[ai];
                is_split(a)
                    || a.off.div_euclid(8) == (a.off + i64::from(a.ty.bytes()) - 1).div_euclid(8)
            });
            if breakable {
                for &ai in group {
                    if is_split(&accs[ai]) {
                        todo.insert(accs[ai].inst.index());
                    }
                }
            }
        }
    }
    if todo.is_empty() { return false; }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) { continue; }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for i in old {
            if !todo.contains(i.index()) { out.push(i); continue; }
            match *f.inst(i) {
                InstData::Load { flags, addr, offset, .. } => {
                    let flags = flags.widened();
                    let lo = push1(f, &mut out, InstData::Load { ty: Type::I32, flags, addr, offset }, Type::I32);
                    let hi = push1(f, &mut out, InstData::Load { ty: Type::I32, flags, addr, offset: offset + 4 }, Type::I32);
                    let lo = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: lo }, Type::I64);
                    let hi = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: hi }, Type::I64);
                    let (ci, shift) = make_const(f, Type::I64, 32).unwrap();
                    out.push(ci);
                    let hi = push1(f, &mut out, InstData::Binary { op: BinaryOp::Ishl, args: [hi, shift] }, Type::I64);
                    let value = push1(f, &mut out, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, Type::I64);
                    f.replace_uses(f.first_result(i), value);
                }
                InstData::Store { flags, value, addr, offset } => {
                    let value = f.resolve(value);
                    for n in [0, 4] {
                        let word = extract_bits(f, &mut out, value, n as u32 * 8, Type::I32);
                        let si = f.make_inst(InstData::Store { flags: flags.widened(), value: word, addr, offset: offset + n }, &[]);
                        out.push(si);
                    }
                }
                _ => unreachable!(),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    resolve_aliases(f);
    true
}

/// An `i128` access to 16 bytes that other accesses read or write one
/// 8-byte half at a time (a pair of words built or taken apart through
/// memory) becomes two `i64` accesses, so that the halves are two fields.
/// Every target moves an `i128` as two words: the split costs nothing where
/// the slot stays in memory.
fn split_i128_halves(f: &mut Function, an: &Analysis) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for su in &an.slots {
        if su.bad || !su.memops.is_empty() || !su.accesses.iter().any(|a| a.ty == Type::I128) {
            continue;
        }
        for a in su.accesses.iter().filter(|a| a.ty == Type::I128) {
            if matches!(*f.inst(a.inst), InstData::Load { offset, .. } | InstData::Store { offset, .. } if offset.checked_add(8).is_none()) {
                continue;
            }
            let (mut halves, mut other) = (false, false);
            for b in &su.accesses {
                let len = i64::from(b.ty.bytes());
                if b.off + len <= a.off || b.off >= a.off + 16 {
                    continue;
                }
                if len == 8 && (b.off == a.off || b.off == a.off + 8) {
                    halves = true;
                } else if !(b.ty == Type::I128 && b.off == a.off) {
                    other = true;
                }
            }
            if halves && !other {
                todo.insert(a.inst.index());
            }
        }
    }
    if todo.is_empty() {
        return false;
    }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for i in old {
            if !todo.contains(i.index()) {
                out.push(i);
                continue;
            }
            match *f.inst(i) {
                InstData::Load { flags, addr, offset, .. } => {
                    let flags = flags.widened();
                    let lo = push1(f, &mut out, InstData::Load { ty: Type::I64, flags, addr, offset }, Type::I64);
                    let hi = push1(f, &mut out, InstData::Load { ty: Type::I64, flags, addr, offset: offset + 8 }, Type::I64);
                    let lo = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg: lo }, Type::I128);
                    let hi = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I128, arg: hi }, Type::I128);
                    let (ci, shift) = make_const(f, Type::I128, 64).unwrap();
                    out.push(ci);
                    let hi = push1(f, &mut out, InstData::Binary { op: BinaryOp::Ishl, args: [hi, shift] }, Type::I128);
                    let value = push1(f, &mut out, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, Type::I128);
                    f.replace_uses(f.first_result(i), value);
                }
                InstData::Store { flags, value, addr, offset } => {
                    let value = f.resolve(value);
                    for n in [0, 8] {
                        let word = extract_bits(f, &mut out, value, n as u32 * 8, Type::I64);
                        let si = f.make_inst(InstData::Store { flags: flags.widened(), value: word, addr, offset: offset + n }, &[]);
                        out.push(si);
                    }
                }
                _ => unreachable!(),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    resolve_aliases(f);
    true
}

// ---------------------------------------------------------------- promotion

#[derive(Copy, Clone, Debug)]
struct Field {
    off: i64,
    ty: Type,
}

#[derive(Copy, Clone, Debug)]
struct AccInfo {
    var: u32,
    /// Bit offset of the access inside the field.
    shift: u32,
    ty: Type,
    store: bool,
}

/// (Access index, field index, shift) for the accesses we can promote.
type AccessFields = Vec<(usize, usize, u32)>;

/// Every transitively overlapping group is independent of the next one.
/// An unsupported group can keep using memory alongside the promoted ones.
fn partition(accs: &[Access], store_back: bool) -> (Vec<Field>, AccessFields) {
    let mut idx: Vec<usize> = (0..accs.len()).collect();
    idx.sort_by_key(|&i| (accs[i].off, accs[i].ty.bytes()));
    let mut fields: Vec<Field> = Vec::new();
    let mut map = Vec::with_capacity(accs.len());
    let mut i = 0;
    while i < idx.len() {
        let start = accs[idx[i]].off;
        let mut end = start + accs[idx[i]].ty.bytes() as i64;
        let mut j = i + 1;
        while j < idx.len() && accs[idx[j]].off < end {
            end = end.max(accs[idx[j]].off + accs[idx[j]].ty.bytes() as i64);
            j += 1;
        }
        let group = &idx[i..j];
        i = j;
        let exact = group.iter().all(|&g| accs[g].off == start && accs[g].ty.bytes() as i64 == end - start);
        let ty = if exact {
            group.iter().map(|&g| accs[g].ty).find(|t| t.is_int()).unwrap_or(accs[group[0]].ty)
        } else if end - start == 32
            && group.iter().any(|&g| accs[g].ty == Type::V256 && accs[g].off == start)
            && group.iter().all(|&g| {
                (accs[g].ty == Type::V256 && accs[g].off == start)
                    || (accs[g].ty == Type::V128 && (accs[g].off == start || accs[g].off == start + 16))
            })
        {
            Type::V256
        } else if end - start == 16
            && group.iter().any(|&g| accs[g].ty == Type::V128)
            && group.iter().all(|&g| (accs[g].off == start && accs[g].ty.bytes() == 16) || lane_shape(accs[g].ty, accs[g].off - start).is_some())
        {
            // A vector that is also read or written one lane at a time
            // (`[u64; 8]` state filled word by word and then updated two
            // words at a time): the lanes are extracted and inserted.
            Type::V128
        } else {
            let span = (end - start) as u32;
            if span > 8 {
                continue;
            }
            Type::int(span.next_power_of_two() * 8).unwrap()
        };
        // A store-back must fit the physical field. A rounded-up integer
        // in SSA is fine, but spilling its padding could overwrite the next
        // group or extend beyond the end of the slot.
        if store_back && (ty.bytes() as i64 != end - start || i32::try_from(start).is_err()) {
            continue;
        }
        let fi = fields.len();
        fields.push(Field { off: start, ty });
        for &g in group {
            map.push((g, fi, ((accs[g].off - start) * 8) as u32));
        }
    }
    (fields, map)
}

/// The shape whose lanes a 4- or 8-byte scalar of type `ty` at byte `rel`
/// of a `v128` field is one of.
fn lane_shape(ty: Type, rel: i64) -> Option<VecShape> {
    let bytes = i64::from(ty.bytes());
    if !matches!(bytes, 4 | 8) || rel % bytes != 0 {
        return None;
    }
    VecShape::from_lane(ty)
}

/// Buffers [`promote`] keeps per thread from one function to the next.
#[derive(Default)]
struct Scratch {
    acc_of: Vec<u32>,
    live: Vec<u32>,
    defb: Vec<u32>,
    placed: Vec<u32>,
    df: Vec<SmallVec<[Block; 2]>>,
    phis: Vec<SmallVec<[(u32, Value); 2]>>,
    out: Vec<Inst>,
    def_blocks: Vec<SmallVec<[Block; 4]>>,
    ue_blocks: Vec<SmallVec<[Block; 4]>>,
    def_stamp: Vec<u32>,
    use_stamp: Vec<u32>,
    log: Vec<(u32, Value)>,
    work: Vec<Block>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
    static DERIVED_SCRATCH: std::cell::RefCell<Vec<(StackSlot, i64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The thread's [`Scratch`], given back when dropped (unless a buffer grew
/// so large that keeping it would hold too much memory).
struct Kept(Scratch);

impl Kept {
    fn take() -> Kept {
        Kept(SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default())
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        const MAX: usize = 1 << 16;
        fn trim<T>(v: &mut Vec<T>) {
            if v.capacity() > MAX {
                // Drop oversized scratch buffer instead of retaining its capacity in TLS.
                #[allow(clippy::new_instead_of_clear)]
                {
                    *v = Vec::new();
                }
            } else {
                v.clear();
            }
        }
        let mut s = std::mem::take(&mut self.0);
        trim(&mut s.acc_of);
        trim(&mut s.live);
        trim(&mut s.defb);
        trim(&mut s.placed);
        trim(&mut s.df);
        trim(&mut s.phis);
        trim(&mut s.out);
        trim(&mut s.def_blocks);
        trim(&mut s.ue_blocks);
        trim(&mut s.def_stamp);
        trim(&mut s.use_stamp);
        trim(&mut s.log);
        trim(&mut s.work);
        let _ = SCRATCH.try_with(|c| *c.borrow_mut() = s);
    }
}

/// `v` cleared and filled with `n` copies of `x`.
fn reset<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> &mut Vec<T> {
    v.clear();
    v.resize(n, x);
    v
}

/// One promoted field around a `nocapture` call: stored to the slot before
/// the call and, unless `readonly`, loaded back after it.
#[derive(Copy, Clone)]
struct SyncField {
    slot: StackSlot,
    var: u32,
    off: i64,
    ty: Type,
}

/// Sync fields attached to a single `nocapture` call instruction, indexed by
/// `SYNC_TAG | site_idx` in `acc_of` so non-sync instructions do zero lookups.
#[derive(Default)]
struct SyncSite {
    stores: SmallVec<[SyncField; 4]>,
    reloads: SmallVec<[SyncField; 4]>,
}

#[inline]
fn invoke_normal_at(f: &Function, insts: &[Inst], idx: usize) -> Option<Block> {
    match insts.get(idx + 1).map(|&next| *f.inst(next)) {
        Some(InstData::Invoke { normal, .. }) => Some(normal.block),
        _ => None,
    }
}

fn push_sync_stores(
    f: &mut Function,
    out: &mut Vec<Inst>,
    fields: &[(SyncField, Value)],
    block_stamp: u32,
    mem_clean: &mut [(u32, Value)],
) {
    let mut addr: Option<(StackSlot, Value)> = None;
    for &(sf, val) in fields {
        let a = match addr {
            Some((s, a)) if s == sf.slot => a,
            _ => {
                let ptr_ty = f.ptr_ty();
                let (ai, a) = make1(f, InstData::StackAddr { slot: sf.slot, offset: 0 }, ptr_ty);
                out.push(ai);
                addr = Some((sf.slot, a));
                a
            }
        };
        let width = sf.ty.bytes();
        let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
        if f.slots[sf.slot.index()].align >= width && sf.off % i64::from(width) == 0 {
            flags = flags.with(MemFlags::ALIGNED);
        }
        let st = f.make_inst(InstData::Store { flags, value: val, addr: a, offset: sf.off as i32 }, &[]);
        out.push(st);
        mem_clean[sf.var as usize] = (block_stamp, val);
    }
}

fn push_sync_loads(
    f: &mut Function,
    out: &mut Vec<Inst>,
    fields: &[SyncField],
    cur: &mut [Value],
    log: &mut Vec<(u32, Value)>,
    block_stamp: u32,
    mem_clean: &mut [(u32, Value)],
) {
    let mut addr: Option<(StackSlot, Value)> = None;
    for sf in fields {
        let a = match addr {
            Some((s, a)) if s == sf.slot => a,
            _ => {
                let ptr_ty = f.ptr_ty();
                let (ai, a) = make1(f, InstData::StackAddr { slot: sf.slot, offset: 0 }, ptr_ty);
                out.push(ai);
                addr = Some((sf.slot, a));
                a
            }
        };
        let width = sf.ty.bytes();
        let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
        if f.slots[sf.slot.index()].align >= width && sf.off % i64::from(width) == 0 {
            flags = flags.with(MemFlags::ALIGNED);
        }
        let (li, lv) = make1(f, InstData::Load { ty: sf.ty, flags, addr: a, offset: sf.off as i32 }, sf.ty);
        out.push(li);
        log.push((sf.var, cur[sf.var as usize]));
        cur[sf.var as usize] = lv;
        mem_clean[sf.var as usize] = (block_stamp, lv);
    }
}

fn promote(f: &mut Function, an: &Analysis, cfg: &Cfg, dt: &DomTree, regions: &[Option<BitSet>]) -> bool {
    let mut kept = Kept::take();
    let Scratch { acc_of, live, defb, placed, df, phis, out, def_blocks, ue_blocks, def_stamp, use_stamp, log, work } = &mut kept.0;
    let mut var_ty: Vec<Type> = Vec::new();
    let acc_of = reset(acc_of, f.insts.len(), u32::MAX);
    let mut accs: Vec<AccInfo> = Vec::new();
    // Per var: the bits some store writes. The others are uninitialized
    // wherever they are read (padding copied along with a value), so a
    // store covering all the written bits defines the whole field: it
    // does not merge with (and keep alive) the previous contents.
    let mut written: Vec<u128> = Vec::new();
    // Slots promoted only outside their escaped region: (slot, first var, fields).
    let mut partial: Vec<(StackSlot, u32, Vec<Field>)> = Vec::new();
    // Calls that touch a promoted slot without keeping its address.
    let mut sync_sites: Vec<SyncSite> = Vec::new();
    let mut synced_slots = BitSet::new(an.slots.len());
    // Every edge into a slot's escaped region stores every field back, and
    // keeps the fields alive up to it. Slots that the cleanup code of a
    // function with thousands of unwinding calls drops have thousands of
    // such edges each (`proc_macro::quote::quote` with unwinding: 32 per
    // instruction, 6 MB of code and 50 s in the register allocator; the
    // parsers of `syn` reach 6): past a budget for the function, the slots
    // with many store-backs stay in memory.
    let mut store_backs: Vec<usize> = vec![0; an.slots.len()];
    // Those on unwind edges (see `MAX_PAD_STORE_BACKS`).
    let mut pad_backs: Vec<usize> = vec![0; an.slots.len()];
    let mut pads: Option<Vec<bool>> = None;
    let mut loops = None;
    let mut total = 0usize;
    // Every edge of the function (source, target), listed once for all
    // the slots with a region.
    let mut all_edges: Vec<(u32, u32)> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        let Some(m) = &regions[si] else { continue };
        if su.bad || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        if all_edges.is_empty() {
            for b in 0..f.blocks.len() {
                if let Some(t) = f.terminator(Block::new(b)) {
                    f.for_each_dest(t, |bc| all_edges.push((b as u32, bc.block.0)));
                }
            }
        }
        let pads = pads.get_or_insert_with(|| forge_ir::unwind::cleanup_blocks(f));
        let (mut edges, mut pad_edges) = (0, 0);
        for &(s, d) in &all_edges {
            if !m.contains(s as usize) && m.contains(d as usize) {
                edges += 1;
                pad_edges += (!pads.is_empty() && pads[d as usize]) as usize;
            }
        }
        // An upper bound on the fields: the accesses.
        let fields = su.accesses.len().min(f.slots[si].size as usize);
        let sb = edges * fields;
        let pb = if !pads.is_empty() { fields * pad_edges } else { 0 };
        store_backs[si] = sb;
        total += store_backs[si];
        pad_backs[si] = pb;
    }
    let over_budget = total > MAX_STORE_BACKS.max(MAX_STORE_BACKS_PER_INST * f.insts.len());
    let max_params = (0..f.blocks.len()).map(|b| f.block_params(Block::new(b)).len()).max().unwrap_or(0);
    const LIFE_TAG: u32 = 1u32 << 31;
    const SYNC_TAG: u32 = 1u32 << 30;
    const EV_KIND_MASK: u32 = LIFE_TAG | SYNC_TAG;
    const EV_SYNC_RO: u32 = SYNC_TAG;
    const EV_SYNC_RW: u32 = LIFE_TAG | SYNC_TAG;
    let mut slot_vars: Vec<(u32, u32)> = vec![(0, 0); an.slots.len()];
    let mut acc_blocks = BitSet::new(f.blocks.len());
    let mut acc_list: Vec<(Block, u32)> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        let needs_store_back = regions[si].is_some() || !su.syncs.is_empty();
        let (fields, mut map) = partition(&su.accesses, needs_store_back);
        if fields.is_empty() {
            continue;
        }
        if regions[si].is_some() && ((over_budget && store_backs[si] > MAX_SLOT_STORE_BACKS) || pad_backs[si] > MAX_PAD_STORE_BACKS) {
            continue;
        }
        // A write-once aggregate consumed by address on the normal path
        // already needs its stores there. Promoting it would duplicate them
        // on unwind edges and keep the initializer values live across calls.
        if pad_backs[si] != 0
            && pad_backs[si] < store_backs[si]
            && fields.len() == su.accesses.len()
            && su.accesses.iter().all(|a| a.store)
        {
            let analysis = loops.get_or_insert_with(|| crate::util::analyses_loops(f));
            if su.accesses.iter().all(|a| analysis.li().block_loop[a.block.index()].is_none()) {
                continue;
            }
        }
        if !fits_param_budget(max_params, var_ty.len(), fields.len()) {
            continue;
        }
        // Calls outside the escaped region whose address use does not outlive
        // them are synchronized in place: fields are stored before the call
        // and, unless `readonly`, reloaded immediately after it.
        let mut sync_plan: SmallVec<[SyncUse; 2]> = SmallVec::new();
        for &sync in &su.syncs {
            if regions[si].as_ref().is_some_and(|m| m.contains(sync.block.index())) {
                continue;
            }
            sync_plan.push(sync);
        }
        let base = var_ty.len() as u32;
        var_ty.extend(fields.iter().map(|fl| fl.ty));
        if !sync_plan.is_empty() {
            synced_slots.insert(si);
            for &sync in &sync_plan {
                acc_blocks.insert(sync.block.index());
                let cur_tag = acc_of[sync.inst.index()];
                let site_idx = if cur_tag != u32::MAX && cur_tag & SYNC_TAG != 0 {
                    (cur_tag & !SYNC_TAG) as usize
                } else {
                    let idx = sync_sites.len();
                    sync_sites.push(SyncSite::default());
                    acc_of[sync.inst.index()] = SYNC_TAG | idx as u32;
                    idx
                };
                let site = &mut sync_sites[site_idx];
                for (k, fl) in fields.iter().enumerate() {
                    let sf = SyncField { slot: StackSlot::new(si), var: base + k as u32, off: fl.off, ty: fl.ty };
                    site.stores.push(sf);
                    if !sync.readonly {
                        site.reloads.push(sf);
                    }
                }
            }
        }
        if regions[si].is_some() {
            partial.push((StackSlot::new(si), base, fields.clone()));
        }
        if map.len() > 1 {
            // `partition` groups by `(off, bytes)`; restore `su.accesses`
            // (exact RPO + block instruction) order for def/use scanning.
            map.sort_unstable_by_key(|&(index, _, _)| index);
        }
        slot_vars[si] = (base, fields.len() as u32);
        written.resize(var_ty.len(), 0);
        if !sync_plan.is_empty() {
            // A `nocapture` callee can read or write any byte of the slot, so
            // partial stores in this function must preserve all other bits.
            for (k, fl) in fields.iter().enumerate() {
                written[base as usize + k] = full_written_mask(fl.ty);
            }
        }
        let partial_slot = regions[si].is_some();
        let lts: &[(Inst, Block, u32)] = &su.lifetimes;
        let mut li = 0usize;
        if sync_plan.is_empty() {
            for (index, fi, shift) in map {
                let a = &su.accesses[index];
                while li < lts.len() && lts[li].2 < a.order {
                    let (linst, lb, _) = lts[li];
                    if partial_slot || matches!(*f.inst(linst), InstData::Lifetime { kind: LifetimeKind::Start, .. }) {
                        let tag = LIFE_TAG | si as u32;
                        acc_of[linst.index()] = tag;
                        acc_blocks.insert(lb.index());
                        acc_list.push((lb, tag));
                    }
                    li += 1;
                }
                let ai = accs.len() as u32;
                acc_of[a.inst.index()] = ai;
                acc_blocks.insert(a.block.index());
                acc_list.push((a.block, ai));
                accs.push(AccInfo { var: base + fi as u32, shift, ty: a.ty, store: a.store });
                if a.store {
                    if fields[fi].ty == Type::V256 {
                        written[base as usize + fi] |= v256_half_mask(a.ty, shift);
                    } else {
                        written[base as usize + fi] |= bits_mask(a.ty) << shift;
                    }
                }
            }
            while li < lts.len() {
                let (linst, lb, _) = lts[li];
                if partial_slot || matches!(*f.inst(linst), InstData::Lifetime { kind: LifetimeKind::Start, .. }) {
                    let tag = LIFE_TAG | si as u32;
                    acc_of[linst.index()] = tag;
                    acc_blocks.insert(lb.index());
                    acc_list.push((lb, tag));
                }
                li += 1;
            }
        } else {
            let mut syi = 0usize;
            let drain_before = |limit: u32,
                                li: &mut usize,
                                syi: &mut usize,
                                acc_of: &mut [u32],
                                acc_blocks: &mut BitSet,
                                acc_list: &mut Vec<(Block, u32)>| {
                loop {
                    let l_ord = lts.get(*li).map_or(u32::MAX, |x| x.2);
                    let s_ord = sync_plan.get(*syi).map_or(u32::MAX, |x| x.order);
                    if l_ord >= limit && s_ord >= limit {
                        break;
                    }
                    if l_ord < s_ord {
                        let (linst, lb, _) = lts[*li];
                        if partial_slot || matches!(*f.inst(linst), InstData::Lifetime { kind: LifetimeKind::Start, .. }) {
                            let tag = LIFE_TAG | si as u32;
                            acc_of[linst.index()] = tag;
                            acc_blocks.insert(lb.index());
                            acc_list.push((lb, tag));
                        }
                        *li += 1;
                    } else {
                        let sync = sync_plan[*syi];
                        let tag = if sync.readonly { EV_SYNC_RO | si as u32 } else { EV_SYNC_RW | si as u32 };
                        acc_list.push((sync.block, tag));
                        *syi += 1;
                    }
                }
            };
            for (index, fi, shift) in map {
                let a = &su.accesses[index];
                drain_before(a.order, &mut li, &mut syi, acc_of, &mut acc_blocks, &mut acc_list);
                let ai = accs.len() as u32;
                acc_of[a.inst.index()] = ai;
                acc_blocks.insert(a.block.index());
                acc_list.push((a.block, ai));
                accs.push(AccInfo { var: base + fi as u32, shift, ty: a.ty, store: a.store });
                if a.store {
                    if fields[fi].ty == Type::V256 {
                        written[base as usize + fi] |= v256_half_mask(a.ty, shift);
                    } else {
                        written[base as usize + fi] |= bits_mask(a.ty) << shift;
                    }
                }
            }
            drain_before(u32::MAX, &mut li, &mut syi, acc_of, &mut acc_blocks, &mut acc_list);
        }
    }
    if var_ty.is_empty() {
        return false;
    }
    let nvars = var_ty.len();
    let nb = f.blocks.len();

    // Per-var def blocks and upward-exposed use blocks.
    // Within each slot, `su.accesses`, `su.lifetimes`, and `su.syncs` are
    // merged in exact `(rpo_block, inst)` order, and distinct slots map to
    // disjoint variable indices `v`, so iterating `acc_list` visits every
    // variable's events in exact RPO + block order without scanning
    // non-access instructions across the function.
    let def_blocks = reset(def_blocks, nvars, SmallVec::new());
    let ue_blocks = reset(ue_blocks, nvars, SmallVec::new());
    let def_stamp = reset(def_stamp, nvars, u32::MAX);
    // Reused as the active block id for per-(block, var) kill tracking.
    let use_stamp = reset(use_stamp, nvars, u32::MAX);
    let mut kill_mask = vec![0u128; nvars];
    let mut read_before_kill = vec![false; nvars];
    let mut first_store_in_blk = vec![u32::MAX; nvars];
    let mut fresh_store = vec![false; accs.len()];
    let flush_var = |v: usize,
                     use_stamp: &mut [u32],
                     kill_mask: &mut [u128],
                     read_before_kill: &mut [bool],
                     first_store_in_blk: &mut [u32],
                     ue_blocks: &mut [SmallVec<[Block; 4]>],
                     fresh_store: &mut [bool]| {
        let bs = use_stamp[v];
        if bs == u32::MAX {
            return;
        }
        let full_kill = !read_before_kill[v] && (kill_mask[v] == u128::MAX || (written[v] != 0 && written[v] & !kill_mask[v] == 0));
        if full_kill {
            if first_store_in_blk[v] != u32::MAX {
                fresh_store[first_store_in_blk[v] as usize] = true;
            }
        } else {
            ue_blocks[v].push(Block(bs));
        }
        use_stamp[v] = u32::MAX;
        kill_mask[v] = 0;
        read_before_kill[v] = false;
        first_store_in_blk[v] = u32::MAX;
    };
    for &(b, ev) in &acc_list {
        let bs = b.0;
        let kind = ev & EV_KIND_MASK;
        if kind == 0 {
            let a = accs[ev as usize];
            let v = a.var as usize;
            if use_stamp[v] != bs {
                flush_var(v, use_stamp, &mut kill_mask, &mut read_before_kill, &mut first_store_in_blk, ue_blocks, &mut fresh_store);
                use_stamp[v] = bs;
            }
            if a.store {
                if first_store_in_blk[v] == u32::MAX && kill_mask[v] == 0 {
                    first_store_in_blk[v] = ev;
                }
                let smask = if var_ty[v] == Type::V256 { v256_half_mask(a.ty, a.shift) } else { bits_mask(a.ty) << a.shift };
                kill_mask[v] |= smask;
                if def_stamp[v] != bs {
                    def_stamp[v] = bs;
                    def_blocks[v].push(b);
                }
            } else {
                let killed = kill_mask[v] == u128::MAX || (written[v] != 0 && written[v] & !kill_mask[v] == 0);
                if !killed {
                    read_before_kill[v] = true;
                }
            }
            continue;
        }
        let (base, cnt) = slot_vars[(ev & !EV_KIND_MASK) as usize];
        if kind == LIFE_TAG {
            for v in base as usize..(base + cnt) as usize {
                if use_stamp[v] != bs {
                    flush_var(v, use_stamp, &mut kill_mask, &mut read_before_kill, &mut first_store_in_blk, ue_blocks, &mut fresh_store);
                    use_stamp[v] = bs;
                }
                kill_mask[v] = u128::MAX;
                if def_stamp[v] != bs {
                    def_stamp[v] = bs;
                    def_blocks[v].push(b);
                }
            }
        } else if kind == EV_SYNC_RO {
            for v in base as usize..(base + cnt) as usize {
                if use_stamp[v] != bs {
                    flush_var(v, use_stamp, &mut kill_mask, &mut read_before_kill, &mut first_store_in_blk, ue_blocks, &mut fresh_store);
                    use_stamp[v] = bs;
                }
                let killed = kill_mask[v] == u128::MAX || (written[v] != 0 && written[v] & !kill_mask[v] == 0);
                if !killed {
                    read_before_kill[v] = true;
                }
            }
        } else {
            for v in base as usize..(base + cnt) as usize {
                if use_stamp[v] != bs {
                    flush_var(v, use_stamp, &mut kill_mask, &mut read_before_kill, &mut first_store_in_blk, ue_blocks, &mut fresh_store);
                    use_stamp[v] = bs;
                }
                let killed = kill_mask[v] == u128::MAX || (written[v] != 0 && written[v] & !kill_mask[v] == 0);
                if !killed {
                    read_before_kill[v] = true;
                }
                kill_mask[v] = u128::MAX;
                if def_stamp[v] != bs {
                    def_stamp[v] = bs;
                    def_blocks[v].push(b);
                }
            }
        }
    }
    for v in 0..nvars {
        flush_var(v, use_stamp, &mut kill_mask, &mut read_before_kill, &mut first_store_in_blk, ue_blocks, &mut fresh_store);
    }

    // Store-backs on edges entering a slot's escaped region read the fields:
    // the source blocks are use points (live-out) for those variables.
    // `enters`: the blocks with an edge into some slot's escaped region.
    let mut enters = BitSet::new(if partial.is_empty() { 0 } else { nb });
    let mut srcs: Vec<Block> = Vec::new();
    let mut seen = vec![u32::MAX; if partial.is_empty() { 0 } else { nb }];
    let mut stamp = 0u32;
    for (slot, base, fields) in &partial {
        let m = regions[slot.index()].as_ref().unwrap();
        srcs.clear();
        for &b in &dt.rpo {
            if m.contains(b.index()) || !cfg.succs(b).iter().any(|s| m.contains(s.index())) {
                continue;
            }
            srcs.push(b);
            enters.insert(b.index());
        }
        if srcs.is_empty() {
            continue;
        }
        for k in 0..fields.len() {
            let v = *base as usize + k;
            for &b in def_blocks[v].iter().chain(&ue_blocks[v]) {
                seen[b.index()] = stamp;
            }
            for &b in &srcs {
                if seen[b.index()] != stamp {
                    seen[b.index()] = stamp;
                    ue_blocks[v].push(b);
                }
            }
            stamp += 1;
        }
    }

    // Param placement (pruned by liveness). Skip dominance frontier
    // construction when no promoted field can need a block param: either
    // never read before a local write, or defined in a single block that
    // strictly dominates all upward-exposed uses.
    let phis = reset(phis, nb, SmallVec::new());
    let mut has_phis = false;
    let needs_phi_check = |v: usize| -> bool {
        if ue_blocks[v].is_empty() || def_blocks[v].is_empty() {
            return false;
        }
        if def_blocks[v].len() == 1 {
            let d = def_blocks[v][0];
            if ue_blocks[v].iter().all(|&u| u != d && dt.dominates(d, u)) {
                return false;
            }
        }
        true
    };
    if (0..nvars).any(needs_phi_check) {
        // Dominance frontiers.
        let df = reset(df, nb, SmallVec::new());
        for &b in &dt.rpo {
            let preds = cfg.preds(b);
            if preds.len() < 2 {
                continue;
            }
            let idom = dt.idom[b.index()];
            for &p in preds {
                if !dt.is_reachable(p) {
                    continue;
                }
                let mut r = p;
                while r != idom && r.is_valid() {
                    if df[r.index()].last() != Some(&b) {
                        df[r.index()].push(b);
                    }
                    r = dt.idom[r.index()];
                }
            }
        }

        let live = reset(live, nb, u32::MAX);
        let defb = reset(defb, nb, u32::MAX);
        let placed = reset(placed, nb, u32::MAX);
        work.clear();
        for v in 0..nvars {
            let tag = v as u32;
            if !needs_phi_check(v) {
                continue;
            }
            for &b in &def_blocks[v] {
                defb[b.index()] = tag;
            }
            // Live-in blocks.
            work.clear();
            for &b in &ue_blocks[v] {
                if live[b.index()] != tag {
                    live[b.index()] = tag;
                    work.push(b);
                }
            }
            while let Some(b) = work.pop() {
                for &p in cfg.preds(b) {
                    if live[p.index()] != tag && defb[p.index()] != tag && dt.is_reachable(p) {
                        live[p.index()] = tag;
                        work.push(p);
                    }
                }
            }
            // Iterated dominance frontier of the def blocks.
            work.clear();
            work.extend_from_slice(&def_blocks[v]);
            while let Some(x) = work.pop() {
                for &y in &df[x.index()] {
                    if placed[y.index()] != tag {
                        placed[y.index()] = tag;
                        if live[y.index()] == tag {
                            let p = f.append_block_param(y, var_ty[v]);
                            phis[y.index()].push((tag, p));
                            has_phis = true;
                        }
                        if defb[y.index()] != tag {
                            work.push(y);
                        }
                    }
                }
            }
        }
    }

    // Zero values for reads of never-written bytes.
    let entry = dt.rpo[0];
    let mut zero_of: [Option<Value>; Type::COUNT] = [None; Type::COUNT];
    let mut entry_prefix: Vec<Inst> = Vec::new();
    let mut cur: Vec<Value> = Vec::with_capacity(nvars);
    for &ty in &var_ty {
        let slot = &mut zero_of[ty as usize];
        if slot.is_none() {
            let z = match ty {
                // A 64-byte slot is promoted only where every access to it
                // is the whole `v512` (`partition`'s exact groups).
                Type::V512 => {
                    let (zi, zv) = make_vconst(f, 0);
                    entry_prefix.push(zi);
                    let (hi, hv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
                    entry_prefix.push(hi);
                    let (ci, cv) = make1(f, InstData::VConcat { args: [hv, hv] }, Type::V512);
                    entry_prefix.push(ci);
                    cv
                }
                Type::V256 => {
                    let (zi, zv) = make_vconst(f, 0);
                    entry_prefix.push(zi);
                    let (ci, cv) = make1(f, InstData::VConcat { args: [zv, zv] }, Type::V256);
                    entry_prefix.push(ci);
                    cv
                }
                Type::V128 => {
                    let (zi, zv) = make_vconst(f, 0);
                    entry_prefix.push(zi);
                    zv
                }
                _ => {
                    let (i, z) = make_const(f, ty, 0).unwrap();
                    entry_prefix.push(i);
                    z
                }
            };
            *slot = Some(z);
        }
        cur.push(slot.unwrap());
    }

    // Renaming walk over the dominator tree.
    log.clear();
    struct Frame {
        block: Block,
        child: usize,
        mark: usize,
        prev_bloom: u64,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(dt.rpo.len().min(32));
    let mut pending = Some(entry);
    let mut shareable: Vec<StoreBack> = Vec::new();
    // Operands only need resolving once one is an alias: one from before
    // the pass, or a load replaced earlier in this walk.
    let mut alias_bloom = if an.alias_args.get() { u64::MAX } else { 0u64 };
    // Per-block memory state for promoted sync fields so repeated sync calls
    // in the same block skip storing a field whose value is already in memory.
    let mut mem_clean: Vec<(u32, Value)> = if sync_sites.is_empty() {
        Vec::new()
    } else {
        vec![(u32::MAX, Value::INVALID); nvars]
    };
    let mut pending_sync_stores: SmallVec<[(SyncField, Value); 4]> = SmallVec::new();
    loop {
        if let Some(b) = pending.take() {
            let mark = log.len();
            let prev_bloom = alias_bloom;
            let is_leaf = dt.children[b.index()].is_empty();
            for &(v, p) in &phis[b.index()] {
                log.push((v, cur[v as usize]));
                cur[v as usize] = p;
            }
            // Fast path: when this block has no promoted accesses (and no entry
            // prefix to prepend), avoid taking/copying `insts` or querying `acc_of`.
            if !acc_blocks.contains(b.index()) && !(b == entry && !entry_prefix.is_empty()) {
                if alias_bloom != 0 {
                    let n_insts = f.blocks[b.index()].insts.len();
                    for k in 0..n_insts {
                        let i = f.blocks[b.index()].insts[k];
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                }
                if (has_phis || enters.contains(b.index()))
                    && let Some(i) = f.terminator(b)
                {
                    let n = num_edges(f, i);
                    for e in 0..n {
                        let s = edge(f, i, e).block;
                        if !phis[s.index()].is_empty() {
                            let vals: SmallVec<[Value; 4]> =
                                phis[s.index()].iter().map(|&(v, _)| cur[v as usize]).collect();
                            append_edge_args(f, i, e, &vals);
                        }
                        if enters.contains(b.index()) {
                            let mut back: SmallVec<[(StackSlot, i64, Value); 4]> = SmallVec::new();
                            for (slot, base, fields) in &partial[..] {
                                let m = regions[slot.index()].as_ref().unwrap();
                                if m.contains(s.index()) && !m.contains(b.index()) {
                                    for (k, fl) in fields.iter().enumerate() {
                                        let fv = *base as usize + k;
                                        if zero_of[var_ty[fv] as usize] == Some(cur[fv]) {
                                            continue;
                                        }
                                        back.push((*slot, fl.off, cur[fv]));
                                    }
                                }
                            }
                            if !back.is_empty() && !matches!(f.inst(i), InstData::Invoke { .. }) {
                                shareable.push(StoreBack { term: i, edge: e, dest: s, fields: back });
                            } else if !back.is_empty() {
                                let bc = edge(f, i, e);
                                let sb = f.create_block();
                                f.blocks[sb.index()].cold = f.blocks[s.index()].cold;
                                f.layout.push(sb);
                                crate::util::pipe_fast_mark_cfg_dirty();
                                if matches!(f.inst(i), InstData::Invoke { unwind, .. } if unwind.block == s && e == 1)
                                    && let Some(lp) = f.blocks[s.index()].insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::LandingPad))
                                {
                                    f.blocks[s.index()].insts.retain(|&i| i != lp);
                                    f.append_inst(sb, lp);
                                }
                                append_store_backs(f, sb, &back);
                                let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
                                f.append_inst(sb, j);
                                *edge_mut(f, i, e) = BlockCall { block: sb, args: ValueList::EMPTY };
                            }
                        }
                    }
                }
                if is_leaf {
                    alias_bloom = prev_bloom;
                    while log.len() > mark {
                        let (v, old) = log.pop().unwrap();
                        cur[v as usize] = old;
                    }
                } else {
                    stack.push(Frame { block: b, child: 0, mark, prev_bloom });
                }
                continue;
            }
            // Lazily populate `out` only when an instruction is removed or inserted;
            // blocks with no promoted accesses avoid copying every instruction twice.
            let mut old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut dirty_out = false;
            if b == entry && !entry_prefix.is_empty() {
                dirty_out = true;
                out.clear();
                out.reserve(old.len() + entry_prefix.len());
                out.append(&mut entry_prefix);
            }
            let last_idx = old.len().saturating_sub(1);
            for (idx, &i) in old.iter().enumerate() {
                let ai = acc_of[i.index()];
                if ai == u32::MAX {
                    // Loads replaced earlier in this walk dominate their uses.
                    if alias_bloom != 0 {
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                    if idx == last_idx
                        && (has_phis || enters.contains(b.index()))
                        && f.inst(i).is_terminator()
                    {
                        let n = num_edges(f, i);
                        for e in 0..n {
                            let s = edge(f, i, e).block;
                            if !phis[s.index()].is_empty() {
                                let vals: SmallVec<[Value; 4]> =
                                    phis[s.index()].iter().map(|&(v, _)| cur[v as usize]).collect();
                                append_edge_args(f, i, e, &vals);
                            }
                            // Entering a slot's escaped region: store the
                            // promoted fields back on a split edge.
                            let mut back: SmallVec<[(StackSlot, i64, Value); 4]> = SmallVec::new();
                            for (slot, base, fields) in if enters.contains(b.index()) { &partial[..] } else { &[] } {
                                let m = regions[slot.index()].as_ref().unwrap();
                                if m.contains(s.index()) && !m.contains(b.index()) {
                                    for (k, fl) in fields.iter().enumerate() {
                                        let fv = *base as usize + k;
                                        // Never written on this path: the
                                        // memory is as uninitialized as the
                                        // value, nothing to store.
                                        if zero_of[var_ty[fv] as usize] == Some(cur[fv]) {
                                            continue;
                                        }
                                        back.push((*slot, fl.off, cur[fv]));
                                    }
                                }
                            }
                            // (An invoke's edges take no arguments and an
                            // unwind destination belongs to its invoke.)
                            if !back.is_empty() && !matches!(f.inst(i), InstData::Invoke { .. }) {
                                shareable.push(StoreBack { term: i, edge: e, dest: s, fields: back });
                            } else if !back.is_empty() {
                                let bc = edge(f, i, e);
                                let sb = f.create_block();
                                f.blocks[sb.index()].cold = f.blocks[s.index()].cold;
                                f.layout.push(sb);
                                crate::util::pipe_fast_mark_cfg_dirty();
                                // A unique pad may itself be the escaped
                                // region. Capture its exception before the
                                // stores, on the actual unwind destination.
                                if matches!(f.inst(i), InstData::Invoke { unwind, .. } if unwind.block == s && e == 1)
                                    && let Some(lp) = f.blocks[s.index()].insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::LandingPad))
                                {
                                    f.blocks[s.index()].insts.retain(|&i| i != lp);
                                    f.append_inst(sb, lp);
                                }
                                append_store_backs(f, sb, &back);
                                let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
                                f.append_inst(sb, j);
                                *edge_mut(f, i, e) = BlockCall { block: sb, args: ValueList::EMPTY };
                            }
                        }
                    }
                    if dirty_out {
                        out.push(i);
                    }
                    continue;
                }
                if ai & LIFE_TAG != 0 {
                    let (base, cnt) = slot_vars[(ai & !LIFE_TAG) as usize];
                    for v in base..(base + cnt) {
                        log.push((v, cur[v as usize]));
                        cur[v as usize] = zero_of[var_ty[v as usize] as usize].unwrap();
                        if !mem_clean.is_empty() {
                            mem_clean[v as usize].0 = u32::MAX;
                        }
                    }
                    if dirty_out {
                        out.push(i);
                    }
                    continue;
                }
                if ai & SYNC_TAG != 0 {
                    if alias_bloom != 0 {
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                    let site = &sync_sites[(ai & !SYNC_TAG) as usize];
                    pending_sync_stores.clear();
                    for &sf in &site.stores {
                        let fv = sf.var as usize;
                        let val = f.resolve(cur[fv]);
                        if zero_of[var_ty[fv] as usize] == Some(val) {
                            continue;
                        }
                        if mem_clean[fv] == (b.0, val) {
                            continue;
                        }
                        pending_sync_stores.push((sf, val));
                    }
                    if !pending_sync_stores.is_empty() || !site.reloads.is_empty() {
                        if !dirty_out {
                            dirty_out = true;
                            out.clear();
                            out.reserve(old.len() + pending_sync_stores.len() + site.reloads.len() + 2);
                            out.extend_from_slice(&old[..idx]);
                        }
                        if !pending_sync_stores.is_empty() {
                            push_sync_stores(f, out, &pending_sync_stores, b.0, &mut mem_clean);
                        }
                        out.push(i);
                        if !site.reloads.is_empty() {
                            push_sync_loads(f, out, &site.reloads, &mut cur, log, b.0, &mut mem_clean);
                        }
                    } else if dirty_out {
                        out.push(i);
                    }
                    continue;
                }
                if !dirty_out {
                    dirty_out = true;
                    out.clear();
                    out.reserve(old.len());
                    out.extend_from_slice(&old[..idx]);
                }
                let a = accs[ai as usize];
                let v = a.var as usize;
                let fty = var_ty[v];
                if a.store {
                    let InstData::Store { value, .. } = *f.inst(i) else { unreachable!() };
                    let value = f.resolve(value);
                    let prev = if fresh_store[ai as usize] { zero_of[fty as usize].unwrap() } else { cur[v] };
                    let nv = if a.shift == 0 && a.ty.bytes() == fty.bytes() {
                        convert(f, out, value, fty)
                    } else if fty == Type::V256 {
                        debug_assert_eq!(a.ty, Type::V128);
                        if a.shift == 0 {
                            let hi = push1(f, out, InstData::VHalf { hi: true, arg: prev }, Type::V128);
                            push1(f, out, InstData::VConcat { args: [value, hi] }, Type::V256)
                        } else {
                            debug_assert_eq!(a.shift, 128);
                            let lo = push1(f, out, InstData::VHalf { hi: false, arg: prev }, Type::V128);
                            push1(f, out, InstData::VConcat { args: [lo, value] }, Type::V256)
                        }
                    } else if fty == Type::V128 {
                        let shape = lane_shape(a.ty, i64::from(a.shift / 8)).unwrap();
                        // Like `insert_bits`: when no other lane is ever
                        // written, the previous contents are not read (the
                        // variable need not be live here).
                        let rest = written[v] & !(bits_mask(a.ty) << a.shift);
                        let old = if rest == 0 { zero_of[Type::V128 as usize].unwrap() } else { prev };
                        let lane = (a.shift / a.ty.bits()) as u8;
                        push1(f, out, InstData::InsertLane { shape, lane, args: [old, value] }, Type::V128)
                    } else {
                        insert_bits(f, out, prev, value, a.shift, written[v])
                    };
                    log.push((a.var, cur[v]));
                    cur[v] = nv;
                } else {
                    let x = if fty == Type::V256 && a.ty == Type::V128 {
                        push1(f, out, InstData::VHalf { hi: a.shift == 128, arg: cur[v] }, Type::V128)
                    } else if fty == Type::V128 && a.ty.bytes() < 16 {
                        let shape = lane_shape(a.ty, i64::from(a.shift / 8)).unwrap();
                        let lane = (a.shift / a.ty.bits()) as u8;
                        push1(f, out, InstData::ExtractLane { shape, lane, arg: cur[v] }, a.ty)
                    } else {
                        extract_bits(f, out, cur[v], a.shift, a.ty)
                    };
                    let r = f.first_result(i);
                    f.replace_uses(r, x);
                    alias_bloom |= 1u64 << (r.0 & 63);
                }
            }
            if dirty_out {
                old.clear();
                old.extend_from_slice(out);
            }
            f.blocks[b.index()].insts = old;
            if is_leaf {
                alias_bloom = prev_bloom;
                while log.len() > mark {
                    let (v, old) = log.pop().unwrap();
                    cur[v as usize] = old;
                }
            } else {
                stack.push(Frame { block: b, child: 0, mark, prev_bloom });
            }
        }
        let Some(top) = stack.last_mut() else { break };
        let b = top.block;
        if top.child < dt.children[b.index()].len() {
            pending = Some(dt.children[b.index()][top.child]);
            top.child += 1;
            continue;
        }
        let fr = stack.pop().unwrap();
        alias_bloom = fr.prev_bloom;
        while log.len() > fr.mark {
            let (v, old) = log.pop().unwrap();
            cur[v as usize] = old;
        }
    }
    insert_store_backs(f, shareable);
    // The store-backs run on every edge into a region (and sync stores/loads
    // run around `nocapture` calls), where a scoped slot need not be live (on
    // a path that ended it, or that never started it): those slots are made
    // unscoped.
    if !partial.is_empty() || !synced_slots.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| {
            synced_slots.contains(s.index()) || partial.iter().any(|p| p.0 == s)
        });
    }
    true
}

/// A slot, an offset in it and the value it holds.
type FieldBack = (StackSlot, i64, Value);
type FieldBacks = SmallVec<[FieldBack; 4]>;

/// Fields to store back on an edge that enters an escaped region.
struct StoreBack {
    term: Inst,
    edge: usize,
    dest: Block,
    fields: FieldBacks,
}

fn append_store_backs(f: &mut Function, b: Block, fields: &[FieldBack]) {
    let mut addr: Option<(StackSlot, Value)> = None;
    for &(slot, off, v) in fields {
        let a = match addr {
            Some((s0, a)) if s0 == slot => a,
            _ => {
                let ptr_ty = f.ptr_ty();
                let (ai, a) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                f.append_inst(b, ai);
                addr = Some((slot, a));
                a
            }
        };
        let width = f.value_type(v).bytes();
        let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
        if f.slots[slot.index()].align >= width && off % i64::from(width) == 0 {
            flags = flags.with(MemFlags::ALIGNED);
        }
        let st = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: off as i32 }, &[]);
        f.append_inst(b, st);
    }
}

/// Block that stores `fields` and goes on to `dest` with the arguments it
/// is given.
fn store_back_block(f: &mut Function, dest: Block, fields: &[FieldBack]) -> Block {
    let sb = f.create_block();
    f.blocks[sb.index()].cold = f.blocks[dest.index()].cold;
    f.layout.push(sb);
    crate::util::pipe_fast_mark_cfg_dirty();
    let tys: SmallVec<[Type; 4]> = f.block_params(dest).iter().map(|&p| f.value_type(p)).collect();
    let args: SmallVec<[Value; 4]> = tys.iter().map(|&ty| f.append_block_param(sb, ty)).collect();
    append_store_backs(f, sb, fields);
    let bc = f.block_call(dest, &args);
    let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
    f.append_inst(sb, j);
    sb
}

/// The store-backs on the edges into one escaped region. The landing pads
/// of the calls a local is live across all lead to the one cleanup that
/// drops it, and a field that no call in between changed has the same value
/// on each of those edges: what they agree on is stored once, in a block
/// they share, and only the rest on the edges themselves (again one block
/// for the edges that store the same). A value that reaches every edge
/// into a block dominates it.
fn insert_store_backs(f: &mut Function, mut todo: Vec<StoreBack>) {
    if todo.iter().map(|x| x.fields.len()).sum::<usize>() <= MAX_PRIVATE_STORE_BACKS {
        for x in todo {
            let sb = f.create_block();
            f.blocks[sb.index()].cold = f.blocks[x.dest.index()].cold;
            f.layout.push(sb);
            crate::util::pipe_fast_mark_cfg_dirty();
            append_store_backs(f, sb, &x.fields);
            let dest = edge(f, x.term, x.edge);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(sb, j);
            *edge_mut(f, x.term, x.edge) = BlockCall { block: sb, args: ValueList::EMPTY };
        }
        return;
    }
    for x in &mut todo {
        for field in &mut x.fields {
            field.2 = f.resolve(field.2);
        }
    }
    // Edges of one destination together, in the order they were found.
    todo.sort_by_key(|x| x.dest.0);
    let mut rest = &todo[..];
    while let Some(first) = rest.first() {
        let n = rest.iter().take_while(|x| x.dest == first.dest).count();
        let (group, next) = rest.split_at(n);
        rest = next;
        let mut dest = first.dest;
        let mut common = FieldBacks::new();
        if n > 1 {
            common.extend(first.fields.iter().copied().filter(|x| group[1..].iter().all(|g| g.fields.contains(x))));
        }
        if !common.is_empty() {
            dest = store_back_block(f, dest, &common);
        }
        let mut made: SmallVec<[(FieldBacks, Block); 4]> = SmallVec::new();
        for g in group {
            let own: FieldBacks = g.fields.iter().copied().filter(|x| !common.contains(x)).collect();
            let to = if own.is_empty() {
                dest
            } else if let Some(m) = made.iter().find(|m| m.0 == own) {
                m.1
            } else {
                let b = store_back_block(f, dest, &own);
                made.push((own, b));
                b
            };
            edge_mut(f, g.term, g.edge).block = to;
        }
    }
}

fn push1(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, d, ty);
    out.push(i);
    v
}

/// Converts between same-sized int and float types.
fn convert(f: &mut Function, out: &mut Vec<Inst>, v: Value, to: Type) -> Value {
    let from = f.value_type(v);
    if from == to {
        return v;
    }
    debug_assert_eq!(from.bits(), to.bits());
    push1(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty: to, arg: v }, to)
}

fn extract_bits(f: &mut Function, out: &mut Vec<Inst>, field: Value, shift: u32, ty: Type) -> Value {
    let fty = f.value_type(field);
    if shift == 0 && fty.bits() == ty.bits() {
        return convert(f, out, field, ty);
    }
    let mut x = field;
    if fty.is_float() {
        x = convert(f, out, x, fty.as_int());
    }
    let xt = f.value_type(x);
    if shift > 0 {
        let (ci, cv) = make_const(f, xt, shift as u128).unwrap();
        out.push(ci);
        x = push1(f, out, InstData::Binary { op: BinaryOp::Ushr, args: [x, cv] }, xt);
    }
    let ity = ty.as_int();
    if xt.bits() > ity.bits() {
        x = push1(f, out, InstData::Unary { op: UnaryOp::Trunc, ty: ity, arg: x }, ity);
    }
    convert(f, out, x, ty)
}

#[inline]
fn bits_mask(ty: Type) -> u128 {
    if ty.bits() >= 128 { u128::MAX } else { (1u128 << ty.bits()) - 1 }
}

/// Full written-bits mask for a field of type `ty`.
#[inline]
fn full_written_mask(ty: Type) -> u128 {
    if ty == Type::V256 { 0b11 } else { bits_mask(ty) }
}

/// 2-bit half-lane mask for a `V256` field (bit 0 = low 128b, bit 1 = high 128b).
#[inline]
fn v256_half_mask(ty: Type, shift: u32) -> u128 {
    match (ty, shift) {
        (Type::V256, 0) => 0b11,
        (Type::V128, 0) => 0b01,
        (Type::V128, 128) => 0b10,
        _ => unreachable!(),
    }
}

/// `old` with `val` written at bit `shift`. `written`: the bits of the
/// field that some store writes (the rest never holds a defined value).
fn insert_bits(f: &mut Function, out: &mut Vec<Inst>, old: Value, val: Value, shift: u32, written: u128) -> Value {
    let fty = f.value_type(old);
    debug_assert!(fty.is_int());
    let vty = f.value_type(val);
    let mut x = convert(f, out, val, vty.as_int());
    if vty.bits() < fty.bits() {
        x = push1(f, out, InstData::Unary { op: UnaryOp::Uext, ty: fty, arg: x }, fty);
    }
    if shift > 0 {
        let (ci, cv) = make_const(f, fty, shift as u128).unwrap();
        out.push(ci);
        x = push1(f, out, InstData::Binary { op: BinaryOp::Ishl, args: [x, cv] }, fty);
    }
    let vmask = bits_mask(vty);
    let keep = mask(fty, !(vmask << shift));
    if keep & written == 0 {
        return x;
    }
    let (ki, kv) = make_const(f, fty, keep).unwrap();
    out.push(ki);
    let cleared = push1(f, out, InstData::Binary { op: BinaryOp::Band, args: [old, kv] }, fty);
    push1(f, out, InstData::Binary { op: BinaryOp::Bor, args: [cleared, x] }, fty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};

    #[test]
    fn param_budget_keeps_slots_in_memory_near_u16_max() {
        assert!(fits_param_budget(0, 0, 4));
        assert!(fits_param_budget(u16::MAX as usize - 3, 0, 4)); // 65_536
        assert!(!fits_param_budget(u16::MAX as usize - 2, 0, 4)); // 65_537
        assert!(fits_param_budget(u16::MAX as usize, 0, 1));
        assert!(!fits_param_budget(u16::MAX as usize + 1, 0, 1));
        assert!(!fits_param_budget(10, u16::MAX as usize - 9, 1));
        assert!(!fits_param_budget(usize::MAX, 1, 1));
    }

    fn scalarize(src: &str) -> (Module, Module, FuncId) {
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        assert!(sroa(after.bodies[id.index()].as_mut().unwrap()));
        forge_ir::verify::verify_module(&after).unwrap();
        (before, after, id)
    }

    /// A 64-byte slot accessed only as whole `v512` values becomes an SSA
    /// `v512` (a block parameter where two stores meet); one also read in
    /// 16-byte parts keeps that group in memory.
    #[test]
    fn promotes_whole_v512_slots_only() {
        let (before, after, id) = scalarize(r#"
func @f(v512, v512, i8) -> v512, v128 export {
  ss0 = slot 64 align 64
  ss1 = slot 64 align 64
block0(a: v512, b: v512, which: i8):
  q = stack_addr ss0
  store a, q
  brif which, block1, block2
block1:
  store b, q
  jump block2
block2:
  r = load.v512 q
  s = stack_addr ss1
  store r, s
  part = load.v128 s+16
  t = load.v512 s
  return t, part
}
"#);
        let f = after.body(id).unwrap();
        let on_slots: Vec<(Type, i32)> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, offset, .. } => Some((ty, offset)),
                InstData::Store { value, offset, .. } => Some((f.value_type(value), offset)),
                _ => None,
            })
            .collect();
        // ss0 is gone; ss1, also read as a `v128`, stays in memory.
        assert_eq!(on_slots, [(Type::V512, 0), (Type::V128, 16), (Type::V512, 0)], "{f}");
        assert_eq!(f.block_params(f.layout[2]).iter().filter(|&&v| f.value_type(v) == Type::V512).count(), 1, "{f}");
        let a = Val::v512([0x0123_4567_89ab_cdef_0011_2233_4455_6677, 1, 2, 3]);
        let b = Val::v512([4, 5, 0xfeed_face_cafe_f00d_dead_beef_0bad_f00d, 7]);
        for which in [0i8, 1] {
            let args = [a, b, Val::i8(which)];
            assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
        }
    }

    #[test]
    fn promotes_disjoint_tag_around_overlapping_payload() {
        let (before, after, id) = scalarize(r#"
func @f(i128, i64, i8) -> i64, i8 export {
  ss0 = slot 24 align 16
block0(payload: i128, part: i64, which: i8):
  p = stack_addr ss0
  store payload, p
  store part, p+4
  store which, p+16
  brif which, block1, block2
block1:
  tag = iconst.i8 37
  store tag, p+16
  jump block2
block2:
  word = load.i64 p+8
  result = load.i8 p+16
  return word, result
}
"#);
        let f = after.body(id).unwrap();
        assert_eq!(f.block_params(f.layout[2]).len(), 1);
        let memory: Vec<_> = f.layout_insts().filter_map(|(_, i)| match f.inst(i) {
            InstData::Store { offset, .. } | InstData::Load { offset, .. } => Some(*offset),
            _ => None,
        }).collect();
        assert_eq!(memory, [0, 4, 8]);
        for which in [0, 1, -1] {
            let args = [Val::i128(-123456789012345678901), Val::i64(0x123456789abcdef0), Val::i8(which)];
            assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
        }
    }

    #[test]
    fn splits_equal_width_overlapping_const_stores_and_mixed_type_unaligned_i64() {
        // 1. Equal-width overlapping const store (`store.i64 0 @ +4` overlapping `load.i64 @ +8`)
        //    splits at the interior cut so the whole slot promotes.
        let const_src = r#"
func @f(i32, i32) -> i64 export {
  ss0 = slot 16 align 8
block0(a: i32, b: i32):
  p = stack_addr ss0
  z = iconst.i64 0
  store notrap stack a, p
  store notrap stack z, p+4
  store notrap stack b, p+12
  r = load.i64 notrap stack p+8
  return r
}
"#;
        let (before, after, id) = scalarize(const_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        let args = [Val::i32(0x1111_2222), Val::i32(0x3333_4444)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));

        // 2. Unaligned `i64` store (`+4`) alongside an `i16` store (`+0`) and `i64` load (`+0`)
        //    splits into two `i32`s despite the `i16` access in the same slot.
        let overlap_src = r#"
func @f(i16, i64) -> i64, i32 export {
  ss0 = slot 16 align 8
block0(tag: i16, payload: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  store notrap stack z, p
  store notrap stack tag, p
  store notrap stack payload, p+4
  lo = load.i64 notrap stack p
  hi = load.i32 notrap stack p+8
  return lo, hi
}
"#;
        let (before, after, id) = scalarize(overlap_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        let args = [Val::i16(0x1234), Val::i64(0x1122_3344_5566_7788)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
    }

    #[test]
    fn spill_at_escape_fits_the_field_and_the_slot() {
        let (before, after, id) = scalarize(r#"
func @observe(i64) -> i32, i16 local {
block0(p: i64):
  low = load.i32 p
  high = load.i16 p+4
  return low, high
}
func @f(i32, i16, i8) -> i32, i16 export {
  ss0 = slot 6 align 2
block0(x: i32, y: i16, z: i8):
  p = stack_addr ss0
  store x, p
  store y, p+3
  store z, p+5
  jump block1
block1:
  a, b = call @observe(p)
  return a, b
}
"#);
        let f = after.body(id).unwrap();
        let widths: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::Store { value, .. } => Some(f.value_type(value).bytes()),
            _ => None,
        }).collect();
        assert_eq!(widths, [4, 2, 1]);
        let args = [Val::i32(0x12345678), Val::i16(0x4321), Val::i8(-13)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
    }

    /// `n` calls that may unwind into one cleanup that drops three locals
    /// of three words; `grow` stores a word of the first again before each.
    fn cleanup_heavy(n: usize, grow: bool) -> String {
        let mut src = String::from(
            r#"
decl @__forge_test_throw(i64) import
func @drop(i64) -> i64 local noinline {
block0(p: i64):
  a = load.i64 p
  b = load.i64 p+8
  c = load.i64 p+16
  d = isub a, b
  e = imul d, c
  return e
}
func @g(i64) local noinline {
block0(c: i64):
  brif c, block1, block2
block1:
  call @__forge_test_throw(c)
  trap 1
block2:
  return
}
func @f(i64, i64, i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 24 align 8
  ss2 = slot 24 align 8
block0(x: i64, y: i64, at: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  u = stack_addr ss2
  store x, p
  store y, p+8
  store x, p+16
  store y, q
  store x, q+8
  store y, q+16
  store x, u
  store x, u+8
  store y, u+16
  jump block1
"#,
        );
        for k in 1..=n {
            let write = if grow { format!("  h{k} = iadd x, k{k}\n  store h{k}, p+16\n") } else { String::new() };
            src += &format!(
                "block{k}:\n  k{k} = iconst.i64 {k}\n{write}  c{k} = icmp eq at, k{k}\n  w{k} = uext.i64 c{k}\n  call @g(w{k})\n  invoke block{}, catch block{}\n",
                k + 1,
                100 + k
            );
        }
        src += &format!("block{}:\n  r = load.i64 p+16\n  s = load.i64 q+8\n  t = iadd r, s\n  v = load.i64 u+16\n  z = iadd t, v\n  return z\n", n + 1);
        for k in 1..=n {
            src += &format!("block{}: cold\n  e{k} = landingpad\n  jump block99(e{k})\n", 100 + k);
        }
        src + "block99(e: i64): cold\n  m = call @drop(p)\n  n = call @drop(q)\n  l = call @drop(u)\n  o = iadd m, n\n  o1 = iadd o, l\n  o2 = iadd o1, e\n  return o2\n}\n"
    }

    #[test]
    fn store_backs_that_agree_are_shared_by_the_edges_of_a_cleanup() {
        for (n, grow, stores) in [
            // Under the limit every edge has its own.
            (3, false, 27),
            // Three slots of three fields, once.
            (4, false, 9),
            // The field that changes between the calls stays on its edge.
            (4, true, 8 + 4),
        ] {
            let (before, after, id) = scalarize(&cleanup_heavy(n, grow));
            let f = after.body(id).unwrap();
            let count = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
            assert_eq!(count, stores, "{n} {grow}\n{f}");
            for at in 0..=n as i64 + 1 {
                let args = [Val::i64(11), Val::i64(5), Val::i64(at)];
                let (a, b) = (run_outcome(&before, id, &args, 1000), run_outcome(&after, id, &args, 1000));
                assert_eq!(a.result.unwrap(), b.result.unwrap(), "{n} {grow} {at}\n{f}");
            }
        }
    }

    #[test]
    fn store_backs_are_not_shared_with_an_edge_that_stores_something_else() {
        // The first call unwinds before the locals are written, and its
        // pad fills them with something else.
        let mut fill = String::new();
        for k in 0..3 {
            fill += &format!("  f{k} = stack_addr ss{k}\n  store ex, f{k}\n  store ex, f{k}+8\n  store ex, f{k}+16\n");
        }
        let first = format!(
            "  k = iconst.i64 99\n  c = icmp eq at, k\n  w = uext.i64 c\n  call @g(w)\n  invoke block50, catch block51\nblock51: cold\n  ex = landingpad\n{fill}  jump block99(ex)\nblock50:\n"
        );
        let early = cleanup_heavy(3, false)
            .replace("at: i64):\n", &format!("at: i64):\n{first}"))
            .replace("call @drop(p)", "call @drop(p9)")
            .replace("call @drop(q)", "call @drop(q9)")
            .replace("call @drop(u)", "call @drop(u9)")
            .replace("block99(e: i64): cold\n", "block99(e: i64): cold\n  p9 = stack_addr ss0\n  q9 = stack_addr ss1\n  u9 = stack_addr ss2\n");
        let (before, after, id) = scalarize(&early);
        let f = after.body(id).unwrap();
        let count = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
        assert_eq!(count, 9 + 9, "{f}");
        for at in [0, 1, 3, 4, 99] {
            let args = [Val::i64(11), Val::i64(5), Val::i64(at)];
            let (a, b) = (run_outcome(&before, id, &args, 1000), run_outcome(&after, id, &args, 1000));
            assert_eq!(a.result.unwrap(), b.result.unwrap(), "{at}\n{f}");
        }
    }

    #[test]
    fn expanded_memop_chunks_claim_alignment_only_where_it_holds() {
        // ss0 holds one byte at +1, so the 16-byte copy out of it is cut
        // there: its chunks start at +1, +2, +10 and +14 of an 8-aligned
        // slot. The copy from a plain pointer has no alignment at all.
        let mut module = forge_ir::parse::parse_module(r#"
func @f(i64, i64) export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64, v1: i64):
  p = stack_addr ss0
  b = iconst.i8 7
  store b, p+1
  q = stack_addr ss1
  n = iconst.i64 16
  memcpy q, p, n
  memcpy q, v1, n
  return
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let rpo: Vec<Block> = crate::util::analyses_rpo(f).rpo().to_vec();
        let an = analyze(f, &rpo, Vec::new(), None);
        assert!(expand_memops(f, &an, false));
        let mut seen = Vec::new();
        for (_, i) in f.layout_insts() {
            let (ty, flags, offset) = match *f.inst(i) {
                InstData::Load { ty, flags, offset, .. } => (ty, flags, offset),
                InstData::Store { flags, offset, value, .. } => (f.value_type(value), flags, offset),
                _ => continue,
            };
            let aligned = flags.contains(MemFlags::ALIGNED);
            assert!(!aligned || i64::from(offset) % i64::from(ty.bytes()) == 0, "{ty} at {offset} claims aligned:\n{f}");
            seen.push((ty, aligned, offset));
        }
        // The word at the start of the 8-aligned slot stays aligned...
        assert!(seen.contains(&(Type::I64, true, 0)), "{seen:?}\n{f}");
        // ... the chunks cut at +1 do not, and neither does the load of `v1`.
        assert!(seen.contains(&(Type::I64, false, 2)), "{seen:?}\n{f}");
        assert!(seen.contains(&(Type::I32, false, 10)), "{seen:?}\n{f}");
        assert!(seen.contains(&(Type::I64, false, 0)), "{seen:?}\n{f}");
    }

    #[test]
    fn expanded_v256_chunks_claim_alignment_only_where_it_holds() {
        // ss0 is accessed as two `v256`, so the 64-byte operations on it move
        // as `v256` chunks. A chunk is `aligned` only on a 32-aligned slot at
        // a multiple of 32: not on the 8-aligned ss1, not at +16 of the
        // 32-aligned ss2, and not through the plain pointer `p`.
        let mut module = forge_ir::parse::parse_module(r#"
func @f(v256, i64) export {
  ss0 = slot 64 align 32
  ss1 = slot 64 align 8
  ss2 = slot 96 align 32
block0(a: v256, p: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  n = iconst.i64 64
  z = iconst.i8 0
  x = load.v256 notrap readonly p0
  y = load.v256 notrap readonly p0+32
  memset p0, z, n
  memcpy p1, p0, n
  memcpy p0, p, n
  k = iconst.i64 16
  q = iadd p2, k
  memcpy q, p0, n
  return
}
"#).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let rpo: Vec<Block> = crate::util::analyses_rpo(f).rpo().to_vec();
        let an = analyze(f, &rpo, Vec::new(), None);
        assert!(expand_memops(f, &an, false));
        let mut p0 = None;
        let mut aligned_chunks = 0;
        let mut chunks = 0;
        for (_, i) in f.layout_insts() {
            let (ty, flags, addr, offset) = match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => (ty, flags, addr, offset),
                InstData::Store { flags, value, addr, offset } => (f.value_type(value), flags, addr, offset),
                _ => continue,
            };
            // The two loads the function starts with give ss0's address.
            if flags.contains(MemFlags::READONLY) {
                p0 = Some(addr);
                continue;
            }
            assert_eq!(ty, Type::V256, "{f}");
            assert!(flags.contains(MemFlags::NOTRAP), "{f}");
            let on_ss0 = Some(addr) == p0;
            assert_eq!(flags.contains(MemFlags::ALIGNED), on_ss0, "v256 at {addr}+{offset}:\n{f}");
            chunks += 1;
            aligned_chunks += usize::from(on_ss0);
        }
        // Two stores for the memset, two loads and two stores per copy; the
        // memset, the loads of two copies and the stores of one are on ss0.
        assert_eq!((chunks, aligned_chunks), (14, 8), "{f}");
    }

    #[test]
    fn removes_unreachable_predecessor_with_slots() {
        let mut module = forge_ir::parse::parse_module(
            r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1
  jump block2
block1:
  jump block2
block2:
  v2 = load.i64 v1
  return v2
}
"#,
        ).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let dead = f.layout[1];
        assert!(sroa(f));
        assert!(!f.layout.contains(&dead));
        forge_ir::verify::verify_function(f, Some(&module.decls)).unwrap();
        assert!(!sroa(f));
    }

    #[test]
    fn loop_piecewise_full_overwrite_and_lifetime_start_drop_spurious_phis() {
        // 1. All 8 bytes of an i64 slot written inside the loop before the load
        //    (no lifetime marker): must not create a loop-carried PHI.
        let full_src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  z = iconst.i64 0
  jump block1(n, z)
block1(i: i64, acc: i64):
  p = stack_addr ss0
  b0 = trunc.i8 i
  c1 = iconst.i8 1
  b1 = iadd b0, c1
  store notrap stack b0, p
  store notrap stack b1, p+1
  store notrap stack b0, p+2
  store notrap stack b1, p+3
  store notrap stack b0, p+4
  store notrap stack b1, p+5
  store notrap stack b0, p+6
  store notrap stack b1, p+7
  w = load.i64 notrap stack p
  acc2 = iadd acc, w
  one = iconst.i64 1
  i2 = isub i, one
  zero = iconst.i64 0
  more = icmp ne i2, zero
  brif more, block1(i2, acc2), block2(acc2)
block2(res: i64):
  return res
}
"#;
        let (before, after, id) = scalarize(full_src);
        let f = after.body(id).unwrap();
        assert_eq!(f.blocks[f.layout[1].index()].params.len(), 2, "no spurious loop PHI:\n{f}");
        assert_eq!(run_outcome(&before, id, &[Val::i64(4)], 500), run_outcome(&after, id, &[Val::i64(4)], 500));

        // 2. Partial overwrite inside the loop WITH `lifetime.start` also drops the PHI.
        let life_src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  z = iconst.i64 0
  jump block1(n, z)
block1(i: i64, acc: i64):
  lifetime_start ss0
  p = stack_addr ss0
  lo = trunc.i32 i
  store notrap stack lo, p
  w = load.i64 notrap stack p
  lo2 = trunc.i32 w
  w64 = uext.i64 lo2
  acc2 = iadd acc, w64
  one = iconst.i64 1
  i2 = isub i, one
  zero = iconst.i64 0
  more = icmp ne i2, zero
  brif more, block1(i2, acc2), block2(acc2)
block2(res: i64):
  return res
}
"#;
        let (before, after, id) = scalarize(life_src);
        let f = after.body(id).unwrap();
        assert_eq!(f.blocks[f.layout[1].index()].params.len(), 2, "lifetime.start should kill loop PHI:\n{f}");
        assert_eq!(run_outcome(&before, id, &[Val::i64(4)], 500), run_outcome(&after, id, &[Val::i64(4)], 500));

        // 3. Negative: partial overwrite in loop WITHOUT lifetime marker must preserve prior high bytes.
        let partial_src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p0 = stack_addr ss0
  init = iconst.i64 0x1122334400000000
  store notrap stack init, p0
  z = iconst.i64 0
  jump block1(n, z)
block1(i: i64, acc: i64):
  p = stack_addr ss0
  lo = trunc.i32 i
  store notrap stack lo, p
  w = load.i64 notrap stack p
  acc2 = iadd acc, w
  one = iconst.i64 1
  i2 = isub i, one
  zero = iconst.i64 0
  more = icmp ne i2, zero
  brif more, block1(i2, acc2), block2(acc2)
block2(res: i64):
  return res
}
"#;
        let (before, after, id) = scalarize(partial_src);
        let f = after.body(id).unwrap();
        assert_eq!(f.blocks[f.layout[1].index()].params.len(), 3, "partial overwrite must keep loop PHI:\n{f}");
        assert_eq!(run_outcome(&before, id, &[Val::i64(4)], 500), run_outcome(&after, id, &[Val::i64(4)], 500));
    }

    #[test]
    fn promotes_v256_sret_byref_chain_with_scalar_copies_in_loop() {
        // Models a hot loop with 4 chained inlined `_mm256_*` calls where
        // intermediate 32-byte sret/byref slots receive 4x i64 copies (both
        // interleaved and batched, plus a multi-use CSE'd copy across a pure
        // backend intrinsic call), a 2x v128 half-store initialization, and a
        // 4x i64 constant shuffle-mask initialization.
        let src = r#"
func @touch_mem(v256) -> v256 local noinline {
block0(x: v256):
  return x
}
func @f(v256, v128, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
  ss4 = slot 32 align 32
  ss5 = slot 32 align 32
  ss6 = slot 32 align 32
block0(init: v256, half: v128, n: i64):
  p0 = stack_addr ss0
  store notrap init, p0
  p1 = stack_addr ss1
  store notrap half, p1
  store notrap half, p1+16
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  ; Multi-use 4x i64 loads from loop-invariant ss1 (written via 2x v128 in entry)
  k0 = load.i64 notrap aligned p1
  k1 = load.i64 notrap aligned p1+8
  k2 = load.i64 notrap aligned p1+16
  k3 = load.i64 notrap aligned p1+24
  p2 = stack_addr ss2
  store notrap aligned k0, p2
  store notrap aligned k1, p2+8
  store notrap aligned k2, p2+16
  store notrap aligned k3, p2+24
  ; Step 1: load acc from ss0, load key from ss2, add, store to ss3
  acc0 = load.v256 notrap p0
  key0 = load.v256 notrap p2
  s1 = viadd.i32x8 acc0, key0
  p3 = stack_addr ss3
  store notrap s1, p3
  ; Step 2: interleaved 4x i64 copy ss3 -> ss4 (like `__m256i::as_i8x32`)
  p4 = stack_addr ss4
  a0 = load.i64 notrap aligned p3
  store notrap aligned a0, p4
  a1 = load.i64 notrap aligned p3+8
  store notrap aligned a1, p4+8
  a2 = load.i64 notrap aligned p3+16
  store notrap aligned a2, p4+16
  a3 = load.i64 notrap aligned p3+24
  store notrap aligned a3, p4+24
  v4 = load.v256 notrap p4
  ; Step 3: 4x i64 constant store into ss5 (like `_mm256_setr_epi8` mask)
  p5 = stack_addr ss5
  c0 = iconst.i64 0x0102030405060708
  c1 = iconst.i64 0x090a0b0c0d0e0f10
  store notrap c0, p5
  store notrap c1, p5+8
  store notrap c0, p5+16
  store notrap c1, p5+24
  mask = load.v256 notrap p5
  s2_raw = vbxor.i64x4 v4, mask
  s2 = call @touch_mem(s2_raw)
  ; Step 4: reuse k0..k3 into ss6 across the intervening call, then update ss0
  p6 = stack_addr ss6
  store notrap aligned k0, p6
  store notrap aligned k1, p6+8
  store notrap aligned k2, p6+16
  store notrap aligned k3, p6+24
  key1 = load.v256 notrap p6
  s3 = viadd.i32x8 s2, key1
  store notrap s3, p0
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  out = load.v256 notrap p0
  return out
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        let mem_ops = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(mem_ops, 0, "all intermediate V256 sret/byref stack slots must be promoted:\n{f}");
        let init = Val::v256(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00, 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff);
        let half = Val::new(Type::V128, 0x0101_0202_0303_0404_0505_0606_0707_0808);
        for n in [0i64, 1, 4] {
            let args = [init, half, Val::i64(n)];
            let a = run_outcome(&before, id, &args, 10_000);
            let b = run_outcome(&after, id, &args, 10_000);
            assert_eq!(a.result.unwrap(), b.result.unwrap(), "n={n}\n{f}");
        }
    }

    #[test]
    fn non_avx_function_never_gains_v256_from_scalar_32_byte_copies() {
        let src = r#"
func @f(i64, i64) export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(src: i64, dst: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  a0 = load.i64 notrap src
  a1 = load.i64 notrap src+8
  a2 = load.i64 notrap src+16
  a3 = load.i64 notrap src+24
  store notrap a0, p0
  store notrap a1, p0+8
  store notrap a2, p0+16
  store notrap a3, p0+24
  b0 = load.i64 notrap p0
  store notrap b0, p1
  b1 = load.i64 notrap p0+8
  store notrap b1, p1+8
  b2 = load.i64 notrap p0+16
  store notrap b2, p1+16
  b3 = load.i64 notrap p0+24
  store notrap b3, p1+24
  c0 = load.i64 notrap p1
  c1 = load.i64 notrap p1+8
  c2 = load.i64 notrap p1+16
  c3 = load.i64 notrap p1+24
  store notrap c0, dst
  store notrap c1, dst+8
  store notrap c2, dst+16
  store notrap c3, dst+24
  return
}
"#;
        let (_, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        let has_v256 = f.values.iter().any(|v| v.ty == Type::V256)
            || f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V256, .. } | InstData::VConcat { .. } | InstData::VHalf { .. }));
        assert!(!has_v256, "non-AVX function must never gain V256 instructions:\n{f}");
    }

    #[test]
    fn v256_interleaved_overlapping_copy_preserves_semantics() {
        // Interleaved copy where dst overlaps src (+8 bytes on the same slot)
        // produces a repeating 8-byte pattern; coalescing it into a single
        // load.v256 + store.v256 would be unsound.
        let src = r#"
func @f(v256) -> v256 export {
  ss0 = slot 40 align 32
block0(v: v256):
  p = stack_addr ss0
  store notrap v, p
  a0 = load.i64 notrap p
  store notrap a0, p+8
  a1 = load.i64 notrap p+8
  store notrap a1, p+16
  a2 = load.i64 notrap p+16
  store notrap a2, p+24
  a3 = load.i64 notrap p+24
  store notrap a3, p+32
  out = load.v256 notrap p+8
  return out
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let a = run_outcome(&before, id, &[v], 1000);
        let b = run_outcome(&after, id, &[v], 1000);
        assert_eq!(a.result.unwrap(), b.result.unwrap());
    }

    #[test]
    fn v256_coalesce_after_entry_shrink_respects_intervening_store() {
        // Rewriting a 32-byte copy in `entry` shrinks `entry`; subsequent blocks
        // must resolve each entry load's live position so intervening stores
        // after that load are not missed.
        let src = r#"
func @f(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(v: v256, x: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pc = stack_addr ss2
  pd = stack_addr ss3
  store notrap v, pa
  store notrap v, pc
  a0 = load.i64 notrap pa
  a1 = load.i64 notrap pa+8
  a2 = load.i64 notrap pa+16
  a3 = load.i64 notrap pa+24
  store notrap a0, pb
  store notrap a1, pb+8
  store notrap a2, pb+16
  store notrap a3, pb+24
  k0 = load.i64 notrap pc
  store notrap x, pc
  k1 = load.i64 notrap pc+8
  k2 = load.i64 notrap pc+16
  k3 = load.i64 notrap pc+24
  z0 = iconst.i64 0
  z1 = iconst.i64 1
  z2 = iconst.i64 2
  z3 = iconst.i64 3
  jump block1
block1:
  store notrap k0, pd
  store notrap k1, pd+8
  store notrap k2, pd+16
  store notrap k3, pd+24
  r = load.v256 notrap pd
  rb = load.v256 notrap pb
  o = vbxor.i64x4 r, rb
  return o
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let a = run_outcome(&before, id, &[v, Val::i64(0x7777_7777_7777_7777)], 1000);
        let b = run_outcome(&after, id, &[v, Val::i64(0x7777_7777_7777_7777)], 1000);
        assert_eq!(a.result.unwrap(), b.result.unwrap());
    }

    #[test]
    fn wide_copy_coalesce_does_not_sink_loads_across_sync_barrier() {
        for flag in ["notrap", "notrap readonly"] {
            let src = format!(
                r#"
func @f(i64, i64) -> v256, i32 export {{
  ss0 = slot 32 align 32
block0(src: i64, lock: i64):
  w0 = load.i64 {flag} src
  w1 = load.i64 {flag} src+8
  w2 = load.i64 {flag} src+16
  w3 = load.i64 {flag} src+24
  tok = atomic_load.i32 acquire lock
  p = stack_addr ss0
  store notrap stack w0, p
  store notrap stack w1, p+8
  store notrap stack w2, p+16
  store notrap stack w3, p+24
  v = load.v256 notrap stack p
  return v, tok
}}
"#
            );
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            assert!(!sroa(m.bodies[id.index()].as_mut().unwrap()), "must not coalesce across sync barrier ({flag})");
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let src_val = f.blocks[f.layout[0].index()].params[0];
            let insts = f.block_insts(f.layout[0]);
            let acq_pos = insts
                .iter()
                .position(|&i| matches!(*f.inst(i), InstData::AtomicLoad { .. }))
                .expect("acquire load kept");
            assert!(
                !insts[acq_pos + 1..].iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if f.resolve(addr) == src_val)),
                "source load sunk past acquire barrier ({flag}):\n{f}"
            );
        }
    }

    #[test]
    fn v256_coalesce_after_entry_shrink_does_not_panic() {
        // When `entry` shrinks after an earlier coalesced copy and entry loads
        // sit right before the terminator, checking immutability must not index
        // past the end of `entry`.
        let src = r#"
func @f(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(v: v256, x: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  pc = stack_addr ss2
  pd = stack_addr ss3
  store notrap v, pa
  store notrap v, pc
  a0 = load.i64 notrap pa
  a1 = load.i64 notrap pa+8
  a2 = load.i64 notrap pa+16
  a3 = load.i64 notrap pa+24
  store notrap a0, pb
  store notrap a1, pb+8
  store notrap a2, pb+16
  store notrap a3, pb+24
  k0 = load.i64 notrap pc
  k1 = load.i64 notrap pc+8
  k2 = load.i64 notrap pc+16
  k3 = load.i64 notrap pc+24
  jump block1
block1:
  store notrap k0, pd
  store notrap k1, pd+8
  store notrap k2, pd+16
  store notrap k3, pd+24
  r = load.v256 notrap pd
  rb = load.v256 notrap pb
  o = vbxor.i64x4 r, rb
  return o
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let a = run_outcome(&before, id, &[v, Val::i64(5)], 1000);
        let b = run_outcome(&after, id, &[v, Val::i64(5)], 1000);
        assert_eq!(a.result.unwrap(), b.result.unwrap());
    }

    #[test]
    fn expands_and_promotes_256_byte_v256_state_copy() {
        // ChaCha20 4-way AVX2 pattern: 256-byte (`8 x v256`) state copied
        // between stack slots via `memcpy(..., 256)`. Must expand into `v256`
        // ops and promote completely to SSA `v256` with 0 `MemOp`s and 0 stack
        // loads/stores. A non-AVX 256-byte copy must never gain V256.
        let src = r#"
func @chacha_state_avx2(v256, v256) -> v256 export {
  ss0 = slot 256 align 32
  ss1 = slot 256 align 32
block0(a: v256, b: v256):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  c256 = iconst.i64 256
  z = iconst.i8 0
  memset p0, z, c256
  store notrap a, p0
  store notrap b, p0+32
  store notrap a, p0+64
  store notrap b, p0+96
  store notrap a, p0+128
  store notrap b, p0+160
  store notrap a, p0+192
  store notrap b, p0+224
  memcpy p1, p0, c256
  v0 = load.v256 notrap p1
  v1 = load.v256 notrap p1+32
  v2 = load.v256 notrap p1+64
  v3 = load.v256 notrap p1+96
  v4 = load.v256 notrap p1+128
  v5 = load.v256 notrap p1+160
  v6 = load.v256 notrap p1+192
  v7 = load.v256 notrap p1+224
  s0 = viadd.i32x8 v0, v1
  s1 = viadd.i32x8 v2, v3
  s2 = viadd.i32x8 v4, v5
  s3 = viadd.i32x8 v6, v7
  t0 = vbxor.i64x4 s0, s1
  t1 = vbxor.i64x4 s2, s3
  r = viadd.i32x8 t0, t1
  return r
}
func @non_avx_256_copy(i64) -> i64 export {
  ss0 = slot 256 align 8
  ss1 = slot 256 align 8
block0(x: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  c256 = iconst.i64 256
  store notrap x, p0
  memcpy p1, p0, c256
  r = load.i64 notrap p1
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();

        let avx_id = before.decls.func_by_name("chacha_state_avx2").unwrap();
        let plain_id = before.decls.func_by_name("non_avx_256_copy").unwrap();
        assert!(sroa(after.bodies[avx_id.index()].as_mut().unwrap()));
        let _ = sroa(after.bodies[plain_id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();

        let f_avx = after.bodies[avx_id.index()].as_ref().unwrap();
        let memops = f_avx
            .layout_insts()
            .filter(|&(_, i)| matches!(f_avx.inst(i), InstData::MemOp { .. }))
            .count();
        let loads_stores = f_avx
            .layout_insts()
            .filter(|&(_, i)| matches!(f_avx.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(memops, 0, "chacha_state_avx2 must expand 256-byte MemOps:\n{f_avx}");
        assert_eq!(loads_stores, 0, "chacha_state_avx2 must promote all 8 V256 fields to SSA:\n{f_avx}");

        let f_plain = after.bodies[plain_id.index()].as_ref().unwrap();
        let plain_memops = f_plain
            .layout_insts()
            .filter(|&(_, i)| matches!(f_plain.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. }))
            .count();
        // One word and 31 never written: 32 pieces, but a copy outside a
        // loop stays whole (`MAX_WIDE_COPY_PIECES`).
        assert_eq!(plain_memops, 1, "non-AVX 256-byte copy outside a loop must stay whole:\n{f_plain}");
        let plain_has_v256 = f_plain.values.iter().any(|v| v.ty == Type::V256)
            || f_plain.layout_insts().any(|(_, i)| matches!(f_plain.inst(i), InstData::Load { ty: Type::V256, .. } | InstData::VConcat { .. }));
        assert!(!plain_has_v256, "non-AVX function must never gain V256 ops:\n{f_plain}");

        let va = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let vb = Val::v256(0x0a0b_0c0d_0e0f_1011_1213_1415_1617_1819, 0x2a2b_2c2d_2e2f_3031_3233_3435_3637_3839);
        assert_eq!(
            run_outcome(&before, avx_id, &[va, vb], 10_000).result.unwrap(),
            run_outcome(&after, avx_id, &[va, vb], 10_000).result.unwrap(),
        );
        assert_eq!(
            run_outcome(&before, plain_id, &[Val::i64(0x1234_5678_9abc_def0)], 10_000).result.unwrap(),
            run_outcome(&after, plain_id, &[Val::i64(0x1234_5678_9abc_def0)], 10_000).result.unwrap(),
        );
    }

    #[test]
    fn coalesces_v256_split_across_two_slots_holding_same_v256() {
        // Exact `blake3::avx2::hash8` pattern: `v` is stored to temp slot `ss0`
        // and state slot `ss1+128`; CSE/slotfwd reads lane 0 from `ss1+128` and
        // lanes 1..3 from `ss0`, then writes all 4 lanes back to `ss0` before
        // `load.v256 ss0`. Must coalesce directly to `store.v256 v, ss0` and
        // promote away all `load.i64`/`store.i64` so `load.v256` forwards to `v`.
        let src = r#"
func @hash8_split(v256) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 192 align 32
block0(v: v256):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap v, p0
  w1 = load.i64 notrap p0+8
  w2 = load.i64 notrap p0+16
  w3 = load.i64 notrap p0+24
  store notrap v, p1+128
  w0 = load.i64 notrap p1+128
  store notrap w0, p0
  store notrap w1, p0+8
  store notrap w2, p0+16
  store notrap w3, p0+24
  r = load.v256 notrap p0
  s = load.v256 notrap p1+128
  out = vbxor.i64x4 r, s
  return out
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("hash8_split").unwrap();
        assert!(sroa(after.bodies[id.index()].as_mut().unwrap()));
        forge_ir::verify::verify_module(&after).unwrap();

        let f = after.bodies[id.index()].as_ref().unwrap();
        let mem_ops = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(mem_ops, 0, "all split load.i64/store.i64 and v256 slot traffic must promote:\n{f}");
        let v = Val::v256(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, 0x1111_2222_3333_4444_5555_6666_7777_8888);
        assert_eq!(
            run_outcome(&before, id, &[v], 1000).result.unwrap(),
            run_outcome(&after, id, &[v], 1000).result.unwrap(),
        );
    }

    #[test]
    fn v256_origin_invalidated_by_intervening_partial_store() {
        // An intervening `store.i64` overwriting `ss0+8` between `store.v256 v, ss0`
        // and `load.i64 ss0+8` must invalidate `ss0`'s `v256` provenance so
        // `coalesce_wide_copies` never drops the partial overwrite.
        let src = r#"
func @partial_overwrite(v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(v: v256, x: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  store notrap v, p0
  store notrap v, p1
  w0 = load.i64 notrap p1
  store notrap x, p0+8
  w1 = load.i64 notrap p0+8
  w2 = load.i64 notrap p0+16
  w3 = load.i64 notrap p0+24
  store notrap w0, p2
  store notrap w1, p2+8
  store notrap w2, p2+16
  store notrap w3, p2+24
  r = load.v256 notrap p2
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("partial_overwrite").unwrap();
        let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();

        let v = Val::v256(0x0102_0304_0506_0708_1112_1314_1516_1718, 0x2122_2324_2526_2728_3132_3334_3536_3738);
        let x = Val::i64(0xdead_beef_cafe_babe_u64 as i64);
        let expected = run_outcome(&before, id, &[v, x], 1000).result.unwrap();
        let actual = run_outcome(&after, id, &[v, x], 1000).result.unwrap();
        assert_eq!(expected, actual, "intervening partial store must not be overwritten by stale v256 origin");
        assert_ne!(actual, vec![v], "result must reflect x at lane 1, not original v");
    }

    /// `f(a, b)`: fields of `widths` bytes (`i64`/`i32`) of `ss0` set from
    /// `a`, the whole slot copied (`op` of `len` bytes) to `ss1` (twice, in
    /// a loop, with `in_loop`), then folded in order with `b`.
    #[test]
    fn wide_copy_coalesce_respects_ptr32_wrapping_overwrite() {
        let src = r#"
ptr32
func @f(i32) -> v256 export {
  ss0 = slot 32 align 32
block0(p: i32):
  w0 = load.i64 notrap p
  w1 = load.i64 notrap p+8
  w2 = load.i64 notrap p+16
  w3 = load.i64 notrap p+24
  c_neg8 = iconst.i32 0xfffffff8
  c_8 = iconst.i32 8
  q = iadd p, c_neg8
  r = iadd q, c_8
  poison = iconst.i64 0xdeadbeefcafebabe
  store notrap poison, r
  dst = stack_addr ss0
  store notrap stack w0, dst
  store notrap stack w1, dst+8
  store notrap stack w2, dst+16
  store notrap stack w3, dst+24
  v = load.v256 notrap stack dst
  return v
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!sroa(m.bodies[id.index()].as_mut().unwrap()), "wrapped ptr32 store aliases p; must not coalesce");
        forge_ir::verify::verify_module(&m).unwrap();
    }

    fn wide_copy(widths: &[u32], op: &str, len: u32, in_loop: bool) -> String {
        let size: u32 = widths.iter().sum();
        let mut s = format!(
            "func @f(i64, i64) -> i64 export {{\n  ss0 = slot {size} align 8\n  ss1 = slot {size} align 8\nblock0(a: i64, b: i64):\n  p0 = stack_addr ss0\n  p1 = stack_addr ss1\n  s = iconst.i64 0\n"
        );
        let mut off = 0;
        for (i, &w) in widths.iter().enumerate() {
            let t = if w == 8 { "i64" } else { "i32" };
            s += &format!("  c{i} = iconst.i64 {}\n  x{i} = bxor a, c{i}\n", 0x9e37_79b9u64 * (i as u64 + 1));
            if w == 8 {
                s += &format!("  store x{i}, p0+{off}\n");
            } else {
                s += &format!("  t{i} = trunc.{t} x{i}\n  store t{i}, p0+{off}\n");
            }
            off += w;
        }
        s += &format!("  n = iconst.i64 {len}\n");
        if in_loop {
            s += &format!(
                "  jump block1(s)\nblock1(k: i64):\n  {op} p1, p0, n\n  one = iconst.i64 1\n  k1 = iadd k, one\n  two = iconst.i64 2\n  more = icmp ult k1, two\n  brif more, block1(k1), block2\nblock2:\n"
            );
        } else {
            s += &format!("  {op} p1, p0, n\n");
        }
        let mut acc = "s".to_string();
        off = 0;
        for (i, &w) in widths.iter().enumerate() {
            let t = if w == 8 { "i64" } else { "i32" };
            s += &format!("  y{i} = load.{t} p1+{off}\n");
            let y = if w == 8 {
                format!("y{i}")
            } else {
                s += &format!("  z{i} = uext.i64 y{i}\n");
                format!("z{i}")
            };
            s += &format!("  m{i} = imul {acc}, b\n  r{i} = iadd m{i}, {y}\n");
            acc = format!("r{i}");
            off += w;
        }
        s + &format!("  return {acc}\n}}\n")
    }

    fn has_memop(f: &Function) -> bool {
        f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { .. }))
    }

    fn same_outcome(before: &Module, after: &Module, id: FuncId) {
        for (a, b) in [(0, 1), (-1, 3), (0x0123_4567_89ab_cdef, -0x5555_5555_5555_5555), (i64::MIN, 0x10001)] {
            let args = [Val::i64(a), Val::i64(b)];
            assert_eq!(run_outcome(before, id, &args, 10_000).result, run_outcome(after, id, &args, 10_000).result);
        }
    }

    #[test]
    fn promotes_word_state_copied_whole_between_slots() {
        // 32 words (256 bytes), 25 words (200 bytes), and 30 words with a
        // pair of halves (32 pieces), copied in a loop: one load and one
        // store per field.
        let mut halves = vec![8; 30];
        halves.extend([4, 4]);
        for widths in [vec![8; 32], vec![8; 25], halves] {
            for op in ["memcpy", "memmove"] {
                let len = widths.iter().sum();
                let src = wide_copy(&widths, op, len, true);
                let (before, after, id) = scalarize(&src);
                let f = after.body(id).unwrap();
                assert!(!has_memop(f), "{op} of {len} bytes kept:\n{f}");
                assert!(
                    !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. })),
                    "slots kept in memory:\n{f}"
                );
                same_outcome(&before, &after, id);
            }
        }
    }

    #[test]
    fn keeps_wide_copies_of_many_small_fields() {
        // 33 pieces (31 words and two halves), 64 halves: a buffer of small
        // fields stays one copy.
        let mut halves = vec![8; 31];
        halves.extend([4, 4]);
        for widths in [halves, vec![4; 64]] {
            let len = widths.iter().sum();
            let src = wide_copy(&widths, "memcpy", len, true);
            let before = forge_ir::parse::parse_module(&src).unwrap();
            let mut after = before.clone();
            let id = before.decls.func_by_name("f").unwrap();
            sroa(after.bodies[id.index()].as_mut().unwrap());
            forge_ir::verify::verify_module(&after).unwrap();
            let f = after.body(id).unwrap();
            assert!(has_memop(f), "copy of {len} bytes expanded:\n{f}");
            same_outcome(&before, &after, id);
        }
    }

    fn count_insts(f: &Function, pred: impl Fn(&InstData) -> bool) -> usize {
        f.layout_insts().filter(|&(_, i)| pred(f.inst(i))).count()
    }

    fn splat_src(ret: &str, slot: u32, lanes: &[(&str, u32)], tail: &str) -> String {
        let mut body = String::new();
        for (value, off) in lanes {
            body.push_str(&format!("  store notrap aligned {value}, p+{off}\n"));
        }
        format!(
            "func @f(i64, i64) -> {ret} export {{\n  ss0 = slot {slot} align {slot}\nblock0(a: i64, b: i64):\n  m = ineg.i64 a\n  p = stack_addr ss0\n{body}{tail}}}\n"
        )
    }

    /// One 8-byte value stored in every lane of a slot read back whole
    /// (`u64x4::splat(x)` built as `[x; 4]`): a `splat`, and the slot goes.
    #[test]
    fn equal_lane_stores_of_a_vector_slot_become_a_splat() {
        for (ret, bytes, shape) in [("v256", 32u32, VecShape::I64x4), ("v512", 64, VecShape::I64x8)] {
            let lanes: Vec<_> = (0..bytes / 8).map(|k| ("m", 8 * k)).collect();
            let load = format!("  v = load.{ret} notrap p\n  return v\n");
            let (before, after, id) = scalarize(&splat_src(ret, bytes, &lanes, &load));
            let f = after.body(id).unwrap();
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: s, .. } if *s == shape)), 1, "{f}");
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::StackAddr { .. })), 0, "{f}");
            same_outcome(&before, &after, id);
        }
    }

    /// 4-byte lanes, and floats: the lane shape follows the stored type.
    #[test]
    fn equal_float_and_word_lane_stores_become_a_splat_of_their_shape() {
        let src = r#"
func @f(f32, i32) -> v256, v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(x: f32, y: i32):
  p = stack_addr ss0
  q = stack_addr ss1
  store notrap x, p
  store notrap y, q
  store notrap x, p+4
  store notrap y, q+4
  store notrap x, p+8
  store notrap y, q+8
  store notrap x, p+12
  store notrap y, q+12
  store notrap x, p+16
  store notrap y, q+16
  store notrap x, p+20
  store notrap y, q+20
  store notrap x, p+24
  store notrap y, q+24
  store notrap x, p+28
  store notrap y, q+28
  v = load.v256 notrap p
  w = load.v256 notrap q
  return v, w
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        for shape in [VecShape::F32x8, VecShape::I32x8] {
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: s, .. } if *s == shape)), 1, "{shape:?}:\n{f}");
        }
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        for args in [[Val::f32(-1.5), Val::i32(7)], [Val::f32(f32::NAN), Val::i32(-1)]] {
            assert_eq!(run_outcome(&before, id, &args, 1000).result, run_outcome(&after, id, &args, 1000).result);
        }
    }

    /// No `splat` where the lanes differ, where something in between reads
    /// the range half-written or calls out, or where a lane is written
    /// again before the vector is read (that store stays after the splat).
    #[test]
    fn splat_needs_one_value_in_every_lane_and_nothing_in_between() {
        let load = "  v = load.v256 notrap p\n  return v\n";
        let quad = |l: [&'static str; 4]| [(l[0], 0), (l[1], 8), (l[2], 16), (l[3], 24)];
        let cases = [
            (splat_src("v256", 32, &quad(["m", "m", "b", "m"]), load), 0),
            (
                splat_src("v256", 32, &quad(["m", "m", "m", "m"])[..2], "  h = load.i64 notrap p+8\n  store notrap aligned h, p+16\n  store notrap aligned m, p+24\n  v = load.v256 notrap p\n  return v\n"),
                0,
            ),
            (splat_src("v256", 32, &quad(["m", "m", "m", "m"]), "  store notrap aligned b, p+8\n  v = load.v256 notrap p\n  return v\n"), 1),
        ];
        for (src, splats) in cases {
            let before = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&before).unwrap();
            let mut after = before.clone();
            let id = before.decls.func_by_name("f").unwrap();
            let _ = sroa(after.bodies[id.index()].as_mut().unwrap());
            forge_ir::verify::verify_module(&after).unwrap();
            let f = after.body(id).unwrap();
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { .. })), splats, "{f}");
            same_outcome(&before, &after, id);
        }
        let call = r#"
decl @g(i64) import
func @f(i64, i64) -> v256 export {
  ss0 = slot 32 align 32
block0(a: i64, b: i64):
  p = stack_addr ss0
  store notrap aligned a, p
  store notrap aligned a, p+8
  call @g(b)
  store notrap aligned a, p+16
  store notrap aligned a, p+24
  v = load.v256 notrap p
  return v
}
"#;
        let mut m = forge_ir::parse::parse_module(call).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let _ = sroa(m.bodies[id.index()].as_mut().unwrap());
        let f = m.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { .. })), 0, "{f}");
    }

    /// `_mm512_castsi128_si512` stores its `__m128i` and zero quarters: one
    /// `v512` store of the parts joined, and the slot goes.
    #[test]
    fn coalesces_interleaved_wide_copies_and_const_stores_across_disjoint_stores() {
        // Interleaved copies into two disjoint v256 slots coalesce across rounds.
        let src = r#"
func @f(i64, i64) -> v256, v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(p: i64, q: i64):
  d0 = stack_addr ss0
  d1 = stack_addr ss1
  a0 = load.i64 notrap p
  store notrap stack a0, d0
  b0 = load.i64 notrap q
  store notrap stack b0, d1
  a1 = load.i64 notrap p+8
  store notrap stack a1, d0+8
  b1 = load.i64 notrap q+8
  store notrap stack b1, d1+8
  a2 = load.i64 notrap p+16
  store notrap stack a2, d0+16
  b2 = load.i64 notrap q+16
  store notrap stack b2, d1+16
  a3 = load.i64 notrap p+24
  store notrap stack a3, d0+24
  b3 = load.i64 notrap q+24
  store notrap stack b3, d1+24
  v0 = load.v256 notrap stack d0
  v1 = load.v256 notrap stack d1
  return v0, v1
}
"#;
        let (_, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { ty: Type::V256, .. })), 2, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Store { .. })), 0, "{f}");

        // Interleaved constant stores into two disjoint v256 slots also coalesce.
        let csrc = r#"
func @f() -> v256, v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0:
  d0 = stack_addr ss0
  d1 = stack_addr ss1
  k0 = iconst.i64 1
  k1 = iconst.i64 2
  store notrap stack k0, d0
  store notrap stack k1, d1
  store notrap stack k0, d0+8
  store notrap stack k1, d1+8
  store notrap stack k0, d0+16
  store notrap stack k1, d1+16
  store notrap stack k0, d0+24
  store notrap stack k1, d1+24
  v0 = load.v256 notrap stack d0
  v1 = load.v256 notrap stack d1
  return v0, v1
}
"#;
        let (cbefore, cafter, cid) = scalarize(csrc);
        let cf = cafter.body(cid).unwrap();
        assert_eq!(count_insts(cf, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{cf}");
        assert_eq!(run_outcome(&cbefore, cid, &[], 100), run_outcome(&cafter, cid, &[], 100));
    }

    #[test]
    fn v512_written_in_vector_parts_is_one_store_of_their_concatenation() {
        let src = r#"
func @f(i64, i64) -> v512 export {
  ss0 = slot 64 align 64
block0(a: i64, b: i64):
  x = splat.i64x2 a
  y = splat.i64x4 b
  z = vconst 0x0, 0x0
  p = stack_addr ss0
  store notrap x, p
  store notrap z, p+16
  store notrap y, p+32
  v = load.v512 notrap p
  return v
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::VConcat { .. })), 2, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        same_outcome(&before, &after, id);
    }

    /// A 64-byte copy in 8-byte words between slots of a function with a
    /// `v512` access (`ptr::read_unaligned::<__m512i>` compiled without
    /// AVX512F) is one `v512` copy, and both slots are promoted.
    #[test]
    fn v512_copied_in_words_between_slots_is_promoted() {
        let mut src = String::from("func @f(i64, i64) -> v512 export {\n  ss0 = slot 64 align 64\n  ss1 = slot 64 align 64\nblock0(a: i64, b: i64):\n  x = splat.i64x8 a\n  y = insertlane.i64x8 x, b, 5\n  p = stack_addr ss0\n  q = stack_addr ss1\n  store notrap y, p\n");
        for k in 0..8 {
            src.push_str(&format!("  w{k} = load.i64 notrap p+{}\n  store notrap w{k}, q+{}\n", 8 * k, 8 * k));
        }
        src.push_str("  v = load.v512 notrap q\n  return v\n}\n");
        let (before, after, id) = scalarize(&src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::StackAddr { .. })), 0, "{f}");
        same_outcome(&before, &after, id);
    }

    #[test]
    fn splits_slot_to_slot_wide_exit_copy_for_loop_fields() {
        // A loop updates 4 `i32` fields of `ss0`, then copies `ss0` to a
        // temporary `ss1` in two `i64` words at loop exit before returning the
        // fields. Splitting the slot-to-slot exit copy lets SROA promote `ss0`
        // as four `i32` loop-carried params instead of packed `i64` params.
        let src = r#"
func @f(i32, i32, i32) -> i32 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 4
block0(a: i32, b: i32, n: i32):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap a, p0
  store notrap b, p0+4
  store notrap a, p0+8
  store notrap b, p0+12
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  x0 = load.i32 notrap p0
  x1 = load.i32 notrap p0+4
  x2 = load.i32 notrap p0+8
  x3 = load.i32 notrap p0+12
  y0 = iadd x0, x1
  y1 = bxor x1, x2
  y2 = iadd x2, x3
  y3 = bxor x3, y0
  store notrap y0, p0
  store notrap y1, p0+4
  store notrap y2, p0+8
  store notrap y3, p0+12
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  w0 = load.i64 notrap p0
  store notrap w0, p1
  w1 = load.i64 notrap p0+8
  store notrap w1, p1+8
  r0 = load.i32 notrap p1
  r1 = load.i32 notrap p1+4
  r2 = load.i32 notrap p1+8
  r3 = load.i32 notrap p1+12
  s0 = iadd r0, r1
  s1 = iadd r2, r3
  r = iadd s0, s1
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        sroa(after.bodies[id.index()].as_mut().unwrap());
        forge_ir::verify::verify_module(&after).unwrap();
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        let hdr = f.layout[1];
        assert!(
            f.block_params(hdr).iter().all(|&v| f.value_type(v) == Type::I32),
            "expected all i32 loop-carried params, no packed i64:\n{f}"
        );
        for (a, b, n) in [(1, 2, 0), (1, 2, 1), (0x1234_5678, 0x9abc_def0u32 as i32, 6)] {
            let args = [
                forge_interp::Val::new(Type::I32, (a as u32) as u128),
                forge_interp::Val::new(Type::I32, (b as u32) as u128),
                forge_interp::Val::new(Type::I32, n as u128),
            ];
            forge_interp::check_refines(
                &forge_interp::run_outcome(&before, id, &args, 50_000),
                &forge_interp::run_outcome(&after, id, &args, 50_000),
            )
            .unwrap();
        }
    }

    #[test]
    fn keeps_straight_line_wide_copies_whole() {
        // The same states moved once, outside a loop (a large value going
        // from one temporary to the next): one copy, not 32 registers.
        let mut halves = vec![8; 30];
        halves.extend([4, 4]);
        for widths in [vec![8; 32], vec![8; 25], halves] {
            for op in ["memcpy", "memmove"] {
                let len = widths.iter().sum();
                let src = wide_copy(&widths, op, len, false);
                let before = forge_ir::parse::parse_module(&src).unwrap();
                let mut after = before.clone();
                let id = before.decls.func_by_name("f").unwrap();
                sroa(after.bodies[id.index()].as_mut().unwrap());
                forge_ir::verify::verify_module(&after).unwrap();
                let f = after.body(id).unwrap();
                assert!(has_memop(f), "{op} of {len} bytes expanded:\n{f}");
                same_outcome(&before, &after, id);
            }
        }
    }

    /// Expanding a copy from an escaped stack slot written with a narrow field
    /// right before the copy aligns the copy cuts to the narrow store so we do
    /// not emit an overlapping 8-byte load (STLF stall) and CSE/DCE can forward
    /// the field and drop trailing padding.
    #[test]
    fn splits_f32_backed_i64_copies_outside_loops() {
        // `[f32; 2]` copied via a single-use `i64` load/store to `sret` outside any loop
        // splits into two `f32` stores with zero `bitcast`/`bor`.
        let src = r#"
data @out local data align 4 = "\00\00\00\00\00\00\00\00"
func @f(f32, f32) export {
  ss0 = slot 8 align 4
block0(x: f32, y: f32):
  p = stack_addr ss0
  store notrap stack x, p
  store notrap stack y, p+4
  w = load.i64 notrap stack p
  out = symbol_addr @out
  store notrap w, out
  return
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Unary { op: UnaryOp::Bitcast, .. })), 0, "{f}");
        assert_eq!(
            count_insts(f, |d| matches!(d, InstData::Store { value, .. } if f.value_type(*value) == Type::F32)),
            2,
            "{f}"
        );
        let args = [Val::f32(-0.0), Val::f32(f32::from_bits(0x7fc0_1234))];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));

        // Negative: plain `[i32; 2]` copy outside any loop stays a single `i64` store.
        let int_src = r#"
func @f(i64, i32, i32) export {
  ss0 = slot 8 align 4
block0(out: i64, x: i32, y: i32):
  p = stack_addr ss0
  store notrap stack x, p
  store notrap stack y, p+4
  w = load.i64 notrap stack p
  store notrap w, out
  return
}
"#;
        let (_, after_int, id_int) = scalarize(int_src);
        let fi = after_int.body(id_int).unwrap();
        assert_eq!(
            count_insts(fi, |d| matches!(d, InstData::Store { value, .. } if fi.value_type(*value) == Type::I64)),
            1,
            "plain i32 pair outside loops should stay one i64 store:\n{fi}"
        );
    }

    #[test]
    fn copy_from_escaped_slot_with_narrow_store_aligns_cuts() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
decl @escape(i64) import
func @f(i64, i64, i8, i8) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(a: i64, b: i64, flag: i8, slow: i8):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  one = iconst.i64 1
  store notrap aligned one, p0
  store notrap aligned a, p0+8
  store notrap aligned b, p0+16
  store notrap aligned flag, p0+24
  n32 = iconst.i64 32
  memcpy p1, p0, n32
  brif slow, block1, block2
block1:
  call @escape(p0)
  jump block2
block2:
  x = load.i64 notrap aligned p1+8
  y = load.i8 notrap aligned p1+24
  y64 = uext.i64 y
  r = iadd x, y64
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["sroa", "cse", "dce"], after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap();
        let ir = forge_ir::print::function_to_string(after.body(id).unwrap(), Some(&after.decls));
        assert!(!ir.contains("load.i64") && !ir.contains("load.i8"), "expected CSE forwarding & dead padding DCE:\n{ir}");
        for (a, b, flag) in [(10u64, 20u64, 0u8), (100, 200, 1)] {
            let args = [Val::u64(a), Val::u64(b), Val::i8(flag as i8), Val::i8(0)];
            check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&after, id, &args, 100)).unwrap();
        }
    }

    /// Even when the narrow store to an escaped stack slot happens in a
    /// predecessor block (e.g. a fast path before merging with a slow-path
    /// call), expanding the copy in the merge block still aligns its cut to
    /// the narrow store so we emit `load.i8` instead of an STLF-stalling
    /// overlapping `load.i64`.
    #[test]
    fn copy_from_escaped_slot_with_predecessor_narrow_store_aligns_cuts() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
decl @fill_slow(i64) import
func @f(i64, i64, i8, i8) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 32 align 8
block0(a: i64, b: i64, flag: i8, slow: i8):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  brif slow, block2, block1
block1:
  one = iconst.i64 1
  store notrap aligned one, p0
  store notrap aligned a, p0+8
  store notrap aligned b, p0+16
  store notrap aligned flag, p0+24
  jump block3
block2:
  call @fill_slow(p0)
  jump block3
block3:
  n32 = iconst.i64 32
  memcpy p1, p0, n32
  x = load.i64 notrap aligned p1+8
  y = load.i8 notrap aligned p1+24
  y64 = uext.i64 y
  r = iadd x, y64
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["sroa", "dce"], after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap();
        let ir = forge_ir::print::function_to_string(after.body(id).unwrap(), Some(&after.decls));
        assert!(ir.contains("load.i8 notrap aligned") && !ir.contains("load.i64 notrap aligned v0+24"), "expected 1-byte load at +24, not 8-byte STLF load:\n{ir}");
        for (a, b, flag) in [(10u64, 20u64, 0u8), (100, 200, 1)] {
            let args = [Val::u64(a), Val::u64(b), Val::i8(flag as i8), Val::i8(0)];
            check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&after, id, &args, 100)).unwrap();
        }
    }

    /// Do not align copy cuts to a narrow store in an escaped source slot when
    /// `dst` reads the enclosing range as a wider scalar (e.g. a packed
    /// `Option<[u8; 4]>` read as `i64`), which would force SROA to reassemble
    /// the wider scalar via shifts and ORs.
    #[test]
    fn copy_from_escaped_slot_does_not_split_wider_dst_access() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
decl @escape(i64) import
func @f(i32, i8, i8) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(lo: i32, hi: i8, slow: i8):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  brif slow, block1, block2
block1:
  call @escape(p0)
  jump block3
block2:
  store notrap aligned lo, p0
  store notrap aligned hi, p0+4
  jump block3
block3:
  n8 = iconst.i64 8
  memcpy p1, p0, n8
  v = load.i64 notrap aligned p1
  return v
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["sroa", "dce"], after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap();
        let ir = forge_ir::print::function_to_string(after.body(id).unwrap(), Some(&after.decls));
        assert!(ir.contains("load.i64 notrap aligned") && !ir.contains("ishl"), "expected single i64 copy without shift/OR reassembly:\n{ir}");
        for (lo, hi) in [(0x1234_5678u32, 0x9au8), (0, 1)] {
            let args = [Val::i32(lo as i32), Val::i8(hi as i8), Val::i8(0)];
            check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&after, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn keeps_large_scalar_loop_copy_to_external_memory_in_slot() {
        // An 80-byte (10 x i64) scalar slot copied to an external pointer inside
        // a loop should keep its `memcpy` rather than expanding into 10 scalar
        // loads/stores and 10 loop-carried block parameters.
        let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 80 align 8
block0(dst: i64, n: i64):
  p = stack_addr ss0
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c80 = iconst.i64 80
  store notrap c0, p
  store notrap c1, p+8
  store notrap c0, p+16
  store notrap c1, p+24
  store notrap c0, p+32
  store notrap c1, p+40
  store notrap c0, p+48
  store notrap c1, p+56
  store notrap c0, p+64
  store notrap c1, p+72
  jump block1(c0)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  memcpy dst, p, c80
  a = load.i64 notrap p
  b = load.i64 notrap p+8
  store notrap b, p
  store notrap a, p+8
  i2 = iadd i, c1
  jump block1(i2)
block3:
  r = load.i64 notrap p
  return r
}
"#;
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["sroa", "dce"], after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap();
        let f = after.body(id).unwrap();
        assert!(has_memop(f), "expected 80-byte external loop memcpy to remain unexpanded:\n{f}");
        assert!(f.block_params(f.layout[1]).len() <= 2, "expected loop header not to gain 10 scalar params:\n{f}");
    }

    #[test]
    fn expands_const_memset_on_v512_slot() {
        for byte in [0u8, 0x5a, 0xff] {
            let src = format!(
                r#"
func @f(v512, i8) -> v512 export {{
  ss0 = slot 64 align 64
block0(x: v512, cond: i8):
  p = stack_addr ss0
  n = iconst.i64 64
  b = iconst.i8 {byte}
  memset p, b, n
  brif cond, block1, block2
block1:
  store notrap x, p
  jump block2
block2:
  r = load.v512 notrap p
  return r
}}
"#
            );
            let (before, after, id) = scalarize(&src);
            let f = after.body(id).unwrap();
            assert!(!has_memop(f), "expected v512 memset to be expanded:\n{f}");
            assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
            let x = Val::v512([
                0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
                0x1111_2222_3333_4444_5555_6666_7777_8888,
                0xdead_beef_cafe_f00d_0bad_f00d_feed_face,
                0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000,
            ]);
            let expected_fill = {
                let q = u128::from_le_bytes([byte; 16]);
                Val::v512([q, q, q, q])
            };
            for cond in [0i8, 1] {
                let args = [x, Val::i8(cond)];
                let b_out = run_outcome(&before, id, &args, 100);
                let a_out = run_outcome(&after, id, &args, 100);
                assert_eq!(b_out, a_out);
                let want = if cond == 0 { expected_fill } else { x };
                assert_eq!(a_out.result, Ok(vec![want]));
            }
        }
    }

    #[test]
    fn expands_dynamic_memset_on_v512_slot() {
        let src = r#"
func @f(i8) -> v512 export {
  ss0 = slot 64 align 64
block0(b: i8):
  p = stack_addr ss0
  n = iconst.i64 64
  memset p, b, n
  r = load.v512 notrap p
  return r
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert!(!has_memop(f), "expected dynamic memset on v512 slot to be expanded:\n{f}");
        for byte in [0u8, 0x42, 0xff] {
            let args = [Val::i8(byte as i8)];
            let b_out = run_outcome(&before, id, &args, 100);
            let a_out = run_outcome(&after, id, &args, 100);
            assert_eq!(b_out, a_out);
            let q = u128::from_le_bytes([byte; 16]);
            assert_eq!(a_out.result, Ok(vec![Val::v512([q, q, q, q])]));
        }
    }

    #[test]
    fn expands_multi_v512_const_memset_and_preserves_alignment() {
        let src = r#"
func @f(i64) -> v512, v512 export {
  ss0 = slot 128 align 64
  ss1 = slot 128 align 16
block0(flag: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  n = iconst.i64 128
  b = iconst.i8 42
  memset p0, b, n
  memset p1, b, n
  a0 = load.v512 notrap p0
  a1 = load.v512 notrap p0+64
  b0 = load.v512 notrap p1
  b1 = load.v512 notrap p1+64
  c = icmp eq flag, flag
  brif c, block1, block2
block1:
  return a0, b1
block2:
  return a1, b0
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert!(!has_memop(f), "expected 128-byte v512 memsets to be expanded:\n{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        let args = [Val::i64(1)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));
    }

    #[test]
    fn expands_const_memset_on_escaped_v512_slot_with_alignment_flags() {
        let src = r#"
decl @sink(i64) import
func @f(i8) -> v512 export {
  ss0 = slot 64 align 64
  ss1 = slot 64 align 16
block0(cond: i8):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  n = iconst.i64 64
  b = iconst.i8 171
  memset p0, b, n
  memset p1, b, n
  v0 = load.v512 notrap p0
  v1 = load.v512 notrap p1
  brif cond, block1, block2
block1:
  call @sink(p0)
  call @sink(p1)
  return v0
block2:
  return v1
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert!(!has_memop(f), "expected v512 memsets before escape to be expanded:\n{f}");
        let mut saw_ss0 = false;
        let mut saw_ss1 = false;
        for (_, i) in f.layout_insts() {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i)
                && f.value_type(value) == Type::V512
                && offset == 0
                && let Some(&InstData::StackAddr { slot, offset: 0 }) = f.value_inst_data(f.resolve(addr))
            {
                if slot.index() == 0 {
                    assert!(flags.contains(MemFlags::ALIGNED), "expected aligned v512 store to 64-byte aligned slot:\n{f}");
                    saw_ss0 = true;
                } else if slot.index() == 1 {
                    assert!(!flags.contains(MemFlags::ALIGNED), "expected unaligned v512 store to 16-byte aligned slot:\n{f}");
                    saw_ss1 = true;
                }
            }
        }
        assert!(saw_ss0 && saw_ss1, "expected v512 store-backs to both escaped slots:\n{f}");
        let args = [Val::i8(0)];
        let b_out = run_outcome(&before, id, &args, 100);
        let a_out = run_outcome(&after, id, &args, 100);
        assert_eq!(b_out, a_out);
        let q = u128::from_le_bytes([171u8; 16]);
        assert_eq!(a_out.result, Ok(vec![Val::v512([q, q, q, q])]));
    }

    #[test]
    fn coalesces_v128_copies_splats_and_keeps_byte_slots_promoted() {
        // 1. `[f32; 4]` copied via two `i64` chunks into a `v128`-read slot
        //    coalesces to `v128` and promotes directly to `insertlane.f32x4`.
        let cast_src = r#"
func @f(f32, f32, f32, f32) -> v128 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 1
block0(a: f32, b: f32, c: f32, d: f32):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap stack a, p0
  store notrap stack b, p0+4
  store notrap stack c, p0+8
  store notrap stack d, p0+12
  w0 = load.i64 notrap p0
  store notrap stack w0, p1
  w1 = load.i64 notrap p0+8
  store notrap stack w1, p1+8
  v = load.v128 notrap stack p1
  return v
}
"#;
        let (before, after, id) = scalarize(cast_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Unary { op: UnaryOp::Bitcast, .. })), 0, "{f}");
        assert!(count_insts(f, |d| matches!(d, InstData::InsertLane { shape: VecShape::F32x4, .. })) >= 1, "{f}");
        let args = [Val::f32(1.25), Val::f32(-0.0), Val::f32(f32::INFINITY), Val::f32(f32::from_bits(0x7fc0_00ab))];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));

        // 2. Uniform `[x; 4]` copied via two `i64` chunks joins into one `splat.f32x4`.
        let splat_src = r#"
func @f(f32) -> v128 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 1
block0(x: f32):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap stack x, p0
  store notrap stack x, p0+4
  store notrap stack x, p0+8
  store notrap stack x, p0+12
  w0 = load.i64 notrap p0
  store notrap stack w0, p1
  w1 = load.i64 notrap p0+8
  store notrap stack w1, p1+8
  v = load.v128 notrap stack p1
  return v
}
"#;
        let (before, after, id) = scalarize(splat_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: VecShape::F32x4, .. })), 1, "{f}");
        let args = [Val::f32(-3.5)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));

        // 3. Negative (promotability guard): a byte-filled `[u8; 16]` slot copied via
        //    two `i64` chunks into a `v128` slot must stay promoted (not widened onto
        //    `ss0`, where `i8` lanes would block `V128` promotion).
        let byte_src = r#"
func @f(i8, i8) -> v128 export {
  ss0 = slot 16 align 1
  ss1 = slot 16 align 1
block0(a: i8, b: i8):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap stack a, p0
  store notrap stack b, p0+1
  store notrap stack a, p0+2
  store notrap stack b, p0+3
  store notrap stack a, p0+4
  store notrap stack b, p0+5
  store notrap stack a, p0+6
  store notrap stack b, p0+7
  store notrap stack a, p0+8
  store notrap stack b, p0+9
  store notrap stack a, p0+10
  store notrap stack b, p0+11
  store notrap stack a, p0+12
  store notrap stack b, p0+13
  store notrap stack a, p0+14
  store notrap stack b, p0+15
  w0 = load.i64 notrap p0
  store notrap stack w0, p1
  w1 = load.i64 notrap p0+8
  store notrap stack w1, p1+8
  v = load.v128 notrap stack p1
  return v
}
"#;
        let (before, after, id) = scalarize(byte_src);
        let f = after.body(id).unwrap();
        assert_eq!(
            count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })),
            0,
            "byte-filled slot must remain promoted:\n{f}"
        );
        let args = [Val::i8(0x12), Val::i8(0x34)];
        assert_eq!(run_outcome(&before, id, &args, 100), run_outcome(&after, id, &args, 100));

        // 4. Negative (non-SIMD soundness): without an existing `v128` access,
        //    no `v128` instructions are introduced.
        let scalar_src = r#"
func @f(f32) -> f32 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 4
block0(x: f32):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store notrap stack x, p0
  store notrap stack x, p0+4
  store notrap stack x, p0+8
  store notrap stack x, p0+12
  w0 = load.i64 notrap p0
  store notrap stack w0, p1
  w1 = load.i64 notrap p0+8
  store notrap stack w1, p1+8
  r = load.f32 notrap stack p1+12
  return r
}
"#;
        let (before, after, id) = scalarize(scalar_src);
        let f = after.body(id).unwrap();
        assert!(!f.values.iter().any(|v| v.ty == Type::V128), "unexpected v128 in scalar function:\n{f}");
        assert_eq!(run_outcome(&before, id, &[Val::f32(2.5)], 100), run_outcome(&after, id, &[Val::f32(2.5)], 100));
    }

    #[test]
    fn coalesces_narrow_i8_and_i16_v128_constants_and_splats() {
        // 1. 16x `store.i8` constant LUT into a v128-read slot becomes one `vconst`.
        let lut_src = r#"
func @f() -> v128 export {
  ss0 = slot 16 align 16
block0:
  p = stack_addr ss0
  c0 = iconst.i8 0
  c1 = iconst.i8 1
  c2 = iconst.i8 2
  c3 = iconst.i8 3
  c4 = iconst.i8 4
  c5 = iconst.i8 5
  c6 = iconst.i8 6
  c7 = iconst.i8 7
  c8 = iconst.i8 8
  c9 = iconst.i8 9
  c10 = iconst.i8 10
  c11 = iconst.i8 11
  c12 = iconst.i8 12
  c13 = iconst.i8 13
  c14 = iconst.i8 14
  c15 = iconst.i8 15
  store notrap stack c0, p
  store notrap stack c1, p+1
  store notrap stack c2, p+2
  store notrap stack c3, p+3
  store notrap stack c4, p+4
  store notrap stack c5, p+5
  store notrap stack c6, p+6
  store notrap stack c7, p+7
  store notrap stack c8, p+8
  store notrap stack c9, p+9
  store notrap stack c10, p+10
  store notrap stack c11, p+11
  store notrap stack c12, p+12
  store notrap stack c13, p+13
  store notrap stack c14, p+14
  store notrap stack c15, p+15
  v = load.v128 notrap stack p
  return v
}
"#;
        let (before, after, id) = scalarize(lut_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Vconst { .. })), 1, "{f}");
        assert_eq!(run_outcome(&before, id, &[], 100), run_outcome(&after, id, &[], 100));

        // 2. 8x `store.i16` uniform dynamic value becomes one `splat.i16x8`.
        let splat16_src = r#"
func @f(i16) -> v128 export {
  ss0 = slot 16 align 16
block0(x: i16):
  p = stack_addr ss0
  store notrap stack x, p
  store notrap stack x, p+2
  store notrap stack x, p+4
  store notrap stack x, p+6
  store notrap stack x, p+8
  store notrap stack x, p+10
  store notrap stack x, p+12
  store notrap stack x, p+14
  v = load.v128 notrap stack p
  return v
}
"#;
        let (before, after, id) = scalarize(splat16_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: VecShape::I16x8, .. })), 1, "{f}");
        assert_eq!(run_outcome(&before, id, &[Val::i16(255)], 100), run_outcome(&after, id, &[Val::i16(255)], 100));

        // 3. 16x `store.i8` uniform dynamic value becomes one `splat.i8x16`.
        let splat8_src = r#"
func @f(i8) -> v128 export {
  ss0 = slot 16 align 16
block0(x: i8):
  p = stack_addr ss0
  store notrap stack x, p
  store notrap stack x, p+1
  store notrap stack x, p+2
  store notrap stack x, p+3
  store notrap stack x, p+4
  store notrap stack x, p+5
  store notrap stack x, p+6
  store notrap stack x, p+7
  store notrap stack x, p+8
  store notrap stack x, p+9
  store notrap stack x, p+10
  store notrap stack x, p+11
  store notrap stack x, p+12
  store notrap stack x, p+13
  store notrap stack x, p+14
  store notrap stack x, p+15
  v = load.v128 notrap stack p
  return v
}
"#;
        let (before, after, id) = scalarize(splat8_src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. })), 0, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Splat { shape: VecShape::I8x16, .. })), 1, "{f}");
        assert_eq!(run_outcome(&before, id, &[Val::i8(0x5a)], 100), run_outcome(&after, id, &[Val::i8(0x5a)], 100));
    }

    fn run_sroa_with_attrs(src: &str) -> (Module, Module, FuncId) {
        let before = forge_ir::parse::parse_module(src).unwrap();
        let mut after = before.clone();
        let decls = after.decls.clone();
        let table = crate::fnattr::solve_module(&after.bodies, &decls).unwrap();
        let cx = PassCtx {
            decls: &decls,
            level: crate::OptLevel::O2,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        let id = after.decls.func_by_name("f").unwrap();
        let f = after.bodies[id.index()].as_mut().unwrap();
        run(f, &cx);
        verify::verify_function(f, Some(&decls)).unwrap_or_else(|e| panic!("verify failed: {e}\n{f}"));
        if let Some((blk, i, v)) = crate::util::find_aliased_operand(f) {
            panic!("aliased operand {v} in {i} ({blk})\n{f}");
        }
        (before, after, id)
    }

    // Publish progress separately. The atomic must stay in the loop, but
    // it cannot observe the private descriptor.
    const GROW_LOOP: &str = r#"
func @resize(i64) local noinline {
block0(p: i64):
  old = load.i64 notrap p
  new = iadd old, old
  store notrap new, p
  h = load.i64 notrap p+16
  buf = load.i64 notrap p+8
  moved = iadd buf, old
  store notrap moved, p+8
  start = iadd h, old
  store notrap start, p+16
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 32 align 8
  ss1 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  progress = stack_addr ss1
  z = iconst.i64 0
  one = iconst.i64 1
  store notrap one, p
  store notrap z, p+8
  store notrap z, p+16
  store notrap z, p+24
  jump block1(z, z)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block5
block2:
  atomic_store relaxed i, progress
  cap = load.i64 notrap p
  len = load.i64 notrap p+24
  full = icmp eq len, cap
  brif full, block3, block4
block3:
  call @resize(p)
  jump block4
block4:
  size = load.i64 notrap p
  base = load.i64 notrap p+8
  head = load.i64 notrap p+16
  count = load.i64 notrap p+24
  tail = iadd head, count
  wrap = icmp uge tail, size
  sub = isub tail, size
  index = select wrap, sub, tail
  addr = iadd base, index
  sum = iadd acc, addr
  next = iadd count, one
  store notrap next, p+24
  ni = iadd i, one
  jump block1(ni, sum)
block5:
  return acc
}
"#;

    #[test]
    fn nocapture_growth_sync() {
        let three = GROW_LOOP.replace("  store notrap z, p+16\n", "").replace("head = load.i64 notrap p+16", "head = iconst.i64 0")
            .replace("  h = load.i64 notrap p+16\n", "").replace("  start = iadd h, old\n  store notrap start, p+16\n", "")
            .replace("icmp eq len, cap\n  brif full, block3, block4", "icmp ne cap, len\n  brif full, block4, block3");
        let forwarded = GROW_LOOP.replace("block3, block4", "block3, block4(len)")
            .replace("  jump block4\nblock4:", "  fresh = load.i64 notrap p+24\n  jump block4(fresh)\nblock4(count: i64):")
            .replace("  count = load.i64 notrap p+24\n", "");
        for (src, fields, aligned) in [
            (GROW_LOOP.to_owned(), 4, true),
            (three, 3, true),
            (forwarded, 4, true),
            (GROW_LOOP.replace("align 8", "align 1"), 4, false),
        ] {
            let (before, after, id) = run_sroa_with_attrs(&src);
            verify::verify_module(&before).unwrap();
            for n in [0, 1, 2, 3, 17, 64] {
                let args = [Val::i64(n)];
                let expected = run_outcome(&before, id, &args, 10_000);
                assert!(expected.result.is_ok());
                assert_eq!(expected, run_outcome(&after, id, &args, 10_000));
            }
            let f = after.body(id).unwrap();
            assert_eq!(count_insts(f, |d| matches!(d, InstData::AtomicStore { .. })), 1, "{f}");
            let mut counts = (0, 0);
            for &b in &f.layout {
                let insts = f.block_insts(b);
                let call = insts.iter().position(|&i| matches!(f.inst(i), InstData::Call { .. }));
                for (pos, &i) in insts.iter().enumerate() {
                    let flags = match *f.inst(i) {
                        InstData::Store { flags, .. } => {
                            assert!(call.is_some_and(|c| pos < c), "{f}");
                            counts.0 += 1;
                            flags
                        }
                        InstData::Load { flags, .. } => {
                            assert!(call.is_some_and(|c| pos > c), "{f}");
                            counts.1 += 1;
                            flags
                        }
                        _ => continue,
                    };
                    assert_eq!(flags.contains(MemFlags::ALIGNED), aligned);
                }
            }
            assert_eq!(counts, (fields, fields), "{f}");
        }
    }

    #[test]
    fn nocapture_growth_rejects_hot_escaping_and_unprofitable_syncs() {
        let call = "  call @resize(p)";
        let sparse = GROW_LOOP.replace("size = load.i64 notrap p", "size = iconst.i64 1")
            .replace("base = load.i64 notrap p+8", "base = iconst.i64 0")
            .replace("head = load.i64 notrap p+16", "head = iconst.i64 0");
        for src in [
            GROW_LOOP.replace("icmp eq len, cap", "icmp ne len, cap"),
            GROW_LOOP.replace("icmp eq len, cap", "icmp eq len, z"),
            GROW_LOOP.replace("  brif full, block3, block4", "  jump block3"),
            GROW_LOOP.replace(call, &format!("{call}\n{call}")),
            GROW_LOOP.replace("count, one", "count, z"),
            GROW_LOOP.replace("slot 32", "slot 40").replace("  ni =", "  extra = load.i64 notrap p+32\n  ni ="),
            GROW_LOOP.replace("cap = load.i64 notrap", "cap = load.i64 volatile"),
            GROW_LOOP.replace("  jump block4", "  invoke block4, catch block6")
                .replace("  return acc", "  return acc\nblock6: cold\n  ex = landingpad\n  return ex"),
            format!("decl @capture(i64) import\n{}", GROW_LOOP.replace(call, "  call @capture(p)")),
            format!("decl @visit(i64) import\n{}", GROW_LOOP.replace("  cap =", "  call @visit(i)\n  cap =")),
            GROW_LOOP.replace("  atomic_store relaxed i, progress\n", ""),
            sparse,
        ] {
            let (before, after, id) = run_sroa_with_attrs(&src);
            verify::verify_module(&before).unwrap();
            let f = after.body(id).unwrap();
            let mut outside_loads = 0;
            for &b in &f.layout {
                let insts = f.block_insts(b);
                if insts.iter().any(|&i| matches!(f.inst(i), InstData::Call { .. })) {
                    assert!(!insts.iter().any(|&i| matches!(f.inst(i), InstData::Store { .. })), "{src}\n{f}");
                } else {
                    outside_loads += insts.iter().filter(|&&i| matches!(f.inst(i), InstData::Load { .. })).count();
                }
            }
            assert!(outside_loads >= 2, "{src}\n{f}");
        }
        // One more direct store pays for the four fields by the weights alone
        // (`MAX_RW_SYNC_FIELDS`), whatever the growth check says.
        let paid = GROW_LOOP.replace("  ni =", "  store notrap next, p\n  ni =");
        let (before, after, id) = run_sroa_with_attrs(&paid);
        for n in [0, 1, 2, 17] {
            let args = [Val::i64(n)];
            assert_eq!(run_outcome(&before, id, &args, 10_000), run_outcome(&after, id, &args, 10_000));
        }
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. })), 4, "{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Store { .. })), 4, "{f}");
    }

    #[test]
    fn nocapture_sync_cap_skips_unprofitable_writing_loops_and_sret() {
        // 1. Multi-field [u64; 4] writing nocapture call in a loop where the
        // caller only reads 1 field per iteration must NOT promote across the
        // call (emitting 4 stores + 4 loads per iteration vs 1 load).
        let risk_u64x4_read1 = r#"
func @mut_helper(i64, i64) local noinline {
block0(p: i64, i: i64):
  v0 = load.i64 notrap p
  n0 = iadd v0, i
  store notrap n0, p
  v1 = load.i64 notrap p+8
  n1 = iadd v1, n0
  store notrap n1, p+8
  store notrap i, p+16
  store notrap n1, p+24
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 32 align 8
block0(n: i64):
  p = stack_addr ss0
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  c3 = iconst.i64 3
  c4 = iconst.i64 4
  store notrap c1, p
  store notrap c2, p+8
  store notrap c3, p+16
  store notrap c4, p+24
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  call @mut_helper(p, i)
  x = load.i64 notrap p
  nacc = iadd acc, x
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}
"#;
        let (before, after, id) = run_sroa_with_attrs(risk_u64x4_read1);
        assert_eq!(run_outcome(&before, id, &[Val::i64(6)], 10_000), run_outcome(&after, id, &[Val::i64(6)], 10_000));
        let f = after.body(id).unwrap();
        let loop_body = f.layout.iter().copied().find(|&b| {
            f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { .. }))
        }).unwrap();
        let loop_stores = f.block_insts(loop_body).iter().filter(|&&i| matches!(*f.inst(i), InstData::Store { .. })).count();
        let loop_loads = f.block_insts(loop_body).iter().filter(|&&i| matches!(*f.inst(i), InstData::Load { .. })).count();
        assert_eq!(loop_stores, 0, "multi-field writing sync in loop must not emit sync stores:\n{f}");
        assert_eq!(loop_loads, 1, "multi-field writing sync in loop must keep single load:\n{f}");

        // 2. Write-only out-param (sret-style: 0 direct caller stores, 3 fields)
        // must NOT emit pre-call stores or force reloads of unused fields.
        let sret_like = r#"
func @fill3(i64, i64) local noinline {
block0(p: i64, x: i64):
  one = iconst.i64 1
  two = iconst.i64 2
  y = iadd x, one
  z = iadd x, two
  store notrap x, p
  store notrap y, p+8
  store notrap z, p+16
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(x: i64):
  p = stack_addr ss0
  call @fill3(p, x)
  a = load.i64 notrap p
  b = load.i64 notrap p+8
  r = iadd a, b
  return r
}
"#;
        let (before, after, id) = run_sroa_with_attrs(sret_like);
        assert_eq!(run_outcome(&before, id, &[Val::i64(10)], 10_000), run_outcome(&after, id, &[Val::i64(10)], 10_000));
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Store { .. })), 0, "sret-like slot must not gain sync stores:\n{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. })), 2, "sret-like slot must not reload unread field:\n{f}");

        // 3. Single-field writing nocapture call in a loop with zero direct
        // loop accesses must stay in memory instead of adding 2*N sync ops.
        let loop_only_call = r#"
func @touch(i64) local noinline {
block0(p: i64):
  v = load.i64 notrap p
  one = iconst.i64 1
  n = iadd v, one
  store notrap n, p
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  store notrap z, p
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  call @touch(p)
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  r = load.i64 notrap p
  return r
}
"#;
        let (before, after, id) = run_sroa_with_attrs(loop_only_call);
        assert_eq!(run_outcome(&before, id, &[Val::i64(5)], 10_000), run_outcome(&after, id, &[Val::i64(5)], 10_000));
        let f = after.body(id).unwrap();
        let loop_body = f.layout.iter().copied().find(|&b| {
            f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { .. }))
        }).unwrap();
        let loop_mem = f.block_insts(loop_body).iter().filter(|&&i| matches!(*f.inst(i), InstData::Load { .. } | InstData::Store { .. })).count();
        assert_eq!(loop_mem, 0, "zero-access loop must not gain per-iter sync ops:\n{f}");
    }

    #[test]
    fn nocapture_readonly_sync_promoted_and_skips_clean_stores() {
        // 1. Profitable readonly nocapture call in a loop ([u64; 2]): promoted
        // with pre-call stores and zero post-call reloads.
        let ro_loop = r#"
func @ro_peek(i64) -> i64 local noinline {
block0(p: i64):
  a = load.i64 notrap p
  b = load.i64 notrap p+8
  r = bxor a, b
  return r
}
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(n: i64):
  p = stack_addr ss0
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  store notrap c1, p
  store notrap c2, p+8
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  a = load.i64 notrap p
  na = iadd a, i
  store notrap na, p
  b = load.i64 notrap p+8
  nb = iadd b, na
  store notrap nb, p+8
  s = call @ro_peek(p)
  a2 = load.i64 notrap p
  b2 = load.i64 notrap p+8
  t = bxor a2, b2
  nacc1 = iadd acc, s
  nacc = iadd nacc1, t
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni, nacc)
block3:
  return acc
}
"#;
        let (before, after, id) = run_sroa_with_attrs(ro_loop);
        assert_eq!(run_outcome(&before, id, &[Val::i64(8)], 10_000), run_outcome(&after, id, &[Val::i64(8)], 10_000));
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. })), 0, "readonly nocapture loop must eliminate all loads:\n{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Store { .. })), 2, "readonly nocapture loop needs only the 2 pre-call stores:\n{f}");

        // 2. Two consecutive readonly nocapture calls in the same block with
        // no intervening writes emit only one store per field (clean-field skip).
        let dedup_ro = r#"
func @ro_peek(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 notrap p
  return v
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  store notrap x, p
  a = call @ro_peek(p)
  b = call @ro_peek(p)
  c = load.i64 notrap p
  d = load.i64 notrap p
  t1 = iadd a, b
  t2 = iadd c, d
  r = iadd t1, t2
  return r
}
"#;
        let (before, after, id) = run_sroa_with_attrs(dedup_ro);
        assert_eq!(run_outcome(&before, id, &[Val::i64(7)], 10_000), run_outcome(&after, id, &[Val::i64(7)], 10_000));
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Load { .. })), 0, "readonly calls must not reload:\n{f}");
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Store { .. })), 1, "second same-block readonly call must skip redundant store:\n{f}");

        // 3. Hot loop before a multi-field writing nocapture call at exit falls
        // back to escaped-region handling so the loop itself is still promoted.
        let loop_then_exit_rw = r#"
func @consume4(i64) -> i64 local noinline {
block0(p: i64):
  a = load.i64 notrap p
  b = load.i64 notrap p+8
  c = load.i64 notrap p+16
  d = load.i64 notrap p+24
  z = iconst.i64 0
  store notrap z, p
  s1 = iadd a, b
  s2 = iadd c, d
  r = iadd s1, s2
  return r
}
func @f(i64) -> i64 export {
  ss0 = slot 32 align 8
block0(n: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  store notrap z, p
  store notrap z, p+8
  store notrap z, p+16
  store notrap z, p+24
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  v0 = load.i64 notrap p
  nv0 = iadd v0, i
  store notrap nv0, p
  v1 = load.i64 notrap p+8
  nv1 = iadd v1, nv0
  store notrap nv1, p+8
  v2 = load.i64 notrap p+16
  nv2 = bxor v2, nv1
  store notrap nv2, p+16
  v3 = load.i64 notrap p+24
  nv3 = iadd v3, nv2
  store notrap nv3, p+24
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  r = call @consume4(p)
  return r
}
"#;
        let (before, after, id) = run_sroa_with_attrs(loop_then_exit_rw);
        assert_eq!(run_outcome(&before, id, &[Val::i64(6)], 10_000), run_outcome(&after, id, &[Val::i64(6)], 10_000));
        let f = after.body(id).unwrap();
        let loop_body = Block::new(2);
        let loop_mem = f.block_insts(loop_body).iter().filter(|&&i| matches!(*f.inst(i), InstData::Load { .. } | InstData::Store { .. })).count();
        assert_eq!(loop_mem, 0, "demoted sync at exit must still promote the preceding hot loop:\n{f}");
    }

    /// A copy of two `f32` stays whole for a loop that reads it whole, even
    /// when no access is wide enough to be cut.
    #[test]
    fn splits_f32_backed_i64_copy_unless_a_loop_reads_it_whole() {
        let src = r#"
func @f(f32, f32, i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(x: f32, y: f32, n: i64):
  p = stack_addr ss0
  q = stack_addr ss1
  store x, p
  store y, p+4
  w = load.i64 p
  store w, q
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  v = load.i64 q
  sum = iadd acc, v
  one = iconst.i64 1
  next = iadd i, one
  more = icmp ult next, n
  brif more, block1(next, sum), block2
block2:
  return sum
}
"#;
        for (end, splits) in [("brif more, block1(next, sum), block2", false), ("jump block2", true)] {
            let src = src.replace("brif more, block1(next, sum), block2", end);
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_mut().unwrap();
            let ana = crate::util::analyses_rpo(f);
            let mut an = analyze(f, ana.rpo(), Vec::new(), None);
            let regions = restrict(f, &ana.cfg, ana.rpo()[0], &mut an, &mut None);
            assert_eq!(split_wide_copies(f, &an, &regions), splits, "{f}");
            forge_ir::verify::verify_module(&m).unwrap();
        }
    }

    #[test]
    fn splits_f32_backed_i64_copy_into_volatile_v128_slot_in_loop() {
        let src = r#"
func @f(f32, f32, f32, i32) -> f32 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 16
block0(x: f32, y: f32, z: f32, n: i32):
  zero = fconst.f32 0x0
  i0 = iconst.i32 0
  jump block1(i0, zero)
block1(i: i32, acc: f32):
  cond = icmp slt i, n
  brif cond, block2, block3
block2:
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  one = fconst.f32 0x3f800000
  store notrap stack x, p0
  store notrap stack y, p0+4
  store notrap stack z, p0+8
  store notrap stack one, p0+12
  w0 = load.i64 notrap stack p0
  store notrap stack w0, p1
  w1 = load.i64 notrap stack p0+8
  store notrap stack w1, p1+8
  v = load.v128 volatile p1
  lane = extractlane.f32x4 v, 0
  acc2 = fadd acc, lane
  k1 = iconst.i32 1
  i2 = iadd i, k1
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert_eq!(count_insts(f, |d| matches!(d, InstData::Unary { op: UnaryOp::Bitcast, .. })), 0, "{f}");
        assert_eq!(
            count_insts(f, |d| matches!(d, InstData::Store { value, .. } if f.value_type(*value) == Type::F32)),
            4,
            "{f}"
        );
        let args = [Val::f32(1.5), Val::f32(2.5), Val::f32(3.5), Val::i32(4)];
        assert_eq!(run_outcome(&before, id, &args, 500), run_outcome(&after, id, &args, 500));
    }

    #[test]
    fn sroa_uses_v128_chunks_for_112_byte_slot_with_scalar_tag_and_skips_ptr32() {
        let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 112 align 8
block0(dst: i64, src: i64):
  p = stack_addr ss0
  n = iconst.i64 112
  memcpy p, src, n
  tag = load.i64 notrap p
  brif tag, block1, block2
block1:
  memcpy dst, p, n
  return tag
block2:
  z = iconst.i64 0
  return z
}
"#;
        let (before, after, id) = scalarize(src);
        let f = after.body(id).unwrap();
        assert!(!has_memop(f), "expected 112-byte slot copies to expand:\n{f}");
        let v128_loads = count_insts(f, |d| matches!(d, InstData::Load { ty: Type::V128, .. }));
        let v128_stores = count_insts(f, |d| matches!(d, InstData::Store { value, .. } if f.value_type(*value) == Type::V128));
        assert_eq!(v128_loads, 6, "expected 6 v128 loads for 104-byte payload:\n{f}");
        assert_eq!(v128_stores, 6, "expected 6 v128 stores for 104-byte payload:\n{f}");
        let mut vm_b = forge_interp::Interpreter::new(&before);
        let mut vm_a = forge_interp::Interpreter::new(&after);
        let src_b = vm_b.mem.malloc(112).unwrap();
        let dst_b = vm_b.mem.malloc(112).unwrap();
        let src_a = vm_a.mem.malloc(112).unwrap();
        let dst_a = vm_a.mem.malloc(112).unwrap();
        let payload: Vec<u8> = (1u8..=112).collect();
        vm_b.mem.slice_mut(src_b, 112).unwrap().copy_from_slice(&payload);
        vm_a.mem.slice_mut(src_a, 112).unwrap().copy_from_slice(&payload);
        let rb = vm_b.call("f", &[Val::ptr(dst_b), Val::ptr(src_b)]).unwrap();
        let ra = vm_a.call("f", &[Val::ptr(dst_a), Val::ptr(src_a)]).unwrap();
        assert_eq!(rb, ra);
        assert_eq!(vm_a.mem.slice(dst_a, 112).unwrap(), payload.as_slice());

        // On ptr_32 (wasm32 without baseline SIMD), SROA must not emit v128 chunks.
        let p32_src = r#"
func @poll_copy32(i32, i32) -> i64 export {
  ss0 = slot 112 align 8
block0(dst: i32, src: i32):
  p = stack_addr ss0
  n = iconst.i32 112
  memcpy p, src, n
  tag = load.i64 notrap p
  memcpy dst, p, n
  return tag
}
"#;
        let mut m32 = forge_ir::parse::parse_module(p32_src).unwrap();
        m32.decls.ptr_32 = true;
        m32.bodies[0].as_mut().unwrap().ptr_32 = true;
        sroa(m32.bodies[0].as_mut().unwrap());
        forge_ir::verify::verify_module(&m32).unwrap();
        let f32 = m32.bodies[0].as_ref().unwrap();
        assert_eq!(count_insts(f32, |d| matches!(d, InstData::Load { ty: Type::V128, .. })), 0, "{f32}");
    }

    #[test]
    fn sroa_v128_chunk_threshold_is_16_on_x86_64_and_32_elsewhere() {
        let run_swap = |len: u64, x86_64: bool| -> Module {
            let src = format!(
                r#"
func @swap(i64, i64) export {{
  ss0 = slot {len} align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  n = iconst.i64 {len}
  memcpy p, a, n
  memcpy a, b, n
  memcpy b, p, n
  return
}}
"#
            );
            let before = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&before).unwrap();
            let mut after = before.clone();
            after.decls.x86_64 = x86_64;
            let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(after.bodies[0].as_mut().unwrap(), &cx));
            forge_ir::verify::verify_module(&after).unwrap();
            {
                let mut vm_b = forge_interp::Interpreter::new(&before);
                let mut vm_a = forge_interp::Interpreter::new(&after);
                let ab = vm_b.mem.malloc(len).unwrap();
                let bb = vm_b.mem.malloc(len).unwrap();
                let aa = vm_a.mem.malloc(len).unwrap();
                let ba = vm_a.mem.malloc(len).unwrap();
                let init_a: Vec<u8> = (1u8..=(len as u8)).collect();
                let init_b: Vec<u8> = (101u8..=(100 + len as u8)).collect();
                vm_b.mem.slice_mut(ab, len).unwrap().copy_from_slice(&init_a);
                vm_b.mem.slice_mut(bb, len).unwrap().copy_from_slice(&init_b);
                vm_a.mem.slice_mut(aa, len).unwrap().copy_from_slice(&init_a);
                vm_a.mem.slice_mut(ba, len).unwrap().copy_from_slice(&init_b);
                vm_b.call("swap", &[Val::ptr(ab), Val::ptr(bb)]).unwrap();
                vm_a.call("swap", &[Val::ptr(aa), Val::ptr(ba)]).unwrap();
                assert_eq!(vm_a.mem.slice(aa, len).unwrap(), vm_b.mem.slice(ab, len).unwrap());
                assert_eq!(vm_a.mem.slice(ba, len).unwrap(), vm_b.mem.slice(bb, len).unwrap());
            }
            after
        };

        for (len, x86_v128, x86_i64, other_i64) in [(16, 1, 0, 2), (24, 1, 1, 3)] {
            let mx = run_swap(len, true);
            let fx = mx.bodies[0].as_ref().unwrap();
            assert_eq!(
                count_insts(fx, |d| matches!(d, InstData::Load { ty: Type::V128, .. })),
                x86_v128,
                "x86-64 {len}B swap should use v128 chunks:\n{fx}"
            );
            assert_eq!(
                count_insts(fx, |d| matches!(d, InstData::Store { value, .. } if fx.value_type(*value) == Type::V128)),
                x86_v128,
                "x86-64 {len}B swap should store v128 chunks:\n{fx}"
            );
            assert_eq!(
                count_insts(fx, |d| matches!(d, InstData::Load { ty: Type::I64, .. })),
                x86_i64,
                "x86-64 {len}B swap tail i64 count:\n{fx}"
            );

            let ma = run_swap(len, false);
            let fa = ma.bodies[0].as_ref().unwrap();
            assert_eq!(
                count_insts(fa, |d| matches!(d, InstData::Load { ty: Type::V128, .. })),
                0,
                "non-x86-64 {len}B swap must stay scalar (threshold >= 32):\n{fa}"
            );
            assert_eq!(
                count_insts(fa, |d| matches!(d, InstData::Store { value, .. } if fa.value_type(*value) == Type::V128)),
                0,
                "non-x86-64 {len}B swap must not store v128:\n{fa}"
            );
            assert_eq!(
                count_insts(fa, |d| matches!(d, InstData::Load { ty: Type::I64, .. })),
                other_i64,
                "non-x86-64 {len}B swap should use scalar i64 loads:\n{fa}"
            );
            assert_eq!(
                count_insts(fa, |d| matches!(d, InstData::Store { value, .. } if fa.value_type(*value) == Type::I64)),
                other_i64,
                "non-x86-64 {len}B swap should use scalar i64 stores:\n{fa}"
            );
        }

        // Copies >= 32B still use v128 chunks on non-x86-64 targets.
        let m32 = run_swap(32, false);
        let f32 = m32.bodies[0].as_ref().unwrap();
        assert_eq!(
            count_insts(f32, |d| matches!(d, InstData::Load { ty: Type::V128, .. })),
            2,
            "non-x86-64 32B swap should still use v128 chunks:\n{f32}"
        );
        assert_eq!(
            count_insts(f32, |d| matches!(d, InstData::Store { value, .. } if f32.value_type(*value) == Type::V128)),
            2,
            "non-x86-64 32B swap should still store v128 chunks:\n{f32}"
        );
    }

    #[test]
    fn large_rw_nocapture_slot_demotes_before_memop_expansion() {
        let src = r#"
func @mut_point(i64) export {
block0(p: i64):
  v = load.i64 notrap p
  one = iconst.i64 1
  v1 = iadd v, one
  store notrap v1, p
  return
}

func @caller(i64, i64) export {
  ss0 = slot 160 align 8
block0(src: i64, dst: i64):
  p = stack_addr ss0
  n = iconst.i64 160
  memcpy p, src, n
  call @mut_point(p)
  memcpy dst, p, n
  return
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let decls = m.decls.clone();
        let table = crate::fnattr::solve_module(&m.bodies, &decls).unwrap();
        let cx = PassCtx {
            decls: &decls,
            level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };
        let caller_id = m.decls.func_by_name("caller").unwrap();
        let f = m.bodies[caller_id.index()].as_mut().unwrap();
        let _ = run(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(caller_id).unwrap();
        // A 160B slot exceeds MAX_RW_SYNC_FIELDS (4) and must demote before
        // `expand_memops` so its post-call bulk memcpy stays a MemOp instead
        // of being scalarized into 20 i64 loads and stores.
        let memops = count_insts(f, |d| matches!(d, InstData::MemOp { kind: MemOpKind::Copy, .. }));
        let scalar_loads = count_insts(f, |d| matches!(d, InstData::Load { ty: Type::I64, .. }));
        assert!(memops >= 1, "expected post-call 160B memcpy to stay MemOp:\n{f}");
        assert_eq!(scalar_loads, 0, "large RW synced slot must not be scalarized:\n{f}");
    }

    const RW_SYNC_QUAD: &str = r#"
func @bump(i64) local noinline {
block0(p: i64):
  v = load.i64 notrap p
  one = iconst.i64 1
  v1 = iadd v, one
  store notrap v1, p
  return
}
func @f(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 32 align 8
block0(a: i64, b: i64, c: i64, d: i64):
  p = stack_addr ss0
  store notrap a, p
  store notrap b, p+8
  store notrap c, p+16
  store notrap d, p+24
  x1 = load.i64 notrap p+8
  x3 = load.i64 notrap p+24
  call @bump(p)
  y0 = load.i64 notrap p
  y1 = load.i64 notrap p+8
  y2 = load.i64 notrap p+16
  y3 = load.i64 notrap p+24
  s0 = iadd y0, y1
  s1 = iadd y2, y3
  s2 = iadd s0, s1
  s3 = iadd x1, x3
  s = iadd s2, s3
  return s
}
"#;

    /// Wave 32: a 4-field (32 B) slot synced around one writing `nocapture`
    /// call now fits `MAX_RW_SYNC_FIELDS` (4 fields x 2 ops = 8 ops), a 5-field
    /// one does not.
    #[test]
    fn wave32_rw_sync_promotes_four_fields_not_five() {
        let (before, after, id) = run_sroa_with_attrs(RW_SYNC_QUAD);
        let args = [Val::i64(1), Val::i64(2), Val::i64(3), Val::i64(4)];
        assert_eq!(run_outcome(&before, id, &args, 10_000), run_outcome(&after, id, &args, 10_000));
        let f = after.body(id).unwrap();
        let loads = count_insts(f, |d| matches!(d, InstData::Load { .. }));
        assert_eq!(loads, 4, "4-field RW sync must promote: only the 4 post-call reloads stay:\n{f}");
        let five = RW_SYNC_QUAD
            .replace("slot 32 align 8", "slot 40 align 8")
            .replace("  store notrap d, p+24\n", "  store notrap d, p+24\n  store notrap d, p+32\n")
            .replace("  y3 = load.i64 notrap p+24\n", "  y3 = load.i64 notrap p+24\n  y4 = load.i64 notrap p+32\n")
            .replace("  s1 = iadd y2, y3\n", "  s1a = iadd y2, y3\n  s1 = iadd s1a, y4\n");
        let (before5, after5, id5) = run_sroa_with_attrs(&five);
        assert_eq!(run_outcome(&before5, id5, &args, 10_000), run_outcome(&after5, id5, &args, 10_000));
        let f5 = after5.body(id5).unwrap();
        let loads5 = count_insts(f5, |d| matches!(d, InstData::Load { .. }));
        assert_eq!(loads5, 7, "5 fields exceed MAX_RW_SYNC_FIELDS: pre-call loads stay:\n{f5}");
    }

    #[test]
    fn split_wide_copies_clears_align16_on_non_16b_piece() {
        let src = r#"func @copy_f32_pair(i64, i64) export {
  ss0 = slot 16 align 16
block0(src: i64, dst: i64):
  sp = stack_addr ss0
  w = load.i64 notrap aligned align16 src
  store notrap aligned align16 w, sp
  a = load.f32 notrap aligned align16 sp
  b = load.f32 notrap aligned sp+4
  s = fadd a, b
  store notrap aligned align16 s, sp
  w2 = load.i64 notrap aligned align16 sp
  store notrap aligned align16 w2, dst
  return
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[0].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let mut saw_load0 = false;
        let mut saw_load4 = false;
        let mut saw_store0 = false;
        let mut saw_store4 = false;
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::Load { ty: Type::F32, flags, offset: 0, .. } => {
                    assert!(flags.contains(MemFlags::ALIGN16), "load at +0 should keep align16:\n{f}");
                    saw_load0 = true;
                }
                InstData::Load { ty: Type::F32, flags, offset: 4, .. } => {
                    assert!(!flags.contains(MemFlags::ALIGN16), "load at +4 must clear align16:\n{f}");
                    saw_load4 = true;
                }
                InstData::Store { flags, value, offset: 0, .. } if f.value_type(value) == Type::F32 => {
                    assert!(flags.contains(MemFlags::ALIGN16), "store at +0 should keep align16:\n{f}");
                    saw_store0 = true;
                }
                InstData::Store { flags, value, offset: 4, .. } if f.value_type(value) == Type::F32 => {
                    assert!(!flags.contains(MemFlags::ALIGN16), "store at +4 must clear align16:\n{f}");
                    saw_store4 = true;
                }
                _ => {}
            }
        }
        assert!(
            saw_load0 && saw_load4 && saw_store0 && saw_store4,
            "expected split f32 loads and stores at +0 and +4:\n{f}"
        );
    }

    /// Runs the passes as one O3 pipeline, with the steps it has no use for
    /// skipped, checks the result on `runs` and returns its text.
    fn pipeline_o3(src: &str, list: &[&str], runs: &[&[Val]]) -> String {
        let before = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = before.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &before.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(list, after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap();
        for args in runs {
            assert_eq!(run_outcome(&before, id, args, 1000), run_outcome(&after, id, args, 1000));
        }
        after.bodies[id.index()].as_ref().unwrap().to_string()
    }

    /// The loop of an inlined `str::split(',')`: the iterator (cursor, end,
    /// count, done flag, needle and its length) is a slot, and the `memcmp`
    /// of the needle gets its address. The length is the constant the entry
    /// stored, so `instcombine` folds the `memcmp` after the last `sroa`
    /// before the loop transforms: the address no longer escapes, and the
    /// `sroa` after them promotes the slot although no loop transform
    /// changed anything.
    #[test]
    fn runs_again_when_the_last_escape_of_a_slot_is_folded() {
        let src = r#"
data @text local rodata align 1 = "ab,c,,def,"
decl @memcmp(i64, i64, i64) -> i32 import
func @f(i64, i8) -> i64 export {
  ss0 = slot 48 align 8
block0(v0: i64, v1: i8):
  v2 = stack_addr ss0
  v3 = symbol_addr @text
  store v3, v2
  v4 = iadd v3, v0
  store v4, v2+8
  v5 = iconst.i64 0
  store v5, v2+16
  v6 = iconst.i8 0
  store v6, v2+24
  store v1, v2+32
  v7 = iconst.i64 1
  store v7, v2+40
  jump block1
block1:
  v10 = load.i8 v2+24
  brif v10, block5, block2
block2:
  v11 = load.i64 v2
  v12 = load.i64 v2+8
  v13 = icmp eq v11, v12
  brif v13, block3, block4
block3:
  v14 = iconst.i8 1
  store v14, v2+24
  jump block1
block4:
  v15 = iconst.i64 1
  v16 = iadd v11, v15
  store v16, v2
  v17 = iconst.i64 32
  v18 = iadd v2, v17
  v19 = load.i64 v2+40
  v20 = call @memcmp(v18, v11, v19)
  brif v20, block1, block6
block6:
  v21 = load.i64 v2+16
  v22 = iadd v21, v15
  store v22, v2+16
  jump block1
block5:
  v23 = load.i64 v2+16
  return v23
}
"#;
        let comma = Val::i8(b',' as i8);
        let t = pipeline_o3(src, crate::pipeline_late(crate::OptLevel::O3), &[&[Val::i64(10), comma], &[Val::i64(0), comma]]);
        assert!(!t.contains("call"), "{t}");
        assert!(!t.contains("stack_addr"), "{t}");
    }

    /// The address of the slot is stored, and the store is dead: `dse`
    /// removes the only escape, a pass that otherwise gives `sroa` nothing
    /// to do. The `instcombine` after that `sroa` sees the constants it put
    /// in registers.
    #[test]
    fn runs_again_when_dse_removes_the_last_escape_of_a_slot() {
        let src = r#"
data @last local data align 8 = "\00\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = symbol_addr @last
  store v1, v2
  store v0, v2
  store v0, v1
  v3 = iconst.i64 0
  store v3, v1+8
  v4 = iconst.i64 2
  store v4, v1+16
  jump block1
block1:
  v5 = load.i64 v1
  v6 = iconst.i64 1
  v7 = icmp ule v5, v6
  brif v7, block3, block2
block2:
  v8 = load.i64 v1+8
  v9 = iadd v8, v6
  store v9, v1+8
  v10 = load.i64 v1+16
  v11 = udiv v5, v10
  store v11, v1
  jump block1
block3:
  v12 = load.i64 v1+8
  return v12
}
"#;
        let t = pipeline_o3(src, &["sroa", "dse", "runroll", "sroa", "instcombine"], &[&[Val::i64(1000)], &[Val::i64(1)]]);
        assert!(!t.contains("stack_addr"), "{t}");
        assert!(!t.contains("udiv"), "{t}");
    }
}
