//! Lifetime-based coloring of local IR [`StackSlot`]s.
//!
//! Assigns non-interfering local stack slots to shared frame color groups so
//! backends lay out one stack region per group instead of one per IR slot.
//!
//! Soundness invariants:
//! * Any slot whose address escapes (passed to a non-`sret`/non-`byref` call,
//!   stored to memory, compared with `icmp`, converted, returned, merged in a
//!   `select` or block parameter with another origin, etc.) is treated as live
//!   from its `StackAddr` through every reachable program point (including
//!   around loops).
//! * Non-escaping slots are tracked with exact forward reachability
//!   (`touched_before`) intersected with backward liveness (`used_after`) over
//!   the full CFG, respecting loop back-edges and unwind edges.
//! * A write kills a slot for backward liveness only when it provably
//!   overwrites every byte `[0, size)` before any read (either a single full
//!   `Store`/`MemOp` or, for `size <= 64`, a set of stores in the same block
//!   covering all bytes before any read or invoking call).
//! * Two slots accessed by the same instruction (e.g. `memcpy(dst, src)` or
//!   `call(sret, byref)`) always interfere.
//! * The stack-protector canary slot, zero-sized slots, small volatile-accessed
//!   slots (`size <= 64`), and slots unreferenced in the IR layout are never
//!   merged with any other slot.
//! * An escaped slot with [`InstData::Lifetime`] markers (a *scoped* slot,
//!   from MIR `StorageLive`/`StorageDead`) is live from its
//!   `lifetime_start`, or any use of it, up to its `lifetime_end`, instead
//!   of from its `StackAddr` on: the IR may not touch a dead slot through
//!   any pointer. Its `StackAddr` (which passes hoist and share) starts
//!   nothing, and a direct access or use of its address outside the
//!   markers starts its lifetime again there. Of a non-escaping slot only
//!   the `lifetime_start` counts: nothing reads what the slot held before
//!   it (as after a full overwrite, which partial stores never are); its
//!   exact liveness does the rest, and its `lifetime_end` adds nothing.

use forge_ir::analysis::{Cfg, reverse_postorder};
use forge_ir::*;
use smallvec::SmallVec;

/// `FORGE_NO_SLOT_COLOR=1` disables local IR stack-slot lifetime coloring.
pub fn slot_color_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_SLOT_COLOR").is_none())
}

/// Result of coloring local IR stack slots `0..f.slots.len()`.
#[derive(Clone, Debug)]
pub struct SlotColoring {
    /// Color group index (`0..groups.len()`) for each IR slot `0..f.slots.len()`.
    pub group_of: Vec<u32>,
    /// Required `(size, align)` for each color group.
    pub groups: Vec<(u32, u32)>,
}

impl SlotColoring {
    pub fn identity(slot_size: &[u32], slot_align: &[u32]) -> Self {
        let n = slot_size.len();
        SlotColoring {
            group_of: (0..n as u32).collect(),
            groups: slot_size.iter().copied().zip(slot_align.iter().copied()).collect(),
        }
    }
}

const MAX_SLOTS: usize = 1024;
/// Words of one block-indexed slot bitset (`blocks * ceil(slots / 64)`), at
/// most. Each of the per-block sets (touched, read, killed, in, out) is this
/// size, so the cap bounds the memory of a huge function with many slots; a
/// block count alone would reject a function where the sets stay small.
const MAX_BLOCK_WORDS: usize = 1 << 17;

const ORIG_UNSEEN: u32 = u32::MAX;
const ORIG_NON_SLOT: u32 = u32::MAX - 1;
const ORIG_MULTI: u32 = u32::MAX - 2;

/// What an instruction does to a slot it touches.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum TouchKind {
    /// A load, store, memop or call of the slot's memory (see the flags).
    #[default]
    Access,
    /// The `StackAddr` that takes its address.
    Addr,
    /// Any other use of its address: it escapes there.
    Use,
    /// `lifetime_start`.
    Start,
    /// `lifetime_end`.
    End,
}

#[derive(Copy, Clone, Debug, Default)]
struct SlotTouch {
    slot: u32,
    kind: TouchKind,
    read: bool,
    write: bool,
    full_kill: bool,
    /// Constant byte range `[start, end)` written directly to `slot` (for
    /// intra-block full-coverage detection of slots with `size <= 64`).
    write_range: Option<(u8, u8)>,
}

impl SlotTouch {
    fn new(slot: u32, kind: TouchKind) -> Self {
        SlotTouch { slot, kind, ..Default::default() }
    }
    fn access(slot: u32, read: bool, write: bool) -> Self {
        SlotTouch { slot, read, write, ..Default::default() }
    }
}

fn abi_nocapture_param(sig: &Signature, idx: usize) -> Option<ArgPurpose> {
    let p = sig.params.get(idx)?;
    matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef).then_some(p.purpose)
}

fn direct_slot_offset(f: &Function, v: Value) -> Option<(u32, i64)> {
    let v = f.resolve(v);
    match *f.value_inst_data(v)? {
        InstData::StackAddr { slot, offset } => Some((slot.0, i64::from(offset))),
        InstData::Unary { op: UnaryOp::NonNull, arg, .. } => direct_slot_offset(f, arg),
        _ => None,
    }
}

/// Colors local IR stack slots `0..f.slots.len()` using conservative escape
/// analysis and exact CFG lifetime interference.
pub fn color_stack_slots(
    f: &Function,
    decls: &ModuleDecls,
    canary: Option<u32>,
    slot_size: &[u32],
    slot_align: &[u32],
) -> SlotColoring {
    let nslots = f.slots.len();
    debug_assert_eq!(slot_size.len(), nslots);
    debug_assert_eq!(slot_align.len(), nslots);
    let nb = f.blocks.len();
    let max_words = MAX_BLOCK_WORDS / nb.max(1);
    let slot_cap = MAX_SLOTS.min(max_words.saturating_mul(64));
    if !slot_color_enabled()
        || nslots < 2
        || nslots >= ORIG_MULTI as usize
        || f.layout.is_empty()
        || slot_cap < 2
    {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 1: Track SSA pointer origins and identify escaped slots.
    let nvals = f.values.len();
    let mut origin = vec![ORIG_UNSEEN; nvals];
    let mut escaped = vec![false; nslots];
    let mut referenced = vec![false; nslots];

    // Entry block parameters are non-slot values (caller arguments).
    if let Some(entry) = f.entry_block() {
        for &p in f.block_params(entry) {
            origin[f.resolve(p).index()] = ORIG_NON_SLOT;
        }
    }

    let mark_esc = |orig: u32, escaped: &mut [bool]| {
        if orig < nslots as u32 {
            escaped[orig as usize] = true;
        }
    };

    let merge_origin = |dst: &mut u32, incoming: u32, escaped: &mut [bool]| -> bool {
        if incoming == ORIG_UNSEEN {
            return false;
        }
        let next = match (*dst, incoming) {
            (ORIG_UNSEEN, x) => x,
            (a, b) if a == b => a,
            (a, b) => {
                mark_esc(a, escaped);
                mark_esc(b, escaped);
                ORIG_MULTI
            }
        };
        let changed = next != *dst;
        *dst = next;
        changed
    };

    // Fixed-point provenance propagation across blocks (usually 1-2 rounds).
    let cfg = Cfg::compute(f);
    let rpo = reverse_postorder(f, &cfg);
    let in_rpo = rpo.len() == f.layout.len();
    let order: &[Block] = if in_rpo { &rpo } else { &f.layout };

    // In reverse postorder, a function without a retreating edge (no loop)
    // sees every predecessor of a block, and so (SSA) every definition,
    // before the uses: the first round reaches the fixed point and a second
    // one would only confirm it. Debug builds still run it, and check.
    let mut visited = vec![false; if in_rpo { f.blocks.len() } else { 0 }];
    let mut acyclic = false;
    let mut prov_settled = false;
    for round in 0..8 {
        let mut changed = false;
        let mut retreats = false;
        for &b in order {
            if round == 0 && in_rpo {
                visited[b.index()] = true;
            }
            for &inst in f.block_insts(b) {
                let d = *f.inst(inst);
                match d {
                    InstData::StackAddr { slot, .. } => {
                        let s = slot.0;
                        if (s as usize) < nslots {
                            referenced[s as usize] = true;
                            let r = f.first_result(inst).index();
                            if origin[r] != s {
                                origin[r] = s;
                                changed = true;
                            }
                        }
                    }
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                        let a = origin[f.resolve(arg).index()];
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], a, &mut escaped) {
                            changed = true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, b_arg] } => {
                        let oa = origin[f.resolve(a).index()];
                        let ob = origin[f.resolve(b_arg).index()];
                        let res = match (oa < nslots as u32, ob < nslots as u32) {
                            (true, false) => oa,
                            (false, true) => ob,
                            (true, true) => {
                                mark_esc(oa, &mut escaped);
                                mark_esc(ob, &mut escaped);
                                ORIG_MULTI
                            }
                            (false, false) => {
                                if oa == ORIG_MULTI || ob == ORIG_MULTI {
                                    ORIG_MULTI
                                } else {
                                    ORIG_NON_SLOT
                                }
                            }
                        };
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], res, &mut escaped) {
                            changed = true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [a, b_arg] } => {
                        let oa = origin[f.resolve(a).index()];
                        let ob = origin[f.resolve(b_arg).index()];
                        let res = if oa < nslots as u32 && ob >= nslots as u32 && ob != ORIG_MULTI {
                            oa
                        } else {
                            mark_esc(oa, &mut escaped);
                            mark_esc(ob, &mut escaped);
                            if oa == ORIG_MULTI || ob == ORIG_MULTI || oa < nslots as u32 || ob < nslots as u32 {
                                ORIG_MULTI
                            } else {
                                ORIG_NON_SLOT
                            }
                        };
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], res, &mut escaped) {
                            changed = true;
                        }
                    }
                    InstData::Select { cond, args: [a, b_arg] } => {
                        let oc = origin[f.resolve(cond).index()];
                        mark_esc(oc, &mut escaped);
                        let oa = origin[f.resolve(a).index()];
                        let ob = origin[f.resolve(b_arg).index()];
                        let res = if oa == ob {
                            oa
                        } else if oa == ORIG_UNSEEN {
                            ob
                        } else if ob == ORIG_UNSEEN {
                            oa
                        } else {
                            mark_esc(oa, &mut escaped);
                            mark_esc(ob, &mut escaped);
                            ORIG_MULTI
                        };
                        let r = f.first_result(inst).index();
                        if merge_origin(&mut origin[r], res, &mut escaped) {
                            changed = true;
                        }
                    }
                    _ => {
                        for r in f.inst_results(inst) {
                            if origin[r.index()] == ORIG_UNSEEN {
                                origin[r.index()] = ORIG_NON_SLOT;
                            }
                        }
                    }
                }
            }
            if let Some(term) = f.terminator(b) {
                f.for_each_dest(term, |dest| {
                    if round == 0 && in_rpo && visited[dest.block.index()] {
                        retreats = true;
                    }
                    let params = f.block_params(dest.block);
                    for (&arg, &param) in f.list(dest.args).iter().zip(params) {
                        let a = origin[f.resolve(arg).index()];
                        let a = if a == ORIG_UNSEEN { ORIG_NON_SLOT } else { a };
                        if merge_origin(&mut origin[f.resolve(param).index()], a, &mut escaped) {
                            changed = true;
                        }
                    }
                });
            }
        }
        debug_assert!(!(round == 1 && acyclic && changed), "stack slot provenance of loop-free {} moved after one round", f.name);
        if round == 0 {
            acyclic = in_rpo && !retreats;
        }
        if !changed || (acyclic && !cfg!(debug_assertions)) {
            prov_settled = true;
            break;
        }
    }
    if !prov_settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Any unreferenced, zero-size, canary, or debug-variable slot of this
    // function is excluded from sharing (each gets its own frame slot).
    // Non-debug slots in the same function, and all slots in functions
    // without debug variables, still share frame space normally.
    // When more active slots remain than fit in the bitset budget (`slot_cap`),
    // keep the largest slots so large aggregates still share frame space while
    // the remaining smallest slots stay in singleton groups.
    let mut debug_pinned = Vec::new();
    if let Some(dbg) = decls.debug.as_deref()
        && !dbg.vars.is_empty()
        && let Some(fid) = decls.func_by_name(&f.name)
        && dbg.has_vars_for(fid)
    {
        debug_pinned.resize(nslots, false);
        dbg.for_each_var(fid, |dv| {
            if let Some(slot) = dv.slot
                && (slot as usize) < nslots
            {
                debug_pinned[slot as usize] = true;
            }
        });
    }
    // Small volatile-accessed slots (such as `black_box` barriers) keep their
    // own frame space so independent volatile store/reload pairs do not share
    // one stack address and trigger store-queue / mixed-width STLF stalls.
    let mut volatile_pinned = Vec::new();
    for &b in order {
        for &inst in f.block_insts(b) {
            let addr = match *f.inst(inst) {
                InstData::Load { addr, flags, .. } | InstData::Store { addr, flags, .. }
                    if flags.contains(MemFlags::VOLATILE) =>
                {
                    addr
                }
                _ => continue,
            };
            let o = origin[f.resolve(addr).index()];
            if (o as usize) < nslots && slot_size[o as usize] <= 64 {
                if volatile_pinned.is_empty() {
                    volatile_pinned.resize(nslots, false);
                }
                volatile_pinned[o as usize] = true;
            }
        }
    }
    let mut active_slots: Vec<usize> = (0..nslots)
        .filter(|&s| {
            referenced[s]
                && slot_size[s] > 0
                && canary != Some(s as u32)
                && !debug_pinned.get(s).copied().unwrap_or(false)
                && !volatile_pinned.get(s).copied().unwrap_or(false)
        })
        .collect();
    if active_slots.len() > slot_cap {
        active_slots.select_nth_unstable_by(slot_cap, |&a, &b| {
            (slot_size[b], slot_align[b], a).cmp(&(slot_size[a], slot_align[a], b))
        });
        active_slots.truncate(slot_cap);
        active_slots.sort_unstable();
    }
    let mut slot_to_act = vec![u32::MAX; nslots];
    for (ai, &s) in active_slots.iter().enumerate() {
        slot_to_act[s] = ai as u32;
    }
    let na = active_slots.len();
    if na < 2 {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 2: Inspect all uses to finalize `escaped` and record per-instruction
    // memory accesses for active slots.
    let mut inst_touches: Vec<SmallVec<[SlotTouch; 2]>> = Vec::with_capacity(order.iter().map(|&b| f.block_insts(b).len()).sum());
    let mut block_touch_range: Vec<(u32, u32)> = vec![(0, 0); f.blocks.len()];
    let mut block_invoking_idx: Vec<u32> = vec![u32::MAX; f.blocks.len()];

    let mut scoped = vec![false; nslots];
    let orig_of = |v: Value, origin: &[u32]| -> Option<u32> {
        let o = origin[f.resolve(v).index()];
        (o < nslots as u32 && slot_to_act[o as usize] != u32::MAX).then_some(o)
    };

    for &b in order {
        let start = inst_touches.len() as u32;
        let invoking = f.invoking_call(b);
        for (idx, &inst) in f.block_insts(b).iter().enumerate() {
            if invoking == Some(inst) {
                block_invoking_idx[b.index()] = idx as u32;
            }
            let mut touches: SmallVec<[SlotTouch; 2]> = SmallVec::new();
            // A use of a slot's address other than an access through it:
            // the slot escapes, and it is in use there.
            macro_rules! esc {
                ($s:expr) => {{
                    let s = $s;
                    escaped[s as usize] = true;
                    touches.push(SlotTouch::new(s, TouchKind::Use));
                }};
            }
            let d = *f.inst(inst);
            match d {
                InstData::StackAddr { slot, .. } => {
                    // Tracked as an access only if the slot turns out to be
                    // escaped (checked below using `escaped[]`).
                    let s = slot.0;
                    if (s as usize) < nslots && slot_to_act[s as usize] != u32::MAX {
                        touches.push(SlotTouch::new(s, TouchKind::Addr));
                    }
                }
                InstData::Lifetime { kind, slot } => {
                    let s = slot.0;
                    if (s as usize) < nslots && slot_to_act[s as usize] != u32::MAX {
                        scoped[s as usize] = true;
                        touches.push(SlotTouch::new(
                            s,
                            match kind {
                                LifetimeKind::Start => TouchKind::Start,
                                LifetimeKind::End => TouchKind::End,
                            },
                        ));
                    }
                }
                InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, true, false));
                    }
                }
                InstData::Store { value, addr, offset, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        let vbytes = f.value_type(f.resolve(value)).bytes();
                        let ssz = slot_size[s as usize];
                        let (full_kill, write_range) = match direct_slot_offset(f, addr) {
                            Some((ds, base_off)) if ds == s => {
                                let total = base_off + i64::from(offset);
                                if total == 0 && vbytes >= ssz {
                                    (true, (ssz <= 64).then_some((0, ssz as u8)))
                                } else if ssz <= 64 && total >= 0 && total + i64::from(vbytes) <= i64::from(ssz) {
                                    (false, Some((total as u8, (total as u32 + vbytes) as u8)))
                                } else {
                                    (false, None)
                                }
                            }
                            _ => (false, None),
                        };
                        touches.push(SlotTouch { full_kill, write_range, ..SlotTouch::access(s, false, true) });
                    }
                }
                InstData::AtomicStore { value, addr, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, false, true));
                    }
                }
                InstData::AtomicRmw { addr, value, .. } => {
                    if let Some(sv) = orig_of(value, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, true, true));
                    }
                }
                InstData::AtomicCas { addr, expected, replacement, .. } => {
                    if let Some(sv) = orig_of(expected, &origin) {
                        esc!(sv);
                    }
                    if let Some(sv) = orig_of(replacement, &origin) {
                        esc!(sv);
                    }
                    if let Some(s) = orig_of(addr, &origin) {
                        touches.push(SlotTouch::access(s, true, true));
                    }
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    if let Some(sl) = orig_of(len, &origin) {
                        esc!(sl);
                    }
                    if kind == MemOpKind::Set {
                        if let Some(ss) = orig_of(src, &origin) {
                            esc!(ss);
                        }
                    } else if let Some(ss) = orig_of(src, &origin) {
                        touches.push(SlotTouch::access(ss, true, false));
                    }
                    if let Some(sd) = orig_of(dst, &origin) {
                        let ssz = slot_size[sd as usize];
                        let len_const = f.iconst_value(f.resolve(len)).filter(|&n| n >= 0).map(|n| n as u64);
                        let (full_kill, write_range) = match (direct_slot_offset(f, dst), len_const) {
                            (Some((ds, off)), Some(n)) if ds == sd => {
                                if off == 0 && n >= u64::from(ssz) {
                                    (true, (ssz <= 64).then_some((0, ssz as u8)))
                                } else if ssz <= 64 && off >= 0 && (off as u64) + n <= u64::from(ssz) {
                                    (false, Some((off as u8, (off as u64 + n) as u8)))
                                } else {
                                    (false, None)
                                }
                            }
                            _ => (false, None),
                        };
                        touches.push(SlotTouch { full_kill, write_range, ..SlotTouch::access(sd, false, true) });
                    }
                }
                InstData::Call { callee, args } => {
                    let sig = decls.funcs.get(callee.index()).map(|d| &d.sig);
                    let arg_list = f.list(args);
                    for (k, &a) in arg_list.iter().enumerate() {
                        let Some(s) = orig_of(a, &origin) else { continue };
                        match sig.and_then(|sig| abi_nocapture_param(sig, k)) {
                            Some(ArgPurpose::StructReturn) => {
                                let same_elsewhere = arg_list.iter().enumerate().any(|(j, &other)| j != k && orig_of(other, &origin) == Some(s));
                                // StructReturn storage may be larger than the returned value and
                                // unwritten bytes preserve caller contents, so it is never a full kill.
                                touches.push(SlotTouch::access(s, same_elsewhere, true));
                            }
                            Some(ArgPurpose::ByRef) => {
                                touches.push(SlotTouch::access(s, true, true));
                            }
                            _ => esc!(s),
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } => {
                    if let Some(sc) = orig_of(callee, &origin) {
                        esc!(sc);
                    }
                    let sig_data = &f.sigs[sig.index()];
                    let arg_list = f.list(args);
                    for (k, &a) in arg_list.iter().enumerate() {
                        let Some(s) = orig_of(a, &origin) else { continue };
                        match abi_nocapture_param(sig_data, k) {
                            Some(ArgPurpose::StructReturn) => {
                                let same_elsewhere = arg_list.iter().enumerate().any(|(j, &other)| j != k && orig_of(other, &origin) == Some(s));
                                // StructReturn storage may be larger than the returned value and
                                // unwritten bytes preserve caller contents, so it is never a full kill.
                                touches.push(SlotTouch::access(s, same_elsewhere, true));
                            }
                            Some(ArgPurpose::ByRef) => {
                                touches.push(SlotTouch::access(s, true, true));
                            }
                            _ => esc!(s),
                        }
                    }
                }
                InstData::Unary { op: UnaryOp::NonNull, .. }
                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                | InstData::Select { .. }
                | InstData::Jump { .. }
                | InstData::Invoke { .. } => {}
                InstData::Brif { cond, .. } => {
                    if let Some(s) = orig_of(cond, &origin) {
                        esc!(s);
                    }
                }
                InstData::Switch { arg, .. } => {
                    if let Some(s) = orig_of(arg, &origin) {
                        esc!(s);
                    }
                }
                _ => {
                    f.for_each_arg(inst, |a| {
                        if let Some(s) = orig_of(a, &origin) {
                            esc!(s);
                        }
                    });
                }
            }
            inst_touches.push(touches);
        }
        block_touch_range[b.index()] = (start, inst_touches.len() as u32);
    }

    // Step 3: Compute forward `touched_in` and backward `read_in` over the CFG.
    let nb = f.blocks.len();
    let w = na.div_ceil(64);
    let set_bit = |bits: &mut [u64], a: usize| bits[a / 64] |= 1u64 << (a % 64);
    let clear_bit = |bits: &mut [u64], a: usize| bits[a / 64] &= !(1u64 << (a % 64));
    let has_bit = |bits: &[u64], a: usize| (bits[a / 64] >> (a % 64)) & 1 != 0;

    let mut escaped_mask = vec![0u64; w];
    for (ai, &s) in active_slots.iter().enumerate() {
        if escaped[s] {
            set_bit(&mut escaped_mask, ai);
        }
    }

    // Per-block summaries (a `lifetime_start` of a non-escaping slot counts
    // as a full overwrite that touches nothing):
    // - `touch_gen`: slots accessed in `b` (for escaped slots: `StackAddr` or
    //   any access; for non-escaping slots: any read or write). For escaped
    //   scoped slots: `lifetime_start` or any use, after their last
    //   `lifetime_end` in `b`.
    // - `touch_kill`: escaped scoped slots whose last event in `b` is a
    //   `lifetime_end`.
    // - `read_gen`: non-escaping slots read (or partially accessed) before a full kill.
    // - `full_kill`: non-escaping slots provably overwritten in full before any read
    //   and before `invoking_call(b)`.
    // - `first_kill_pos`: instruction index within `b` of the first write of a
    //   `full_kill` slot (used during the intra-block backward walk).
    let mut touch_gen = vec![0u64; nb * w];
    let mut touch_kill = vec![0u64; nb * w];
    let mut read_gen = vec![0u64; nb * w];
    let mut full_kill = vec![0u64; nb * w];
    let mut block_first_kill: Vec<SmallVec<[(u32, u32); 4]>> = vec![SmallVec::new(); nb];
    // Per slot, within the current block: the bytes its stores cover so far
    // and where its first write is. `written` lists the slots that have
    // them set, so a block resets only those (a function of hundreds of
    // slots has thousands of blocks that write one or two).
    let mut byte_mask = vec![0u64; na];
    let mut first_write_idx = vec![u32::MAX; na];
    let mut written: Vec<u32> = Vec::new();

    for &b in order {
        let bi = b.index();
        let (ts, te) = block_touch_range[bi];
        let inv_idx = block_invoking_idx[bi];
        for ai in written.drain(..) {
            byte_mask[ai as usize] = 0;
            first_write_idx[ai as usize] = u32::MAX;
        }
        let tg = &mut touch_gen[bi * w..(bi + 1) * w];
        let tk = &mut touch_kill[bi * w..(bi + 1) * w];
        let rg = &mut read_gen[bi * w..(bi + 1) * w];
        let fk = &mut full_kill[bi * w..(bi + 1) * w];

        for (rel, touches) in inst_touches[ts as usize..te as usize].iter().enumerate() {
            let before_invoke = (rel as u32) < inv_idx;
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                let is_esc = escaped[t.slot as usize];
                if is_esc && scoped[t.slot as usize] {
                    // Live from `lifetime_start` or any use (not from its
                    // `StackAddr`) to `lifetime_end`.
                    match t.kind {
                        TouchKind::Addr => {}
                        TouchKind::End => {
                            clear_bit(tg, ai);
                            set_bit(tk, ai);
                        }
                        _ => set_bit(tg, ai),
                    }
                    continue;
                }
                if is_esc {
                    // Escaped slot starts being live at StackAddr or any access.
                    set_bit(tg, ai);
                    continue;
                }
                if t.kind == TouchKind::Start {
                    // The contents are new: nothing reads what was there
                    // before, as after a full overwrite (but no access).
                    if !has_bit(fk, ai) && !has_bit(rg, ai) {
                        set_bit(fk, ai);
                        block_first_kill[bi].push((ai as u32, rel as u32));
                    }
                    continue;
                }
                if !t.read && !t.write {
                    // Pure StackAddr of a non-escaping slot does not touch
                    // memory, nor does its `lifetime_end`.
                    continue;
                }
                set_bit(tg, ai);
                if has_bit(fk, ai) || has_bit(rg, ai) {
                    continue;
                }
                if t.read {
                    set_bit(rg, ai);
                    continue;
                }
                if t.write && before_invoke {
                    if first_write_idx[ai] == u32::MAX {
                        first_write_idx[ai] = rel as u32;
                        written.push(ai as u32);
                    }
                    let mut killed = t.full_kill;
                    if !killed
                        && let Some((lo, hi)) = t.write_range
                    {
                        let ssz = slot_size[t.slot as usize];
                        if ssz <= 64 && hi > lo {
                            let bits = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
                            byte_mask[ai] |= bits;
                            let want = if ssz == 64 { u64::MAX } else { (1u64 << ssz) - 1 };
                            if byte_mask[ai] == want {
                                killed = true;
                            }
                        }
                    }
                    if killed {
                        set_bit(fk, ai);
                        block_first_kill[bi].push((ai as u32, first_write_idx[ai]));
                    }
                }
            }
        }
    }

    // Forward dataflow: `touched_in[b]` = union of `touched_out[p]` over preds `p`.
    let mut touched_in = vec![0u64; nb * w];
    let mut touched_out = vec![0u64; nb * w];
    for &b in order {
        let bi = b.index();
        for k in 0..w {
            touched_out[bi * w + k] = touch_gen[bi * w + k];
        }
    }
    // A round looks again only at the blocks a predecessor of which changed
    // since their last visit: any other one would compute what it has. The
    // rounds are those of a visit of every block (same sets after each, as
    // many of them), without walking thousands of blocks again for the few
    // that still move.
    let mut dirty = vec![true; nb];
    let mut fwd_settled = false;
    for _ in 0..32 {
        let mut changed = false;
        for &b in order {
            let bi = b.index();
            if !std::mem::take(&mut dirty[bi]) {
                continue;
            }
            let mut out_changed = false;
            for k in 0..w {
                let mut tin = touched_in[bi * w + k];
                for &p in cfg.preds(b) {
                    tin |= touched_out[p.index() * w + k];
                }
                if tin != touched_in[bi * w + k] {
                    touched_in[bi * w + k] = tin;
                    changed = true;
                }
                let tout = touch_gen[bi * w + k] | (tin & !touch_kill[bi * w + k]);
                if tout != touched_out[bi * w + k] {
                    touched_out[bi * w + k] = tout;
                    out_changed = true;
                }
            }
            if out_changed {
                changed = true;
                for &s in cfg.succs(b) {
                    dirty[s.index()] = true;
                }
            }
        }
        if !changed {
            fwd_settled = true;
            break;
        }
    }
    if !fwd_settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Backward dataflow: `read_in[b]` = `read_gen[b] | (read_out[b] & !full_kill[b])`.
    let mut read_in = vec![0u64; nb * w];
    for &b in order {
        let bi = b.index();
        for k in 0..w {
            read_in[bi * w + k] = read_gen[bi * w + k];
        }
    }
    // As above, the other way: a block is looked at again when one of its
    // successors changed.
    dirty.fill(true);
    let mut settled = false;
    for _ in 0..32 {
        let mut changed = false;
        for &b in order.iter().rev() {
            let bi = b.index();
            if !std::mem::take(&mut dirty[bi]) {
                continue;
            }
            let mut in_changed = false;
            for k in 0..w {
                let mut rout = 0u64;
                for &s in cfg.succs(b) {
                    rout |= read_in[s.index() * w + k];
                }
                let rin = read_gen[bi * w + k] | (rout & !full_kill[bi * w + k]);
                if rin != read_in[bi * w + k] {
                    read_in[bi * w + k] = rin;
                    in_changed = true;
                }
            }
            if in_changed {
                changed = true;
                for &p in cfg.preds(b) {
                    dirty[p.index()] = true;
                }
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return SlotColoring::identity(slot_size, slot_align);
    }

    // Step 4: Build symmetric interference matrix over `active_slots`.
    let mut interfere = vec![0u64; na * w];
    let mut fwd_state: Vec<u64> = Vec::new();
    let mut live_read = vec![0u64; w];
    let mut live_now = vec![0u64; w];
    let mut cur_touched = vec![0u64; w];

    for &b in order {
        let bi = b.index();
        let (ts, te) = block_touch_range[bi];
        let ninst = (te - ts) as usize;
        if ninst == 0 {
            continue;
        }

        // Record `touched_before[rel]` for each instruction in `b` (forward pass).
        fwd_state.clear();
        fwd_state.reserve(ninst * w);
        cur_touched.copy_from_slice(&touched_in[bi * w..(bi + 1) * w]);
        for touches in &inst_touches[ts as usize..te as usize] {
            fwd_state.extend_from_slice(&cur_touched);
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                if escaped[t.slot as usize] && scoped[t.slot as usize] {
                    match t.kind {
                        TouchKind::Addr => {}
                        TouchKind::End => clear_bit(&mut cur_touched, ai),
                        _ => set_bit(&mut cur_touched, ai),
                    }
                } else if escaped[t.slot as usize] || t.read || t.write {
                    set_bit(&mut cur_touched, ai);
                }
            }
        }

        // Backward walk through `b`, intersecting `touched_before` with `live_read`
        // (and treating escaped slots as always read once touched).
        live_read.fill(0);
        for &s in cfg.succs(b) {
            for k in 0..w {
                live_read[k] |= read_in[s.index() * w + k];
            }
        }
        let inv_idx = block_invoking_idx[bi];
        // The block's first kills by position, met from the last one on the
        // way back (rather than all of them looked at for each instruction).
        block_first_kill[bi].sort_unstable_by_key(|&(_, kill_rel)| kill_rel);
        let kills = &block_first_kill[bi];
        let mut kc = kills.len();

        for rel in (0..ninst).rev() {
            let touches = &inst_touches[ts as usize + rel];
            if touches.is_empty() {
                continue;
            }
            let tb = &fwd_state[rel * w..(rel + 1) * w];
            for k in 0..w {
                // Live right AFTER this instruction (for escaped slots, once
                // touched before or at this instruction, always live).
                live_now[k] = (tb[k] & live_read[k]) | (tb[k] & escaped_mask[k]);
            }

            // Collect active slots touched by this instruction.
            let mut inst_slots: SmallVec<[usize; 4]> = SmallVec::new();
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize {
                    continue;
                }
                let is_esc = escaped[t.slot as usize];
                if !is_esc && !t.read && !t.write {
                    continue;
                }
                // A scoped slot is not in use at its `StackAddr`, nor at
                // its `lifetime_end` (live until then anyway).
                if is_esc && scoped[t.slot as usize] && matches!(t.kind, TouchKind::Addr | TouchKind::End) {
                    continue;
                }
                if !inst_slots.contains(&ai) {
                    inst_slots.push(ai);
                }
                // Any touched slot conflicts with everything currently live.
                for k in 0..w {
                    interfere[ai * w + k] |= live_now[k];
                }
            }
            // Any two slots accessed by the same instruction conflict with each other.
            for idx_a in 0..inst_slots.len() {
                let a = inst_slots[idx_a];
                for &c in &inst_slots[idx_a + 1..] {
                    set_bit(&mut interfere[a * w..(a + 1) * w], c);
                    set_bit(&mut interfere[c * w..(c + 1) * w], a);
                }
            }

            // Update backward `live_read` for instructions before `rel`: apply
            // full kills first, then reads (so an instruction that both reads
            // and writes the same slot keeps it live before the instruction).
            let before_invoke = (rel as u32) < inv_idx;
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize || escaped[t.slot as usize] {
                    continue;
                }
                if (t.write && !t.read && t.full_kill && before_invoke) || t.kind == TouchKind::Start {
                    live_read[ai / 64] &= !(1u64 << (ai % 64));
                }
            }
            while kc > 0 && kills[kc - 1].1 > rel as u32 {
                kc -= 1;
            }
            while kc > 0 && kills[kc - 1].1 == rel as u32 {
                let ai = kills[kc - 1].0 as usize;
                live_read[ai / 64] &= !(1u64 << (ai % 64));
                kc -= 1;
            }
            for t in touches {
                let ai = slot_to_act[t.slot as usize] as usize;
                if ai == u32::MAX as usize || escaped[t.slot as usize] {
                    continue;
                }
                if t.read {
                    set_bit(&mut live_read, ai);
                }
            }
        }
    }

    // Symmetrize interference matrix and clear diagonal.
    for a in 0..na {
        interfere[a * w + a / 64] &= !(1u64 << (a % 64));
        for k in 0..w {
            let mut bits = interfere[a * w + k];
            while bits != 0 {
                let c = 64 * k + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                set_bit(&mut interfere[c * w..(c + 1) * w], a);
            }
        }
    }

    // Step 5: Greedy coloring (largest size & alignment first).
    let mut act_order: Vec<usize> = (0..na).collect();
    act_order.sort_unstable_by(|&a, &b| {
        let (sa, sb) = (active_slots[a], active_slots[b]);
        (slot_size[sb], slot_align[sb], sa).cmp(&(slot_size[sa], slot_align[sa], sb))
    });

    struct Group {
        size: u32,
        align: u32,
        members: SmallVec<[u64; 2]>,
    }
    let mut groups: Vec<(u32, u32)> = Vec::with_capacity(nslots);
    let mut color_groups: Vec<Group> = Vec::new();
    let mut group_of = vec![u32::MAX; nslots];

    let conflicts = |ai: usize, members: &[u64]| -> bool {
        let row = &interfere[ai * w..(ai + 1) * w];
        row.iter().zip(members).any(|(&x, &y)| (x & y) != 0)
    };
    let align_compat = |a: u32, b: u32| -> bool {
        let (lo, hi) = (a.min(b).max(1), a.max(b).max(1));
        hi % lo == 0
    };

    for ai in act_order {
        let s = active_slots[ai];
        let sz = slot_size[s];
        let al = slot_align[s].max(1);
        // Prefer exact (size, align) match, then the tightest-fitting
        // (Best-Fit via `rposition` over descending-size `color_groups`) group
        // that already satisfies size & align, then the tightest-fitting group
        // with size >= sz whose alignment can be bumped cleanly without
        // introducing new over-alignment (>16).
        let picked = color_groups
            .iter()
            .position(|g| g.size == sz && g.align == al && !conflicts(ai, &g.members))
            .or_else(|| {
                color_groups
                    .iter()
                    .rposition(|g| g.size >= sz && g.align >= al && align_compat(g.align, al) && !conflicts(ai, &g.members))
            })
            .or_else(|| {
                color_groups.iter().rposition(|g| {
                    g.size >= sz && al <= 16 && align_compat(g.align, al) && !conflicts(ai, &g.members)
                })
            });
        if let Some(gi) = picked {
            let g = &mut color_groups[gi];
            g.align = g.align.max(al);
            groups[gi].1 = g.align;
            set_bit(&mut g.members, ai);
            group_of[s] = gi as u32;
        } else {
            let gi = color_groups.len() as u32;
            let mut members = SmallVec::from_elem(0u64, w);
            set_bit(&mut members, ai);
            color_groups.push(Group { size: sz, align: al, members });
            groups.push((sz, al));
            group_of[s] = gi;
        }
    }

    // Assign each excluded slot (unreferenced, size-0, canary) its own group.
    for s in 0..nslots {
        if group_of[s] == u32::MAX {
            group_of[s] = groups.len() as u32;
            groups.push((slot_size[s], slot_align[s]));
        }
    }

    SlotColoring { group_of, groups }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::builder::{FunctionBuilder, SsaState};

    fn make_decls() -> ModuleDecls {
        ModuleDecls::default()
    }

    #[test]
    fn disjoint_same_block_slots_share_one_group() {
        let mut f = Function::new("disjoint", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 8);
        let s1 = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 11);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn disjoint_slots_in_a_function_with_more_blocks_than_the_old_cap_share() {
        // The per-block slot bitsets are one word per block here: a long
        // chain of blocks with two slots stays far inside the word budget,
        // where a flat block-count cap gave every slot its own group.
        let mut f = Function::new("many_blocks", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 11);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let n: usize = 2100;
        let chain: Vec<Block> = (0..n).map(|_| b.create_block()).collect();
        b.jump(chain[0], &[]);
        for i in 0..n - 1 {
            b.switch_to_block(chain[i]);
            b.jump(chain[i + 1], &[]);
        }
        b.switch_to_block(chain[n - 1]);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn overlapping_same_block_slots_do_not_share() {
        let mut f = Function::new("overlap", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c1 = b.iconst(Type::I64, 11);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c1, p0, 0);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn loop_carried_slot_does_not_share_with_loop_local_slot() {
        let mut f = Function::new("loop_carry", Signature::new(&[Type::I64], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let n = b.append_block_param(entry, Type::I64);
        let header = b.create_block();
        let i = b.append_block_param(header, Type::I64);
        let exit = b.create_block();

        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let zero = b.iconst(Type::I64, 0);
        b.store(MemFlags::trusted(), zero, p0, 0);
        b.jump(header, &[zero]);

        b.switch_to_block(header);
        // s1 is written while s0 is live across the loop back-edge.
        let acc = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let next_acc = b.iadd(acc, i);
        b.store(MemFlags::trusted(), next_acc, p0, 0);
        let p1 = b.stack_addr(s1, 0);
        b.store(MemFlags::trusted(), i, p1, 0);
        let tmp = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let one = b.iconst(Type::I64, 1);
        let next_i = b.iadd(tmp, one);
        let cond = b.icmp(IntCC::Ult, next_i, n);
        b.brif(cond, header, &[next_i], exit, &[]);

        b.switch_to_block(exit);
        let res = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        b.ret(&[res]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn escaped_slot_held_across_call_does_not_share() {
        let mut decls = ModuleDecls::default();
        let ext_fn = decls.declare_func("ext_capture", Signature::new(&[Type::I64], &[]), Linkage::Import);
        let ext_use = decls.declare_func("ext_use", Signature::new(&[], &[Type::I64]), Linkage::Import);

        let mut f = Function::new("escaped", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 42);
        b.store(MemFlags::trusted(), c1, p0, 0);
        b.call(ext_fn, &[p0], &[]);
        // s1 is non-escaping, used after ext_capture(p0) and before ext_use()
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 99);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let call_i = b.call(ext_use, &[], &[Type::I64]);
        let r0 = b.func.first_result(call_i);
        let sum = b.iadd(v1, r0);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn pointer_comparison_escapes_slots() {
        let mut f = Function::new("ptr_cmp", Signature::new(&[], &[Type::I8]));
        let s0 = f.create_stack_slot(8, 8);
        let s1 = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let eq = b.icmp(IntCC::Eq, p0, p1);
        b.ret(&[eq]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn disjoint_full_killed_slots_inside_loop_share() {
        let mut f = Function::new("loop_disjoint", Signature::new(&[Type::I64], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 8);
        let s1 = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let n = b.append_block_param(entry, Type::I64);
        let header = b.create_block();
        let i = b.append_block_param(header, Type::I64);
        let acc = b.append_block_param(header, Type::I64);
        let exit = b.create_block();
        let out = b.append_block_param(exit, Type::I64);

        b.switch_to_block(entry);
        let zero = b.iconst(Type::I64, 0);
        b.jump(header, &[zero, zero]);

        b.switch_to_block(header);
        // Full 16-byte init of s0 (two 8-byte stores covering [0..16))
        let p0 = b.stack_addr(s0, 0);
        b.store(MemFlags::trusted(), i, p0, 0);
        b.store(MemFlags::trusted(), acc, p0, 8);
        let a0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let a1 = b.load(Type::I64, MemFlags::trusted(), p0, 8);
        let t0 = b.iadd(a0, a1);
        // Full 16-byte init of s1 (two 8-byte stores covering [0..16))
        let p1 = b.stack_addr(s1, 0);
        b.store(MemFlags::trusted(), t0, p1, 0);
        b.store(MemFlags::trusted(), i, p1, 8);
        let b0 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let b1 = b.load(Type::I64, MemFlags::trusted(), p1, 8);
        let next_acc = b.iadd(b0, b1);
        let one = b.iconst(Type::I64, 1);
        let next_i = b.iadd(i, one);
        let cond = b.icmp(IntCC::Ult, next_i, n);
        b.brif(cond, header, &[next_i, next_acc], exit, &[next_acc]);

        b.switch_to_block(exit);
        b.ret(&[out]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn alignment_preserved_when_merging_disjoint_slots() {
        let mut f = Function::new("align_merge", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 4);
        let s1 = f.create_stack_slot(16, 16);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(Type::I64, 1);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(Type::I64, 2);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[4, 16]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.groups[0], (16, 16));
    }

    #[test]
    fn same_instruction_memcpy_slots_do_not_share() {
        let mut f = Function::new("memcpy_overlap", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(16, 8);
        let s1 = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c1 = b.iconst(Type::I64, 7);
        b.store(MemFlags::trusted(), c1, p0, 0);
        let len = b.iconst(Type::I64, 16);
        b.memop(MemOpKind::Copy, p1, p0, len);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        b.ret(&[v1]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
        assert_eq!(c.groups.len(), 2);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn sret_nocapture_disjoint_slots_share() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[], &[]);
        sig.params.push(AbiParam { ty: Type::I64, purpose: ArgPurpose::StructReturn, ..AbiParam::new(Type::I64) });
        let make_pair = decls.declare_func("make_pair", sig, Linkage::Import);

        let mut f = Function::new("sret_disjoint", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(24, 8);
        let s1 = f.create_stack_slot(24, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        b.call(make_pair, &[p0], &[]);
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        b.call(make_pair, &[p1], &[]);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[24, 24], &[8, 8]);
        assert_eq!(c.groups.len(), 1);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn forward_dataflow_unconverged_reverse_chain_does_not_merge() {
        let mut decls = ModuleDecls::default();
        let escape_fn = decls.declare_func("escape_ptr", Signature::new(&[Type::I64], &[]), Linkage::Import);
        let h_fn = decls.declare_func("h", Signature::new(&[], &[Type::I64]), Linkage::Import);

        let mut f = Function::new("rev_chain_unconverged", Signature::new(&[], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_c = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);

        // Create entry, an unreachable block (forcing `order` to fall back to `f.layout`),
        // and 40 blocks laid out in reverse execution order: entry -> chain[39] -> ... -> chain[0].
        let entry = b.create_block();
        let dead = b.create_block();
        let chain: Vec<Block> = (0..40).map(|_| b.create_block()).collect();

        b.switch_to_block(entry);
        let p_a = b.stack_addr(s_a, 0);
        let c1 = b.iconst(Type::I64, 42);
        b.store(MemFlags::trusted(), c1, p_a, 0);
        b.call(escape_fn, &[p_a], &[]);
        b.jump(chain[39], &[]);

        b.switch_to_block(dead);
        let zero = b.iconst(Type::I64, 0);
        b.ret(&[zero]);

        for i in (1..40).rev() {
            b.switch_to_block(chain[i]);
            b.jump(chain[i - 1], &[]);
        }

        b.switch_to_block(chain[0]);
        let p_c = b.stack_addr(s_c, 0);
        let c2 = b.iconst(Type::I64, 99);
        b.store(MemFlags::trusted(), c2, p_c, 0);
        let v_c = b.load(Type::I64, MemFlags::trusted(), p_c, 0);
        let call_h = b.call(h_fn, &[], &[Type::I64]);
        let r_h = b.func.first_result(call_h);
        let sum = b.iadd(v_c, r_h);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[8, 8], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn sret_does_not_full_kill_preserved_tail_bytes() {
        let mut decls = ModuleDecls::default();
        let mut sig = Signature::new(&[], &[]);
        sig.params.push(AbiParam { ty: Type::I64, purpose: ArgPurpose::StructReturn, ..AbiParam::new(Type::I64) });
        let make8 = decls.declare_func("make8", sig, Linkage::Import);

        let mut f = Function::new("sret_partial_preserve", Signature::new(&[], &[Type::I64]));
        let big = f.create_stack_slot(16, 8);
        let tmp = f.create_stack_slot(16, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);

        let p_big = b.stack_addr(big, 0);
        let c1 = b.iconst(Type::I64, 0x1111);
        b.store(MemFlags::trusted(), c1, p_big, 8);

        let p_tmp = b.stack_addr(tmp, 0);
        let c2 = b.iconst(Type::I64, 0x2222);
        b.store(MemFlags::trusted(), c2, p_tmp, 0);
        let v_tmp = b.load(Type::I64, MemFlags::trusted(), p_tmp, 0);

        b.call(make8, &[p_big], &[]);
        let v_big_tail = b.load(Type::I64, MemFlags::trusted(), p_big, 8);
        let sum = b.iadd(v_tmp, v_big_tail);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &decls, None, &[16, 16], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn provenance_unconverged_nonnull_chain_does_not_merge() {
        let mut f = Function::new("prov_unconverged", Signature::new(&[], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_c = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);

        // Create entry, an unreachable block (forcing `order` to fall back to `f.layout`),
        // and 16 blocks laid out in reverse execution order: entry -> chain[15] -> ... -> chain[0].
        // Each block wraps the pointer to `s_a` in `UnaryOp::NonNull`, requiring >8 provenance
        // propagation rounds to reach `chain[0]`.
        let entry = b.create_block();
        let dead = b.create_block();
        let chain: Vec<Block> = (0..16).map(|_| b.create_block()).collect();

        b.switch_to_block(entry);
        let p_a = b.stack_addr(s_a, 0);
        let c1 = b.iconst(Type::I64, 42);
        b.store(MemFlags::trusted(), c1, p_a, 0);
        b.jump(chain[15], &[]);

        b.switch_to_block(dead);
        let zero = b.iconst(Type::I64, 0);
        b.ret(&[zero]);

        let mut p = p_a;
        for i in (1..16).rev() {
            b.switch_to_block(chain[i]);
            p = b.unary(UnaryOp::NonNull, Type::I64, p);
            b.jump(chain[i - 1], &[]);
        }

        b.switch_to_block(chain[0]);
        p = b.unary(UnaryOp::NonNull, Type::I64, p);
        let p_c = b.stack_addr(s_c, 0);
        let c2 = b.iconst(Type::I64, 99);
        b.store(MemFlags::trusted(), c2, p_c, 0);
        let v_c = b.load(Type::I64, MemFlags::trusted(), p_c, 0);
        let v_a = b.load(Type::I64, MemFlags::trusted(), p, 0);
        let sum = b.iadd(v_c, v_a);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    /// The dataflow rounds look again only at the blocks next to one that
    /// changed. Here the blocks are walked in layout order (an unreachable
    /// block keeps the reverse postorder from covering the layout), against
    /// the flow, so the sets take a round per block to cross the chain and
    /// then go around the loop: `a` is live across it and keeps apart from
    /// `b`; `c`, written once `a` is read for the last time, shares with one
    /// of them.
    #[test]
    fn dirty_block_rounds_carry_liveness_through_a_reversed_chain_and_a_loop() {
        let mut f = Function::new("reversed_loop", Signature::new(&[Type::I64], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_b = f.create_stack_slot(8, 8);
        let s_c = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let n = b.append_block_param(entry, Type::I64);
        let dead = b.create_block();
        let chain: Vec<Block> = (0..12).map(|_| b.create_block()).collect();
        let header = b.create_block();
        let i = b.append_block_param(header, Type::I64);
        let body = b.create_block();
        let exit = b.create_block();

        b.switch_to_block(entry);
        let p_a = b.stack_addr(s_a, 0);
        let k7 = b.iconst(Type::I64, 7);
        b.store(MemFlags::trusted(), k7, p_a, 0);
        b.jump(chain[11], &[]);

        b.switch_to_block(dead);
        let zero = b.iconst(Type::I64, 0);
        b.ret(&[zero]);

        for k in (1..12).rev() {
            b.switch_to_block(chain[k]);
            b.jump(chain[k - 1], &[]);
        }
        b.switch_to_block(chain[0]);
        let z = b.iconst(Type::I64, 0);
        b.jump(header, &[z]);

        b.switch_to_block(header);
        let more = b.icmp(IntCC::Ult, i, n);
        b.brif(more, body, &[], exit, &[]);

        b.switch_to_block(body);
        let p_b = b.stack_addr(s_b, 0);
        b.store(MemFlags::trusted(), i, p_b, 0);
        let v_b = b.load(Type::I64, MemFlags::trusted(), p_b, 0);
        let one = b.iconst(Type::I64, 1);
        let next = b.iadd(v_b, one);
        b.jump(header, &[next]);

        b.switch_to_block(exit);
        let v_a = b.load(Type::I64, MemFlags::trusted(), p_a, 0);
        let p_c = b.stack_addr(s_c, 0);
        b.store(MemFlags::trusted(), v_a, p_c, 0);
        let v_c = b.load(Type::I64, MemFlags::trusted(), p_c, 0);
        b.ret(&[v_c]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8, 8], &[8, 8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1], "a is live across the loop that uses b");
        assert_eq!(c.groups.len(), 2, "{:?}", c.group_of);
    }

    /// The bytes a block's stores cover are counted per block: a slot that
    /// one block overwrites in full with two halves, and the next one with
    /// one half only, is still read there through the other half, so it
    /// stays live from the first block into the second and keeps apart from
    /// `b`, which lives in between.
    #[test]
    fn covered_bytes_of_one_block_do_not_complete_a_store_of_the_next() {
        let mut f = Function::new("halves", Signature::new(&[], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_b = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let first = b.create_block();
        let second = b.create_block();

        b.switch_to_block(first);
        let p_a = b.stack_addr(s_a, 0);
        let lo = b.iconst(Type::I32, 1);
        let hi = b.iconst(Type::I32, 2);
        b.store(MemFlags::trusted(), lo, p_a, 0);
        b.store(MemFlags::trusted(), hi, p_a, 4);
        let whole = b.load(Type::I64, MemFlags::trusted(), p_a, 0);
        let p_b = b.stack_addr(s_b, 0);
        b.store(MemFlags::trusted(), whole, p_b, 0);
        let v_b = b.load(Type::I64, MemFlags::trusted(), p_b, 0);
        b.jump(second, &[]);

        b.switch_to_block(second);
        let lo2 = b.iconst(Type::I32, 3);
        b.store(MemFlags::trusted(), lo2, p_a, 0);
        let again = b.load(Type::I64, MemFlags::trusted(), p_a, 0);
        let sum = b.iadd(again, v_b);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8, 8], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    /// One block that overwrites, then reads, forty slots one after the
    /// other (half of them in two halves): the first kills are met from the
    /// last one on the way back, and the forty share one group.
    #[test]
    fn many_slots_killed_in_turn_in_one_block_share_one_group() {
        let n = 40;
        let mut f = Function::new("in_turn", Signature::new(&[], &[Type::I64]));
        let slots: Vec<StackSlot> = (0..n).map(|_| f.create_stack_slot(8, 8)).collect();
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let mut acc = b.iconst(Type::I64, 0);
        for (k, &s) in slots.iter().enumerate() {
            let p = b.stack_addr(s, 0);
            if k % 2 == 0 {
                let v = b.iconst(Type::I64, k as i64);
                b.store(MemFlags::trusted(), v, p, 0);
            } else {
                let lo = b.iconst(Type::I32, k as i64);
                b.store(MemFlags::trusted(), lo, p, 4);
                b.store(MemFlags::trusted(), lo, p, 0);
            }
            let v = b.load(Type::I64, MemFlags::trusted(), p, 0);
            acc = b.iadd(acc, v);
        }
        b.ret(&[acc]);

        let c = color_stack_slots(&f, &make_decls(), None, &vec![8; n], &vec![8; n]);
        assert_eq!(c.groups.len(), 1, "{:?}", c.group_of);
    }

    /// A function without a loop settles its pointer origins in one round
    /// (debug builds run the second one and check it changes nothing): a
    /// pointer to `a` merged with itself at a join stays `a`'s and lets `a`
    /// share with `c`, while a join of pointers to `b` and `d` lets both
    /// escape: written through the join, they stay live to the end and
    /// keep apart from `e`, used after it.
    #[test]
    fn loop_free_pointer_origins_settle_in_one_round() {
        let mut f = Function::new("diamonds", Signature::new(&[Type::I64], &[Type::I64]));
        let s_a = f.create_stack_slot(8, 8);
        let s_b = f.create_stack_slot(8, 8);
        let s_c = f.create_stack_slot(8, 8);
        let s_d = f.create_stack_slot(8, 8);
        let s_e = f.create_stack_slot(8, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let x = b.append_block_param(entry, Type::I64);
        let left = b.create_block();
        let right = b.create_block();
        let join = b.create_block();
        let q = b.append_block_param(join, Type::I64);
        let left2 = b.create_block();
        let right2 = b.create_block();
        let join2 = b.create_block();
        let r = b.append_block_param(join2, Type::I64);

        b.switch_to_block(entry);
        let p_a = b.stack_addr(s_a, 0);
        b.brif(x, left, &[], right, &[]);
        b.switch_to_block(left);
        b.jump(join, &[p_a]);
        b.switch_to_block(right);
        b.jump(join, &[p_a]);

        b.switch_to_block(join);
        b.store(MemFlags::trusted(), x, q, 0);
        let v_a = b.load(Type::I64, MemFlags::trusted(), q, 0);
        let p_c = b.stack_addr(s_c, 0);
        b.store(MemFlags::trusted(), v_a, p_c, 0);
        let v_c = b.load(Type::I64, MemFlags::trusted(), p_c, 0);
        b.brif(v_c, left2, &[], right2, &[]);

        b.switch_to_block(left2);
        let p_b = b.stack_addr(s_b, 0);
        b.jump(join2, &[p_b]);
        b.switch_to_block(right2);
        let p_d = b.stack_addr(s_d, 0);
        b.jump(join2, &[p_d]);

        b.switch_to_block(join2);
        b.store(MemFlags::trusted(), v_c, r, 0);
        let p_e = b.stack_addr(s_e, 0);
        b.store(MemFlags::trusted(), x, p_e, 0);
        let v_e = b.load(Type::I64, MemFlags::trusted(), p_e, 0);
        let v_r = b.load(Type::I64, MemFlags::trusted(), r, 0);
        let sum = b.iadd(v_e, v_r);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[8; 5], &[8; 5]);
        assert_eq!(c.group_of[0], c.group_of[2], "a and c are live one after the other");
        assert_ne!(c.group_of[1], c.group_of[4], "b escapes and is live where e is");
        assert_ne!(c.group_of[3], c.group_of[4], "d escapes and is live where e is");
    }

    /// `ext_capture(p)` keeps `p`: the slot escapes.
    fn capture_decls() -> (ModuleDecls, FuncId) {
        let mut decls = ModuleDecls::default();
        let ext = decls.declare_func("ext_capture", Signature::new(&[Type::I64], &[]), Linkage::Import);
        (decls, ext)
    }

    /// Two escaped 64-byte slots, each filled and handed to `ext_capture`;
    /// their addresses are made up front (as `licm` and `hoist` leave
    /// them). `scopes(b, s0, s1, phase)` adds markers: phase 0 before the
    /// first slot's use, 1 between the uses, 2 after the second's.
    fn two_escaped_uses(scopes: impl Fn(&mut FunctionBuilder, StackSlot, StackSlot, u32)) -> (Function, ModuleDecls) {
        let (decls, ext) = capture_decls();
        let mut f = Function::new("scoped", Signature::new(&[], &[]));
        let s0 = f.create_stack_slot(64, 8);
        let s1 = f.create_stack_slot(64, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c = b.iconst(Type::I64, 7);
        scopes(&mut b, s0, s1, 0);
        b.store(MemFlags::trusted(), c, p0, 0);
        b.call(ext, &[p0], &[]);
        scopes(&mut b, s0, s1, 1);
        b.store(MemFlags::trusted(), c, p1, 0);
        b.call(ext, &[p1], &[]);
        scopes(&mut b, s0, s1, 2);
        b.ret(&[]);
        (f, decls)
    }

    #[test]
    fn escaped_slots_in_disjoint_scopes_share() {
        let (f, decls) = two_escaped_uses(|b, s0, s1, phase| match phase {
            0 => b.lifetime(LifetimeKind::Start, s0),
            1 => {
                b.lifetime(LifetimeKind::End, s0);
                b.lifetime(LifetimeKind::Start, s1);
            }
            _ => b.lifetime(LifetimeKind::End, s1),
        });
        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_eq!(c.group_of[0], c.group_of[1], "s0 ends before s1 starts");
    }

    #[test]
    fn escaped_slots_without_markers_or_in_overlapping_scopes_do_not_share() {
        let (f, decls) = two_escaped_uses(|_, _, _, _| {});
        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1], "an unscoped escaped slot lives on");
        let (f, decls) = two_escaped_uses(|b, s0, s1, phase| match phase {
            0 => {
                b.lifetime(LifetimeKind::Start, s0);
                b.lifetime(LifetimeKind::Start, s1);
            }
            1 => {}
            _ => {
                b.lifetime(LifetimeKind::End, s1);
                b.lifetime(LifetimeKind::End, s0);
            }
        });
        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1], "nested scopes");
        // Only the second slot is scoped: the first one, escaped, lives on.
        let (f, decls) = two_escaped_uses(|b, _, s1, phase| match phase {
            1 => b.lifetime(LifetimeKind::Start, s1),
            2 => b.lifetime(LifetimeKind::End, s1),
            _ => {}
        });
        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1], "s0 has no end");
    }

    #[test]
    fn access_after_the_end_of_a_scope_keeps_the_slot_live() {
        // A pass that moved an access past the end (or a scope without a
        // start) only makes the slot live again from that access.
        let (decls, ext) = capture_decls();
        let mut f = Function::new("late", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(64, 8);
        let s1 = f.create_stack_slot(64, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c = b.iconst(Type::I64, 7);
        b.lifetime(LifetimeKind::Start, s0);
        b.store(MemFlags::trusted(), c, p0, 0);
        b.call(ext, &[p0], &[]);
        b.lifetime(LifetimeKind::End, s0);
        b.lifetime(LifetimeKind::Start, s1);
        b.store(MemFlags::trusted(), c, p1, 0);
        b.call(ext, &[p1], &[]);
        let late = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        b.lifetime(LifetimeKind::End, s1);
        b.ret(&[late]);
        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn scopes_inside_a_loop_share() {
        // The shape of two inlined calls in a loop body: each slot lives
        // from its start to its end on every turn, not around the loop.
        let (decls, ext) = capture_decls();
        let mut f = Function::new("loop_scopes", Signature::new(&[Type::I64], &[]));
        let s0 = f.create_stack_slot(64, 8);
        let s1 = f.create_stack_slot(64, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let n = b.append_block_param(entry, Type::I64);
        let header = b.create_block();
        let exit = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        b.jump(header, &[]);
        b.switch_to_block(header);
        b.lifetime(LifetimeKind::Start, s0);
        b.store(MemFlags::trusted(), n, p0, 0);
        b.call(ext, &[p0], &[]);
        b.lifetime(LifetimeKind::End, s0);
        b.lifetime(LifetimeKind::Start, s1);
        b.store(MemFlags::trusted(), n, p1, 8);
        b.call(ext, &[p1], &[]);
        b.lifetime(LifetimeKind::End, s1);
        b.brif(n, header, &[], exit, &[]);
        b.switch_to_block(exit);
        b.ret(&[]);
        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_eq!(c.group_of[0], c.group_of[1]);
    }

    #[test]
    fn a_start_ends_what_a_nonescaping_slot_held_on_the_last_turn() {
        // Partial stores never kill a slot's contents: without the starts,
        // what each slot holds is read on the next turn as far as the
        // reads can tell, and both slots stay live around the loop.
        for scoped in [false, true] {
            let mut f = Function::new("partial", Signature::new(&[Type::I64], &[Type::I64]));
            let s0 = f.create_stack_slot(16, 8);
            let s1 = f.create_stack_slot(16, 8);
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let n = b.append_block_param(entry, Type::I64);
            let header = b.create_block();
            let acc = b.append_block_param(header, Type::I64);
            let exit = b.create_block();
            b.switch_to_block(entry);
            let p0 = b.stack_addr(s0, 0);
            let p1 = b.stack_addr(s1, 0);
            b.jump(header, &[n]);
            b.switch_to_block(header);
            if scoped {
                b.lifetime(LifetimeKind::Start, s0);
            }
            b.store(MemFlags::trusted(), acc, p0, 0);
            let x = b.load(Type::I64, MemFlags::trusted(), p0, 0);
            if scoped {
                b.lifetime(LifetimeKind::End, s0);
                b.lifetime(LifetimeKind::Start, s1);
            }
            b.store(MemFlags::trusted(), x, p1, 8);
            let y = b.load(Type::I64, MemFlags::trusted(), p1, 8);
            if scoped {
                b.lifetime(LifetimeKind::End, s1);
            }
            b.brif(y, header, &[y], exit, &[]);
            b.switch_to_block(exit);
            b.ret(&[y]);
            let c = color_stack_slots(&f, &make_decls(), None, &[16, 16], &[8, 8]);
            assert_eq!(c.group_of[0] == c.group_of[1], scoped, "scoped: {scoped}");
        }
    }

    /// Naive reference model of the liveness: a slot is live from its first
    /// access to its last, so two slots interfere exactly when their
    /// intervals overlap. Plain `O(n^2)` intervals, independent of the
    /// word-indexed bitset.
    fn naive_interference(lifetimes: &[(usize, usize, usize)]) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for (i, &(s, lo, hi)) in lifetimes.iter().enumerate() {
            for &(t, lo2, hi2) in &lifetimes[i + 1..] {
                if lo <= hi2 && lo2 <= hi {
                    pairs.push((s, t));
                }
            }
        }
        pairs
    }

    /// More live slots at once than a bitset word holds: 130 slots whose
    /// lifetimes come from a table, checked against the naive model above.
    /// Slots 0..=64 and 128 are all live together across the slot-64 word
    /// boundary, and slot 70 comes and goes inside slot 6's lifetime: a clear
    /// of the wrong word (slot 70's end clearing slot 6) would drop a pair the
    /// model says overlaps and let a later slot reuse live memory. Slot 65,
    /// disjoint from everything, still reuses a group: the optimisation fires.
    #[test]
    fn crossing_a_bitset_word_keeps_live_slots_apart() {
        let n = 130;
        // (slot, first access, last access): one store at the first, one load
        // at the last, so the slot is live in between.
        let mut lifetimes: Vec<(usize, usize, usize)> = Vec::new();
        for s in 0..65 {
            lifetimes.push((s, s, 300 + s));
        }
        lifetimes.push((128, 65, 365));
        // In the second word, inside slot 6's lifetime.
        lifetimes.push((129, 70, 80));
        lifetimes.push((70, 100, 110));
        // After every other lifetime: genuinely disjoint.
        lifetimes.push((65, 400, 410));
        // Every other slot stays referenced (hence active, so a slot is a
        // bitset index) in a disjoint tail.
        let mut t = 500;
        for s in (65..n).filter(|s| ![65, 70, 128, 129].contains(s)) {
            lifetimes.push((s, t, t + 1));
            t += 2;
        }
        assert_eq!(lifetimes.len(), n);

        let mut events: Vec<(usize, usize, bool)> = Vec::new(); // (time, slot, load)
        for &(s, lo, hi) in &lifetimes {
            events.push((lo, s, false));
            events.push((hi, s, true));
        }
        events.sort_unstable_by_key(|e| e.0);

        let mut f = Function::new("cross_word", Signature::new(&[], &[Type::I64]));
        let slots: Vec<StackSlot> = (0..n).map(|_| f.create_stack_slot(8, 8)).collect();
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let mut acc = b.iconst(Type::I64, 0);
        for &(_, s, load) in &events {
            let p = b.stack_addr(slots[s], 0);
            if load {
                let v = b.load(Type::I64, MemFlags::trusted(), p, 0);
                acc = b.iadd(acc, v);
            } else {
                let v = b.iconst(Type::I64, s as i64);
                b.store(MemFlags::trusted(), v, p, 0);
            }
        }
        b.ret(&[acc]);

        let c = color_stack_slots(&f, &make_decls(), None, &vec![8; n], &vec![8; n]);
        for (a, d) in naive_interference(&lifetimes) {
            assert_ne!(c.group_of[a], c.group_of[d], "overlapping slots {a} and {d} share group {}", c.group_of[a]);
        }
        // Slot 70's end does not clear slot 6: slot 6 is still live, and slot
        // 129 is touched only in between.
        assert_ne!(c.group_of[6], c.group_of[70]);
        assert_ne!(c.group_of[6], c.group_of[129]);
        // The optimisation still fires for a disjoint slot.
        assert_eq!(c.group_of[65], c.group_of[0]);
        assert!(c.groups.len() < n, "{} groups", c.groups.len());
    }

    #[test]
    fn disjoint_48_arms_over_slot_cap_still_color_large_slots() {
        // 48 disjoint switch arms, each with 2 large 32 KiB escaped scoped
        // structs plus 24 small 8-byte slots (1,248 active slots total,
        // exceeding `MAX_SLOTS = 1024`). The 96 large slots must still be
        // prioritized into the coloring budget and collapse to 2 groups
        // (64 KiB total instead of 3 MiB), while excluded small slots keep
        // their own singleton groups.
        let (decls, ext) = capture_decls();
        let arms = 48usize;
        let small_per_arm = 24usize;
        let mut f = Function::new("big_match_over_cap", Signature::new(&[Type::I64], &[Type::I64]));
        let mut big_a = Vec::with_capacity(arms);
        let mut big_b = Vec::with_capacity(arms);
        let mut smalls = Vec::with_capacity(arms * small_per_arm);
        for _ in 0..arms {
            big_a.push(f.create_stack_slot(32768, 8));
            big_b.push(f.create_stack_slot(32768, 8));
            for _ in 0..small_per_arm {
                smalls.push(f.create_stack_slot(8, 8));
            }
        }
        assert!(f.slots.len() > MAX_SLOTS);
        let sizes: Vec<u32> = f.slots.iter().map(|s| s.size).collect();
        let aligns: Vec<u32> = f.slots.iter().map(|s| s.align).collect();

        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let discr = b.append_block_param(entry, Type::I64);
        let exit = b.create_block();
        let res = b.append_block_param(exit, Type::I64);
        let arm_blocks: Vec<Block> = (0..arms).map(|_| b.create_block()).collect();

        let default_blk = b.create_block();
        b.switch_to_block(entry);
        let cases: Vec<(u64, Block)> = arm_blocks.iter().enumerate().map(|(k, &blk)| (k as u64, blk)).collect();
        b.switch(discr, &cases, default_blk);
        b.switch_to_block(default_blk);
        let zero = b.iconst(Type::I64, 0);
        b.jump(exit, &[zero]);

        for k in 0..arms {
            b.switch_to_block(arm_blocks[k]);
            let sa = big_a[k];
            let sb = big_b[k];
            b.lifetime(LifetimeKind::Start, sa);
            b.lifetime(LifetimeKind::Start, sb);
            let pa = b.stack_addr(sa, 0);
            let pb = b.stack_addr(sb, 0);
            b.call(ext, &[pa], &[]);
            b.call(ext, &[pb], &[]);
            let va = b.load(Type::I64, MemFlags::trusted(), pa, 0);
            let vb = b.load(Type::I64, MemFlags::trusted(), pb, 0);
            let mut acc = b.iadd(va, vb);
            for j in 0..small_per_arm {
                let ss = smalls[k * small_per_arm + j];
                let ps = b.stack_addr(ss, 0);
                b.store(MemFlags::trusted(), acc, ps, 0);
                let vs = b.load(Type::I64, MemFlags::trusted(), ps, 0);
                acc = b.iadd(acc, vs);
            }
            b.lifetime(LifetimeKind::End, sb);
            b.lifetime(LifetimeKind::End, sa);
            b.jump(exit, &[acc]);
        }

        b.switch_to_block(exit);
        b.ret(&[res]);

        let c = color_stack_slots(&f, &decls, None, &sizes, &aligns);
        let big_bytes: u64 = c.groups.iter().filter(|&&(sz, _)| sz >= 32768).map(|&(sz, _)| u64::from(sz)).sum();
        assert_eq!(big_bytes, 65536, "96 disjoint 32 KiB slots should share 2 groups (64 KiB), got {big_bytes}");
        for k in 0..arms {
            assert_ne!(c.group_of[big_a[k].index()], c.group_of[big_b[k].index()], "arm {k} live pair overlaps");
        }
    }

    #[test]
    fn large_slot_merged_with_excluded_small_slot_in_select_still_escapes() {
        // Even when a small slot falls outside the `MAX_SLOTS` coloring cap,
        // provenance Step 1 must still mark a large slot escaped when their
        // addresses meet in a `select`, preventing the large slot from
        // sharing memory with a subsequent live large slot.
        let mut f = Function::new("esc_over_cap", Signature::new(&[Type::I64], &[Type::I64]));
        let big0 = f.create_stack_slot(4096, 8);
        let big1 = f.create_stack_slot(4096, 8);
        let mut smalls = Vec::with_capacity(MAX_SLOTS + 16);
        for _ in 0..MAX_SLOTS + 16 {
            smalls.push(f.create_stack_slot(8, 8));
        }
        let sizes: Vec<u32> = f.slots.iter().map(|s| s.size).collect();
        let aligns: Vec<u32> = f.slots.iter().map(|s| s.align).collect();

        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let cond = b.append_block_param(entry, Type::I64);
        b.switch_to_block(entry);
        let p0 = b.stack_addr(big0, 0);
        let p_small = b.stack_addr(*smalls.last().unwrap(), 0);
        let c1 = b.iconst(Type::I64, 11);
        b.store(MemFlags::trusted(), c1, p0, 0);
        b.store(MemFlags::trusted(), c1, p_small, 0);
        // `select` mixes `big0` and an excluded small slot: `big0` escapes.
        let chosen = b.select(cond, p0, p_small);
        // Keep all small slots referenced so `smalls.last()` is excluded by cap.
        let mut acc = c1;
        for &ss in &smalls[..smalls.len() - 1] {
            let ps = b.stack_addr(ss, 0);
            b.store(MemFlags::trusted(), acc, ps, 0);
            let vs = b.load(Type::I64, MemFlags::trusted(), ps, 0);
            acc = b.iadd(acc, vs);
        }
        // `big1` is written and read before `chosen` is read.
        let p1 = b.stack_addr(big1, 0);
        let c2 = b.iconst(Type::I64, 22);
        b.store(MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        let v_chosen = b.load(Type::I64, MemFlags::trusted(), chosen, 0);
        let out = b.iadd(v1, v_chosen);
        let out = b.iadd(out, acc);
        b.ret(&[out]);

        let c = color_stack_slots(&f, &make_decls(), None, &sizes, &aligns);
        assert_ne!(c.group_of[big0.index()], c.group_of[big1.index()]);
    }

    #[test]
    fn slot_read_in_unwind_pad_does_not_share_with_invoke_slot() {
        let mut decls = ModuleDecls::default();
        decls.unwind = true;
        let thrower = decls.declare_func("thrower", Signature::new(&[Type::I64, Type::I64], &[]), Linkage::Import);

        let mut f = Function::new("unwind_interfere", Signature::new(&[Type::I64], &[Type::I64]));
        let s0 = f.create_stack_slot(64, 8);
        let s1 = f.create_stack_slot(64, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let x = b.append_block_param(entry, Type::I64);
        let normal = b.create_block();
        let pad = b.create_block();

        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        b.store(MemFlags::trusted(), x, p0, 0);
        let p1 = b.stack_addr(s1, 0);
        b.call(thrower, &[p1, x], &[]);
        b.invoke(normal, pad, true);

        b.switch_to_block(normal);
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0);
        b.ret(&[v1]);

        b.switch_to_block(pad);
        let _lp = b.landingpad();
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0);
        b.ret(&[v0]);

        let c = color_stack_slots(&f, &decls, None, &[64, 64], &[8, 8]);
        assert_ne!(c.group_of[0], c.group_of[1], "s0 is live across invoke into unwind pad");
    }

    #[test]
    fn debug_vars_pin_only_their_own_function_and_slots() {
        let mut decls = ModuleDecls::default();
        let big_id = decls.declare_func("big_frame", Signature::new(&[Type::I64], &[Type::I64]), Linkage::Export);
        let other_id = decls.declare_func("other_fn", Signature::new(&[Type::I64], &[Type::I64]), Linkage::Export);
        let mixed_id = decls.declare_func("mixed_frame", Signature::new(&[Type::I64], &[Type::I64]), Linkage::Export);

        let build_sequential_big = |name: &str, extra_debug_slots: usize| {
            let mut f = Function::new(name, Signature::new(&[Type::I64], &[Type::I64]));
            let mut big_slots = Vec::new();
            for _ in 0..8 {
                big_slots.push(f.create_stack_slot(1024, 8));
            }
            let mut dbg_slots = Vec::new();
            for _ in 0..extra_debug_slots {
                dbg_slots.push(f.create_stack_slot(8, 8));
            }
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let mut acc = b.append_block_param(entry, Type::I64);
            b.switch_to_block(entry);
            for s in &dbg_slots {
                let p = b.stack_addr(*s, 0);
                b.store(MemFlags::trusted(), acc, p, 0);
                acc = b.load(Type::I64, MemFlags::trusted(), p, 0);
            }
            for s in &big_slots {
                let p = b.stack_addr(*s, 0);
                b.lifetime(LifetimeKind::Start, *s);
                b.store(MemFlags::trusted(), acc, p, 0);
                let v = b.load(Type::I64, MemFlags::trusted(), p, 0);
                b.lifetime(LifetimeKind::End, *s);
                acc = b.iadd(acc, v);
            }
            b.ret(&[acc]);
            f
        };

        let dv = |func, name: &str, slot| DebugVar {
            func,
            name: name.into(),
            type_name: "i64".into(),
            type_size: 8,
            type_kind: DebugTypeKind::Signed,
            file: 0,
            line: 1,
            arg: false,
            slot: Some(slot),
            offset: 0,
        };
        decls.debug = Some(Box::new(DebugInfo {
            producer: "test".into(),
            name: "u".into(),
            comp_dir: "/".into(),
            files: vec!["a.rs".into()],
            funcs: Vec::new(),
            vars: vec![
                dv(other_id, "x", 0),
                dv(mixed_id, "d0", 8),
                dv(mixed_id, "d1", 9),
            ],
            ..Default::default()
        }));

        // `big_frame` has NO debug vars of its own even though `other_fn` and
        // `mixed_frame` do: all 8 x 1 KiB non-overlapping slots share 1 group.
        let big = build_sequential_big("big_frame", 0);
        let sizes = vec![1024; 8];
        let aligns = vec![8; 8];
        let c_big = color_stack_slots(&big, &decls, None, &sizes, &aligns);
        let total_big: u32 = c_big.groups.iter().map(|g| g.0).sum();
        assert_eq!(total_big, 1024, "unrelated big_frame must share all 8 x 1 KiB slots");
        assert_eq!(big_id.index(), 0);

        // `mixed_frame` pins ONLY slots 8 and 9 (its own debug vars); slots 0..8
        // still collapse into 1 x 1 KiB group!
        let mixed = build_sequential_big("mixed_frame", 2);
        let mixed_sizes = [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 8, 8];
        let mixed_aligns = [8; 10];
        let c_mixed = color_stack_slots(&mixed, &decls, None, &mixed_sizes, &mixed_aligns);
        assert_ne!(c_mixed.group_of[8], c_mixed.group_of[9], "debug slots must stay distinct");
        let total_mixed: u32 = c_mixed.groups.iter().map(|g| g.0).sum();
        assert_eq!(total_mixed, 1024 + 8 + 8, "non-debug 1 KiB slots must still share");
    }

    #[test]
    fn small_volatile_slots_do_not_share_frame_space() {
        let mut f = Function::new("volatile_barriers", Signature::new(&[Type::V128, Type::I64], &[Type::V128]));
        let s_in = f.create_stack_slot(16, 16);
        let s_ptr = f.create_stack_slot(8, 8);
        let s_out = f.create_stack_slot(16, 16);
        let s_norm_a = f.create_stack_slot(16, 16);
        let s_norm_b = f.create_stack_slot(16, 16);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        let v_in = b.append_block_param(entry, Type::V128);
        let ptr_in = b.append_block_param(entry, Type::I64);
        b.switch_to_block(entry);

        // Sequential non-overlapping volatile barriers of mixed sizes (16B, 8B, 16B).
        let p_in = b.stack_addr(s_in, 0);
        b.store(MemFlags::trusted(), v_in, p_in, 0);
        let v1 = b.load(Type::V128, MemFlags::VOLATILE, p_in, 0);

        let p_ptr = b.stack_addr(s_ptr, 0);
        b.store(MemFlags::trusted(), ptr_in, p_ptr, 0);
        let _p1 = b.load(Type::I64, MemFlags::VOLATILE, p_ptr, 0);

        let p_out = b.stack_addr(s_out, 0);
        b.store(MemFlags::trusted(), v1, p_out, 0);
        let v2 = b.load(Type::V128, MemFlags::VOLATILE, p_out, 0);

        // Sequential non-overlapping non-volatile slots still share one frame slot.
        let p_na = b.stack_addr(s_norm_a, 0);
        b.store(MemFlags::trusted(), v2, p_na, 0);
        let v3 = b.load(Type::V128, MemFlags::trusted(), p_na, 0);

        let p_nb = b.stack_addr(s_norm_b, 0);
        b.store(MemFlags::trusted(), v3, p_nb, 0);
        let v4 = b.load(Type::V128, MemFlags::trusted(), p_nb, 0);

        b.ret(&[v4]);

        let c = color_stack_slots(&f, &make_decls(), None, &[16, 8, 16, 16, 16], &[16, 8, 16, 16, 16]);
        assert_ne!(c.group_of[0], c.group_of[1], "16B and 8B volatile slots must not share");
        assert_ne!(c.group_of[0], c.group_of[2], "independent 16B volatile slots must not share");
        assert_ne!(c.group_of[1], c.group_of[2], "8B and 16B volatile slots must not share");
        assert_ne!(c.group_of[0], c.group_of[3], "volatile slot must not share with non-volatile slot");
        assert_eq!(c.group_of[3], c.group_of[4], "non-overlapping non-volatile slots must still share");
    }

    #[test]
    fn best_fit_coloring_packs_witness_into_two_groups_and_disp8_frame() {
        // 4-slot witness: S0(1024, 8), S1(32, 8), S2(16, 8), S3(12, 8)
        // with interference path S0 <-> S1 <-> S3 <-> S2:
        //   - Worst-Fit (`position`) places S2 into S0's 1024B group, forcing
        //     S3 into a 3rd group (3 groups, 1068B frame, S2 in a >128B group).
        //   - Best-Fit (`rposition`) places S2 into S1's 32B group and S3 into
        //     S0's 1024B group (2 groups, 1056B frame, S2 in a <=128B group).
        let mut f = Function::new("best_fit_witness", Signature::new(&[], &[Type::I64]));
        let s0 = f.create_stack_slot(1024, 8);
        let s1 = f.create_stack_slot(32, 8);
        let s2 = f.create_stack_slot(16, 8);
        let s3 = f.create_stack_slot(12, 8);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);

        let p0 = b.stack_addr(s0, 0);
        let p1 = b.stack_addr(s1, 0);
        let p2 = b.stack_addr(s2, 0);
        let p3 = b.stack_addr(s3, 0);
        let c0 = b.iconst(Type::I64, 1);
        let c1 = b.iconst(Type::I64, 2);
        let c2 = b.iconst(Type::I64, 3);
        let c3 = b.iconst(Type::I64, 4);

        // Live intervals realizing exact interference S0-S1, S1-S3, S3-S2:
        b.store(MemFlags::trusted(), c0, p0, 0); // S0 live
        b.store(MemFlags::trusted(), c1, p1, 0); // S1 live (interferes with S0)
        let v0 = b.load(Type::I64, MemFlags::trusted(), p0, 0); // S0 dead
        b.store(MemFlags::trusted(), c3, p3, 0); // S3 live (interferes with S1)
        let v1 = b.load(Type::I64, MemFlags::trusted(), p1, 0); // S1 dead
        b.store(MemFlags::trusted(), c2, p2, 0); // S2 live (interferes with S3)
        let v3 = b.load(Type::I64, MemFlags::trusted(), p3, 0); // S3 dead
        let v2 = b.load(Type::I64, MemFlags::trusted(), p2, 0); // S2 dead

        let t0 = b.iadd(v0, v1);
        let t1 = b.iadd(v2, v3);
        let sum = b.iadd(t0, t1);
        b.ret(&[sum]);

        let c = color_stack_slots(&f, &make_decls(), None, &[1024, 32, 16, 12], &[8, 8, 8, 8]);
        assert_eq!(c.groups.len(), 2, "Best-Fit must color into 2 groups, got {:?}", c.groups);
        let total_bytes: u32 = c.groups.iter().map(|g| g.0).sum();
        assert_eq!(total_bytes, 1024 + 32, "Best-Fit frame must be 1056 bytes");
        assert_eq!(c.group_of[1], c.group_of[2], "S2(16B) must pack into S1's 32B group");
        assert_eq!(c.group_of[0], c.group_of[3], "S3(12B) must pack into S0's 1024B group");
        assert_ne!(c.group_of[0], c.group_of[1]);
        assert_ne!(c.group_of[1], c.group_of[3]);
        assert_ne!(c.group_of[2], c.group_of[3]);
        assert!(
            c.groups[c.group_of[2] as usize].0 <= 128,
            "hot 16B slot S2 must stay in a <=128B group for disp8 eligibility"
        );
    }
}
