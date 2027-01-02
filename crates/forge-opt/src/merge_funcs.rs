//! Merge equivalent local monomorphizations, on compact, numbered SSA.
//! In whole-program O2+ builds `merge_direct_duplicates_pre_late` merges
//! direct duplicates before `argfacts` and the late per-function pipeline,
//! keeping only bodies whose `opt_cap`, `opt_size`, `pre_opt` and argument
//! facts agree while summing PGO counts into the representative, so duplicates
//! are optimized and codegen'd once; `run_sized` merges them again after that
//! pipeline, where those facts no longer block a match and the shared body
//! keeps the argument facts all its members have.
//! `FORGE_NO_ICF` turns both off. Direct-only duplicates can share an entry
//! point. A body specialized on one callee can also be shared through
//! wrappers that bind that callee to an extra pointer argument (on wasm32
//! only a callee the module defines: [`bindable_callee`]). Bodies that
//! differ in a few constants or symbol addresses share one that takes them as
//! arguments. `FORGE_NO_PARAM_MERGE=1` turns off both kinds of shared body.
//! A function that leaves with a guaranteed tail call keeps its body
//! ([`MustTail`]), and so does one of an `opt-level=1` crate
//! ([`keeps_identity`]).
use std::hash::{Hash, Hasher};
use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering}};

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHasher};
use smallvec::SmallVec;

/// The marker of a guaranteed WebAssembly tail call (Rust's `become`,
/// `forge_ir::wasm_intrinsic::MUSTTAIL`), to find the functions that leave
/// with one.
///
/// No entry point may stand in for such a function: a forwarding thunk, or
/// one that binds the constants and callees of a shared body, is a call and
/// a `return`, which keeps a frame where the `become` was to free one, once
/// for every round of a cycle of them. (Only a module with `tail-call` makes
/// that call a tail call too; a function may enable the feature for itself,
/// or be linked into a module without it.) So these functions keep their
/// bodies, and a shared body never holds a marker, whose callee stays the
/// literal `symbol_addr` the backend needs for a `return_call`.
///
/// The same holds of a function that reads its return address
/// ([`InstData::ReturnAddress`]): behind another entry point, it would
/// return there.
#[derive(Clone, Copy)]
struct MustTail {
    marker: Option<FuncId>,
    frame_address: Option<FuncId>,
}

impl MustTail {
    fn new(decls: &ModuleDecls) -> Self {
        let marker = decls.func_by_name(forge_ir::wasm_intrinsic::MUSTTAIL).filter(|&id| decls.func(id).linkage == Linkage::Import);
        Self { marker, frame_address: decls.frame_address() }
    }

    /// Whether `f`, declared as `decl`, holds a guaranteed tail call or reads
    /// its own frame (only a `noinline` function does).
    fn in_body(self, f: &Function, decl: &FuncDecl) -> bool {
        (decl.inline == InlineHint::Never && f.reads_frame(self.frame_address))
            || self.marker.is_some_and(|marker| f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == marker)))
    }
}

/// Whether `f` comes from an `opt-level=1` crate that LTO put in a module
/// optimized at a higher level (no function is merged in an O1 module).
/// Such a function keeps its own body, so that backtraces name it, as they
/// do without LTO.
fn keeps_identity(f: &Function, decl: &FuncDecl) -> bool {
    // A second return resumes this exact frame. Even two such functions
    // must not be replaced by forwarding thunks to a shared body.
    // A used entry can be named outside the visible call graph.
    f.opt_cap == 1 || f.has_returns_twice || decl.used
}

/// Deduplicate identical local anonymous read-only data allocations
/// (`__forge_alloc.*`) across crates in a whole-program module before
/// `cold_outline`, `merge_funcs`, and `cold_args` run. Two crates that
/// instantiate the same panic message, `Location`, or constant table get
/// distinct `DataId`s during merging; unifying them here lets all late
/// outlining and function-merging passes recognize identical operands.
pub(crate) fn dedup_anon_data(m: &mut Module) {
    let nd = m.decls.datas.len();
    if nd < 2 {
        return;
    }
    let is_anon = |d: &DataDecl| {
        d.linkage == Linkage::Local
            && d.kind == DataKind::ReadOnly
            && !d.bytes.is_empty()
            && d.name.starts_with("__forge_alloc.")
    };
    let mut canon: Vec<u32> = (0..nd as u32).collect();
    let mut any = false;
    type DataKey<'a> = (&'a [u8], u32, SmallVec<[(u32, Symbol, i64, bool); 4]>);
    // Iterate to a fixed point (usually 2 rounds: leaf strings, then Location/slices referencing them).
    for _ in 0..4 {
        let mut seen: FxHashMap<DataKey<'_>, u32> =
            FxHashMap::with_capacity_and_hasher(nd, Default::default());
        let mut round_changed = false;
        for i in 0..nd {
            if canon[i] as usize != i {
                continue;
            }
            let d = &m.decls.datas[i];
            if !is_anon(d) {
                continue;
            }
            let relocs: SmallVec<[(u32, Symbol, i64, bool); 4]> = d
                .relocs
                .iter()
                .map(|r| {
                    let sym = match r.target {
                        Symbol::Data(t) => Symbol::Data(DataId::new(canon[t.index()] as usize)),
                        other => other,
                    };
                    (r.offset, sym, r.addend, r.rel32)
                })
                .collect();
            match seen.entry((&d.bytes[..], d.align, relocs)) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    canon[i] = *e.get();
                    round_changed = true;
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(i as u32);
                }
            }
        }
        if !round_changed {
            break;
        }
        any = true;
        for i in 0..nd {
            canon[i] = canon[canon[i] as usize];
        }
    }
    if !any {
        return;
    }
    for d in &mut m.decls.datas {
        for r in &mut d.relocs {
            if let Symbol::Data(t) = &mut r.target {
                *t = DataId::new(canon[t.index()] as usize);
            }
        }
    }
    for f in m.bodies.iter_mut().flatten() {
        for inst in &mut f.insts {
            if let InstData::SymbolAddr { sym: Symbol::Data(t), .. } = inst {
                *t = DataId::new(canon[t.index()] as usize);
            }
        }
    }
}

// Keep floating-point operands in their original order because swapping
// them can change the NaN payload the backend propagates.
fn canonical_inst(mut d: InstData) -> InstData {
    match &mut d {
        InstData::Binary { op, args } if op.is_commutative() && !op.is_float() && args[1] < args[0] => {
            args.swap(0, 1);
        }
        InstData::Icmp { cc, args } if args[1] < args[0] => {
            *cc = cc.swap();
            args.swap(0, 1);
        }
        _ => {}
    }
    d
}

fn same_tables(f: &Function, g: &Function) -> bool {
    f.sig == g.sig
        && f.eh == g.eh
        && f.aarch64_fp16 == g.aarch64_fp16
        && f.stack_protector == g.stack_protector
        && f.insts.len() == g.insts.len()
        && f.values == g.values
        && f.results == g.results
        && f.pool == g.pool
        && f.layout == g.layout
        && f.blocks.len() == g.blocks.len()
        && f.blocks
            .iter()
            .zip(&g.blocks)
            .all(|(a, b)| a.params == b.params && a.insts == b.insts)
        && f.sigs == g.sigs
        && f.slots == g.slots
        && f.switches == g.switches
}

fn same_pre_late_facts(f: &Function, g: &Function) -> bool {
    f.opt_cap == g.opt_cap
        && f.opt_size == g.opt_size
        && f.opt_speed == g.opt_speed
        && f.pre_opt == g.pre_opt
        && f.ro_args == g.ro_args
        && f.noalias_args == g.noalias_args
        && f.deref_args == g.deref_args
        && f.ro_slices == g.ro_slices
        && f.ro_slice_loads == g.ro_slice_loads
        && f.entry_deref_args == g.entry_deref_args
        && f.entry_read_args == g.entry_read_args
}

/// Keeps in `f` only the argument facts `g` has too: a body the callers of
/// both share may not rely on what only the callers of one promise. Later
/// passes (`sret_promote`'s cleanup on wasm32) and the backends read them.
fn keep_shared_arg_facts(f: &mut Function, g: &Function) {
    let keep = |facts: &mut Vec<(u32, u32)>, other: &[(u32, u32)]| {
        facts.retain_mut(|(arg, bytes)| {
            let shared = other.iter().find(|o| o.0 == *arg);
            *bytes = shared.map_or(0, |o| o.1.min(*bytes));
            shared.is_some()
        });
    };
    keep(&mut f.ro_args, &g.ro_args);
    keep(&mut f.deref_args, &g.deref_args);
    keep(&mut f.entry_deref_args, &g.entry_deref_args);
    keep(&mut f.entry_read_args, &g.entry_read_args);
    f.noalias_args.retain(|arg| g.noalias_args.contains(arg));
    f.ro_slices.retain(|s| g.ro_slices.contains(s));
    if f.ro_slice_loads != g.ro_slice_loads {
        f.ro_slice_loads.clear();
    }
}

/// Deterministic DFS preorder of `f`'s blocks starting from `entry_block()`,
/// visiting each terminator's successors in source order. Two functions with
/// identical CFGs produce the same canonical block order even if PGO block
/// layout and compaction permuted their `Block` IDs differently.
fn canon_dfs_blocks(f: &Function) -> Vec<Block> {
    let mut order = Vec::with_capacity(f.layout.len());
    let Some(entry) = f.entry_block() else {
        return order;
    };
    let mut visited = BitSet::new(f.blocks.len());
    let mut stack: SmallVec<[Block; 16]> = SmallVec::new();
    stack.push(entry);
    while let Some(b) = stack.pop() {
        if !visited.insert(b.index()) {
            continue;
        }
        order.push(b);
        let succs = f.successors(b);
        for &s in succs.iter().rev() {
            if !visited.contains(s.index()) {
                stack.push(s);
            }
        }
    }
    if order.len() < f.layout.len() {
        for &b in &f.layout {
            if visited.insert(b.index()) {
                order.push(b);
            }
        }
    }
    order
}

type CanonView = Option<(Function, Vec<Block>)>;

#[cfg(test)]
thread_local! {
    static CANON_CLONE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns a compacted copy of `f` in canonical DFS block order together with
/// `canon_to_orig` (mapping canonical block index `k` to `f`'s original
/// `Block`), or `None` if `f` is already in identity DFS block order.
fn canonicalize_for_merge(f: &Function) -> CanonView {
    if f.layout.is_empty() {
        return None;
    }
    let canon = canon_dfs_blocks(f);
    let is_identity = canon == f.layout
        && f.layout.len() == f.blocks.len()
        && f.layout.iter().enumerate().all(|(k, &b)| b.index() == k);
    if is_identity {
        return None;
    }
    #[cfg(test)]
    CANON_CLONE_COUNT.with(|c| c.set(c.get() + 1));
    let mut clone = f.clone();
    clone.layout = canon.clone();
    crate::compact::compact(&mut clone);
    Some((clone, canon))
}

/// Hash one instruction using only fields invariant under block permutation
/// and compaction (no `Block`, `Value`, `Inst`, `StackSlot`, `SigRef`, or
/// `SwitchRef` IDs).
fn coarse_inst_hash(f: &Function, i: Inst, is_cand: &[bool]) -> u64 {
    let mut h = FxHasher::default();
    let d = *f.inst(i);
    std::mem::discriminant(&d).hash(&mut h);
    for v in f.inst_results(i) {
        f.value_type(v).hash(&mut h);
    }
    match d {
        InstData::Iconst { ty, imm } => (ty, imm).hash(&mut h),
        InstData::Fconst { ty, bits } => (ty, bits).hash(&mut h),
        InstData::Unary { op, ty, .. } => (op, ty).hash(&mut h),
        InstData::Binary { op, .. } => op.hash(&mut h),
        InstData::Overflow { op, .. } => op.hash(&mut h),
        InstData::Icmp { cc, .. } => {
            // `canonical_inst` may swap operands and invert `cc` when
            // renumbered value IDs invert order across block permutations.
            let a = cc as u8;
            let b = cc.swap() as u8;
            (a.min(b), a.max(b)).hash(&mut h);
        }
        InstData::Fcmp { cc, .. } => cc.hash(&mut h),
        InstData::Load { ty, flags, offset, .. } => (ty, flags, offset).hash(&mut h),
        InstData::Store { flags, offset, .. } => (flags, offset).hash(&mut h),
        InstData::StackAddr { slot, offset } => (f.slots[slot.index()], offset).hash(&mut h),
        InstData::Lifetime { kind, slot } => (kind, f.slots[slot.index()]).hash(&mut h),
        InstData::SymbolAddr { sym, offset } => (sym, offset).hash(&mut h),
        InstData::TlsAddr { data } => data.hash(&mut h),
        InstData::Call { callee, args } => {
            let masked = if is_cand[callee.index()] {
                FuncId::new(CAND_PLACEHOLDER as usize)
            } else {
                callee
            };
            (masked, args.len).hash(&mut h);
        }
        InstData::CallIndirect { sig, args, .. } => {
            f.sigs[sig.index()].hash(&mut h);
            args.len.hash(&mut h);
        }
        InstData::MemOp { kind, .. } => kind.hash(&mut h),
        InstData::AtomicLoad { ty, order, .. } => (ty, order).hash(&mut h),
        InstData::AtomicStore { order, .. } => order.hash(&mut h),
        InstData::AtomicRmw { op, ty, order, .. } => (op, ty, order).hash(&mut h),
        InstData::AtomicCas { ty, order, .. } => (ty, order).hash(&mut h),
        InstData::Fence { order, singlethread } => (order, singlethread).hash(&mut h),
        InstData::Vconst { bits } => bits.hash(&mut h),
        InstData::Splat { shape, .. } | InstData::VFma { shape, .. } | InstData::VBitmask { shape, .. } => shape.hash(&mut h),
        InstData::ExtractLane { shape, lane, .. } | InstData::InsertLane { shape, lane, .. } => {
            (shape, lane).hash(&mut h);
        }
        InstData::VUnary { op, shape, .. } => (op, shape).hash(&mut h),
        InstData::VBinary { op, shape, .. } | InstData::VReduce { op, shape, .. } => (op, shape).hash(&mut h),
        InstData::VIcmp { cc, shape, .. } => (cc, shape).hash(&mut h),
        InstData::VFcmp { cc, shape, .. } => (cc, shape).hash(&mut h),
        InstData::Shuffle { idx, .. } => idx.hash(&mut h),
        InstData::VHalf { hi, .. } => hi.hash(&mut h),
        InstData::Jump { dest } => dest.args.len.hash(&mut h),
        InstData::Brif { then_dest, else_dest, .. } => (then_dest.args.len, else_dest.args.len).hash(&mut h),
        InstData::Switch { table, .. } => {
            let sw = &f.switches[table.index()];
            (sw.cases.len(), sw.default.args.len).hash(&mut h);
            for &(lbl, bc) in &sw.cases {
                (lbl, bc.args.len).hash(&mut h);
            }
        }
        InstData::Return { args } => args.len.hash(&mut h),
        InstData::Trap { code } => code.hash(&mut h),
        // (Bodies with unwind tables merge only with equal tables:
        // `same_tables`.)
        InstData::Invoke { normal, unwind, action } => (normal.args.len, unwind.args.len, action).hash(&mut h),
        InstData::EhTypeId { ty } => ty.hash(&mut h),
        InstData::Fma { .. }
        | InstData::Select { .. }
        | InstData::VariadicStart
        | InstData::ReturnAddress
        | InstData::VSelect { .. }
        | InstData::VConcat { .. }
        | InstData::LandingPad => {}
    }
    h.finish()
}

/// Zero-allocation, block-order-invariant coarse fingerprint used to pre-bucket
/// PGO candidates before canonicalizing only multi-member buckets.
fn coarse_pgo_fingerprint(
    f: &Function,
    decl: &FuncDecl,
    is_cand: &[bool],
    pre_late: bool,
    dispatch_key: Option<(FuncId, Block)>,
) -> u64 {
    let mut h = FxHasher::default();
    f.sig.hash(&mut h);
    f.aarch64_fp16.hash(&mut h);
    f.stack_protector.hash(&mut h);
    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align, decl.inline).hash(&mut h);
    decl.target_features.hash(&mut h);
    dispatch_key.hash(&mut h);
    if pre_late {
        f.opt_cap.hash(&mut h);
        f.opt_size.hash(&mut h);
        f.opt_speed.hash(&mut h);
        f.pre_opt.hash(&mut h);
        f.ro_args.hash(&mut h);
        f.noalias_args.hash(&mut h);
        f.deref_args.hash(&mut h);
        f.ro_slices.hash(&mut h);
        f.ro_slice_loads.len().hash(&mut h);
        f.entry_deref_args.hash(&mut h);
        f.entry_read_args.hash(&mut h);
    }
    f.layout.len().hash(&mut h);
    let mut total_params = 0usize;
    let mut total_insts = 0usize;
    let mut block_sum = 0u64;
    let mut block_xor = 0u64;
    for &b in &f.layout {
        let bd = &f.blocks[b.index()];
        total_params += bd.params.len();
        total_insts += bd.insts.len();
        let mut bh = FxHasher::default();
        bd.params.len().hash(&mut bh);
        for &p in &bd.params {
            f.value_type(p).hash(&mut bh);
        }
        bd.insts.len().hash(&mut bh);
        for &i in &bd.insts {
            coarse_inst_hash(f, i, is_cand).hash(&mut bh);
        }
        let bval = bh.finish();
        block_sum = block_sum.wrapping_add(bval);
        block_xor ^= bval.rotate_left(17);
    }
    (total_params, total_insts, block_sum, block_xor).hash(&mut h);
    h.finish()
}

fn add_pgo_block_count(a: u64, b: u64) -> u64 {
    use crate::pgo::{PGO_COUNT_MAX, PGO_COUNT_UNKNOWN};
    if a == PGO_COUNT_UNKNOWN || b == PGO_COUNT_UNKNOWN {
        PGO_COUNT_UNKNOWN
    } else {
        a.saturating_add(b).min(PGO_COUNT_MAX)
    }
}

/// Fold `dup`'s PGO entry and per-block execution counts into `rep`, mapping
/// each canonical block index `k` through `rep_canon` and `dup_canon` so
/// functions whose `Block` IDs were permuted differently (for example by PGO
/// block layout) still sum matching CFG blocks 1:1.
fn merge_pgo_counts(
    rep: &mut Function,
    dup: &Function,
    rep_canon: Option<&[Block]>,
    dup_canon: Option<&[Block]>,
) {
    let rep_orig_entry = rep.pgo_entry_count;
    let dup_orig_entry = dup.pgo_entry_count;
    rep.pgo_entry_count = match (rep_orig_entry, dup_orig_entry) {
        (Some(a), Some(b)) => Some(a.saturating_add(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let nb = rep_canon.map_or(rep.blocks.len(), |c| c.len());
    debug_assert_eq!(nb, dup_canon.map_or(dup.blocks.len(), |c| c.len()));
    let rep_block = |k: usize| rep_canon.map_or(Block::new(k), |c| c[k]);
    let dup_block = |k: usize| dup_canon.map_or(Block::new(k), |c| c[k]);

    match (rep.pgo_block_counts.is_empty(), dup.pgo_block_counts.is_empty()) {
        (true, true) => {}
        (false, false) => {
            if rep.pgo_block_counts.len() < rep.blocks.len() {
                rep.pgo_block_counts.resize(rep.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
            }
            for k in 0..nb {
                let rb = rep_block(k).index();
                let db = dup_block(k).index();
                let a = rep.pgo_block_counts[rb];
                let b = dup
                    .pgo_block_counts
                    .get(db)
                    .copied()
                    .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                rep.pgo_block_counts[rb] = add_pgo_block_count(a, b);
                rep.blocks[rb].pgo_trust = rep.blocks[rb].pgo_trust.max(dup.blocks[db].pgo_trust);
            }
        }
        (true, false) => {
            // If `rep` had a positive entry count with no per-block counts,
            // do not poison it with `dup`'s block counts (which may be all zero).
            if !rep_orig_entry.is_some_and(|c| c > 0) {
                let mut mapped = vec![0u64; rep.blocks.len()];
                for k in 0..nb {
                    let rb = rep_block(k).index();
                    let db = dup_block(k).index();
                    mapped[rb] = dup
                        .pgo_block_counts
                        .get(db)
                        .copied()
                        .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                    rep.blocks[rb].pgo_trust = dup.blocks[db].pgo_trust;
                }
                rep.pgo_block_counts = mapped;
            }
        }
        (false, true) => {
            // If `dup` had a positive entry count with no per-block counts,
            // `rep`'s per-block counts no longer reflect all executions.
            if dup_orig_entry.is_some_and(|c| c > 0) {
                rep.pgo_block_counts.clear();
            }
        }
    }
}

/// Sentinel class id used to mask candidate callees during structural bucketing.
const CAND_PLACEHOLDER: u32 = u32::MAX - 1;
const NOT_CAND: u32 = u32::MAX;

/// Structural fingerprint of `f` where calls to candidate functions are
/// replaced with `CAND_PLACEHOLDER` (ignoring which specific candidate each
/// call targets, while keeping fixed non-candidate callees exact).
fn structural_fingerprint(f: &Function, decl: &FuncDecl, is_cand: &[bool], pre_late: bool) -> u64 {
    let mut h = FxHasher::default();
    f.sig.hash(&mut h);
    f.aarch64_fp16.hash(&mut h);
    f.stack_protector.hash(&mut h);
    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align).hash(&mut h);
        decl.target_features.hash(&mut h);
    if pre_late {
        f.opt_cap.hash(&mut h);
        f.opt_size.hash(&mut h);
        f.opt_speed.hash(&mut h);
        f.ro_args.hash(&mut h);
        f.noalias_args.hash(&mut h);
        f.deref_args.hash(&mut h);
        f.ro_slices.hash(&mut h);
        f.ro_slice_loads.hash(&mut h);
        f.entry_deref_args.hash(&mut h);
        f.entry_read_args.hash(&mut h);
    }
    f.pool.hash(&mut h);
    f.insts.len().hash(&mut h);
    for &d in &f.insts {
        let mut d = canonical_inst(d);
        if let InstData::Call { callee, .. } = &mut d
            && is_cand[callee.index()]
        {
            *callee = FuncId::new(CAND_PLACEHOLDER as usize);
        }
        d.hash(&mut h);
    }
    h.finish()
}

fn same_insts_modulo(f: &Function, g: &Function, class: &[u32]) -> bool {
    f.insts.len() == g.insts.len()
        && f.insts.iter().zip(&g.insts).all(|(&a, &b)| {
            let mut a = canonical_inst(a);
            let mut b = canonical_inst(b);
            if let (InstData::Call { callee: ca, .. }, InstData::Call { callee: cb, .. }) = (&mut a, &mut b) {
                let ka = class[ca.index()];
                let kb = class[cb.index()];
                if ka != NOT_CAND || kb != NOT_CAND {
                    if ka != kb {
                        return false;
                    }
                    *ca = FuncId::new(CAND_PLACEHOLDER as usize);
                    *cb = FuncId::new(CAND_PLACEHOLDER as usize);
                }
            }
            a == b
        })
}

/// The candidates that the members of the merge groups call, in instruction
/// order and once per call. The members of a group make the same number of them.
#[derive(Default)]
struct CandidateCallees {
    list: Vec<FuncId>,
    /// The range in `list` of each member, in the order of the groups.
    of_member: Vec<(u32, u32)>,
}

impl CandidateCallees {
    /// Add the callees of the next member, whose body is `f`.
    fn push(&mut self, f: &Function, is_cand: &[bool]) {
        self.extend(f.insts.iter().filter_map(|d| match *d {
            InstData::Call { callee, .. } if is_cand[callee.index()] => Some(callee),
            _ => None,
        }));
    }

    fn extend(&mut self, callees: impl Iterator<Item = FuncId>) {
        let start = self.list.len() as u32;
        self.list.extend(callees);
        self.of_member.push((start, self.list.len() as u32));
    }
}

/// A function of a merge group and the range of its callees in
/// [`CandidateCallees`].
#[derive(Clone, Copy)]
struct Member {
    id: FuncId,
    callees: (u32, u32),
}

/// Groups of functions, each a run of `members`. A split cuts a run in place,
/// so the runs always follow each other in group order. A run of one is a
/// function with no duplicate.
struct GroupRuns<'a> {
    callees: &'a [FuncId],
    members: Vec<Member>,
    /// The length of the run that starts at each position.
    len: Vec<u32>,
    next_class: u32,
    /// The runs split off in this round, with the class each one gets.
    fresh: Vec<(u32, u32)>,
}

impl GroupRuns<'_> {
    fn run(&self, start: usize) -> &[Member] {
        &self.members[start..start + self.len[start] as usize]
    }

    fn callees(&self, m: Member) -> &[FuncId] {
        &self.callees[m.callees.0 as usize..m.callees.1 as usize]
    }

    /// The start of every run between two run boundaries.
    fn starts(&self, from: usize, to: usize) -> impl Iterator<Item = usize> {
        let mut next = from;
        std::iter::from_fn(move || {
            let start = next;
            (start < to).then(|| {
                next += self.len[start] as usize;
                start
            })
        })
    }

    /// Cut the run at `start` into one run per distinct list of callee
    /// classes, in the order the lists first occur. The first run keeps its
    /// class. Returns whether there was more than one list.
    fn split(&mut self, start: usize, class: &[u32]) -> bool {
        let callees = self.callees;
        let run = &mut self.members[start..start + self.len[start] as usize];
        let first = run[0];
        if first.callees.0 == first.callees.1 {
            return false;
        }
        let classes = |m: Member| callees[m.callees.0 as usize..m.callees.1 as usize].iter().map(|c| class[c.index()]);
        let Some(odd) = run[1..].iter().position(|&m| !classes(m).eq(classes(first))) else {
            return false;
        };
        let odd = odd + 1;
        let mut lens: SmallVec<[u32; 8]> = SmallVec::from_slice(&[odd as u32, 1]);
        if odd + 1 < run.len() {
            let mut index: FxHashMap<SmallVec<[u32; 4]>, usize> = FxHashMap::default();
            index.insert(classes(first).collect(), 0);
            let mut parts: Vec<SmallVec<[Member; 2]>> = vec![SmallVec::from_slice(&run[..odd])];
            let mut list: Vec<u32> = Vec::new();
            for &m in &run[odd..] {
                list.clear();
                list.extend(classes(m));
                if let Some(&k) = index.get(list.as_slice()) {
                    parts[k].push(m);
                } else {
                    index.insert(SmallVec::from_slice(&list), parts.len());
                    parts.push(SmallVec::from_slice(&[m]));
                }
            }
            lens = parts.iter().map(|p| p.len() as u32).collect();
            for (slot, m) in run.iter_mut().zip(parts.into_iter().flatten()) {
                *slot = m;
            }
        }
        let mut at = start;
        for (k, len) in lens.into_iter().enumerate() {
            self.len[at] = len;
            if k > 0 {
                self.fresh.push((at as u32, self.next_class));
                self.next_class += 1;
            }
            at += len as usize;
        }
        true
    }

    /// End a round: every split in it saw the classes from before the round.
    fn commit(&self, class: &mut [u32]) {
        for &(start, cid) in &self.fresh {
            for m in self.run(start as usize) {
                class[m.id.index()] = cid;
            }
        }
    }
}

/// Rounds of [`refine_groups`] that visit every group. Most modules need no
/// more than this, and then never pay for the lists of callers, which cost
/// more than a few rounds over a small number of groups.
const FULL_ROUNDS: usize = 4;

/// Split `multi` until the members of each group call the same classes in the
/// same order, and return the groups that still have more than one member.
/// `callees` lists the callees of the members in the order of `multi`.
///
/// Every round uses the classes the previous one left, numbers the new ones in
/// group order and keeps the members of a group in order. After `FULL_ROUNDS`,
/// a round only visits the groups that call a function whose class the previous
/// round changed: no other group can split, as its members already agreed and
/// their callees kept their classes.
fn refine_groups(
    multi: Vec<SmallVec<[FuncId; 2]>>,
    callees: &CandidateCallees,
    class: &mut [u32],
    next_class: u32,
) -> Vec<SmallVec<[FuncId; 2]>> {
    if callees.list.is_empty() {
        return multi;
    }
    let total = multi.iter().map(|g| g.len()).sum();
    debug_assert_eq!(callees.of_member.len(), total);
    let mut groups = GroupRuns {
        callees: &callees.list,
        members: Vec::with_capacity(total),
        len: vec![0; total],
        next_class,
        fresh: Vec::new(),
    };
    let mut ranges = callees.of_member.iter();
    for g in &multi {
        groups.len[groups.members.len()] = g.len() as u32;
        groups.members.extend(g.iter().zip(&mut ranges).map(|(&id, &callees)| Member { id, callees }));
    }
    let collect = |groups: &GroupRuns| {
        let runs = groups.starts(0, total).map(|p| groups.run(p)).filter(|r| r.len() > 1);
        runs.map(|r| r.iter().map(|m| m.id).collect()).collect()
    };
    let mut first_fresh = next_class;
    for _ in 0..FULL_ROUNDS {
        first_fresh = groups.next_class;
        groups.fresh.clear();
        let mut p = 0;
        while p < total {
            let next = p + groups.len[p] as usize;
            groups.split(p, class);
            p = next;
        }
        groups.commit(class);
        if groups.fresh.is_empty() {
            return collect(&groups);
        }
    }

    // The functions that still have a possible duplicate, with the start of
    // their run plus one. Zero is none here and below: these are the only
    // arrays as long as the module, and zeroed pages cost nothing until used.
    let mut owner = vec![0u32; class.len()];
    for p in groups.starts(0, total).filter(|&p| groups.len[p] > 1) {
        for m in groups.run(p) {
            owner[m.id.index()] = p as u32 + 1;
        }
    }
    // The callers of each of them that also have one, as linked lists: the
    // last entry for each callee, and for each entry its caller and the
    // entry before it. Entry 0 ends every list.
    let mut last_call = vec![0u32; class.len()];
    let mut calls = vec![(FuncId::INVALID, 0u32)];
    let mut dirty: Vec<u32> = Vec::new();
    for p in groups.starts(0, total).filter(|&p| groups.len[p] > 1) {
        let mut changed = false;
        for &m in groups.run(p) {
            for c in groups.callees(m) {
                changed |= class[c.index()] >= first_fresh;
                let last = &mut last_call[c.index()];
                if owner[c.index()] != 0 && calls[*last as usize].0 != m.id {
                    calls.push((m.id, *last));
                    *last = calls.len() as u32 - 1;
                }
            }
        }
        if changed {
            dirty.push(p as u32);
        }
    }
    let mut marked = vec![false; total];
    while !dirty.is_empty() {
        groups.fresh.clear();
        for p in dirty.drain(..) {
            let p = p as usize;
            marked[p] = false;
            let end = p + groups.len[p] as usize;
            if groups.split(p, class) {
                for q in groups.starts(p, end) {
                    let run = groups.run(q);
                    for m in run {
                        owner[m.id.index()] = if run.len() > 1 { q as u32 + 1 } else { 0 };
                    }
                }
            }
        }
        groups.commit(class);
        for &(start, _) in &groups.fresh {
            for m in groups.run(start as usize) {
                let mut call = last_call[m.id.index()];
                while call != 0 {
                    let (caller, before) = calls[call as usize];
                    if let Some(p) = owner[caller.index()].checked_sub(1)
                        && !std::mem::replace(&mut marked[p as usize], true)
                    {
                        dirty.push(p);
                    }
                    call = before;
                }
            }
        }
        dirty.sort_unstable();
    }
    collect(&groups)
}

/// An unused trailing ABI argument can keep two monomorphizations from
/// sharing a body. Removing it also saves setup at every direct call.
fn trim_unused_trailing_params(m: &mut Module, candidates: &[FuncId]) {
    let mut retained = FxHashMap::default();
    for &id in candidates {
        let f = m.bodies[id.index()].as_mut().unwrap();
        if f.sig.variadic_from.is_some() || f.sig.params.is_empty() || f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal) {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        let mut keep = 0;
        for (_, i) in f.layout_insts() {
            f.for_each_arg(i, |v| {
                if let ValueDef::Param(b, k) = f.value_def(f.resolve(v))
                    && b == entry
                {
                    keep = keep.max(usize::from(k) + 1);
                }
            });
            if keep == f.sig.params.len() {
                break;
            }
        }
        if keep == f.sig.params.len() {
            continue;
        }
        f.sig.params.truncate(keep);
        f.blocks[entry.index()].params.truncate(keep);
        f.ro_args.retain(|&(k, _)| (k as usize) < keep);
        f.noalias_args.retain(|&k| (k as usize) < keep);
        f.deref_args.retain(|&(k, _)| (k as usize) < keep);
        f.ro_slices.retain(|&(p, l, _)| (p as usize) < keep && (l as usize) < keep);
        f.entry_deref_args.retain(|&(k, _)| (k as usize) < keep);
        f.entry_read_args.retain(|&(k, _)| (k as usize) < keep);
        m.decls.funcs[id.index()].sig.params.truncate(keep);
        retained.insert(id, keep as u32);
    }
    if retained.is_empty() {
        return;
    }
    for (k, body) in m.bodies.iter_mut().enumerate() {
        let Some(f) = body else { continue };
        let mut changed = retained.contains_key(&FuncId::new(k));
        for d in &mut f.insts {
            if let InstData::Call { callee, args } = d
                && let Some(&len) = retained.get(callee)
            {
                *args = ValueList { len, ..*args };
                changed = true;
            }
        }
        if changed {
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    }
}

struct DispatchHelpers {
    // Switch identity and explicit destination of the helper's call.
    arms: FxHashMap<FuncId, ((FuncId, Block), Block)>,
    few_sites: usize,
}

/// Only compare direct callees of wide switch arms (the 1/16 tier in
/// `rare_blocks`). Multiple cases may target the same block.
pub(crate) fn merge_dispatch_helpers(m: &mut Module, few_sites: usize) {
    let mut arms = FxHashMap::default();
    for (caller, f) in m.defined_funcs() {
        if f.layout.len() < 16 || f.switches.is_empty() {
            continue;
        }
        let mut seen = BitSet::new(f.blocks.len());
        for &b in &f.layout {
            let Some(InstData::Switch { table, .. }) = f.terminator(b).map(|t| f.inst(t)) else { continue };
            let cases = &f.switches[table.index()].cases;
            if cases.len() < 16 {
                continue;
            }
            // Equal bodies must have equal lengths, so reject undersized
            // buckets before paying for a module-wide scan.
            let mut sizes = FxHashMap::<usize, Vec<_>>::default();
            for (_, arm) in cases {
                if seen.insert(arm.block.index()) {
                    for &i in f.block_insts(arm.block) {
                        if let InstData::Call { callee, .. } = *f.inst(i)
                            && let Some(body) = m.body(callee)
                            && m.decls.func(callee).linkage == Linkage::Local
                            && !matches!(m.decls.func(callee).inline, InlineHint::Always | InlineHint::Never)
                        {
                            sizes.entry(body.insts.len()).or_default().push((callee, arm.block));
                        }
                    }
                }
            }
            for group in sizes.values().filter(|g| g.len() > few_sites) {
                for &(callee, arm) in group {
                    arms.insert(callee, ((caller, b), arm));
                }
            }
        }
    }
    if arms.len() > few_sites {
        merge_direct_duplicates_impl(m, true, Some(DispatchHelpers { arms, few_sites }));
    }
}

pub(crate) fn merge_direct_duplicates_pre_late(m: &mut Module) {
    merge_direct_duplicates_impl(m, true, None);
}

pub(crate) fn merge_direct_duplicates(m: &mut Module) {
    merge_direct_duplicates_impl(m, false, None);
}

fn merge_direct_duplicates_impl(m: &mut Module, pre_late: bool, mut dispatch: Option<DispatchHelpers>) {
    // These entry points may be named by something other than a direct
    // call, even when they have local linkage.
    let nf = m.decls.funcs.len();
    let mut address_taken = BitSet::new(nf);
    if let Some(id) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        address_taken.insert(id.index());
    }
    for data in &m.decls.datas {
        for reloc in &data.relocs {
            if let Symbol::Func(id) = reloc.target {
                address_taken.insert(id.index());
            }
        }
    }
    let live_funcs: Vec<&Function> = m.defined_funcs().map(|(_, f)| f).collect();
    let addr_threads = forge_ir::threads::limit().min(live_funcs.len() / 64 + 1);
    if let Some(h) = &mut dispatch {
        // A second call would lose its own inlining opportunity. Exclude
        // such helpers before refinement, in the same walk as symbol uses.
        let mut seen = BitSet::new(nf);
        for f in &live_funcs {
            for (_, i) in f.layout_insts() {
                match *f.inst(i) {
                    InstData::SymbolAddr { sym: Symbol::Func(id), .. } => { address_taken.insert(id.index()); }
                    InstData::Call { callee, .. } if !seen.insert(callee.index()) => { h.arms.remove(&callee); }
                    _ => {}
                }
            }
        }
        if h.arms.len() <= h.few_sites {
            return;
        }
    } else if addr_threads <= 1 {
        for f in &live_funcs {
            for (_, i) in f.layout_insts() {
                if let InstData::SymbolAddr { sym: Symbol::Func(id), .. } = *f.inst(i) {
                    address_taken.insert(id.index());
                }
            }
        }
    } else {
        let chunk = live_funcs.len().div_ceil(addr_threads);
        let partials: Vec<std::sync::Mutex<Vec<usize>>> = (0..addr_threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next_chunk = AtomicUsize::new(0);
        let funcs_ref = &live_funcs;
        forge_ir::threads::run(addr_threads, || {
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= addr_threads {
                    break;
                }
                let start = (cid * chunk).min(funcs_ref.len());
                let end = (start + chunk).min(funcs_ref.len());
                let mut hit = Vec::new();
                for &f in &funcs_ref[start..end] {
                    for &b in &f.layout {
                        for &i in &f.blocks[b.index()].insts {
                            if let InstData::SymbolAddr { sym: Symbol::Func(id), .. } = f.insts[i.index()] {
                                hit.push(id.index());
                            }
                        }
                    }
                }
                *partials[cid].lock().unwrap() = hit;
            }
        });
        for p in partials {
            for x in p.into_inner().unwrap() {
                address_taken.insert(x);
            }
        }
    }
    // Before inlining, leave address-taken entries and noinline bodies
    // alone even in whole-program mode; never introduce forwarding thunks.
    let helpers = dispatch.as_ref();
    let allow_thunks = m.decls.whole_program && helpers.is_none();
    let personality = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"));
    let candidates: Vec<_> = m.defined_funcs().filter_map(|(id, f)| {
        let decl = m.decls.func(id);
        (decl.linkage == Linkage::Local
            && helpers.is_none_or(|h| h.arms.contains_key(&id))
            && Some(id) != personality
            && decl.name != "rust_eh_personality"
            // Outside whole-program mode, keep individually named no-inline
            // and address-taken entries untouched. In whole-program mode,
            // identical cross-crate monomorphizations (including vtable /
            // drop_glue entries) join the bisimulation: direct calls rewrite to
            // the canonical representative, and address-taken duplicates shrink
            // to tiny forwarding thunks so their addresses stay distinct. That
            // also serves `addr_significant` functions, which the object
            // writer then never folds back onto one another: an entry point
            // only disappears here when nothing in the program names it.
            && (allow_thunks || (!address_taken.contains(id.index()) && decl.inline != InlineHint::Never))
            && !decl.name.starts_with("__forge_")
            && !keeps_identity(f, decl)
            && decl.sig == f.sig).then_some(id)
    }).collect();
    if candidates.len() < 2 {
        return;
    }
    if !pre_late {
        let direct_only: Vec<_> = candidates.iter().copied().filter(|id| !address_taken.contains(id.index())).collect();
        trim_unused_trailing_params(m, &direct_only);
    }
    let mut is_cand = vec![false; nf];
    for &id in &candidates {
        is_cand[id.index()] = true;
    }
    let module_has_pgo = candidates.iter().any(|&id| {
        m.body(id)
            .is_some_and(|f| f.pgo_entry_count.is_some() || !f.pgo_block_counts.is_empty())
    });
    // Step 1: coarse structural partition ignoring which candidate callee a
    // direct call targets (fixed non-candidate callees stay exact).
    // When PGO data is present, pre-bucket with a zero-allocation, block-order-
    // invariant coarse key and only canonicalize (clone + compact) candidates
    // in multi-member coarse buckets, dropping temporary clones per bucket so
    // peak RSS stays bounded on large whole-program PGO builds.
    let nc = candidates.len();
    let threads = forge_ir::threads::limit().min(nc / 64 + 1);
    let all_same: Vec<u32> = is_cand.iter().map(|&c| if c { CAND_PLACEHOLDER } else { NOT_CAND }).collect();
    let mut class: Vec<u32> = vec![NOT_CAND; nf];
    let mut multi: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
    let mut callees = CandidateCallees::default();
    let mut canon_blocks: FxHashMap<FuncId, Vec<Block>> = FxHashMap::default();
    let next_class: u32;

    if !module_has_pgo {
        let hashes: Vec<u64> = if threads <= 1 {
            candidates
                .iter()
                .map(|&id| structural_fingerprint(m.body(id).unwrap(), m.decls.func(id), &is_cand, pre_late))
                .collect()
        } else {
            let out: Vec<std::sync::atomic::AtomicU64> = (0..nc).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let next = AtomicUsize::new(0);
            let m_ref = &*m;
            let is_cand_ref = &is_cand;
            forge_ir::threads::run(threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let id = candidates[k];
                    let h = structural_fingerprint(m_ref.body(id).unwrap(), m_ref.decls.func(id), is_cand_ref, pre_late);
                    out[k].store(h, Ordering::Relaxed);
                }
            });
            out.into_iter().map(|a| a.into_inner()).collect()
        };
        let mut groups: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
        let mut buckets = FxHashMap::<u64, SmallVec<[u32; 1]>>::with_capacity_and_hasher(nc, Default::default());
        for (&id, h) in candidates.iter().zip(hashes) {
            let f = m.body(id).unwrap();
            let decl = m.decls.func(id);
            let key = helpers.map_or(h, |d| {
                let mut hash = FxHasher::default();
                (h, d.arms[&id].0).hash(&mut hash);
                hash.finish()
            });
            let bucket = buckets.entry(key).or_default();
            if let Some(&gid) = bucket.iter().find(|&&gid| {
                let rep = groups[gid as usize][0];
                if helpers.is_some_and(|h| h.arms[&id].0 != h.arms[&rep].0) {
                    return false;
                }
                let d = m.decls.func(rep);
                let g = m.body(rep).unwrap();
                // A body merged across different inline hints would hand the
                // call sites of a `never` function to an `always` one (inlined
                // by the late/tiny pass that runs after this merge), or lose an
                // `always` one to a `never` representative.
                (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align, decl.inline)
                    == (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align, d.inline)
                    && decl.target_features == d.target_features
                    && same_tables(f, g)
                    && (!pre_late || same_pre_late_facts(f, g))
                    && (m.decls.whole_program || f.emit_order == g.emit_order)
                    && same_insts_modulo(f, g, &all_same)
            }) {
                class[id.index()] = gid;
                groups[gid as usize].push(id);
            } else {
                let gid = groups.len() as u32;
                class[id.index()] = gid;
                groups.push(SmallVec::from_slice(&[id]));
                bucket.push(gid);
            }
        }
        multi = groups.into_iter().filter(|g| g.len() > 1).collect();
        if multi.is_empty() {
            return;
        }
        next_class = nc as u32;
        // Pre-extract each non-singleton candidate's sequence of candidate callees
        // (guaranteed to align 1:1 across members of the same structural group).
        for grp in &multi {
            for &id in grp {
                callees.push(m.body(id).unwrap(), &is_cand);
            }
        }
    } else {
        let coarse_keys: Vec<u64> = if threads <= 1 {
            candidates
                .iter()
                .map(|&id| {
                    let dk = helpers.map(|h| h.arms[&id].0);
                    coarse_pgo_fingerprint(m.body(id).unwrap(), m.decls.func(id), &is_cand, pre_late, dk)
                })
                .collect()
        } else {
            let out: Vec<std::sync::atomic::AtomicU64> = (0..nc).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let next = AtomicUsize::new(0);
            let m_ref = &*m;
            let is_cand_ref = &is_cand;
            forge_ir::threads::run(threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let id = candidates[k];
                    let dk = helpers.map(|h| h.arms[&id].0);
                    let h = coarse_pgo_fingerprint(m_ref.body(id).unwrap(), m_ref.decls.func(id), is_cand_ref, pre_late, dk);
                    out[k].store(h, Ordering::Relaxed);
                }
            });
            out.into_iter().map(|a| a.into_inner()).collect()
        };
        let mut coarse_groups: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
        let mut coarse_map = FxHashMap::<u64, usize>::with_capacity_and_hasher(nc, Default::default());
        for (&id, key) in candidates.iter().zip(coarse_keys) {
            match coarse_map.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    coarse_groups[*e.get()].push(id);
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    let idx = coarse_groups.len();
                    e.insert(idx);
                    coarse_groups.push(SmallVec::from_slice(&[id]));
                }
            }
        }
        let mut next_gid = 0u32;
        for cgrp in coarse_groups {
            if cgrp.len() == 1 {
                class[cgrp[0].index()] = next_gid;
                next_gid += 1;
                continue;
            }
            let c_len = cgrp.len();
            let c_threads = threads.min(c_len / 64 + 1);
            let (hashes, mut views): (Vec<u64>, Vec<CanonView>) = if c_threads <= 1 {
                let mut hashes = Vec::with_capacity(c_len);
                let mut views = Vec::with_capacity(c_len);
                for &id in &cgrp {
                    let orig = m.body(id).unwrap();
                    let canon = canonicalize_for_merge(orig);
                    let view = canon.as_ref().map_or(orig, |(f, _)| f);
                    hashes.push(structural_fingerprint(view, m.decls.func(id), &is_cand, pre_late));
                    views.push(canon);
                }
                (hashes, views)
            } else {
                let slots: Vec<OnceLock<(u64, CanonView)>> = (0..c_len).map(|_| OnceLock::new()).collect();
                let next = AtomicUsize::new(0);
                let m_ref = &*m;
                let is_cand_ref = &is_cand;
                let cgrp_ref = &cgrp;
                forge_ir::threads::run(c_threads, || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= c_len {
                            break;
                        }
                        let id = cgrp_ref[k];
                        let orig = m_ref.body(id).unwrap();
                        let canon = canonicalize_for_merge(orig);
                        let view = canon.as_ref().map_or(orig, |(f, _)| f);
                        let h = structural_fingerprint(view, m_ref.decls.func(id), is_cand_ref, pre_late);
                        let _ = slots[k].set((h, canon));
                    }
                });
                let mut hashes = Vec::with_capacity(c_len);
                let mut views = Vec::with_capacity(c_len);
                for slot in slots {
                    let (h, c) = slot.into_inner().unwrap();
                    hashes.push(h);
                    views.push(c);
                }
                (hashes, views)
            };
            let mut local_groups: Vec<SmallVec<[usize; 2]>> = Vec::new();
            let mut fine_buckets = FxHashMap::<u64, SmallVec<[usize; 1]>>::with_capacity_and_hasher(c_len, Default::default());
            for (idx, (&id, h)) in cgrp.iter().zip(hashes).enumerate() {
                let f = views[idx].as_ref().map_or_else(|| m.body(id).unwrap(), |(f, _)| f);
                let decl = m.decls.func(id);
                let key = helpers.map_or(h, |d| {
                    let mut hash = FxHasher::default();
                    (h, d.arms[&id].0).hash(&mut hash);
                    hash.finish()
                });
                let bucket = fine_buckets.entry(key).or_default();
                if let Some(&lgid) = bucket.iter().find(|&&lgid| {
                    let rep_idx = local_groups[lgid][0];
                    let rep = cgrp[rep_idx];
                    if helpers.is_some_and(|h| h.arms[&id].0 != h.arms[&rep].0) {
                        return false;
                    }
                    let d = m.decls.func(rep);
                    let g = views[rep_idx].as_ref().map_or_else(|| m.body(rep).unwrap(), |(f, _)| f);
                    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align, decl.inline)
                        == (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align, d.inline)
                        && decl.target_features == d.target_features
                        && same_tables(f, g)
                        && (!pre_late || same_pre_late_facts(f, g))
                        && same_insts_modulo(f, g, &all_same)
                }) {
                    local_groups[lgid].push(idx);
                } else {
                    let lgid = local_groups.len();
                    local_groups.push(SmallVec::from_slice(&[idx]));
                    bucket.push(lgid);
                }
            }
            for lgrp in local_groups {
                let gid = next_gid;
                next_gid += 1;
                for &idx in &lgrp {
                    class[cgrp[idx].index()] = gid;
                }
                if lgrp.len() > 1 {
                    let mut grp = SmallVec::with_capacity(lgrp.len());
                    for &idx in &lgrp {
                        let id = cgrp[idx];
                        grp.push(id);
                        let f = views[idx].as_ref().map_or_else(|| m.body(id).unwrap(), |(f, _)| f);
                        callees.push(f, &is_cand);
                        if let Some((_, order)) = views[idx].take() {
                            canon_blocks.insert(id, order);
                        }
                    }
                    multi.push(grp);
                }
            }
        }
        if multi.is_empty() {
            return;
        }
        next_class = next_gid;
    }
    // Step 2: partition refinement (bisimulation) to fixpoint. Handles
    // self-recursion, mutual recursion, and arbitrarily deep call chains.
    multi = refine_groups(multi, &callees, &mut class, next_class);
    // Leave small groups to the normal merge: they may still qualify for
    // the inliner's few-site budget. Only count groups after refinement.
    if let Some(h) = helpers {
        multi.retain(|g| {
            g.len() > h.few_sites
                && g.iter().map(|id| h.arms[id].1).collect::<rustc_hash::FxHashSet<_>>().len() > h.few_sites
        });
    }
    if multi.is_empty() {
        return;
    }
    let mut canonical: Vec<_> = (0..nf).map(FuncId::new).collect();
    let mut thunks: Vec<(FuncId, FuncId)> = Vec::new();
    let musttail = MustTail::new(&m.decls);
    for grp in multi {
        // Prefer an address-taken member as representative so non-address-taken
        // duplicates can be deleted outright without adding a thunk; break ties
        // by highest PGO entry count and then least restrictive `opt_size`
        // (keeping the first member on equal keys for deterministic output).
        let rep = {
            let rep_key = |id: FuncId| {
                let body = m.body(id);
                (
                    address_taken.contains(id.index()),
                    body.and_then(|f| f.pgo_entry_count).unwrap_or(0),
                    u8::MAX - body.map_or(0, |f| f.opt_size.level()),
                )
            };
            let mut best = grp[0];
            let mut best_key = rep_key(best);
            for &id in &grp[1..] {
                let key = rep_key(id);
                if key > best_key {
                    best = id;
                    best_key = key;
                }
            }
            best
        };
        let rep_canon = canon_blocks.get(&rep).map(Vec::as_slice);
        let mut rep_body = m.bodies[rep.index()].take().unwrap();
        let nb = rep_canon.map_or(rep_body.blocks.len(), |c| c.len());
        let rep_block = |k: usize| rep_canon.map_or(Block::new(k), |c| c[k]);
        let mut all_cold: SmallVec<[bool; 16]> = (0..nb).map(|k| rep_body.blocks[rep_block(k).index()].cold).collect();
        let mut any_cold: SmallVec<[bool; 16]> = all_cold.clone();
        let mut best_emit_count = rep_body.pgo_entry_count.unwrap_or(0);
        let mut best_emit_order: Option<Vec<Block>> = None;
        for &dup in &grp {
            if dup == rep {
                continue;
            }
            let dup_canon = canon_blocks.get(&dup).map(Vec::as_slice);
            let dup_block = |k: usize| dup_canon.map_or(Block::new(k), |c| c[k]);
            let dup_body = m.body(dup).unwrap();
            // Do not let a size-optimized or capped duplicate (e.g. a cold `-Oz` copy)
            // downgrade a speed-optimized peer before `pgo_split` / codegen.
            if !pre_late {
                (rep_body.opt_cap, rep_body.opt_size, rep_body.opt_speed) = crate::util::combine_opt_meta([&rep_body, dup_body]);
                // (Before the late passes, members have the same facts.)
                keep_shared_arg_facts(&mut rep_body, dup_body);
            }
            for k in 0..nb {
                let c = dup_body.blocks[dup_block(k).index()].cold;
                all_cold[k] &= c;
                any_cold[k] |= c;
            }
            if !dup_body.emit_order.is_empty() && dup_body.pgo_entry_count.unwrap_or(0) > best_emit_count {
                let mut dup_to_rep = vec![Block::INVALID; dup_body.blocks.len()];
                for k in 0..nb {
                    dup_to_rep[dup_block(k).index()] = rep_block(k);
                }
                let mapped: Vec<Block> = dup_body
                    .emit_order
                    .iter()
                    .filter_map(|&b| {
                        let t = dup_to_rep.get(b.index()).copied().unwrap_or(Block::INVALID);
                        t.is_valid().then_some(t)
                    })
                    .collect();
                if mapped.len() == rep_body.layout.len() {
                    best_emit_count = dup_body.pgo_entry_count.unwrap_or(0);
                    best_emit_order = Some(mapped);
                }
            }
            merge_pgo_counts(&mut rep_body, dup_body, rep_canon, dup_canon);
            canonical[dup.index()] = rep;
            if !address_taken.contains(dup.index()) {
                m.bodies[dup.index()] = None;
            } else if dup_body.num_live_insts() > 10
                && dup_body.sig.variadic_from.is_none()
                && dup_body.sig.call_conv == CallConv::default()
                && !dup_body.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
                // Named by its address, a duplicate that leaves with a
                // guaranteed tail call keeps its body.
                && !musttail.in_body(dup_body, m.decls.func(dup))
            {
                thunks.push((dup, rep));
            }
        }
        let entry_idx = rep_body.entry_block().map(|b| b.index());
        let hot_pgo = crate::pgo::has_hot_pgo(&rep_body);
        for k in 0..nb {
            let rb = rep_block(k).index();
            let zero_in_hot = hot_pgo
                && Some(rb) != entry_idx
                && rep_body.pgo_block_counts.get(rb).copied() == Some(0);
            // Preserve `all_cold[k]` for non-zero blocks so blocks marked cold
            // in every member (such as trap or landing-pad blocks) stay cold.
            rep_body.blocks[rb].cold = if zero_in_hot { any_cold[k] } else { all_cold[k] };
        }
        if let Some(order) = best_emit_order {
            rep_body.emit_order = order;
        }
        m.bodies[rep.index()] = Some(rep_body);
    }
    forge_ir::threads::par_map_mut(&mut m.bodies, 64, |_, f| {
        for d in f.iter_mut().flat_map(|f| &mut f.insts) {
            if let InstData::Call { callee, .. } = d {
                *callee = canonical[callee.index()];
            }
        }
    });
    for (dup, rep) in thunks {
        let d = m.decls.func(dup);
        let old = m.body(dup).unwrap();
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        thunk.aarch64_fp16 = old.aarch64_fp16;
        thunk.stack_protector = old.stack_protector;
        thunk.opt_cap = old.opt_cap;
        thunk.opt_size = old.opt_size;
        thunk.opt_speed = old.opt_speed;
        thunk.pgo_entry_count = old.pgo_entry_count;
        if !old.pgo_block_counts.is_empty() {
            let entry_cnt = old
                .entry_block()
                .and_then(|eb| old.pgo_block_counts.get(eb.index()).copied())
                .or(old.pgo_entry_count)
                .unwrap_or(0);
            thunk.pgo_block_counts = vec![entry_cnt];
        } else if let Some(entry_cnt) = old.pgo_entry_count {
            thunk.pgo_block_counts = vec![entry_cnt];
        }
        if pre_late {
            thunk.ro_args = old.ro_args.clone();
            thunk.noalias_args = old.noalias_args.clone();
            thunk.deref_args = old.deref_args.clone();
            thunk.ro_slices = old.ro_slices.clone();
            thunk.entry_deref_args = old.entry_deref_args.clone();
            thunk.entry_read_args = old.entry_read_args.clone();
        }
        let b = thunk.append_block();
        let vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
        let returns: Vec<_> = d.sig.returns.iter().map(|p| p.ty).collect();
        let list = thunk.make_list(&vals);
        let call = thunk.make_inst(InstData::Call { callee: rep, args: list }, &returns);
        thunk.append_inst(b, call);
        let rets: Vec<_> = thunk.inst_results(call).collect();
        let rlist = thunk.make_list(&rets);
        let ret = thunk.make_inst(InstData::Return { args: rlist }, &[]);
        thunk.append_inst(b, ret);
        m.define_func(dup, thunk);
    }
}

#[cfg(test)]
pub fn run(m: &mut Module) {
    run_sized(m, 0);
}

/// Like [`run`], also allowing parameterized and shared-callee merging on
/// warm local functions (and in single-crate builds) under `-Os`/`-Oz`:
/// parameterized merging of warm functions at `-Os` and above
/// (`size_level > 0`), shared-callee merging of warm functions only at `-Oz`
/// (`size_level > 1`).
#[cfg(test)]
pub fn run_sized(m: &mut Module, size_level: u8) {
    run_sized_inner(m, size_level, true);
}

/// Runs parameterized and shared-callee merging (plus direct-duplicate merging
/// when `run_direct` is true; `lib.rs` passes `false` when a pre-`pgo_split`
/// direct pass just ran and `pgo_split` outlined no new cold helpers).
pub(crate) fn run_sized_inner(m: &mut Module, size_level: u8, run_direct: bool) {
    let timing = crate::options().time;
    let t0 = timing.then(std::time::Instant::now);
    if run_direct && std::env::var_os("FORGE_NO_ICF").is_none() {
        merge_direct_duplicates(m);
        // Each step rewrites the bodies the previous one left in place.
        crate::own_module_pool_entries(m, "merge_funcs(direct)");
    }
    let direct_ms = t0.map(|t| t.elapsed().as_secs_f64() * 1e3);
    let allow_warm_param = size_level >= 1;
    let allow_warm_shared = size_level >= 2;
    let mut cached_uses = None;
    let param_merge = std::env::var_os("FORGE_NO_PARAM_MERGE").is_none();
    let t1 = timing.then(std::time::Instant::now);
    if param_merge {
        // Run constant-parameterized merging first so callers of a merged
        // group stay direct calls rather than becoming indirect through a
        // callee-parameterized helper.
        for _ in 0..3 {
            let (changed, uses) = merge_parameterized_with_uses(m, allow_warm_param);
            if !changed {
                cached_uses = Some(uses);
                break;
            }
            crate::own_module_pool_entries(m, "merge_funcs(parameterized)");
        }
    }
    let param_ms = t1.map(|t| t.elapsed().as_secs_f64() * 1e3);
    let t2 = timing.then(std::time::Instant::now);
    if param_merge {
        merge_shared_callees_with_uses(m, cached_uses, allow_warm_shared);
    }
    let shared_ms = t2.map(|t| t.elapsed().as_secs_f64() * 1e3);
    if timing && let (Some(d), Some(p), Some(s)) = (direct_ms, param_ms, shared_ms) {
        eprintln!("  merge_funcs breakdown: direct={d:.1}ms param={p:.1}ms shared={s:.1}ms");
    }
}

#[cfg(test)]
fn merge_shared_callees(m: &mut Module) {
    merge_shared_callees_with_uses(m, None, false);
}

#[cfg(test)]
pub(crate) fn merge_parameterized(m: &mut Module) -> bool {
    merge_parameterized_with_uses(m, false).0
}

/// Share cold / drop-glue / non-warm local bodies that have the same
/// non-constant skeleton and differ in up to two direct callees that
/// [`bindable_callee`] allows (and optionally a few integer constants or
/// symbol addresses). Each member becomes a small tail-call thunk binding
/// its callees and constants into trailing arguments of one
/// `forge.shared.*` helper.
///
/// Outside `-Oz` (`allow_warm == false`), avoid introducing indirect calls on
/// hot paths: skip PGO-hot functions, skip small/medium non-cold vtable /
/// data-table entries (`in_data`) that lack direct callers, skip small/medium
/// warm atomic refcount drop glues and small vtable drop glues, and never turn
/// direct calls inside non-cold loops into `call_indirect`.
fn merge_shared_callees_with_uses(m: &mut Module, cached_uses: Option<Uses>, allow_warm: bool) {
    let uses = cached_uses.unwrap_or_else(|| Uses::new(m));
    let musttail = MustTail::new(&m.decls);
    let candidates: Vec<(FuncId, &Function, &FuncDecl, bool)> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let decl = m.decls.func(id);
            let size_opt = (allow_warm && !f.opt_speed) || f.opt_size.level() >= 2;
            let warm_ok = size_opt && f.insts.len() >= 40;
            let is_cold = uses.cold_func[id.index()];
            let in_data = uses.in_data.contains(id.index());
            // Outside `-Oz`, a data-referenced function (vtable or
            // function-pointer table entry such as `Future::poll` or
            // `Service::call`) has no direct callers (`uses.warm == 0`), so it
            // is not cold unless explicitly marked or proven cold. Large table
            // entries (> MAX_HOT_SHARED_TABLE_INSTS) may still merge outside
            // warm loops so multi-KB monomorphizations do not bloat `.text`.
            let cold_only = is_cold || (uses.warm[id.index()] == 0 && (size_opt || !in_data));
            let large_table_ok = uses.warm[id.index()] == 0 && in_data && f.insts.len() > MAX_HOT_SHARED_TABLE_INSTS;
            if (!size_opt && is_pgo_hot(f))
                || !(warm_ok || cold_only || large_table_ok || decl.drop_glue)
                || (!size_opt
                    && !cold_only
                    && decl.drop_glue
                    && ((f.insts.len() <= MAX_HOT_DROP_ATOMIC_INSTS && has_warm_atomic_rmw(f))
                        || (in_data && warm_live_insts(f) <= SMALL_SHARED_TABLE_BODY)))
                || Some(id) == m.decls.personality
                || decl.name == "rust_eh_personality"
                || (decl.name.starts_with("__forge_") && !decl.name.starts_with("__forge_cold_"))
                || decl.name.starts_with("forge.")
                || crate::is_forge_cold_helper(&decl.name)
                || uses.calls_self.contains(id.index())
                || f.insts.len() < 16
                || decl.sig != f.sig
                || f.sig.variadic_from.is_some()
                || f.sig.call_conv != CallConv::default()
                || f.sig.params.len() >= 7
                || f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
                || decl.linkage != Linkage::Local
                || keeps_identity(f, decl)
                // Every member becomes a thunk.
                || musttail.in_body(f, decl)
            {
                return None;
            }
            let entry = f.entry_block()?;
            if f.layout.iter().any(|&b| f.successors(b).contains(&entry)) {
                return None;
            }
            let pgo_cold = f.pgo_entry_count == Some(0);
            let allow_loop_indirect = size_opt || cold_only || pgo_cold;
            Some((id, f, decl, allow_loop_indirect))
        })
        .collect();
    if candidates.len() < 2 {
        return;
    }
    let decls = &m.decls;
    let multi = bucket_candidates(&candidates, |&(_, f, decl, allow_loop_indirect), scratch| {
        let mode = if allow_loop_indirect { BlankCalls::All } else { BlankCalls::OutsideLoops };
        Skeleton::fingerprint(f, decl, decls, mode, false, SkelRequire::Calls, scratch)
    });
    if multi.is_empty() {
        return;
    }
    let build = |&(id, f, _, allow_loop_indirect): &(FuncId, &Function, &FuncDecl, bool), scratch: &mut SkelScratch| {
        let mode = if allow_loop_indirect { BlankCalls::All } else { BlankCalls::OutsideLoops };
        (id, Skeleton::build(f, decls, mode, false, scratch))
    };
    const MAX_SHARED_CALLEES: usize = 2;
    type SharedPlan = (Vec<(FuncId, Skeleton)>, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module, scratch: &mut SkelScratch| -> Vec<SharedPlan> {
        let skels: Vec<(FuncId, Skeleton)> = bucket.iter().map(|&ci| build(&candidates[ci], scratch)).collect();
        let mut raw = Vec::new();
        let mut done = vec![false; skels.len()];
        const MAX_MISSES: usize = 128;
        for (k, (rep, rep_sk)) in skels.iter().enumerate() {
            if done[k] {
                continue;
            }
            let rep = *rep;
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let size = f.num_live_insts() as isize;
            let ncalls = rep_sk.calls.len();
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![k];
            type ParamCandidate = (isize, usize, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
            let mut call_varies = vec![false; ncalls];
            let mut const_varies = vec![false; nconsts];
            let mut best: ParamCandidate = (0, 0, Vec::new(), Vec::new());
            let mut misses = 0usize;
            for j in k + 1..skels.len() {
                if done[j] {
                    continue;
                }
                let (cid, cand_sk) = (skels[j].0, &skels[j].1);
                let (g, d) = (m.body(cid).unwrap(), m.decls.func(cid));
                if (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align) != (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.align)
                    || d.target_features != r.target_features
                    || !rep_sk.same_structure(cand_sk, f, g)
                {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                let mut call_tuples: Vec<SmallVec<[FuncId; 8]>> = Vec::new();
                let mut call_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                let mut too_many = false;
                for ci in 0..ncalls {
                    let c0 = rep_sk.calls[ci].1;
                    let differs = call_varies[ci] || cand_sk.calls[ci].1 != c0;
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[FuncId; 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        tup.push(skels[msi].1.calls[ci].1);
                    }
                    tup.push(cand_sk.calls[ci].1);
                    if let Some(pidx) = call_tuples.iter().position(|t| *t == tup) {
                        call_slots[pidx].push(ci);
                    } else {
                        if call_tuples.len() == MAX_SHARED_CALLEES || f.sig.params.len() + call_tuples.len() + 1 > MAX_REG_ARGS {
                            too_many = true;
                            break;
                        }
                        call_tuples.push(tup);
                        call_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many || call_slots.is_empty() {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                let mut const_tuples: Vec<SmallVec<[(InstData, Type); 8]>> = Vec::new();
                let mut const_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                for ci in 0..nconsts {
                    let c0 = (rep_sk.consts[ci].2, rep_sk.consts[ci].3);
                    let differs = const_varies[ci] || (cand_sk.consts[ci].2, cand_sk.consts[ci].3) != c0;
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[(InstData, Type); 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        let cm = &skels[msi].1.consts[ci];
                        tup.push((cm.2, cm.3));
                    }
                    tup.push((cand_sk.consts[ci].2, cand_sk.consts[ci].3));
                    if let Some(pidx) = const_tuples.iter().position(|t| *t == tup) {
                        const_slots[pidx].push(ci);
                    } else {
                        let extra = call_slots.len() + const_tuples.len() + 1;
                        if extra > MAX_EXTRA || f.sig.params.len() + extra > MAX_REG_ARGS {
                            too_many = true;
                            break;
                        }
                        const_tuples.push(tup);
                        const_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                for slots in &call_slots {
                    for &ci in slots {
                        call_varies[ci] = true;
                    }
                }
                for slots in &const_slots {
                    for &ci in slots {
                        const_varies[ci] = true;
                    }
                }
                group_si.push(j);
                let thunk_cost = (2 * call_slots.len() + const_slots.len() + 2) as isize;
                let saved = (group_si.len() as isize - 1) * size - group_si.len() as isize * thunk_cost - 2;
                if saved > best.0 {
                    best = (saved, group_si.len(), call_slots, const_slots);
                }
            }
            let (saved, len, call_slots, const_slots) = best;
            if saved < MIN_PARAM_SAVED || call_slots.is_empty() {
                continue;
            }
            group_si.truncate(len);
            for &si in &group_si[1..] {
                done[si] = true;
            }
            raw.push((group_si, call_slots, const_slots));
        }
        if raw.is_empty() {
            return Vec::new();
        }
        let mut slots: Vec<(FuncId, Option<Skeleton>)> = skels.into_iter().map(|(id, sk)| (id, Some(sk))).collect();
        raw.into_iter()
            .map(|(group_si, call_slots, const_slots)| {
                let members = group_si.into_iter().map(|si| (slots[si].0, slots[si].1.take().unwrap())).collect();
                (members, call_slots, const_slots)
            })
            .collect()
    };
    let b_threads = forge_ir::threads::limit().min(multi.len()).max(1);
    let plans: Vec<SharedPlan> = if b_threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        let multi_ref = &multi;
        forge_ir::threads::run(b_threads, || {
            let mut scratch = SkelScratch::default();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(&multi_ref[index], module, &mut scratch));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        let mut scratch = SkelScratch::default();
        multi.iter().flat_map(|bucket| match_bucket(bucket, m, &mut scratch)).collect()
    };
    for (members, call_slots, const_slots) in plans {
        let (rep, rep_sk) = (members[0].0, &members[0].1);
        let mut body = m.body(rep).unwrap().clone();
        (body.opt_cap, body.opt_size, body.opt_speed) = crate::util::combine_opt_meta(members.iter().filter_map(|(id, _)| m.body(*id)));
        body.ro_args.clear();
        body.noalias_args.clear();
        body.deref_args.clear();
        body.ro_slices.clear();
        body.ro_slice_loads.clear();
        body.entry_deref_args.clear();
        body.entry_read_args.clear();
        body.name = merged_name(m, "forge.shared.", rep);
        let entry = body.entry_block().unwrap();
        // Reserve callee parameters first to match the thunk argument order.
        let mut indirect = Vec::new();
        for slots in &call_slots {
            let ptr_ty = body.ptr_ty();
            let p = body.append_block_param(entry, ptr_ty);
            body.sig.params.push(AbiParam::new(ptr_ty));
            let target_sig = m.decls.func(rep_sk.calls[slots[0]].1).sig.clone();
            let sig = SigRef::new(body.sigs.len());
            body.sigs.push(target_sig);
            for &ci in slots {
                let inst = rep_sk.insts[rep_sk.calls[ci].0 as usize];
                indirect.push((inst, p, sig));
            }
        }
        // Rewrite differing constant operands via trailing typed params.
        if !const_slots.is_empty() {
            let mut rewrites: FxHashMap<(Inst, u32), Value> = FxHashMap::default();
            for slots in &const_slots {
                let ty = rep_sk.consts[slots[0]].3;
                let p = body.append_block_param(entry, ty);
                body.sig.params.push(AbiParam::new(ty));
                for &ci in slots {
                    let (skel_op_idx, arg_k, _, _) = rep_sk.consts[ci];
                    let inst = rep_sk.insts[skel_op_idx as usize];
                    rewrites.insert((inst, arg_k), p);
                }
            }
            for &inst in &rep_sk.insts {
                let mut arg_k = 0u32;
                body.map_args(inst, |v| {
                    let k = arg_k;
                    arg_k += 1;
                    rewrites.get(&(inst, k)).copied().unwrap_or(v)
                });
            }
        }
        // Constant positions were recorded on direct calls. Indirect calls
        // visit the callee pointer before their argument list.
        for (inst, callee, sig) in indirect {
            let InstData::Call { args, .. } = *body.inst(inst) else { unreachable!() };
            *body.inst_mut(inst) = InstData::CallIndirect { callee, sig, args };
        }
        if !const_slots.is_empty() {
            crate::dce::dce(&mut body);
            crate::compact::compact(&mut body);
        }
        let helper_name = body.name.clone();
        let helper = m.declare_func(&helper_name, body.sig.clone(), Linkage::Local);
        let r = m.decls.func(rep).clone();
        let all_cold = members.iter().all(|(id, _)| m.decls.func(*id).cold);
        let hd = &mut m.decls.funcs[helper.index()];
        hd.cold = all_cold;
        hd.nounwind = r.nounwind;
        hd.noreturn = r.noreturn;
        hd.drop_glue = r.drop_glue;
        hd.target_features = r.target_features;
        hd.align = r.align;
        if let Some(dbg) = m.decls.debug.as_deref_mut()
            && let Some(rep_dbg) = dbg.funcs.iter().find(|d| d.func == rep).cloned()
        {
            dbg.funcs.push(forge_ir::DebugFunc { func: helper, linkage_name: helper_name, ..rep_dbg });
        }
        let fp16 = (body.aarch64_fp16, body.stack_protector);
        let returns: Vec<_> = body.sig.returns.iter().map(|p| p.ty).collect();
        m.define_func(helper, body);
        for (id, sk) in &members {
            let id = *id;
            let d = m.decls.func(id);
            let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
            (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
            if let Some(old) = m.body(id) {
                thunk.opt_cap = old.opt_cap;
                thunk.opt_size = old.opt_size;
                thunk.opt_speed = old.opt_speed;
            }
            let b = thunk.append_block();
            let mut vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
            let ptr_ty = thunk.ptr_ty();
            for slots in &call_slots {
                let target = sk.calls[slots[0]].1;
                let p = thunk.make_inst(InstData::SymbolAddr { sym: Symbol::Func(target), offset: 0 }, &[ptr_ty]);
                thunk.append_inst(b, p);
                vals.push(thunk.first_result(p));
            }
            for slots in &const_slots {
                let (_, _, data, ty) = sk.consts[slots[0]];
                let c = thunk.make_inst(data, &[ty]);
                thunk.append_inst(b, c);
                vals.push(thunk.first_result(c));
            }
            let list = thunk.make_list(&vals);
            let call = thunk.make_inst(InstData::Call { callee: helper, args: list }, &returns);
            thunk.append_inst(b, call);
            let res: Vec<_> = thunk.inst_results(call).collect();
            let list = thunk.make_list(&res);
            let ret = thunk.make_inst(InstData::Return { args: list }, &[]);
            thunk.append_inst(b, ret);
            m.define_func(id, thunk);
        }
    }
}

/// Operands a parameterized body may take from its callers, at most.
const MAX_EXTRA: usize = 6;
/// Smallest body worth sharing (instructions, dead ones included).
const MIN_PARAM_INSTS: usize = 8;
/// A short vtable method can spend much of its time setting up a thunk's
/// arguments and jumping to the shared body. Count non-cold live instructions.
const SMALL_TABLE_BODY: usize = 16;
/// Shared-callee merging also introduces an indirect call and callee-saved
/// register pressure, so small vtable drop glues stay direct outside `-Oz`.
const SMALL_SHARED_TABLE_BODY: usize = 24;
/// Maximum IR instruction count for excluding non-cold vtable / data-table
/// entries from shared-callee merging outside `-Oz`. Larger monomorphic table
/// entries still merge outside warm loops to avoid multi-KB code growth.
const MAX_HOT_SHARED_TABLE_INSTS: usize = 48;
/// Maximum IR instruction count for excluding warm atomic-RMW `drop_glue`
/// bodies from shared-callee merging outside `-Oz`. Keeps small/medium
/// refcount fast paths direct while allowing large compound drop glues to merge.
const MAX_HOT_DROP_ATOMIC_INSTS: usize = 64;
/// Maximum IR instruction count for excluding non-cold vtable entries with
/// warm atomic RMW/CAS ops from constant-parameterized merging outside
/// `-Os`/`-Oz`. `forge.param.*` thunks add no indirect calls, so large bodies
/// should still share code.
const MAX_HOT_PARAM_ATOMIC_INSTS: usize = 32;
/// Maximum IR instruction count for keeping strength-reducible loop integer
/// constants fixed in non-cold vtable entries during parameterized merging
/// outside `-Os`/`-Oz`.
const MAX_HOT_PARAM_LOOP_INSTS: usize = 128;
/// Live instructions a merge must save, net of argument setup and thunks.
const MIN_PARAM_SAVED: isize = 6;
/// Arguments AArch64 and x86-64 pass in registers, about.
const MAX_REG_ARGS: usize = 8;

/// Whether PGO observed this function executing at runtime (including the hot
/// half kept after `pgo_split`, whereas outlined cold halves have count 0).
fn is_pgo_hot(f: &Function) -> bool {
    f.pgo_entry_count.is_some_and(|c| c > 0)
}

/// Live instructions in non-cold blocks of `f`.
fn warm_live_insts(f: &Function) -> usize {
    f.layout
        .iter()
        .filter(|&&b| !f.blocks[b.index()].cold)
        .map(|&b| f.block_insts(b).len())
        .sum()
}

/// Whether a non-cold block of `f` performs an atomic read-modify-write or CAS
/// (typical of reference-count fast paths such as `Arc::drop` or `Bytes::clone`).
fn has_warm_atomic_rmw(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        !f.blocks[b.index()].cold
            && f.block_insts(b)
                .iter()
                .any(|&i| matches!(*f.inst(i), InstData::AtomicRmw { .. } | InstData::AtomicCas { .. }))
    })
}

/// Whether `f`'s CFG contains a cycle reachable from its entry block.
/// When `skip_cold` is true, edges into cold blocks are ignored.
fn has_loop(f: &Function, skip_cold: bool) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    if skip_cold && f.blocks[entry.index()].cold {
        return false;
    }
    let n = f.blocks.len();
    if f.layout.len() <= 1 {
        return f.successors(entry).contains(&entry);
    }
    // 0 = unvisited, 1 = on DFS stack, 2 = finished.
    type DfsFrame = (Block, SmallVec<[Block; 2]>, usize);
    let mut state: SmallVec<[u8; 32]> = smallvec::smallvec![0u8; n];
    let mut stack: SmallVec<[DfsFrame; 32]> = smallvec::smallvec![(entry, f.successors(entry), 0)];
    state[entry.index()] = 1;
    while let Some((b, succs, idx)) = stack.last_mut() {
        if *idx < succs.len() {
            let s = succs[*idx];
            *idx += 1;
            if skip_cold && f.blocks[s.index()].cold {
                continue;
            }
            match state[s.index()] {
                0 => {
                    state[s.index()] = 1;
                    stack.push((s, f.successors(s), 0));
                }
                1 => return true,
                _ => {}
            }
        } else {
            state[b.index()] = 2;
            stack.pop();
        }
    }
    false
}

/// Non-cold blocks inside any loop of `f`, or `None` when `f` has no warm cycle.
fn warm_loop_blocks(f: &Function) -> Option<BitSet> {
    if !has_loop(f, true) {
        return None;
    }
    let cfg = forge_ir::analysis::Cfg::compute(f);
    let dt = forge_ir::analysis::DomTree::compute(f, &cfg);
    let loops = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
    let mut in_loop = BitSet::new(f.blocks.len());
    if !loops.loops.is_empty() {
        for &b in &f.layout {
            if !f.blocks[b.index()].cold && loops.loop_depth(b) > 0 {
                in_loop.insert(b.index());
            }
        }
    } else {
        // Irreducible cycle: conservatively mark all non-cold reachable blocks.
        for &b in &dt.rpo {
            if !f.blocks[b.index()].cold {
                in_loop.insert(b.index());
            }
        }
    }
    Some(in_loop)
}

/// A position where members of a group may differ: an integer constant or
/// a symbol address. (Differing callees would become indirect calls, which
/// cost too much even in `#[cold]` functions such as `reserve`'s.)
fn variant_slot(d: InstData) -> bool {
    match d {
        InstData::Iconst { ty, .. } => ty.is_int() && ty.bits() <= 64,
        InstData::SymbolAddr { .. } => true,
        _ => false,
    }
}

/// Whether a shared body may take `callee`, the callee of one of its direct
/// calls, from its callers as a pointer argument, and call it indirectly.
///
/// Not a variadic function, nor a backend pseudo-op (`__forge_*`), which
/// only a direct call reaches. Nor, on wasm32, a function the module does
/// not define (#1183): its address is a slot in the function table holding
/// the import itself, and tools change an import's type after the link
/// while fixing only the direct calls of it. wasm-bindgen gives a `JsValue`
/// parameter the type `externref` and moves those calls to a shim, so a
/// `call_indirect` that still passes an `i32` traps (`function signature
/// mismatch`). Such a call stays direct, as it is in the source: functions
/// that differ in it are no longer alike.
fn bindable_callee(decls: &ModuleDecls, callee: FuncId) -> bool {
    let cd = decls.func(callee);
    cd.sig.variadic_from.is_none() && !cd.name.starts_with("__forge_") && (cd.linkage.is_definition() || !decls.ptr_32)
}

#[derive(Clone, Copy)]
enum BlankCalls {
    /// Keep all direct calls literal (`merge_parameterized`).
    None,
    /// Blank every bindable direct call (cold bodies and `-Oz`).
    All,
    /// Blank bindable direct calls except those inside non-cold loop blocks.
    OutsideLoops,
}

/// Blank `d`'s value operands and remap block targets to layout indices so
/// two functions with identical non-constant skeletons compare equal even when
/// CSE merged equal constants in one of them.
fn skel_op(f: &Function, i: Inst, block_idx: &[u32], blank_call: bool) -> InstData {
    let mut d = *f.inst(i);
    let z = Value::new(0);
    let blank_list = |l: ValueList| ValueList { start: 0, len: l.len };
    let map_bc = |bc: &mut BlockCall| {
        bc.block = Block::new(block_idx[bc.block.index()] as usize);
        bc.args = blank_list(bc.args);
    };
    match &mut d {
        InstData::Call { callee, args } => {
            if blank_call {
                *callee = FuncId::INVALID;
            }
            *args = blank_list(*args);
        }
        InstData::CallIndirect { callee, sig, args } => {
            *callee = z;
            *sig = SigRef::new(0);
            *args = blank_list(*args);
        }
        InstData::Jump { dest } => map_bc(dest),
        InstData::Brif { cond, then_dest, else_dest } => {
            *cond = z;
            map_bc(then_dest);
            map_bc(else_dest);
        }
        InstData::Invoke { normal, unwind, .. } => {
            map_bc(normal);
            map_bc(unwind);
        }
        InstData::Return { args } => *args = blank_list(*args),
        InstData::Switch { arg, table } => {
            *arg = z;
            *table = SwitchRef::new(0);
        }
        InstData::Trap { .. } | InstData::LandingPad | InstData::VariadicStart | InstData::Fence { .. } => {}
        _ => crate::inline::remap_fixed(&mut d, |_| z),
    }
    d
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SkelArg {
    Val(u32),
    Const(Type),
}

type SwitchSkel = ((u32, u32), Vec<(u64, u32, u32)>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum SkelRequire {
    Calls,
    Consts,
}

#[derive(Default)]
struct SkelScratch {
    block_idx: Vec<u32>,
    val_id: Vec<u32>,
}

fn fill_block_idx(f: &Function, block_idx: &mut Vec<u32>) {
    block_idx.clear();
    block_idx.resize(f.blocks.len(), u32::MAX);
    for (idx, &b) in f.layout.iter().enumerate() {
        block_idx[b.index()] = idx as u32;
    }
}

fn should_blank_call(f: &Function, decls: &ModuleDecls, blank_mode: BlankCalls, i: Inst, in_loop: bool) -> bool {
    match *f.inst(i) {
        InstData::Call { callee, .. } => match blank_mode {
            BlankCalls::None => false,
            BlankCalls::All => bindable_callee(decls, callee),
            BlankCalls::OutsideLoops => !in_loop && bindable_callee(decls, callee),
        },
        _ => false,
    }
}

struct SkelPrep {
    fixed: BitSet,
    loop_blks: Option<BitSet>,
}

impl SkelPrep {
    fn new(f: &Function, decls: &ModuleDecls, blank_mode: BlankCalls, keep_loop_consts: bool) -> (Self, bool) {
        // Lowering uses a literal length to expand small memory operations inline,
        // and x86-64 inline `asm!` `sym` operands require literal `symbol_addr`s.
        // (No candidate holds the marker of a guaranteed WebAssembly tail call,
        // which names its callee by one too: [`MustTail`].)
        let mut fixed = BitSet::new(f.insts.len());
        let check_loop_calls = matches!(blank_mode, BlankCalls::OutsideLoops);
        let want_bindable = !matches!(blank_mode, BlankCalls::None);
        let mut has_warm_bindable_call = false;
        let mut has_bindable_call = false;
        for (b, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::MemOp { args: [_, _, len], .. } => {
                    if let ValueDef::Result(def, _) = f.value_def(f.resolve(len))
                        && matches!(f.inst(def), InstData::Iconst { .. })
                    {
                        fixed.insert(def.index());
                    }
                }
                InstData::Call { callee, args } => {
                    if crate::util::is_inline_asm_call(decls, callee) {
                        for &a in f.list(args) {
                            if let ValueDef::Result(def, _) = f.value_def(f.resolve(a))
                                && matches!(f.inst(def), InstData::SymbolAddr { .. })
                            {
                                fixed.insert(def.index());
                            }
                        }
                    } else if want_bindable
                        && (!has_bindable_call
                            || (check_loop_calls && !has_warm_bindable_call && !f.blocks[b.index()].cold))
                        && bindable_callee(decls, callee)
                    {
                        has_bindable_call = true;
                        if check_loop_calls && !f.blocks[b.index()].cold {
                            has_warm_bindable_call = true;
                        }
                    }
                }
                _ => {}
            }
        }
        let loop_blks = if has_warm_bindable_call || keep_loop_consts { warm_loop_blocks(f) } else { None };
        // Keep integer constants feeding mul/div/shift/rotate ops inside warm
        // loops literal so parameterized merging does not turn immediate shifts
        // or constant multipliers into live-across-loop parameters.
        if keep_loop_consts
            && let Some(ref loops) = loop_blks
        {
            for &b in &f.layout {
                if !loops.contains(b.index()) {
                    continue;
                }
                for &i in f.block_insts(b) {
                    if !matches!(
                        *f.inst(i),
                        InstData::Binary {
                            op: forge_ir::BinaryOp::Imul
                                | forge_ir::BinaryOp::Umulhi
                                | forge_ir::BinaryOp::Smulhi
                                | forge_ir::BinaryOp::Udiv
                                | forge_ir::BinaryOp::Sdiv
                                | forge_ir::BinaryOp::Urem
                                | forge_ir::BinaryOp::Srem
                                | forge_ir::BinaryOp::Ishl
                                | forge_ir::BinaryOp::Ushr
                                | forge_ir::BinaryOp::Sshr
                                | forge_ir::BinaryOp::Rotl
                                | forge_ir::BinaryOp::Rotr,
                            ..
                        }
                    ) {
                        continue;
                    }
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if let ValueDef::Result(def, 0) = f.value_def(v)
                            && matches!(*f.inst(def), InstData::Iconst { .. })
                        {
                            fixed.insert(def.index());
                        }
                    });
                }
            }
        }
        (Self { fixed, loop_blks }, has_bindable_call)
    }

    fn is_const_inst(&self, f: &Function, i: Inst) -> bool {
        !self.fixed.contains(i.index()) && variant_slot(*f.inst(i))
    }
}

/// Stream-hash every candidate without materializing `Skeleton`s, group
/// candidate indices by `u64` fingerprint in deterministic insertion order,
/// and discard singleton buckets.
fn bucket_candidates<C: Sync>(
    candidates: &[C],
    hash_one: impl Fn(&C, &mut SkelScratch) -> Option<u64> + Sync,
) -> Vec<SmallVec<[usize; 2]>> {
    let threads = forge_ir::threads::limit().min(candidates.len() / 32).max(1);
    let hashes: Vec<Option<u64>> = if threads > 1 {
        let slots: Vec<OnceLock<Option<u64>>> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            let mut scratch = SkelScratch::default();
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                let _ = slots[index].set(hash_one(candidate, &mut scratch));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        let mut scratch = SkelScratch::default();
        candidates.iter().map(|c| hash_one(c, &mut scratch)).collect()
    };
    let mut buckets = Vec::<SmallVec<[usize; 2]>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (ci, hash) in hashes.into_iter().enumerate() {
        let Some(h) = hash else { continue };
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(SmallVec::new());
            buckets.len() - 1
        });
        buckets[k].push(ci);
    }
    buckets.retain(|b| b.len() > 1);
    buckets
}

struct Skeleton {
    block_shapes: Vec<(SmallVec<[Type; 4]>, u32)>,
    ops: Vec<(InstData, SmallVec<[Type; 2]>, u32)>,
    args: Vec<SkelArg>,
    /// Extra structural data for `CallIndirect` sigs, blanked `Call` sigs, and `Switch` tables.
    sigs: Vec<Signature>,
    call_meta: Vec<(Signature, bool, bool)>,
    switches: Vec<SwitchSkel>,
    /// Original instruction for each skeleton op.
    insts: Vec<Inst>,
    /// Per `SkelArg::Const` in order: `(skel_op_idx, arg_idx_within_op, data, ty)`.
    consts: Vec<(u32, u32, InstData, Type)>,
    /// Per blanked `Call` in order: `(skel_op_idx, callee)`.
    calls: Vec<(u32, FuncId)>,
}

impl Skeleton {
    /// Stream the structural hash of `f` without materializing `Skeleton`
    /// `Vec`s or cloning `Signature`s. Returns `None` when `require` is not
    /// satisfied (`calls` or `consts` would be empty).
    ///
    /// Every hashed item is a pure function of the decl attributes checked
    /// alongside `same_structure` and the fields compared by `same_structure`,
    /// so two functions with equal decl attributes and `same_structure == true`
    /// always produce the exact same `u64`.
    fn fingerprint(
        f: &Function,
        decl: &FuncDecl,
        decls: &ModuleDecls,
        blank_mode: BlankCalls,
        keep_loop_consts: bool,
        require: SkelRequire,
        scratch: &mut SkelScratch,
    ) -> Option<u64> {
        let (prep, has_bindable_call) = SkelPrep::new(f, decls, blank_mode, keep_loop_consts);
        if require == SkelRequire::Calls && !has_bindable_call {
            return None;
        }
        fill_block_idx(f, &mut scratch.block_idx);
        scratch.val_id.clear();
        scratch.val_id.resize(f.values.len(), u32::MAX);
        let block_idx: &[u32] = &scratch.block_idx;
        let val_id = &mut scratch.val_id;

        let mut h = FxHasher::default();
        f.sig.hash(&mut h);
        f.aarch64_fp16.hash(&mut h);
        f.stack_protector.hash(&mut h);
        (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align).hash(&mut h);
        decl.target_features.hash(&mut h);
        f.slots.hash(&mut h);

        let mut next_id = 0u32;
        f.layout.len().hash(&mut h);
        for &b in &f.layout {
            let params = f.block_params(b);
            params.len().hash(&mut h);
            for &p in params {
                val_id[p.index()] = next_id;
                next_id += 1;
                f.value_type(p).hash(&mut h);
            }
            let mut count = 0u32;
            for &i in f.block_insts(b) {
                if prep.is_const_inst(f, i) {
                    continue;
                }
                count += 1;
                for r in f.inst_results(i) {
                    val_id[r.index()] = next_id;
                    next_id += 1;
                }
            }
            count.hash(&mut h);
        }

        let val_id: &[u32] = val_id;
        let mut has_calls = false;
        let mut has_consts = false;
        for &b in &f.layout {
            let in_loop = prep.loop_blks.as_ref().is_some_and(|l| l.contains(b.index()));
            for &i in f.block_insts(b) {
                if prep.is_const_inst(f, i) {
                    continue;
                }
                let blank_call = should_blank_call(f, decls, blank_mode, i, in_loop);
                skel_op(f, i, block_idx, blank_call).hash(&mut h);
                let mut n_res = 0u32;
                for v in f.inst_results(i) {
                    f.value_type(v).hash(&mut h);
                    n_res += 1;
                }
                n_res.hash(&mut h);
                match *f.inst(i) {
                    InstData::Call { callee, .. } if blank_call => {
                        has_calls = true;
                        let cd = decls.func(callee);
                        (&cd.sig, cd.nounwind, cd.noreturn).hash(&mut h);
                    }
                    InstData::CallIndirect { sig, .. } => {
                        f.sigs[sig.index()].hash(&mut h);
                    }
                    InstData::Switch { table, .. } => {
                        let sw = &f.switches[table.index()];
                        (block_idx[sw.default.block.index()], sw.default.args.len).hash(&mut h);
                        sw.cases.len().hash(&mut h);
                        for &(lbl, bc) in &sw.cases {
                            (lbl, block_idx[bc.block.index()], bc.args.len).hash(&mut h);
                        }
                    }
                    _ => {}
                }
                let mut n_args = 0u32;
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if let ValueDef::Result(def, 0) = f.value_def(v)
                        && prep.is_const_inst(f, def)
                    {
                        has_consts = true;
                        SkelArg::Const(f.value_type(v)).hash(&mut h);
                    } else {
                        SkelArg::Val(val_id[v.index()]).hash(&mut h);
                    }
                    n_args += 1;
                });
                n_args.hash(&mut h);
            }
        }
        let keep = match require {
            SkelRequire::Calls => has_calls,
            SkelRequire::Consts => has_consts,
        };
        keep.then_some(h.finish())
    }

    fn build(
        f: &Function,
        decls: &ModuleDecls,
        blank_mode: BlankCalls,
        keep_loop_consts: bool,
        scratch: &mut SkelScratch,
    ) -> Self {
        let (prep, _) = SkelPrep::new(f, decls, blank_mode, keep_loop_consts);
        fill_block_idx(f, &mut scratch.block_idx);
        scratch.val_id.clear();
        scratch.val_id.resize(f.values.len(), u32::MAX);
        let block_idx: &[u32] = &scratch.block_idx;
        let val_id = &mut scratch.val_id;
        let mut next_id = 0u32;
        let mut block_shapes = Vec::with_capacity(f.layout.len());
        let mut insts = Vec::with_capacity(f.insts.len());
        let mut inst_in_loop = Vec::new();
        if prep.loop_blks.is_some() {
            inst_in_loop.reserve(f.insts.len());
        }
        for &b in &f.layout {
            let in_loop = prep.loop_blks.as_ref().is_some_and(|l| l.contains(b.index()));
            let p_tys: SmallVec<[Type; 4]> = f.block_params(b).iter().map(|&p| {
                val_id[p.index()] = next_id;
                next_id += 1;
                f.value_type(p)
            }).collect();
            let mut count = 0u32;
            for &i in f.block_insts(b) {
                if prep.is_const_inst(f, i) {
                    continue;
                }
                insts.push(i);
                if prep.loop_blks.is_some() {
                    inst_in_loop.push(in_loop);
                }
                count += 1;
                for r in f.inst_results(i) {
                    val_id[r.index()] = next_id;
                    next_id += 1;
                }
            }
            block_shapes.push((p_tys, count));
        }
        let val_id: &[u32] = val_id;
        let mut ops = Vec::with_capacity(insts.len());
        let mut args = Vec::with_capacity(insts.len() * 2);
        let mut sigs = Vec::new();
        let mut call_meta = Vec::new();
        let mut switches = Vec::new();
        let mut consts = Vec::new();
        let mut calls = Vec::new();
        for (si, &i) in insts.iter().enumerate() {
            let in_loop = inst_in_loop.get(si).copied().unwrap_or(false);
            let blank_call = should_blank_call(f, decls, blank_mode, i, in_loop);
            let op = skel_op(f, i, block_idx, blank_call);
            let rtys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if blank_call {
                        let cd = decls.func(callee);
                        call_meta.push((cd.sig.clone(), cd.nounwind, cd.noreturn));
                        calls.push((si as u32, callee));
                    }
                }
                InstData::CallIndirect { sig, .. } => sigs.push(f.sigs[sig.index()].clone()),
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    let def = (block_idx[sw.default.block.index()], sw.default.args.len);
                    let cases = sw.cases.iter().map(|&(lbl, bc)| (lbl, block_idx[bc.block.index()], bc.args.len)).collect();
                    switches.push((def, cases));
                }
                _ => {}
            }
            let start = args.len();
            let mut arg_k = 0u32;
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if let ValueDef::Result(def, 0) = f.value_def(v)
                    && prep.is_const_inst(f, def)
                {
                    let ty = f.value_type(v);
                    args.push(SkelArg::Const(ty));
                    consts.push((si as u32, arg_k, *f.inst(def), ty));
                } else {
                    args.push(SkelArg::Val(val_id[v.index()]));
                }
                arg_k += 1;
            });
            ops.push((op, rtys, (args.len() - start) as u32));
        }
        Self { block_shapes, ops, args, sigs, call_meta, switches, insts, consts, calls }
    }

    fn same_structure(&self, other: &Self, f: &Function, g: &Function) -> bool {
        f.sig == g.sig
            && f.eh == g.eh
            && f.aarch64_fp16 == g.aarch64_fp16
            && f.stack_protector == g.stack_protector
            && f.slots == g.slots
            && self.block_shapes == other.block_shapes
            && self.ops == other.ops
            && self.args == other.args
            && self.sigs == other.sigs
            && self.call_meta == other.call_meta
            && self.switches == other.switches
    }
}

struct Uses {
    /// Named by a data relocation, the personality, or a `symbol_addr`.
    referenced: BitSet,
    /// Data relocations include vtable entries with no visible direct caller.
    in_data: BitSet,
    /// Direct calls in the layout.
    sites: Vec<u32>,
    /// Direct calls and `symbol_addr`s in blocks that are not cold, of
    /// functions that are not cold.
    warm: Vec<u32>,
    calls_self: BitSet,
    tail_targets: BitSet,
    /// `cold`, `noreturn`, or `returns_through_cold` functions.
    cold_func: Vec<bool>,
}

impl Uses {
    fn new(m: &Module) -> Self {
        let n = m.decls.funcs.len();
        let cold_func = forge_ir::threads::par_map(n, 64, |i| {
            let d = &m.decls.funcs[i];
            d.cold || d.noreturn || m.bodies[i].as_ref().is_some_and(|b| crate::inline::returns_through_cold(b, &m.decls))
        });
        let mut u = Uses { referenced: BitSet::new(n), in_data: BitSet::new(n), sites: vec![0; n], warm: vec![0; n], calls_self: BitSet::new(n), tail_targets: BitSet::new(n), cold_func };
        if let Some(id) = m.decls.personality {
            u.referenced.insert(id.index());
        }
        for data in &m.decls.datas {
            for reloc in &data.relocs {
                if let Symbol::Func(id) = reloc.target {
                    u.referenced.insert(id.index());
                    u.in_data.insert(id.index());
                }
            }
        }
        let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
        let nf = funcs.len();
        let threads = forge_ir::threads::limit().min(nf / 64 + 1);
        if threads <= 1 {
            for &(id, f) in &funcs {
                let cold_caller = u.cold_func[id.index()];
                for &b in &f.layout {
                    let insts = f.block_insts(b);
                    // Backends recognize a call immediately followed by a return.
                    // Conservatively keep void returns, which can discard a call result.
                    if let [.., call, ret] = insts
                        && let InstData::Call { callee, .. } = *f.inst(*call)
                        && let InstData::Return { args } = *f.inst(*ret)
                        && (f.list(args).is_empty() || f.inst_results(*call).eq(f.list(args).iter().copied()))
                        && callee.index() < n
                    {
                        u.tail_targets.insert(callee.index());
                    }
                    let warm_block = !cold_caller && !f.blocks[b.index()].cold;
                    for &i in insts {
                        let t = match *f.inst(i) {
                            InstData::SymbolAddr { sym: Symbol::Func(t), .. } => {
                                u.referenced.insert(t.index());
                                t
                            }
                            InstData::Call { callee, .. } => {
                                u.sites[callee.index()] += 1;
                                if callee == id {
                                    u.calls_self.insert(id.index());
                                }
                                callee
                            }
                            _ => continue,
                        };
                        if warm_block && !u.cold_func[t.index()] {
                            u.warm[t.index()] += 1;
                        }
                    }
                }
            }
        } else {
            let chunk = nf.div_ceil(threads);
            type UsagePartial = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>);
            let partials: Vec<std::sync::Mutex<Option<UsagePartial>>> =
                (0..threads).map(|_| std::sync::Mutex::new(None)).collect();
            let next_chunk = AtomicUsize::new(0);
            let cold_ref = &u.cold_func;
            let funcs_ref = &funcs;
            forge_ir::threads::run(threads, || {
                loop {
                    let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if cid >= threads {
                        break;
                    }
                    let start = (cid * chunk).min(nf);
                    let end = (start + chunk).min(nf);
                    let mut referenced = Vec::new();
                    let mut calls = Vec::new();
                    let mut warm = Vec::new();
                    let mut calls_self = Vec::new();
                    let mut tail_targets = Vec::new();
                    for &(id, f) in &funcs_ref[start..end] {
                        let cold_caller = cold_ref[id.index()];
                        for &b in &f.layout {
                            let insts = f.block_insts(b);
                            if let [.., call, ret] = insts
                                && let InstData::Call { callee, .. } = *f.inst(*call)
                                && let InstData::Return { args } = *f.inst(*ret)
                                && (f.list(args).is_empty() || f.inst_results(*call).eq(f.list(args).iter().copied()))
                                && callee.index() < n
                            {
                                tail_targets.push(callee.index());
                            }
                            let warm_block = !cold_caller && !f.blocks[b.index()].cold;
                            for &i in insts {
                                let t = match *f.inst(i) {
                                    InstData::SymbolAddr { sym: Symbol::Func(t), .. } => {
                                        referenced.push(t.index());
                                        t
                                    }
                                    InstData::Call { callee, .. } => {
                                        calls.push(callee.index());
                                        if callee == id {
                                            calls_self.push(id.index());
                                        }
                                        callee
                                    }
                                    _ => continue,
                                };
                                if warm_block && !cold_ref[t.index()] {
                                    warm.push(t.index());
                                }
                            }
                        }
                    }
                    *partials[cid].lock().unwrap() = Some((referenced, calls, warm, calls_self, tail_targets));
                }
            });
            for p in partials {
                if let Some((referenced, calls, warm, calls_self, tail_targets)) = p.into_inner().unwrap() {
                    for x in referenced { u.referenced.insert(x); }
                    for x in calls { u.sites[x] += 1; }
                    for x in warm { u.warm[x] += 1; }
                    for x in calls_self { u.calls_self.insert(x); }
                    for x in tail_targets { u.tail_targets.insert(x); }
                }
            }
        }
        u
    }

    /// Live instructions saved by sharing one body of `size` between
    /// `group`, which passes `extra` operands: each direct call sets them
    /// up, and each member whose address escapes keeps a thunk.
    fn savings(&self, group: &[FuncId], size: usize, extra: usize) -> isize {
        let calls: isize = group.iter().map(|id| self.sites[id.index()] as isize).sum();
        let thunks = group.iter().filter(|id| self.referenced.contains(id.index())).count() as isize;
        let extra = extra as isize;
        (group.len() as isize - 1) * size as isize - (calls - 1) * extra - thunks * (extra + 2)
    }
}

/// Monomorphizations that differ only in a few integer constants or symbol
/// addresses (`Debug` impls naming different types and fields, trait
/// methods of generic wrappers, error constructors) share one body that
/// takes those operands as extra trailing arguments.
///
/// Direct callers pass the operands themselves; a member whose address
/// escapes (a vtable entry) keeps its name as a thunk that adds them. Both
/// cost each call a few instructions, so outside size-opt builds (`-Os`/`-Oz`)
/// only non-PGO-hot functions that nothing warm calls or names take part;
/// small non-cold table entries (and small atomic-RMW table entries) stay
/// un-thunked, and small/medium table entries keep mul/div/shift integer
/// constants inside warm loops fixed. Returns whether anything changed.
fn merge_parameterized_with_uses(m: &mut Module, allow_warm: bool) -> (bool, Uses) {
    let uses = Uses::new(m);
    let musttail = MustTail::new(&m.decls);
    let candidates: Vec<_> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let decl = m.decls.func(id);
            let warm_ok = (allow_warm && !f.opt_speed) || f.opt_size.level() >= 1;
            let hot_table = !warm_ok && !uses.cold_func[id.index()] && uses.in_data.contains(id.index());
            if decl.linkage != Linkage::Local
                || (decl.name.starts_with("__forge_") && !decl.name.starts_with("__forge_cold_"))
                || decl.name.starts_with("forge.")
                || crate::is_forge_cold_helper(&decl.name)
                || (!warm_ok && is_pgo_hot(f))
                || (!warm_ok && uses.warm[id.index()] != 0)
                || (hot_table
                    && (warm_live_insts(f) <= SMALL_TABLE_BODY
                        || (f.insts.len() <= MAX_HOT_PARAM_ATOMIC_INSTS && has_warm_atomic_rmw(f))))
                || uses.calls_self.contains(id.index())
                || Some(id) == m.decls.personality
                || decl.name == "rust_eh_personality"
                || f.insts.len() < MIN_PARAM_INSTS
                || decl.sig != f.sig
                || f.sig.variadic_from.is_some()
                || f.sig.call_conv != CallConv::default()
                || f.sig.params.len() >= MAX_REG_ARGS
                || f.entry_block().is_none()
                || keeps_identity(f, decl)
                // A member whose address escapes becomes a thunk.
                || musttail.in_body(f, decl)
            {
                return None;
            }
            let keep_loop_consts = hot_table && f.insts.len() <= MAX_HOT_PARAM_LOOP_INSTS;
            Some((id, f, decl, keep_loop_consts))
        })
        .collect();
    if candidates.len() < 2 {
        return (false, uses);
    }
    let decls = &m.decls;
    let multi = bucket_candidates(&candidates, |&(_, f, decl, keep_loop_consts), scratch| {
        Skeleton::fingerprint(f, decl, decls, BlankCalls::None, keep_loop_consts, SkelRequire::Consts, scratch)
    });
    if multi.is_empty() {
        return (false, uses);
    }
    let build = |&(id, f, _, keep_loop_consts): &(FuncId, &Function, &FuncDecl, bool), scratch: &mut SkelScratch| {
        (id, Skeleton::build(f, decls, BlankCalls::None, keep_loop_consts, scratch))
    };
    // Each planned merge: `(members, param_slots_by_const_idx)` where each
    // entry in `param_groups` is the list of const-slot indices that share one
    // extra parameter (identical constant tuple across all members of the group).
    type ParamPlan = (Vec<(FuncId, Skeleton)>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module, scratch: &mut SkelScratch| -> Vec<ParamPlan> {
        let skels: Vec<(FuncId, Skeleton)> = bucket.iter().map(|&ci| build(&candidates[ci], scratch)).collect();
        let mut raw = Vec::new();
        let mut done = vec![false; skels.len()];
        const MAX_MISSES: usize = 128;
        for (k, (rep, rep_sk)) in skels.iter().enumerate() {
            if done[k] {
                continue;
            }
            let rep = *rep;
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let mut size = None;
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![k];
            let mut group_ids = vec![rep];
            let mut const_varies = vec![false; nconsts];
            let mut best: (isize, usize, Vec<SmallVec<[usize; 2]>>) = (0, 0, Vec::new());
            let mut misses = 0usize;
            for j in k + 1..skels.len() {
                if done[j] {
                    continue;
                }
                let (cid, cand_sk) = (skels[j].0, &skels[j].1);
                let (g, d) = (m.body(cid).unwrap(), m.decls.func(cid));
                if (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.align) != (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.align)
                    || d.target_features != r.target_features
                    || !rep_sk.same_structure(cand_sk, f, g)
                {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                // Check which const slots differ across `group_si + [cand_si]`
                // and deduplicate identical value-tuples into shared parameters.
                let has_tail = uses.tail_targets.contains(cid.index())
                    || group_ids.iter().any(|x| uses.tail_targets.contains(x.index()));
                let max_params = if has_tail {
                    if f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal || p.ty.bits() > 64) { 0 } else { 4 }
                } else {
                    MAX_REG_ARGS
                };
                let mut param_tuples: Vec<SmallVec<[(InstData, Type); 8]>> = Vec::new();
                let mut param_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                let mut too_many = false;
                for ci in 0..nconsts {
                    let c0 = (rep_sk.consts[ci].2, rep_sk.consts[ci].3);
                    let differs = const_varies[ci] || (cand_sk.consts[ci].2, cand_sk.consts[ci].3) != c0;
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[(InstData, Type); 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        let cm = &skels[msi].1.consts[ci];
                        tup.push((cm.2, cm.3));
                    }
                    tup.push((cand_sk.consts[ci].2, cand_sk.consts[ci].3));
                    if let Some(pidx) = param_tuples.iter().position(|t| *t == tup) {
                        param_slots[pidx].push(ci);
                    } else {
                        if param_tuples.len() == MAX_EXTRA || f.sig.params.len() + param_tuples.len() + 1 > max_params {
                            too_many = true;
                            break;
                        }
                        param_tuples.push(tup);
                        param_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many {
                    misses += 1;
                    if misses >= MAX_MISSES {
                        break;
                    }
                    continue;
                }
                for slots in &param_slots {
                    for &ci in slots {
                        const_varies[ci] = true;
                    }
                }
                group_si.push(j);
                group_ids.push(cid);
                let saved = uses.savings(&group_ids, *size.get_or_insert_with(|| f.num_live_insts()), param_slots.len());
                if saved > best.0 {
                    best = (saved, group_si.len(), param_slots);
                }
            }
            let (saved, len, param_slots) = best;
            if saved < MIN_PARAM_SAVED || param_slots.is_empty() {
                continue;
            }
            group_si.truncate(len);
            for &si in &group_si[1..] {
                done[si] = true;
            }
            raw.push((group_si, param_slots));
        }
        if raw.is_empty() {
            return Vec::new();
        }
        let mut slots: Vec<(FuncId, Option<Skeleton>)> = skels.into_iter().map(|(id, sk)| (id, Some(sk))).collect();
        raw.into_iter()
            .map(|(group_si, param_slots)| {
                let members = group_si.into_iter().map(|si| (slots[si].0, slots[si].1.take().unwrap())).collect();
                (members, param_slots)
            })
            .collect()
    };
    let threads = forge_ir::threads::limit().min(multi.len()).max(1);
    let groups: Vec<ParamPlan> = if threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        let multi_ref = &multi;
        forge_ir::threads::run(threads, || {
            let mut scratch = SkelScratch::default();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(&multi_ref[index], module, &mut scratch));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        let mut scratch = SkelScratch::default();
        multi.iter().flat_map(|bucket| match_bucket(bucket, m, &mut scratch)).collect()
    };
    // A group that calls or passes the address of a claimed member waits for
    // the next round, so the planned rewrites remain independent.
    let mut claimed = BitSet::new(m.decls.funcs.len());
    for (id, _) in groups.iter().flat_map(|(g, _)| g) {
        claimed.insert(id.index());
    }
    let mut changed = false;
    let mut call_rewrites = FxHashMap::default();
    let mut deferred_thunks = Vec::new();
    for (members, param_slots) in groups {
        let group: Vec<FuncId> = members.iter().map(|(id, _)| *id).collect();
        let conflict = members.iter().any(|(a, sk)| {
            let f = m.body(*a).unwrap();
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if claimed.contains(callee.index())))
                || param_slots.iter().any(|slots| {
                    matches!(sk.consts[slots[0]].2, InstData::SymbolAddr { sym: Symbol::Func(t), .. } if claimed.contains(t.index()))
                })
        });
        if !conflict {
            prepare_parameterized(m, &group, &members, &param_slots, &uses.referenced, &mut call_rewrites, &mut deferred_thunks);
            changed = true;
        }
    }
    if !call_rewrites.is_empty() {
        for f in m.bodies.iter_mut().flatten() {
            for bi in 0..f.layout.len() {
                let b = f.layout[bi];
                if !f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if call_rewrites.contains_key(&callee))) {
                    continue;
                }
                let old = std::mem::take(&mut f.blocks[b.index()].insts);
                let mut new = Vec::with_capacity(old.len() + MAX_EXTRA);
                for i in old {
                    if let InstData::Call { callee, args: list } = *f.inst(i)
                        && let Some((helper, extra_args)) = call_rewrites.get(&callee)
                    {
                        let mut vals: SmallVec<[Value; 8]> = f.list(list).into();
                        for &(d, ty) in extra_args {
                            let ni = f.make_inst(d, &[ty]);
                            new.push(ni);
                            vals.push(f.first_result(ni));
                        }
                        let list = f.make_list(&vals);
                        *f.inst_mut(i) = InstData::Call { callee: *helper, args: list };
                    }
                    new.push(i);
                }
                f.blocks[b.index()].insts = new;
            }
        }
    }
    for (id, helper, extra_args, returns, fp16, opt_meta) in deferred_thunks {
        let d = m.decls.func(id);
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
        (thunk.opt_cap, thunk.opt_size, thunk.opt_speed) = opt_meta;
        let b = thunk.append_block();
        let mut vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
        for &(a, ty) in &extra_args {
            let i = thunk.make_inst(a, &[ty]);
            thunk.append_inst(b, i);
            vals.push(thunk.first_result(i));
        }
        let list = thunk.make_list(&vals);
        let call = thunk.make_inst(InstData::Call { callee: helper, args: list }, &returns);
        thunk.append_inst(b, call);
        let vals: Vec<_> = thunk.inst_results(call).collect();
        let list = thunk.make_list(&vals);
        let ret = thunk.make_inst(InstData::Return { args: list }, &[]);
        thunk.append_inst(b, ret);
        m.define_func(id, thunk);
    }
    (changed, uses)
}

/// A free name for a function made from the body of `rep`: `prefix` and a
/// hash of `rep`'s name. Not its ID: a function added or removed elsewhere
/// moves the IDs, and the name would then change, and with it every cached
/// result that covers the function.
fn merged_name(m: &Module, prefix: &str, rep: FuncId) -> String {
    // FNV-1a: the same on every host.
    let hash = m.decls.func(rep).name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    let mut name = format!("{prefix}{hash:016x}");
    while m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
        name.push('_');
    }
    name
}

type ParamArgs = SmallVec<[(InstData, Type); MAX_EXTRA]>;
type DeferredThunk = (FuncId, FuncId, ParamArgs, Vec<Type>, (Option<bool>, forge_ir::StackProtector), (u8, OptSize, bool));

fn prepare_parameterized(
    m: &mut Module,
    group: &[FuncId],
    members: &[(FuncId, Skeleton)],
    param_slots: &[SmallVec<[usize; 2]>],
    referenced: &BitSet,
    call_rewrites: &mut FxHashMap<FuncId, (FuncId, ParamArgs)>,
    deferred_thunks: &mut Vec<DeferredThunk>,
) {
    let rep = group[0];
    let rep_sk = &members[0].1;
    // What each member passes, in `param_slots` order.
    let args: Vec<SmallVec<[(InstData, Type); MAX_EXTRA]>> = members
        .iter()
        .map(|(_, sk)| param_slots.iter().map(|slots| (sk.consts[slots[0]].2, sk.consts[slots[0]].3)).collect())
        .collect();
    let mut body = m.body(rep).unwrap().clone();
    (body.opt_cap, body.opt_size, body.opt_speed) = crate::util::combine_opt_meta(group.iter().filter_map(|&id| m.body(id)));
    // Facts about one member's arguments need not hold for the others'.
    body.ro_args.clear();
    body.noalias_args.clear();
    body.deref_args.clear();
    body.ro_slices.clear();
    body.ro_slice_loads.clear();
    body.entry_deref_args.clear();
    body.entry_read_args.clear();
    body.name = merged_name(m, "forge.param.", rep);
    let entry = body.entry_block().unwrap();
    // Map `(inst, arg_idx_within_inst) -> new block param`.
    let mut rewrites: FxHashMap<(Inst, u32), Value> = FxHashMap::default();
    for slots in param_slots {
        let ty = rep_sk.consts[slots[0]].3;
        let p = body.append_block_param(entry, ty);
        body.sig.params.push(AbiParam::new(ty));
        for &ci in slots {
            let (skel_op_idx, arg_k, _, _) = rep_sk.consts[ci];
            let inst = rep_sk.insts[skel_op_idx as usize];
            rewrites.insert((inst, arg_k), p);
        }
    }
    for &inst in &rep_sk.insts {
        let mut arg_k = 0u32;
        body.map_args(inst, |v| {
            let k = arg_k;
            arg_k += 1;
            rewrites.get(&(inst, k)).copied().unwrap_or(v)
        });
    }
    crate::dce::dce(&mut body);
    crate::compact::compact(&mut body);
    let r = m.decls.func(rep).clone();
    let helper_name = body.name.clone();
    let helper = m.declare_func(&helper_name, body.sig.clone(), Linkage::Local);
    let d = &mut m.decls.funcs[helper.index()];
    (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.inline, d.align) = (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.inline, r.align);
    d.target_features = r.target_features;
    if let Some(dbg) = m.decls.debug.as_deref_mut()
        && let Some(rep_dbg) = dbg.funcs.iter().find(|d| d.func == rep).cloned()
    {
        dbg.funcs.push(forge_ir::DebugFunc { func: helper, linkage_name: helper_name, ..rep_dbg });
    }
    let returns: Vec<_> = body.sig.returns.iter().map(|p| p.ty).collect();
    let fp16 = (body.aarch64_fp16, body.stack_protector);
    m.define_func(helper, body);
    for (&id, extra_args) in group.iter().zip(args) {
        if referenced.contains(id.index()) {
            let opt_meta = m.body(id).map_or((0, OptSize::None, false), |old| (old.opt_cap, old.opt_size, old.opt_speed));
            deferred_thunks.push((id, helper, extra_args.clone(), returns.clone(), fp16, opt_meta));
        } else {
            m.bodies[id.index()] = None;
        }
        call_rewrites.insert(id, (helper, extra_args));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Trap, Val};

    #[test]
    fn commuted_integer_bodies_and_their_callers_share_one_entry() {
        let mut m = forge_ir::parse::parse_module(r#"
func @add_a(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = iadd x, y
  return z
}
func @add_b(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = iadd y, x
  return z
}
func @wrap_a(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = call @add_a(x, y)
  return z
}
func @wrap_b(i64, i64) -> i64 local {
block0(x: i64, y: i64):
  z = call @add_b(x, y)
  return z
}
func @caller(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  a = call @wrap_a(x, y)
  b = call @wrap_b(a, x)
  return b
}
"#).unwrap();
        let call = |m: &Module| Interpreter::new(m).call("caller", &[Val::i64(7), Val::i64(11)]).unwrap();
        let before = call(&m);
        merge_direct_duplicates(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        for name in ["add_b", "wrap_b"] {
            assert!(m.body(m.decls.func_by_name(name).unwrap()).is_none(), "{m}");
        }
        assert_eq!(m.defined_funcs().count(), 3);
        assert_eq!(call(&m), before);
    }

    #[test]
    fn unused_trailing_parameters_merge_without_dropping_argument_effects() {
        let mut m = forge_ir::parse::parse_module(r#"
decl @effect(i64) -> i64 import
func @short(i64) -> i64 local {
block0(x: i64):
  z = imul x, x
  return z
}
func @long(i64, i64) -> i64 local {
block0(x: i64, unused: i64):
  z = imul x, x
  return z
}
func @kept_abi(i64, i64 byref, i64) -> i64 local {
block0(x: i64, slot: i64, unused: i64):
  z = imul x, x
  return z
}
func @caller(i64) -> i64 export {
block0(x: i64):
  side = call @effect(x)
  a = call @long(x, side)
  b = call @short(a)
  return b
}
"#).unwrap();
        let call = |m: &Module| {
            let called = std::cell::Cell::new(false);
            let mut interp = Interpreter::new(m);
            interp.register_host("effect", |_, args| {
                called.set(true);
                Ok(vec![args[0]])
            });
            let result = interp.call("caller", &[Val::i64(7)]).unwrap();
            assert!(called.get());
            result
        };
        let before = call(&m);
        merge_direct_duplicates(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        let long = m.decls.func_by_name("long").unwrap();
        assert!(m.body(long).is_none(), "{m}");
        let kept = m.decls.func_by_name("kept_abi").unwrap();
        assert_eq!(m.decls.func(kept).sig.params.len(), 3);
        assert_eq!(call(&m), before);
    }

    #[test]
    fn returns_twice_bodies_never_share_an_entry() {
        let mut src = String::new();
        for name in ["plain", "other", "save", "resume"] {
            src += &format!("func @{name}(i64) -> i64 local {{\nblock0(x: i64):\n  return x\n}}\n");
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        for name in ["save", "resume"] {
            let id = m.decls.func_by_name(name).unwrap();
            m.bodies[id.index()].as_mut().unwrap().has_returns_twice = true;
        }
        merge_direct_duplicates(&mut m);
        assert_eq!(m.defined_funcs().count(), 3);
        for name in ["save", "resume"] {
            assert!(
                m.body(m.decls.func_by_name(name).unwrap())
                    .unwrap()
                    .has_returns_twice
            );
        }
    }

    #[test]
    fn observable_entries_and_distinct_target_features_keep_their_bodies() {
        let names = [
            ("direct", "local"),
            ("address", "local"),
            ("relocated", "local"),
            ("personality", "local"),
            ("public", "export"),
            ("hidden", "hidden"),
            ("weak", "weak"),
            ("nounwind", "local nounwind"),
            ("noinline", "local noinline"),
            ("feature", "local"),
        ];
        let mut src = String::new();
        for (name, linkage) in names {
            src += &format!("func @{name}(i64) -> i64 {linkage} {{\nblock0(x: i64):\n  return x\n}}\n");
        }
        src += "func @address_of() -> ptr export {\nblock0:\n  a = symbol_addr @address\n  return a\n}\n";
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let fid = |m: &Module, name| m.decls.func_by_name(name).unwrap();
        let cell = m.declare_data("cell", Linkage::Export, DataKind::ReadOnly);
        let target = Symbol::Func(fid(&m, "relocated"));
        m.decls.define_data(cell, 8, vec![0; 8], vec![DataReloc { offset: 0, target, addend: 0, rel32: false }]);
        m.decls.personality = Some(fid(&m, "personality"));
        let feature = fid(&m, "feature");
        m.bodies[feature.index()].as_mut().unwrap().aarch64_fp16 = Some(true);
        let n = m.defined_funcs().count();
        merge_direct_duplicates(&mut m);
        assert_eq!(m.defined_funcs().count(), n, "{m}");
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn distinct_decl_target_features_do_not_merge_and_shared_body_inherits_them() {
        let mut m = specialized_module();
        let a = m.decls.func_by_name("a").unwrap();
        let b = m.decls.func_by_name("b").unwrap();
        m.decls.funcs[a.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        let n = m.decls.funcs.len();
        run(&mut m);
        assert_eq!(m.decls.funcs.len(), n, "distinct target_features must not share a body");

        m.decls.funcs[b.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        run(&mut m);
        assert_eq!(m.decls.funcs.len(), n + 1, "matching target_features may share a body");
        assert_eq!(m.decls.funcs[n].target_features(), &["aes"]);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn equivalent_unwind_bodies_merge_without_losing_the_callers_catch() {
        let mut src = String::from("unwind\ndecl @raise(i64) import\n");
        for (name, edge) in [("a", "catch"), ("b", "catch"), ("c", "unwind")] {
            src += &format!(r#"
func @{name}(i64) -> i64 local {{
block0(x: i64):
  call @raise(x)
  invoke block1, {edge} block2
block1:
  return x
block2:
  exc = landingpad
  return exc
}}
"#);
        }
        src += r#"
func @caller(i64) -> i64 export {
block0(x: i64):
  y = call @b(x)
  invoke block1(y), catch block2
block1(y1: i64):
  return y1
block2:
  exc = landingpad
  return exc
}
"#;
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            interp.register_host("raise", |_, args| {
                if args[0].bits == 0 { Ok(vec![]) } else { Err(Trap::Unwind(42)) }
            });
            [0, 1].map(|x| interp.call("caller", &[Val::i64(x)]).unwrap())
        };
        let before = outcomes(&m);
        merge_direct_duplicates(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(m.body(m.decls.func_by_name("b").unwrap()).is_none(), "{m}");
        assert!(m.body(m.decls.func_by_name("c").unwrap()).is_some(), "{m}");
        assert_eq!(outcomes(&m), before);
    }

    fn specialized_module() -> Module {
        let mut src = String::new();
        for (name, constant) in [("one", 1), ("two", 2)] {
            src += &format!(
                "func @{name}(i64) -> i64 local {{\nblock0(v0: i64):\n  v1 = iconst.i64 {constant}\n  v2 = iadd v0, v1\n  return v2\n}}\n"
            );
        }
        for (name, callee) in [("a", "one"), ("b", "two")] {
            src += &format!("func @{name}(i64) -> i64 local cold {{\nblock0(v0: i64):\n");
            for k in 1..32 {
                src += &format!("  v{k} = iadd v{}, v0\n", k - 1);
            }
            src += &format!("  v32 = call @{callee}(v31)\n  return v32\n}}\n");
        }
        src += "func @caller(i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(v0: i64):\n  v1 = call @a(v0)\n  v2 = symbol_addr @b\n  v3 = call_indirect sig0, v2(v1)\n  return v3\n}\n";
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        m
    }

    #[test]
    fn specialized_entry_points_bind_the_original_callee() {
        let mut m = specialized_module();
        for name in ["a", "b"] {
            let id = m.decls.func_by_name(name).unwrap();
            m.bodies[id.index()].as_mut().unwrap().aarch64_fp16 = Some(false);
        }
        let call = |m: &Module| Interpreter::new(m).call("caller", &[Val::i64(3)]).unwrap();
        let size = |m: &Module| m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>();
        let before = call(&m);
        let old_size = size(&m);
        let n = m.decls.funcs.len();
        run(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.decls.funcs.len(), n + 1);
        for name in ["a", "b", &m.decls.funcs[n].name] {
            let id = m.decls.func_by_name(name).unwrap();
            assert_eq!(m.bodies[id.index()].as_ref().unwrap().aarch64_fp16, Some(false));
        }
        assert_eq!(call(&m), before);
        assert!(size(&m) < old_size);
    }

    #[test]
    fn a_shared_body_requires_the_same_target_features() {
        let mut m = specialized_module();
        for (name, enabled) in [("a", true), ("b", false)] {
            let id = m.decls.func_by_name(name).unwrap();
            m.bodies[id.index()].as_mut().unwrap().aarch64_fp16 = Some(enabled);
        }
        let n = m.decls.funcs.len();
        run(&mut m);
        assert_eq!(m.decls.funcs.len(), n);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    /// `fmt0..fmtN`: equal bodies but for a string and an integer constant.
    /// `driver` calls each with `x` (directly, or through a table of entry
    /// points), from a function that is `cold` or not, and sums the results.
    fn variant_source(n: usize, ty: &str, attrs: &str, driver: &str, through_table: bool) -> String {
        let mut src = String::from("decl @effect(i64) -> i64 import\n");
        for k in 0..n {
            let text = ["alpha", "bravo", "c", "delta", "echo"][k];
            src += &format!(r#"
data @s{k} local rodata align 1 = "{text}"
func @fmt{k}(i64) -> i64 local {attrs} {{
block0(x: i64):
  p = symbol_addr @s{k}
  c = load.i8 p
  w = uext.i64 c
  k = iconst.{ty} {imm}
  kk = {widen}
  a = iadd x, kk
  b = imul a, w
  d = bxor b, kk
  e = iadd d, x
  f = imul e, kk
  g = bxor f, w
  h = call @effect(g)
  i = iadd h, a
  return i
}}
"#, imm = 3 + 7 * k, widen = if ty == "i64" { "iadd k, k".to_string() } else { "trunc.i64 k".to_string() });
        }
        if through_table {
            src += &format!("data @table local rodata align 8 zero {}", 8 * n);
            for k in 0..n {
                src += &format!(" reloc {} @fmt{k}", 8 * k);
            }
            src += "\n";
        }
        let (driver, entry) = match driver {
            "coldblock" => ("", "  jump block1\nblock1: cold\n"),
            d => (d, ""),
        };
        src += &format!("func @driver(i64) -> i64 export {driver} {{\n  sig0 = (i64) -> i64\nblock0(x: i64):\n{entry}  t = symbol_addr @table\n  acc0 = iconst.i64 0\n");
        if !through_table {
            src = src.replace("  t = symbol_addr @table\n", "");
        }
        for k in 0..n {
            if through_table {
                src += &format!("  fp{k} = load.i64 t+{}\n  r{k} = call_indirect sig0, fp{k}(x)\n", 8 * k);
            } else {
                src += &format!("  r{k} = call @fmt{k}(x)\n");
            }
            src += &format!("  acc{} = iadd acc{k}, r{k}\n", k + 1);
        }
        src += &format!("  return acc{n}\n}}\n");
        src
    }

    fn variant_module(n: usize, ty: &str, attrs: &str, driver: &str, through_table: bool) -> Module {
        let src = variant_source(n, ty, attrs, driver, through_table);
        let mut m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        m.decls.whole_program = true;
        m
    }

    fn effect_trace(m: &Module, x: i64) -> (Vec<Val>, Vec<u64>) {
        let seen = std::cell::RefCell::new(Vec::new());
        let mut interp = Interpreter::new(m);
        interp.register_host("effect", |_, args| {
            seen.borrow_mut().push(args[0].bits as u64);
            Ok(vec![Val::i64(args[0].bits as i64 ^ 5)])
        });
        let r = interp.call("driver", &[Val::i64(x)]).unwrap();
        (r, seen.take())
    }

    fn shared_bodies(m: &Module) -> Vec<&Function> {
        m.defined_funcs().filter(|(id, _)| m.decls.func(*id).name.starts_with("forge.param.")).map(|(_, f)| f).collect()
    }

    fn live_size(m: &Module) -> usize {
        m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum()
    }

    #[test]
    fn bodies_differing_in_constants_share_one_body_called_with_them() {
        let mut m = variant_module(4, "i64", "", "cold", false);
        let before: Vec<_> = [0, 9, -4].map(|x| effect_trace(&m, x)).into();
        let old = live_size(&m);
        assert!(merge_parameterized(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        let shared = shared_bodies(&m);
        assert_eq!(shared.len(), 1, "{m}");
        // One argument for the string, one for the constant.
        assert_eq!(shared[0].sig.params.len(), 3);
        for k in 0..4 {
            assert!(m.body(m.decls.func_by_name(&format!("fmt{k}")).unwrap()).is_none(), "{m}");
        }
        assert_eq!([0, 9, -4].map(|x| effect_trace(&m, x)).to_vec(), before);
        assert!(live_size(&m) < old, "{} -> {}", old, live_size(&m));
        assert!(!merge_parameterized(&mut m));
    }

    #[test]
    fn small_table_entries_avoid_thunks_unless_optimizing_for_size() {
        let mut m = variant_module(5, "i64", "", "", true);
        let before = effect_trace(&m, 17);
        assert!(!merge_parameterized(&mut m));
        assert!(merge_parameterized_with_uses(&mut m, true).0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(effect_trace(&m, 17), before);
    }

    #[test]
    fn small_identical_table_entries_still_deduplicate() {
        let src = variant_source(2, "i64", "", "", true)
            .replace("symbol_addr @s1", "symbol_addr @s0")
            .replace("iconst.i64 10", "iconst.i64 3");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        let old = live_size(&m);
        let before = effect_trace(&m, 17);
        run(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(live_size(&m) < old && shared_bodies(&m).is_empty(), "{m}");
        assert_eq!(effect_trace(&m, 17), before);
    }

    /// Merging keeps one entry point per address-significant function whose
    /// address is taken, with the flag the object writer needs to keep them
    /// apart; one that is only called is deleted like any other duplicate.
    #[test]
    fn address_significant_duplicates_keep_distinct_entries() {
        let twin = |name: &str, ops: usize| {
            let mut s = format!("func @{name}(i64) -> i64 local addr_significant {{\nblock0(x: i64):\n  v0 = iadd x, x\n");
            for k in 0..ops {
                s += &format!("  v{} = imul v{k}, x\n", k + 1);
            }
            s + &format!("  return v{ops}\n}}\n")
        };
        let mut src: String = [("big_a", 14), ("big_b", 14), ("big_c", 14), ("called", 14), ("small_a", 2), ("small_b", 2)]
            .iter()
            .map(|&(n, ops)| twin(n, ops))
            .collect();
        src += "data @table export rodata align 8 zero 16 reloc 0 @big_c reloc 8 @small_b\n";
        src += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = symbol_addr @big_a\n  b = symbol_addr @big_b\n  s = symbol_addr @small_a\n  \
                ab = icmp eq a, b\n  sa = icmp eq a, s\n  t = symbol_addr @table\n  c = load.i64 t\n  bc = icmp eq b, c\n  \
                o = bor ab, sa\n  p = bor o, bc\n  w = uext.i64 p\n  r = call @called(x)\n  q = iadd r, w\n  return q\n}\n";
        for pre_late in [false, true] {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            let before = Interpreter::new(&m).call("driver", &[Val::i64(3)]).unwrap();
            if pre_late {
                merge_direct_duplicates_pre_late(&mut m);
            } else {
                run(&mut m);
            }
            forge_ir::verify::verify_module(&m).unwrap();
            let body = |n: &str| m.body(m.decls.func_by_name(n).unwrap());
            for n in ["big_a", "big_b", "big_c", "small_a", "small_b"] {
                assert!(body(n).is_some(), "@{n} lost its entry\n{m}");
                assert!(m.decls.func(m.decls.func_by_name(n).unwrap()).addr_significant);
            }
            assert!(body("called").is_none(), "{m}");
            let thunks = ["big_a", "big_b", "big_c"].iter().filter(|n| body(n).unwrap().num_live_insts() <= 2).count();
            assert_eq!(thunks, 2, "{m}");
            assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(3)]).unwrap(), before);
        }
    }

    #[test]
    fn large_table_entries_can_still_share_a_body() {
        let src = variant_source(5, "i64", "", "", true).replace(
            "  return i",
            "  j = imul i, x\n  l = bxor j, x\n  r = imul l, i\n  return r",
        );
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let before = effect_trace(&m, 17);
        assert!(merge_parameterized(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(effect_trace(&m, 17), before);
    }

    #[test]
    fn cold_escaping_entry_points_stay_behind_thunks() {
        let mut m = variant_module(5, "i64", "cold", "", true);
        let before = effect_trace(&m, 17);
        assert!(merge_parameterized(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_bodies(&m).len(), 1, "{m}");
        for k in 0..5 {
            let thunk = m.body(m.decls.func_by_name(&format!("fmt{k}")).unwrap()).unwrap();
            assert!(thunk.num_live_insts() <= 5, "{thunk}");
        }
        assert_eq!(effect_trace(&m, 17), before);
    }

    #[test]
    fn warm_direct_callers_keep_their_constants_inline() {
        let mut m = variant_module(4, "i64", "", "", false);
        assert!(!merge_parameterized(&mut m));
        // The same calls from a cold block are fair game.
        let mut m = variant_module(4, "i64", "", "coldblock", false);
        let before = effect_trace(&m, 2);
        assert!(merge_parameterized(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(effect_trace(&m, 2), before);
    }

    #[test]
    fn memory_operation_lengths_stay_constant() {
        let src = variant_source(2, "i64", "", "cold", false);
        for op in ["memcpy x, p, k", "memmove x, p, k", "memset x, c, k"] {
            let src = src.replace("  kk = ", &format!("  {op}\n  kk = "));
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            assert!(!merge_parameterized(&mut m), "{op}: {m}");
        }
    }

    #[test]
    fn fallback_personality_keeps_its_body() {
        let src = variant_source(2, "i64", "", "cold", false)
            .replace("@fmt1", "@rust_eh_personality");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.func_by_name("rust_eh_personality").unwrap();
        assert!(m.decls.personality.is_none());
        let before = m.body(id).unwrap().to_string();
        assert!(!merge_parameterized(&mut m));
        assert_eq!(m.body(id).unwrap().to_string(), before);

        let mut m = forge_ir::parse::parse_module(r#"
func @other() local {
block0:
  return
}
func @rust_eh_personality() local {
block0:
  return
}
"#).unwrap();
        let id = m.decls.func_by_name("rust_eh_personality").unwrap();
        merge_direct_duplicates(&mut m);
        assert!(m.body(id).is_some());
        crate::inline::remove_dead_functions(&mut m);
        assert!(m.body(id).is_some());
    }

    #[test]
    fn tail_call_target_keeps_its_register_arguments() {
        let mut src = variant_source(2, "i64", "", "cold", false);
        for name in ["fmt0", "fmt1"] {
            src = src.replace(&format!("func @{name}(i64)"), &format!("func @{name}(i64, i64, i64, i64, i64)"))
                .replace(&format!("call @{name}(x)"), &format!("call @{name}(x, x, x, x, x)"));
        }
        src = src.replacen("block0(x: i64):", "block0(x: i64, a0: i64, a1: i64, a2: i64, a3: i64):", 2);
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(merge_parameterized(&mut m));
        assert_eq!(shared_bodies(&m)[0].sig.params.len(), 7);

        src += r#"
func @tail(i64) -> i64 export cold {
block0(x: i64):
  r = call @fmt1(x, x, x, x, x)
  return r
}
"#;
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        assert!(!merge_parameterized(&mut m), "{m}");
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn wide_constants_are_not_parameters() {
        let mut m = variant_module(3, "i128", "", "cold", false);
        assert!(!merge_parameterized(&mut m), "{m}");
    }

    /// `w0..w2` differ in which `fmt` they call, so they cannot share a body
    /// at first; the `fmt` group merges, which turns those calls into calls
    /// of one body with different constants, and they merge next.
    #[test]
    fn callers_of_a_group_merge_in_a_later_round() {
        let mut m = variant_module(3, "i64", "cold", "cold", false);
        let mut src = m.to_string();
        for k in 0..3 {
            src += &format!("func @w{k}(i64) -> i64 local cold {{\nblock0(x: i64):\n");
            for j in 1..10 {
                src += &format!("  v{j} = imul x, x\n  x{j} = iadd v{j}, x\n");
            }
            src += &format!("  y = call @fmt{k}(x9)\n  z = iadd y, x1\n  return z\n}}\n");
        }
        for k in 0..3 {
            src = src.replace(&format!("r{k} = call @fmt{k}(x)"), &format!("r{k} = call @w{k}(x)"));
        }
        m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        m.decls.whole_program = true;
        let before = effect_trace(&m, 6);
        run(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_bodies(&m).len(), 2, "{m}");
        assert_eq!(effect_trace(&m, 6), before);
    }

    #[test]
    fn bodies_calling_different_functions_stay_apart() {
        let mut src = String::from("decl @effect(i64) -> i64 import\n");
        for k in 0..3 {
            src += &format!("func @leaf{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {k}\n  y = iadd x, c\n  z = call @effect(y)\n  return z\n}}\n");
        }
        for k in 0..3 {
            src += &format!("func @body{k}(i64) -> i64 local ATTR {{\nblock0(x: i64):\n");
            for j in 1..10 {
                src += &format!("  v{j} = imul x, x\n  x{j} = iadd v{j}, x\n");
            }
            src += &format!("  y = call @leaf{k}(x9)\n  z = call @effect(y)\n  return z\n}}\n");
        }
        src += "func @driver(i64) -> i64 export cold {\nblock0(x: i64):\n  a = call @body0(x)\n  b = call @body1(a)\n  c = call @body2(b)\n  return c\n}\n";
        let parse = |attr: &str| {
            let mut m = forge_ir::parse::parse_module(&src.replace("ATTR", attr)).unwrap();
            m.decls.whole_program = true;
            m
        };
        // Not even in cold functions: the shared body would call indirectly.
        for attr in ["", "cold", "dropglue"] {
            assert!(!merge_parameterized(&mut parse(attr)), "{attr}");
        }
    }

    #[test]
    fn a_recursive_body_keeps_its_own_entry() {
        let text = variant_module(3, "i64", "", "cold", false).to_string();
        let start = text.find("func @fmt0").unwrap();
        let end = start + text[start..].find("\n}\n").unwrap();
        let src = format!("{}{}{}", &text[..start], text[start..end].replace("call @effect", "call @fmt0"), &text[end..]);
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        assert!(merge_parameterized(&mut m), "{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        // fmt1 and fmt2 share a body; fmt0, which calls itself, keeps its own.
        assert!(m.body(m.decls.func_by_name("fmt0").unwrap()).is_some());
        assert_eq!(shared_bodies(&m).len(), 1);
        assert_eq!(shared_bodies(&m)[0].sig.params.len(), 3);
    }

    #[test]
    fn dedup_anon_data_and_cse_folded_constants_merge_together() {
        let mut m = forge_ir::parse::parse_module(
            r#"
data @__forge_alloc.1 local rodata align 4 = "abcd"
data @__forge_alloc.2 local rodata align 4 = "abcd"
decl @sink(ptr, i64, i64) -> i64 import nounwind
func @a(i64) -> i64 local cold {
block0(x: i64):
  p = symbol_addr @__forge_alloc.1
  c = iconst.i64 8
  y = iadd x, c
  z = imul y, c
  w = iadd z, c
  u = imul w, c
  v = iadd u, c
  t = imul v, c
  q = iadd t, c
  r = call @sink(p, q, c)
  return r
}
func @b(i64) -> i64 local cold {
block0(x: i64):
  p = symbol_addr @__forge_alloc.2
  c1 = iconst.i64 16
  c2 = iconst.i64 8
  y = iadd x, c1
  z = imul y, c2
  w = iadd z, c1
  u = imul w, c2
  v = iadd u, c1
  t = imul v, c2
  q = iadd t, c1
  r = call @sink(p, q, c2)
  return r
}
func @driver(i64) -> i64 export cold {
block0(x: i64):
  r1 = call @a(x)
  r2 = call @b(r1)
  return r2
}
"#,
        )
        .unwrap();
        m.decls.whole_program = true;
        dedup_anon_data(&mut m);
        assert!(merge_parameterized(&mut m), "{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        // Identical `__forge_alloc.*` data unified, and `@a` (1 CSE'd `iconst 8`)
        // merged with `@b` (2 distinct `iconst`s `16` and `8`) via 1 extra param.
        assert_eq!(shared_bodies(&m).len(), 1, "{m}");
        assert_eq!(shared_bodies(&m)[0].sig.params.len(), 2, "{m}");
    }

    #[test]
    fn whole_program_constant_merge_honors_the_environment() {
        const EXPECT: &str = "FORGE_CONST_MERGE_EXPECT";
        if std::env::var_os(EXPECT).is_none() {
            for (flag, expected) in [("1", "2"), ("0", "1"), ("", "1")] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "merge_funcs::tests::whole_program_constant_merge_honors_the_environment"])
                    .env("FORGE_NO_CONST_MERGE", flag)
                    .env(EXPECT, expected)
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{flag:?}: {out:?}");
            }
            return;
        }
        let mut m = forge_ir::parse::parse_module(r#"
data @__forge_alloc.1 local rodata align 4 = "abcd"
data @__forge_alloc.2 local rodata align 4 = "abcd"
decl @observe(ptr, ptr) import nounwind
func @driver() export {
block0:
  a = symbol_addr @__forge_alloc.1
  b = symbol_addr @__forge_alloc.2
  call @observe(a, b)
  return
}
"#).unwrap();
        m.decls.whole_program = true;
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        let f = m.body(m.decls.func_by_name("driver").unwrap()).unwrap();
        let distinct: rustc_hash::FxHashSet<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::SymbolAddr { sym: Symbol::Data(id), .. } => Some(id),
            _ => None,
        }).collect();
        assert_eq!(distinct.len().to_string(), std::env::var(EXPECT).unwrap(), "{m}");
    }

    #[test]
    fn shared_callees_merge_with_combined_callee_and_constant_differences() {
        let mut src = String::from("decl @effect(i64) -> i64 import nounwind\n");
        for k in 0..3 {
            src += &format!(
                "func @leaf{k}(i64, i64) -> i64 local noinline {{\nblock0(x: i64, y: i64):\n  c = iconst.i64 {}\n  scaled = imul x, c\n  diff = isub scaled, y\n  z = call @effect(diff)\n  return z\n}}\n",
                k + 1
            );
        }
        for k in 0..3 {
            src += &format!("func @drop{k}(i64) -> i64 local dropglue {{\nblock0(x: i64):\n  k = iconst.i64 {}\n", (k + 1) * 11);
            src += "  v0 = iadd x, k\n";
            for j in 1..10 {
                src += &format!("  t{j} = imul v{}, v{}\n  v{j} = iadd t{j}, k\n", j - 1, j - 1);
            }
            src += &format!("  a = call @leaf{k}(k, v9)\n  r = call @leaf{k}(a, k)\n  return r\n}}\n");
        }
        src += "func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @drop0(x)\n  b = call @drop1(a)\n  c = call @drop2(b)\n  return c\n}\n";
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        let orig = m.clone();
        merge_shared_callees(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        let helpers: Vec<_> = m
            .defined_funcs()
            .filter(|(id, _)| m.decls.func(*id).name.starts_with("forge.shared."))
            .collect();
        assert_eq!(helpers.len(), 1, "{m}");
        let helper = helpers[0].1;
        assert_eq!(helper.sig.params.len(), 3, "{m}");
        let entry = helper.entry_block().unwrap();
        let params = helper.block_params(entry);
        let calls: Vec<_> = helper.layout_insts().filter_map(|(_, i)| match *helper.inst(i) {
            InstData::CallIndirect { callee, args, .. } => Some((callee, helper.list(args))),
            _ => None,
        }).collect();
        assert_eq!(calls.len(), 2, "{m}");
        assert_eq!([calls[0].0, calls[1].0], [params[1]; 2], "{m}");
        assert_eq!(calls[0].1[0], params[2], "{m}");
        assert_eq!(calls[1].1[1], params[2], "{m}");
        let run = |m: &Module, x| {
            let mut interp = forge_interp::Interpreter::new(m);
            interp.register_host("effect", |_, args| Ok(args.to_vec()));
            interp.call("driver", &[forge_interp::Val::i64(x)]).unwrap()
        };
        for x in [0, 1, 5] {
            assert_eq!(run(&m, x), run(&orig, x));
        }
    }

    /// `clear0` and `clear1` as wasm-bindgen imports them (`#[wasm_bindgen]
    /// extern "C"` items such as `js_sys::Map::clear`).
    const BINDGEN_CLEARS: &str = "decl @clear{k}(i32) import nounwind wasmimport \"__wbindgen_placeholder__\" \"__wbg_clear_{k}\"\n";
    /// `clear0` and `clear1` as plain `extern "C"` functions.
    const IMPORTED_CLEARS: &str = "decl @clear{k}(i32) import nounwind\n";
    /// `clear0` and `clear1` defined by the module.
    const LOCAL_CLEARS: &str = "func @clear{k}(i32) local noinline {\nblock0(h: i32):\n  c = iconst.i32 {k}\n  x = iadd h, c\n  call @release(x)\n  return\n}\n";

    /// Two drop glues alike but for the function they hand a handle to:
    /// `drop0` calls `clear0`, `drop1` calls `clear1`, which `clears`
    /// declares (`{k}` stands for the index).
    fn drop_glue_source(ptr32: bool, clears: &str) -> String {
        let (mut src, ptr) = if ptr32 { (String::from("ptr32\n"), "i32") } else { (String::new(), "i64") };
        src += "decl @release(i32) import nounwind\n";
        for k in 0..2 {
            src += &clears.replace("{k}", &k.to_string());
        }
        for k in 0..2 {
            src += &format!("func @drop{k}({ptr}) local dropglue noinline {{\nblock0(p: {ptr}):\n  v0 = load.i32 p\n");
            for j in 1..10 {
                src += &format!("  t{j} = imul v{}, v{}\n  v{j} = iadd t{j}, v0\n", j - 1, j - 1);
            }
            src += &format!("  call @clear{k}(v9)\n  return\n}}\n");
        }
        src += &format!("func @driver({ptr}) export {{\nblock0(p: {ptr}):\n  call @drop0(p)\n  call @drop1(p)\n  return\n}}\n");
        src
    }

    fn shared_callee_helpers(m: &Module) -> usize {
        m.defined_funcs().filter(|(id, _)| m.decls.func(*id).name.starts_with("forge.shared.")).count()
    }

    #[test]
    fn wasm_shared_bodies_never_bind_an_imported_callee() {
        // Bound, `clear0` and `clear1` would be called through the function
        // table, which would then hold both imports. wasm-bindgen gives an
        // import that takes a `JsValue` an `externref` parameter after the
        // link and moves only the direct calls to a shim: the table entry
        // keeps the import, and the `call_indirect` that still passes an
        // `i32` traps (`function signature mismatch`, #1183).
        for clears in [BINDGEN_CLEARS, IMPORTED_CLEARS] {
            for size_level in 0..=2 {
                let mut m = forge_ir::parse::parse_module(&drop_glue_source(true, clears)).unwrap();
                let before = m.to_string();
                run_sized(&mut m, size_level);
                forge_ir::verify::verify_module(&m).unwrap();
                assert_eq!(m.to_string(), before, "size_level={size_level}");
            }
        }
        // A callee the module defines can still be bound: its table entry
        // is a function of this module, with the type it was compiled with.
        let mut m = forge_ir::parse::parse_module(&drop_glue_source(true, LOCAL_CLEARS)).unwrap();
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 1, "{m}");
        for k in 0..2 {
            let thunk = m.body(m.decls.func_by_name(&format!("drop{k}")).unwrap()).unwrap();
            let bound = m.decls.func_by_name(&format!("clear{k}")).unwrap();
            assert!(
                thunk.layout_insts().any(|(_, i)| matches!(*thunk.inst(i), InstData::SymbolAddr { sym: Symbol::Func(f), .. } if f == bound)),
                "{m}"
            );
        }
        // On other targets an imported function's address is an ordinary
        // one, and the same drop glues share a body.
        let mut m = forge_ir::parse::parse_module(&drop_glue_source(false, IMPORTED_CLEARS)).unwrap();
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 1, "{m}");
    }

    #[test]
    fn shared_callee_merge_honors_no_param_merge() {
        const CHILD: &str = "FORGE_TEST_NO_PARAM_MERGE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            for (flag, expected) in [(Some("1"), "0"), (None, "1")] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child.args(["--exact", "merge_funcs::tests::shared_callee_merge_honors_no_param_merge"]).env(CHILD, expected);
                match flag {
                    Some(flag) => child.env("FORGE_NO_PARAM_MERGE", flag),
                    None => child.env_remove("FORGE_NO_PARAM_MERGE"),
                };
                let out = child.output().unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{flag:?}: {out:?}");
            }
            return;
        }
        let mut m = forge_ir::parse::parse_module(&drop_glue_source(false, IMPORTED_CLEARS)).unwrap();
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m).to_string(), std::env::var(CHILD).unwrap(), "{m}");
    }

    #[test]
    fn inline_asm_symbol_operands_are_never_parameterized() {
        let mut src = String::from(
            "decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind\n",
        );
        for k in 0..3 {
            src += &format!("data @sym{k} local rodata align 8 = \"\\0{k}\\00\\00\\00\\00\\00\\00\\00\"\n");
            src += &format!("func @f{k}(i64) -> i64 local cold {{\nblock0(x: i64):\n");
            src += "  v0 = iadd x, x\n";
            for j in 1..10 {
                src += &format!("  v{j} = iadd v{}, x\n", j - 1);
            }
            src += &format!(
                "  s = symbol_addr @sym{k}\n  r = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(s)\n  out = iadd v9, r\n  return out\n}}\n"
            );
        }
        src += "func @caller(i64) -> i64 export {\nblock0(x: i64):\n  a = call @f0(x)\n  b = call @f1(a)\n  c = call @f2(b)\n  return c\n}\n";
        for (whole, size_level) in [(true, 0), (false, 1), (true, 2)] {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = whole;
            run_sized(&mut m, size_level);
            forge_ir::verify::verify_module(&m).unwrap();
            assert!(
                !m.defined_funcs().any(|(id, _)| {
                    let name = &m.decls.func(id).name;
                    name.starts_with("forge.param.") || name.starts_with("forge.shared.")
                }),
                "size_level={size_level} whole={whole}\n{m}"
            );
            for (_, f) in m.defined_funcs() {
                for (_, i) in f.layout_insts() {
                    if let InstData::Call { callee, args } = *f.inst(i)
                        && crate::util::is_inline_asm_call(&m.decls, callee)
                    {
                        let arg = f.resolve(f.list(args)[0]);
                        assert!(
                            matches!(f.value_inst_data(arg), Some(InstData::SymbolAddr { .. })),
                            "inline asm sym arg became non-SymbolAddr: {m}"
                        );
                    }
                }
            }
        }
    }

    /// `f0..f2`, alike but for `differ` (the function they `become`, an
    /// integer constant, or a function they call) and each leaving with a
    /// guaranteed tail call when `marker` is the marker's name; `escaping`
    /// puts their addresses in a table.
    fn become_source(marker: &str, differ: &str, escaping: bool) -> String {
        let mut src = format!("ptr32\ndecl @{marker}(i32) -> i32 import nounwind\ndecl @effect(i32) -> i32 import\n");
        let pick = |what: &str, k: usize| if differ == what { k } else { 0 };
        for k in 0..3 {
            src += &format!("decl @g{k}(i32) -> i32, i32 import\n");
            src += &format!("func @leaf{k}(i32) -> i32 local noinline {{\nblock0(x: i32):\n  c = iconst.i32 {}\n  y = imul x, c\n  z = call @effect(y)\n  return z\n}}\n", k + 2);
        }
        for k in 0..3 {
            src += &format!("func @f{k}(i32) -> i32, i32 local cold {{\n  sig0 = (i32) -> i32, i32\nblock0(x: i32):\n");
            src += &format!("  c = iconst.i32 {}\n  v0 = iadd x, c\n", 3 + 7 * pick("constant", k));
            for j in 1..10 {
                src += &format!("  v{j} = imul v{}, x\n", j - 1);
            }
            src += &format!("  w = call @leaf{}(v9)\n  a = symbol_addr @g{}\n  p = call @{marker}(a)\n", pick("call", k), pick("callee", k));
            src += "  u, v = call_indirect sig0, p(w)\n  return u, v\n}\n";
        }
        if escaping {
            src += "data @table local rodata align 4 zero 12 reloc 0 @f0 reloc 4 @f1 reloc 8 @f2\n";
        }
        src += "func @caller(i32) -> i32 export {\nblock0(x: i32):\n  a, a2 = call @f0(x)\n  b, b2 = call @f1(a)\n  c, c2 = call @f2(b)\n  return c\n}\n";
        src
    }

    fn holds_guaranteed_tail_call(m: &Module, name: &str) -> bool {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { .. }) && crate::util::is_musttail_call(f, &m.decls, i))
    }

    #[test]
    fn functions_with_a_guaranteed_tail_call_keep_their_bodies() {
        // Merged, the function a `become` names would be a parameter of the
        // shared body (a `return_call_indirect`), and an entry point whose
        // address is taken a plain call of that body: a frame the `become`
        // was to free, in every function that enables `tail-call` for
        // itself in a module without it.
        let shared = |m: &Module| {
            m.defined_funcs().any(|(id, _)| {
                let name = &m.decls.func(id).name;
                name.starts_with("forge.param.") || name.starts_with("forge.shared.")
            })
        };
        for differ in ["callee", "constant", "call"] {
            for escaping in [false, true] {
                for (whole, size_level) in [(true, 0), (false, 1), (true, 2)] {
                    let mut m = forge_ir::parse::parse_module(&become_source(forge_ir::wasm_intrinsic::MUSTTAIL, differ, escaping)).unwrap();
                    m.decls.whole_program = whole;
                    forge_ir::verify::verify_module(&m).unwrap();
                    let before = m.to_string();
                    run_sized(&mut m, size_level);
                    forge_ir::verify::verify_module(&m).unwrap();
                    let at = format!("differ={differ} escaping={escaping} size_level={size_level} whole={whole}\n{m}");
                    assert!(!shared(&m), "{at}");
                    for k in 0..3 {
                        assert!(holds_guaranteed_tail_call(&m, &format!("f{k}")), "f{k} lost its tail call: {at}");
                    }
                    assert_eq!(m.to_string(), before, "{at}");
                }
                // It is the marker that keeps them apart: around any other
                // opaque call the same functions share one body, behind an
                // entry point each where their addresses are taken.
                let mut m = forge_ir::parse::parse_module(&become_source("opaque", differ, escaping)).unwrap();
                m.decls.whole_program = true;
                run_sized(&mut m, 2);
                forge_ir::verify::verify_module(&m).unwrap();
                assert!(shared(&m), "differ={differ} escaping={escaping}\n{m}");
                if escaping || differ == "call" {
                    for k in 0..3 {
                        let thunk = m.body(m.decls.func_by_name(&format!("f{k}")).unwrap()).unwrap();
                        assert!(thunk.num_live_insts() <= 4, "differ={differ} escaping={escaping}\n{m}");
                    }
                }
            }
        }
    }

    #[test]
    fn address_taken_duplicates_with_a_guaranteed_tail_call_keep_their_bodies() {
        // `v0` and `v1` are the same function twice, both in a table: `v1`
        // would shrink to a call of `v0` and a return.
        let module = |marker: &str| {
            let mut src = format!("ptr32\ndecl @{marker}(i32) -> i32 import nounwind\ndecl @g(i32) -> i32 import\n");
            for name in ["v0", "v1", "v2"] {
                src += &format!("func @{name}(i32) -> i32 local {{\n  sig0 = (i32) -> i32\nblock0(x: i32):\n  v0 = iadd x, x\n");
                for j in 1..12 {
                    src += &format!("  v{j} = imul v{}, x\n", j - 1);
                }
                src += &format!("  a = symbol_addr @g\n  p = call @{marker}(a)\n  r = call_indirect sig0, p(v11)\n  return r\n}}\n");
            }
            src += "data @vtable local rodata align 4 zero 8 reloc 0 @v0 reloc 4 @v1\n";
            src += "func @driver(i32) -> i32 export {\nblock0(x: i32):\n  a = call @v1(x)\n  b = call @v2(a)\n  return b\n}\n";
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            forge_ir::verify::verify_module(&m).unwrap();
            m
        };
        for pre_late in [true, false] {
            let merge = |m: &mut Module| if pre_late { merge_direct_duplicates_pre_late(m) } else { merge_direct_duplicates(m) };
            let mut m = module(forge_ir::wasm_intrinsic::MUSTTAIL);
            merge(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            let [v0, v1, v2] = ["v0", "v1", "v2"].map(|name| m.decls.func_by_name(name).unwrap());
            for name in ["v0", "v1"] {
                assert!(holds_guaranteed_tail_call(&m, name), "pre_late={pre_late}: {name} lost its tail call\n{m}");
            }
            // The duplicate nothing names by its address has no entry point to keep.
            assert!(m.body(v2).is_none(), "pre_late={pre_late}\n{m}");
            let driver = m.body(m.decls.func_by_name("driver").unwrap()).unwrap();
            let called: Vec<_> = driver.layout_insts().filter_map(|(_, i)| match *driver.inst(i) {
                InstData::Call { callee, .. } => Some(callee),
                _ => None,
            }).collect();
            assert_eq!(called, [v0, v0], "pre_late={pre_late}\n{m}");
            assert!(m.body(v1).is_some());

            // Without the marker `v1` is that call and return.
            let mut m = module("opaque");
            merge(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            let thunk = m.body(m.decls.func_by_name("v1").unwrap()).unwrap();
            assert_eq!(thunk.num_live_insts(), 2, "pre_late={pre_late}\n{m}");
        }
    }

    #[test]
    fn merges_shared_callees_without_whole_program_and_with_line_tables() {
        let mut m = specialized_module();
        m.decls.whole_program = false;
        let rep_id = m.decls.func_by_name("a").unwrap();
        m.decls.debug = Some(Box::new(DebugInfo {
            files: vec!["t.rs".into()],
            funcs: vec![forge_ir::DebugFunc {
                func: rep_id,
                name: "a".into(),
                linkage_name: "a".into(),
                file: 0,
                line: 10,
            }],
            ..DebugInfo::default()
        }));
        for f in m.bodies.iter_mut().flatten() {
            f.locs = vec![forge_ir::pack_loc(0, 10, 1); f.insts.len()];
        }
        let before = Interpreter::new(&m).call("caller", &[Val::i64(5)]).unwrap();
        let n = m.decls.funcs.len();
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.decls.funcs.len(), n + 1, "expected shared helper even when !whole_program + debug");
        let helper_id = FuncId::new(n);
        let helper = m.body(helper_id).unwrap();
        assert!(!helper.locs.is_empty(), "synthesized helper should keep representative line locs");
        assert!(
            m.decls.debug.as_deref().unwrap().funcs.iter().any(|d| d.func == helper_id),
            "synthesized helper should have a cloned DebugFunc entry"
        );
        assert_eq!(Interpreter::new(&m).call("caller", &[Val::i64(5)]).unwrap(), before);
    }

    /// Functions of an `opt-level=1` crate (`opt_cap 1`) keep their bodies
    /// in an LTO module optimized at O3, with each kind of merging. The same
    /// functions without the cap, or capped at O2, do merge.
    #[test]
    fn functions_capped_at_o1_are_not_merged() {
        // `twin_*` are identical, `param_*` differ in a constant, and
        // `callee_*` in the function they call.
        let src = |cap: &str| {
            let mut s = String::from("decl @ext_a(i64) -> i64 import\ndecl @ext_b(i64) -> i64 import\n");
            for (name, k, callee) in
                [("twin_a", 7, "ext_a"), ("twin_b", 7, "ext_a"), ("param_a", 1001, "ext_a"), ("param_b", 2002, "ext_a"), ("callee_a", 5, "ext_a"), ("callee_b", 5, "ext_b")]
            {
                s.push_str(&format!("func @{name}(i64) -> i64 local noinline cold {{\n{cap}block0(x: i64):\n  v0 = iadd x, x\n"));
                let family = name.len() as i64;
                for i in 0..24 {
                    s.push_str(&format!("  k{i} = iconst.i64 {}\n  t{i} = imul v{i}, k{i}\n  v{} = bxor t{i}, x\n", 1000 * family + 2 * i + 3, i + 1));
                }
                s.push_str(&format!("  c = iconst.i64 {k}\n  r = iadd v24, c\n  z = call @{callee}(r)\n  return z\n}}\n"));
            }
            s.push_str("func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @twin_a(x)\n  b = call @twin_b(a)\n  c = call @param_a(b)\n  d = call @param_b(c)\n  e = call @callee_a(d)\n  f = call @callee_b(e)\n  return f\n}\n");
            s
        };
        let names = ["twin_a", "twin_b", "param_a", "param_b", "callee_a", "callee_b"];
        // How many functions still have the body they started with.
        let kept = |cap: &str, pre_late: bool| {
            let mut m = forge_ir::parse::parse_module(&src(cap)).unwrap();
            m.decls.whole_program = true;
            let size = |m: &Module, name: &str| m.body(m.decls.func_by_name(name).unwrap()).map(|f| f.layout_insts().count());
            let before = names.map(|n| size(&m, n));
            if pre_late {
                merge_direct_duplicates_pre_late(&mut m);
            }
            run_sized(&mut m, 0);
            forge_ir::verify::verify_module(&m).unwrap();
            names.iter().zip(before).filter(|&(n, old)| size(&m, n) == old).count()
        };
        for pre_late in [false, true] {
            assert_eq!(kept("  opt_cap 1\n", pre_late), names.len(), "pre_late={pre_late}: an O1 function was merged");
            for cap in ["", "  opt_cap 2\n"] {
                assert!(kept(cap, pre_late) <= 1, "pre_late={pre_late} {cap:?}: {} bodies left", kept(cap, pre_late));
            }
        }
    }

    #[test]
    fn pre_late_merges_direct_duplicates_and_respects_opt_cap() {
        let src = r#"
func @f0(i64) -> i64 local {
  opt_cap 2
  noalias_args 0
block0(x: i64):
  c = iconst.i64 7
  y = iadd x, c
  return y
}
func @f1(i64) -> i64 local {
  opt_cap 2
  noalias_args 0
block0(x: i64):
  c = iconst.i64 7
  y = iadd x, c
  return y
}
func @f2(i64) -> i64 local {
  opt_cap 3
  noalias_args 0
block0(x: i64):
  c = iconst.i64 7
  y = iadd x, c
  return y
}
func @f3(i64) -> i64 local {
  opt_cap 2
block0(x: i64):
  c = iconst.i64 7
  y = iadd x, c
  return y
}
func @driver(i64) -> i64 export {
block0(x: i64):
  a = call @f0(x)
  b = call @f1(a)
  c = call @f2(b)
  d = call @f3(c)
  return d
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        m.decls.whole_program = true;
        let before = Interpreter::new(&m).call("driver", &[Val::i64(10)]).unwrap();

        merge_direct_duplicates_pre_late(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        let f0 = m.decls.func_by_name("f0").unwrap();
        let f1 = m.decls.func_by_name("f1").unwrap();
        let f2 = m.decls.func_by_name("f2").unwrap();
        let f3 = m.decls.func_by_name("f3").unwrap();
        assert!(m.body(f0).is_some(), "canonical f0 kept");
        assert!(m.body(f1).is_none(), "f1 with matching opt_cap/facts should merge pre-late");
        assert!(m.body(f2).is_some(), "f2 with different opt_cap must NOT merge pre-late");
        assert!(m.body(f3).is_some(), "f3 with different noalias_args must NOT merge pre-late");
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(10)]).unwrap(), before);

        // Post-late, `opt_cap` and pre-late arg facts no longer block merging
        // identical bodies (e.g. std O2 and user O3 monomorphizations).
        merge_direct_duplicates(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(m.body(f0).is_some());
        assert!(m.body(f2).is_none(), "post-late should merge identical bodies across opt_cap");
        assert!(m.body(f3).is_none(), "post-late should merge identical bodies across pre-late arg facts");
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(10)]).unwrap(), before);
    }

    /// Every pass and backend after the merge may rely on the facts of the
    /// body it keeps, so they must hold for the callers of each member,
    /// whichever one is kept.
    #[test]
    fn a_late_merge_keeps_only_the_argument_facts_all_members_share() {
        let body = |name: &str, facts: &str| format!(r#"
func @{name}(i64, i64, i64) -> i64 local {{
{facts}
block0(x: i64, y: i64, z: i64):
  a = imul x, y
  b = iadd a, z
  return b
}}
"#);
        let members = [
            "  ro_args 0 16 1 8\n  deref_args 0 16 1 8 2 0\n  noalias_args 0 1 2",
            "  ro_args 1 8 0 4\n  deref_args 2 24 1 8 0 4\n  noalias_args 2 0",
            "  ro_args 0 8\n  deref_args 0 8 2 8\n  noalias_args 1 2",
        ];
        let sorted = |v: &[(u32, u32)]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v
        };
        for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let mut src: String = order.iter().map(|&k| body(&format!("f{k}"), members[k])).collect();
            src.push_str("func @driver(i64) -> i64 export {\nblock0(x: i64):\n  a = call @f0(x, x, x)\n  b = call @f1(a, x, x)\n  c = call @f2(b, x, x)\n  return c\n}\n");
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            merge_direct_duplicates_pre_late(&mut m);
            assert_eq!(m.defined_funcs().count(), 4, "members with different facts merged before the late passes");
            merge_direct_duplicates(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            let kept: Vec<_> = m.defined_funcs().filter(|(_, f)| f.name != "driver").map(|(_, f)| f).collect();
            assert_eq!(kept.len(), 1, "{m}");
            assert_eq!(sorted(&kept[0].ro_args), [(0, 4)], "{order:?}\n{m}");
            // Zero bytes still says that the argument is never zero.
            assert_eq!(sorted(&kept[0].deref_args), [(0, 4), (2, 0)], "{order:?}\n{m}");
            assert_eq!(kept[0].noalias_args, [2], "{order:?}\n{m}");
        }
    }

    /// `x != null && x == p`, with a first store to the result between the
    /// two tests, for a `p` declared nonzero (`@by_ref`) and one that is not
    /// (`@by_ptr`). The final merge shares one body. On wasm32,
    /// `sret_promote` then removes the store and `cfg_simplify` runs again:
    /// it must not drop the zero test, which `@by_ptr(0, 0)` needs.
    #[test]
    fn a_merged_body_keeps_the_zero_test_that_one_member_needs() {
        let body = |name: &str, facts: &str| format!(r#"
func @{name}(i32 sret, i32, i32) local noinline {{
{facts}
block0(out: i32, x: i32, p: i32):
  brif x, block1, block2
block1:
  one = iconst.i32 1
  store notrap aligned one, out
  c = icmp eq x, p
  brif c, block3, block2
block2:
  two = iconst.i32 2
  store notrap aligned two, out
  three = iconst.i32 3
  store notrap aligned three, out+4
  five = iconst.i32 5
  store notrap aligned five, out+8
  return
block3:
  zero = iconst.i32 0
  store notrap aligned zero, out+4
  store notrap aligned zero, out+8
  return
}}
"#);
        let by_ref = body("by_ref", "  ro_args 2 4\n  deref_args 0 12 2 4\n  noalias_args 0 2");
        let by_ptr = body("by_ptr", "  deref_args 0 12\n  noalias_args 0");
        let entry = |name: &str| format!(r#"
func @call_{name}(i32, i32) -> i32 export {{
  ss0 = slot 12 align 4
block0(x: i32, p: i32):
  out = stack_addr ss0
  call @{name}(out, x, p)
  tag = load.i32 notrap stack out
  a = load.i32 notrap stack out+4
  b = load.i32 notrap stack out+8
  ten = iconst.i32 10
  t = imul tag, ten
  u = iadd t, a
  v = imul u, ten
  w = iadd v, b
  return w
}}
"#);
        for bodies in [[&by_ref, &by_ptr], [&by_ptr, &by_ref]] {
            let src = format!("ptr32\n{}{}{}{}", bodies[0], bodies[1], entry("by_ref"), entry("by_ptr"));
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = forge_ir::parse::parse_module(&src).unwrap();
                m.decls.whole_program = true;
                crate::optimize_module(&mut m, level);
                forge_ir::verify::verify_module(&m).unwrap();
                let kept: Vec<_> = m.defined_funcs().filter(|(_, f)| f.name.starts_with("by_")).map(|(_, f)| f).collect();
                assert_eq!(kept.len(), 1, "the two bodies no longer merge\n{m}");
                assert_eq!(kept[0].sig.returns.len(), 3, "the result is no longer promoted\n{m}");
                // (`@by_ref` is never called with a zero `p`.)
                for (name, x, p, want) in [
                    ("call_by_ptr", 0, 0, 235),
                    ("call_by_ptr", 0, 64, 235),
                    ("call_by_ptr", 64, 0, 235),
                    ("call_by_ptr", 64, 64, 100),
                    ("call_by_ref", 0, 64, 235),
                    ("call_by_ref", 64, 64, 100),
                ] {
                    let got = Interpreter::new(&m).call(name, &[Val::i32(x), Val::i32(p)]).unwrap();
                    assert_eq!(got, [Val::i32(want)], "{level:?}: {name}({x}, {p})\n{m}");
                }
            }
        }
    }

    #[test]
    fn pre_late_respects_opt_size_and_post_late_merges_warm_opt_size_functions() {
        let mut ops = String::new();
        for i in 0..20 {
            let _ = std::fmt::Write::write_fmt(&mut ops, format_args!("  v{} = iadd v{i}, c\n", i + 1));
        }
        let src = format!(
            r#"
func @same_o2(i64) -> i64 local {{
  opt_cap 2
block0(v0: i64):
  c = iconst.i64 5
{ops}  return v20
}}
func @same_os(i64) -> i64 local {{
  opt_cap 2
  opt_size s
block0(v0: i64):
  c = iconst.i64 5
{ops}  return v20
}}
func @warm_os_a(i64) -> i64 local {{
  opt_cap 2
  opt_size s
block0(v0: i64):
  c = iconst.i64 11
{ops}  return v20
}}
func @warm_os_b(i64) -> i64 local {{
  opt_cap 2
  opt_size s
block0(v0: i64):
  c = iconst.i64 13
{ops}  return v20
}}
func @warm_o3_a(i64) -> i64 local {{
block0(v0: i64):
  c = iconst.i64 17
{ops}  return v20
}}
func @warm_o3_b(i64) -> i64 local {{
block0(v0: i64):
  c = iconst.i64 19
{ops}  return v20
}}
func @driver(i64) -> i64 export {{
block0(x: i64):
  a = call @same_o2(x)
  b = call @same_os(a)
  c = call @warm_os_a(b)
  d = call @warm_os_b(c)
  e = call @warm_o3_a(d)
  f = call @warm_o3_b(e)
  return f
}}
"#
        );
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        let before = Interpreter::new(&m).call("driver", &[Val::i64(1)]).unwrap();

        merge_direct_duplicates_pre_late(&mut m);
        assert!(m.body(m.decls.func_by_name("same_o2").unwrap()).is_some());
        assert!(
            m.body(m.decls.func_by_name("same_os").unwrap()).is_some(),
            "pre-late must not merge identical bodies across opt_size"
        );

        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(1)]).unwrap(), before);
        assert!(
            m.body(m.decls.func_by_name("warm_os_a").unwrap()).is_none()
                || m.body(m.decls.func_by_name("warm_os_b").unwrap()).is_none(),
            "warm opt_size=s functions should merge via parameterized merging even when root size_level=0:\n{m}"
        );
        assert!(
            m.body(m.decls.func_by_name("warm_o3_a").unwrap()).is_some()
                && m.body(m.decls.func_by_name("warm_o3_b").unwrap()).is_some(),
            "warm opt_size=none functions must stay unmerged when root size_level=0:\n{m}"
        );
    }

    #[test]
    fn address_taken_duplicates_shrink_to_thunks_and_preserve_pgo_counts() {
        let mut src = String::new();
        for name in ["v0", "v1", "v2"] {
            src += &format!(
                r#"
func @{name}(i64) -> i64 local {{
block0(x: i64):
  c0 = iconst.i64 3
  z = icmp ne x, c0
  brif z, block1, block2
block1:
  a1 = iadd x, c0
  a2 = imul a1, c0
  a3 = bxor a2, x
  a4 = iadd a3, c0
  a5 = imul a4, c0
  a6 = bxor a5, a1
  a7 = iadd a6, a2
  a8 = imul a7, c0
  a9 = iadd a8, x
  return a9
block2:
  r = iconst.i64 99
  return r
}}
"#
            );
        }
        src += r#"
data @vtable local rodata align 8 zero 16 reloc 0 @v0 reloc 8 @v1
func @driver(i64) -> i64, i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  t = symbol_addr @vtable
  p0 = load.i64 t
  p1 = load.i64 t+8
  r0 = call_indirect sig0, p0(x)
  r1 = call_indirect sig0, p1(x)
  r2 = call @v1(x)
  r3 = call @v2(x)
  s0 = iadd r0, r1
  s1 = iadd s0, r2
  s2 = iadd s1, r3
  same = icmp ne p0, p1
  distinct = uext.i64 same
  return s2, distinct
}
"#;
        let run_case = |pre_late: bool| {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            for name in ["v0", "v1", "v2"] {
                let id = m.decls.func_by_name(name).unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                f.pgo_entry_count = Some(5000);
                f.pgo_block_counts = vec![5000, 4000, 1000];
            }
            let eval = |m: &Module, x: i64| Interpreter::new(m).call("driver", &[Val::i64(x)]).unwrap();
            let before = [0, 3, 7].map(|x| eval(&m, x));

            if pre_late {
                merge_direct_duplicates_pre_late(&mut m);
            } else {
                merge_direct_duplicates(&mut m);
            }
            forge_ir::verify::verify_module(&m).unwrap();

            let v0 = m.decls.func_by_name("v0").unwrap();
            let v1 = m.decls.func_by_name("v1").unwrap();
            let v2 = m.decls.func_by_name("v2").unwrap();
            // v0 is canonical (address-taken), v1 shrinks to a forwarding thunk,
            // v2 (not address-taken) is removed outright.
            assert!(m.body(v0).unwrap().num_live_insts() > 10, "pre_late={pre_late}");
            assert!(m.body(v2).is_none(), "non-address-taken duplicate should be deleted");
            let thunk = m.body(v1).expect("address-taken duplicate keeps its symbol as a thunk");
            assert_eq!(thunk.num_live_insts(), 2, "expected call+return thunk:\n{thunk}");
            assert_eq!(thunk.blocks.len(), 1);
            assert_eq!(thunk.pgo_entry_count, Some(5000));
            assert_eq!(thunk.pgo_block_counts, vec![5000]);
            let calls_v0 = thunk.layout_insts().any(|(_, i)| {
                matches!(*thunk.inst(i), InstData::Call { callee, .. } if callee == v0)
            });
            assert!(calls_v0, "thunk must forward directly to canonical v0:\n{thunk}");

            let after = [0, 3, 7].map(|x| eval(&m, x));
            assert_eq!(after, before);
            // Second return value checks `p0 != p1` (distinct vtable addresses).
            assert_eq!(after[0][1].bits, 1);
        };
        run_case(true);
        run_case(false);
    }

    #[test]
    fn bisimulation_merges_mutually_recursive_families_and_separates_distinct_leaves() {
        let src = r#"
func @leaf1(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 11
  r = iadd x, c
  return r
}
func @leaf2(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 29
  r = iadd x, c
  return r
}
func @even_a(i64) -> i64 local {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  done = icmp eq n, z
  brif done, block1, block2
block1:
  r = call @leaf1(n)
  return r
block2:
  m = isub n, one
  r2 = call @odd_a(m)
  return r2
}
func @odd_a(i64) -> i64 local {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  done = icmp eq n, z
  brif done, block1, block2
block1:
  r = iconst.i64 100
  return r
block2:
  m = isub n, one
  r2 = call @even_a(m)
  return r2
}
func @even_b(i64) -> i64 local {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  done = icmp eq n, z
  brif done, block1, block2
block1:
  r = call @leaf1(n)
  return r
block2:
  m = isub n, one
  r2 = call @odd_b(m)
  return r2
}
func @odd_b(i64) -> i64 local {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  done = icmp eq n, z
  brif done, block1, block2
block1:
  r = iconst.i64 100
  return r
block2:
  m = isub n, one
  r2 = call @even_b(m)
  return r2
}
func @even_c(i64) -> i64 local {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  done = icmp eq n, z
  brif done, block1, block2
block1:
  r = call @leaf2(n)
  return r
block2:
  m = isub n, one
  r2 = call @odd_c(m)
  return r2
}
func @odd_c(i64) -> i64 local {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  done = icmp eq n, z
  brif done, block1, block2
block1:
  r = iconst.i64 100
  return r
block2:
  m = isub n, one
  r2 = call @even_c(m)
  return r2
}
func @driver(i64) -> i64 export {
block0(n: i64):
  a = call @even_a(n)
  b = call @even_b(n)
  c = call @even_c(n)
  s = iadd a, b
  out = iadd s, c
  return out
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        m.decls.whole_program = true;
        let eval = |m: &Module| (0..6).map(|n| Interpreter::new(m).call("driver", &[Val::i64(n)]).unwrap()).collect::<Vec<_>>();
        let before = eval(&m);

        merge_direct_duplicates(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();

        // Identical mutually recursive family (_b) merges into (_a).
        assert!(m.body(m.decls.func_by_name("even_a").unwrap()).is_some());
        assert!(m.body(m.decls.func_by_name("odd_a").unwrap()).is_some());
        assert!(m.body(m.decls.func_by_name("even_b").unwrap()).is_none(), "even_b should merge into even_a");
        assert!(m.body(m.decls.func_by_name("odd_b").unwrap()).is_none(), "odd_b should merge into odd_a");
        // Structurally identical family (_c) calling distinct leaf2 MUST stay apart.
        assert!(m.body(m.decls.func_by_name("even_c").unwrap()).is_some(), "even_c calls leaf2 and must not merge");
        assert!(m.body(m.decls.func_by_name("odd_c").unwrap()).is_some(), "odd_c calls even_c and must not merge");
        assert_eq!(eval(&m), before);
    }

    #[test]
    fn bisimulation_distinct_wrappers_handles_large_bucket_linearly() {
        use std::fmt::Write;
        let k = 2_000usize;
        let mut src = String::with_capacity(k * 160);
        for i in 0..k {
            writeln!(
                src,
                "func @leaf_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}"
            ).unwrap();
            writeln!(
                src,
                "func @wrap_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  y = call @leaf_{i}(x)\n  return y\n}}"
            ).unwrap();
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        merge_direct_duplicates_pre_late(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        // Every leaf and wrapper is distinct, so none may merge.
        assert_eq!(m.defined_funcs().count(), 2 * k);
    }

    /// The refinement [`refine_groups`] must agree with: every round visits
    /// every group. Also returns how many rounds split a group.
    fn refine_by_full_scans(
        mut multi: Vec<SmallVec<[FuncId; 2]>>,
        calls: &[Vec<usize>],
        class: &mut [u32],
        mut next_class: u32,
    ) -> (Vec<SmallVec<[FuncId; 2]>>, usize) {
        let mut rounds = 0;
        loop {
            let mut next_multi = Vec::new();
            let mut reclass = Vec::new();
            for grp in multi {
                let mut sub: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
                let mut index = FxHashMap::<Vec<u32>, usize>::default();
                for &id in &grp {
                    let classes = calls[id.index()].iter().map(|&c| class[c]).collect();
                    let k = *index.entry(classes).or_insert(sub.len());
                    if k == sub.len() {
                        sub.push(SmallVec::new());
                    }
                    sub[k].push(id);
                }
                for (k, members) in sub.into_iter().enumerate() {
                    if k > 0 {
                        reclass.extend(members.iter().map(|&id| (id, next_class)));
                        next_class += 1;
                    }
                    if members.len() > 1 {
                        next_multi.push(members);
                    }
                }
            }
            multi = next_multi;
            if reclass.is_empty() {
                return (multi, rounds);
            }
            rounds += 1;
            for (id, cid) in reclass {
                class[id.index()] = cid;
            }
        }
    }

    /// Refine `groups` of functions, where function `i` calls `calls[i]`, and
    /// check the groups left, their order and every class against
    /// [`refine_by_full_scans`]. Returns the groups left and the rounds it took.
    fn check_refinement(groups: &[Vec<usize>], calls: &[Vec<usize>]) -> (Vec<Vec<usize>>, usize) {
        let mut class = vec![NOT_CAND; calls.len()];
        let mut callees = CandidateCallees::default();
        for (k, g) in groups.iter().enumerate() {
            for &i in g {
                class[i] = k as u32;
                if g.len() > 1 {
                    callees.extend(calls[i].iter().copied().map(FuncId::new));
                }
            }
        }
        let multi: Vec<SmallVec<[FuncId; 2]>> =
            groups.iter().filter(|g| g.len() > 1).map(|g| g.iter().copied().map(FuncId::new).collect()).collect();
        let mut full_class = class.clone();
        let (full, rounds) = refine_by_full_scans(multi.clone(), calls, &mut full_class, groups.len() as u32);
        let refined = refine_groups(multi, &callees, &mut class, groups.len() as u32);
        assert_eq!(refined, full, "groups {groups:?} calls {calls:?}");
        assert_eq!(class, full_class, "groups {groups:?} calls {calls:?}");
        (refined.iter().map(|g| g.iter().map(|id| id.index()).collect()).collect(), rounds)
    }

    #[test]
    fn refinement_of_call_chains_matches_full_scans() {
        // Functions 0 and 1 are different leaves. Each level has three copies
        // that call their own copy one level down. The first and the last
        // chain end in the same leaf, so they stay duplicates, and the
        // middle one leaves one level per round.
        for depth in [1, 2, FULL_ROUNDS - 1, FULL_ROUNDS, FULL_ROUNDS + 1, 8, 64, 256, 1024] {
            for callers_first in [false, true] {
                let mut groups = vec![vec![0], vec![1]];
                let mut calls = vec![vec![], vec![]];
                for level in 0..depth {
                    let i = 2 + 3 * level;
                    groups.push(vec![i, i + 1, i + 2]);
                    for (copy, leaf) in [0, 1, 0].into_iter().enumerate() {
                        calls.push(vec![if level == 0 { leaf } else { i - 3 + copy }]);
                    }
                }
                let mut expected: Vec<_> = (0..depth).map(|level| vec![2 + 3 * level, 4 + 3 * level]).collect();
                if callers_first {
                    groups.reverse();
                    expected.reverse();
                }
                assert_eq!(check_refinement(&groups, &calls), (expected, depth));
            }
        }
    }

    #[test]
    fn refinement_of_cycles_and_dense_graphs_matches_full_scans() {
        let pairs = |n: usize| (0..n).map(|k| vec![2 * k, 2 * k + 1]).collect::<Vec<_>>();

        // No call, and calls that all agree.
        assert_eq!(check_refinement(&pairs(3), &vec![vec![]; 6]), (pairs(3), 0));
        assert_eq!(check_refinement(&[], &[]), (vec![], 0));
        assert_eq!(check_refinement(&pairs(2), &[vec![2, 2], vec![2, 2], vec![], vec![]]), (pairs(2), 0));
        // The same callees in another order.
        let swapped = [vec![], vec![], vec![0, 1], vec![1, 0]];
        assert_eq!(check_refinement(&[vec![0], vec![1], vec![2, 3]], &swapped), (vec![], 1));
        // Self-recursion, then two rings of mutual recursion.
        assert_eq!(check_refinement(&pairs(1), &[vec![0], vec![1]]), (pairs(1), 0));
        let ring = |n: usize| (0..2 * n).map(|i| vec![(i + 2) % (2 * n)]).collect::<Vec<_>>();
        assert_eq!(check_refinement(&pairs(50), &ring(50)), (pairs(50), 0));
        // One ring also calls another leaf at one place, which separates the
        // two rings around the whole cycle.
        let mut groups = pairs(50);
        let mut calls = ring(50);
        groups.extend([vec![100], vec![101]]);
        calls.extend([vec![], vec![]]);
        calls[0].push(100);
        calls[1].push(101);
        assert_eq!(check_refinement(&groups, &calls), (vec![], 50));

        // One group whose first member leaves in every round, so that all the
        // others change their class.
        let calls: Vec<_> = (0..300usize).map(|i| vec![i.saturating_sub(1); 3]).collect();
        assert_eq!(check_refinement(&[vec![0], (1..300).collect()], &calls), (vec![], 298));

        // Every pair calls all the others, so each round that splits one pair
        // affects the rest, and its own copy of the pair before it.
        let n = 60;
        let calls: Vec<_> = (0..2 * n)
            .map(|i| {
                let others = (2..2 * n).filter(|c| c / 2 != i / 2);
                others.chain((i >= 2).then(|| i - 2)).collect()
            })
            .collect();
        let mut groups = pairs(n);
        groups.splice(0..1, [vec![0], vec![1]]);
        assert_eq!(check_refinement(&groups, &calls), (vec![], n - 1));
    }

    #[test]
    fn refinement_of_random_call_graphs_matches_full_scans() {
        let mut most_rounds = 0;
        let mut past_full_rounds = 0;
        let mut with_duplicates = 0;
        for seed in 0..2_000u64 {
            let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let mut below = |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 32) as usize) % n
            };
            let mut groups;
            let mut calls = Vec::new();
            if seed % 2 == 0 {
                // Members of random groups that call anything.
                let n = 1 + below(120);
                groups = vec![Vec::new(); 1 + below(n)];
                let arity: Vec<usize> = groups.iter().map(|_| below(5)).collect();
                for i in 0..n {
                    let g = below(groups.len());
                    groups[g].push(i);
                    calls.push((0..arity[g]).map(|_| below(n)).collect::<Vec<_>>());
                }
                groups.retain(|g| !g.is_empty());
            } else {
                // Copies of one random graph, with a few calls that go to
                // another copy or another function.
                let copies = 2 + below(5);
                let n = 1 + below(40);
                groups = (0..n).map(|g| (g * copies..(g + 1) * copies).collect()).collect();
                for g in 0..n {
                    let callees: Vec<usize> = (0..1 + below(3)).map(|_| (g + n - 1 - below(n.min(3))) % n).collect();
                    for copy in 0..copies {
                        calls.push(
                            callees
                                .iter()
                                .map(|c| if below(60) == 0 { below(n * copies) } else { c * copies + copy })
                                .collect(),
                        );
                    }
                }
            }
            let (left, rounds) = check_refinement(&groups, &calls);
            most_rounds = most_rounds.max(rounds);
            past_full_rounds += usize::from(rounds > FULL_ROUNDS);
            with_duplicates += usize::from(!left.is_empty());
        }
        // The graphs have to reach the rounds that only visit some groups.
        assert!(past_full_rounds > 500 && with_duplicates > 500 && most_rounds > 16);
    }

    #[test]
    fn deep_call_chains_merge_only_with_their_duplicates() {
        use std::fmt::Write;
        for depth in [8, 64, 256, 1024] {
            let mut src = String::new();
            for (chain, c) in [("a", 11), ("b", 29), ("c", 11)] {
                writeln!(
                    src,
                    "func @{chain}_0(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {c}\n  y = imul x, c\n  return y\n}}"
                ).unwrap();
                for i in 1..=depth {
                    writeln!(
                        src,
                        "func @{chain}_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  r = call @{chain}_{}(y)\n  return r\n}}",
                        i - 1
                    ).unwrap();
                }
            }
            writeln!(
                src,
                "func @driver(i64) -> i64 export {{\nblock0(x: i64):\n  a = call @a_{depth}(x)\n  b = call @b_{depth}(x)\n  c = call @c_{depth}(x)\n  s = isub a, b\n  r = iadd s, c\n  return r\n}}"
            ).unwrap();
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            merge_direct_duplicates(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();

            let defined = |name: String| m.body(m.decls.func_by_name(&name).unwrap()).is_some();
            for i in 0..=depth {
                assert!(defined(format!("a_{i}")) && defined(format!("b_{i}")), "depth {depth} level {i}");
                assert!(!defined(format!("c_{i}")), "depth {depth} level {i}");
            }
            // The interpreter's stack is not deep enough for the longer chains.
            if depth <= 64 {
                let sum = depth * (depth + 1) / 2;
                let result = Interpreter::new(&m).call("driver", &[Val::i64(5)]).unwrap();
                assert_eq!(result, [Val::i64((5 + sum) * (11 - 29 + 11))]);
            }
        }
    }

    #[test]
    fn parallel_merge_direct_duplicates_matches_single_threaded() {
        use std::fmt::Write;
        const CHILD: &str = "FORGE_TEST_PARALLEL_MERGE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "merge_funcs::tests::parallel_merge_direct_duplicates_matches_single_threaded", "--nocapture"])
                    .env_remove("CARGO_MAKEFLAGS")
                    .env_remove("MAKEFLAGS")
                    .env_remove("MFLAGS")
                    .env("FORGE_CODEGEN_THREADS", threads)
                    .env(CHILD, threads)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "threads={threads}: {out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            let single = run_child("1");
            let multi = run_child("4");
            fn extract(s: &str) -> &str {
                let start = s.find("===BEGIN===").expect("missing BEGIN marker");
                let end = s.find("===END===").expect("missing END marker");
                &s[start..end]
            }
            assert_eq!(extract(&single), extract(&multi));
            return;
        }

        let expected_threads: usize = std::env::var(CHILD).unwrap().parse().unwrap();
        assert_eq!(forge_ir::threads::limit(), expected_threads);

        // Build >= 160 local bodies so both `addr_threads` and fingerprint `threads`
        // exceed 1 under `FORGE_CODEGEN_THREADS=4`.
        let mut src = String::new();
        for i in 0..40 {
            // Identical direct-call pairs with distinct constants per pair.
            for dup in 0..2 {
                writeln!(
                    src,
                    "func @dup_{i}_{dup}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}"
                ).unwrap();
            }
        }
        for i in 0..20 {
            // Address-taken duplicate pairs (> 10 insts so thunks are generated).
            for dup in 0..2 {
                writeln!(src, "func @addr_{i}_{dup}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {}", 1000 + i).unwrap();
                writeln!(src, "  v0 = iadd x, c").unwrap();
                for s in 1..12 {
                    writeln!(src, "  v{s} = iadd v{}, c", s - 1).unwrap();
                }
                writeln!(src, "  return v11\n}}").unwrap();
            }
        }
        // Distinct wrappers calling the dup_i_0 / dup_i_1 functions.
        for i in 0..40 {
            writeln!(
                src,
                "func @wrap_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  a = call @dup_{i}_0(x)\n  b = call @dup_{i}_1(a)\n  return b\n}}"
            ).unwrap();
        }
        writeln!(src, "func @driver(i64) -> i64 export {{\nblock0(x: i64):\n  acc0 = iadd x, x").unwrap();
        let mut acc = 0usize;
        for i in 0..20 {
            writeln!(src, "  p0_{i} = symbol_addr @addr_{i}_0").unwrap();
            writeln!(src, "  p1_{i} = symbol_addr @addr_{i}_1").unwrap();
            writeln!(src, "  s0_{i} = iadd p0_{i}, p1_{i}").unwrap();
            writeln!(src, "  acc{} = iadd acc{acc}, s0_{i}", acc + 1).unwrap();
            acc += 1;
        }
        for i in 0..40 {
            writeln!(src, "  w_{i} = call @wrap_{i}(x)").unwrap();
            writeln!(src, "  acc{} = iadd acc{acc}, w_{i}", acc + 1).unwrap();
            acc += 1;
        }
        writeln!(src, "  return acc{acc}\n}}").unwrap();

        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        assert!(m.defined_funcs().count() >= 160);
        merge_direct_duplicates_pre_late(&mut m);
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        println!("===BEGIN===\n{m}\n===END===");
    }

    /// A body its producing crate already optimized (`pre_opt`) and a fresh
    /// one make different inlining decisions in the late pipeline: the
    /// inliner judges a callee once in the first and afresh in the second.
    /// The pre-late merge keeps `opt_cap`, `opt_size` and argument facts apart
    /// for the same reason (while PGO counts are summed into the merged
    /// representative); `pre_opt`, which the late inliner reads, was not in
    /// that list.
    #[test]
    fn pre_late_merge_keeps_pre_opt_apart() {
        let mut m = forge_ir::parse::parse_module(r#"
func @a(i64) -> i64 local {
block0(x: i64):
  y = iadd x, x
  z = imul y, x
  return z
}
func @b(i64) -> i64 local {
block0(x: i64):
  y = iadd x, x
  z = imul y, x
  return z
}
func @driver(i64) -> i64 export {
block0(x: i64):
  p = call @a(x)
  q = call @b(p)
  return q
}
"#).unwrap();
        m.decls.whole_program = true;
        let a = m.decls.func_by_name("a").unwrap();
        let b = m.decls.func_by_name("b").unwrap();
        m.bodies[a.index()].as_mut().unwrap().pre_opt = true;
        let orig = m.clone();
        let driver = orig.decls.func_by_name("driver").unwrap();
        let args = [forge_interp::Val::i64(7)];
        let before = forge_interp::run_outcome(&orig, driver, &args, 10_000);

        merge_direct_duplicates_pre_late(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(m.body(b).is_some(), "a pre_opt body must not share with a fresh one:\n{m}");
        forge_interp::check_refines(&before, &forge_interp::run_outcome(&m, driver, &args, 10_000)).unwrap();

        // After the late pipeline the policy has no consumer left, so the
        // post-late merge may still share identical bodies.
        merge_direct_duplicates(&mut m);
        assert!(m.body(b).is_none(), "{m}");
        forge_interp::check_refines(&before, &forge_interp::run_outcome(&m, driver, &args, 10_000)).unwrap();
    }

    #[test]
    fn excludes_forge_cold_helpers_from_parameterized_and_shared_merge() {
        let build_shared = |prefix: &str| {
            let mut shared_src = String::from("decl @effect(i64) -> i64 import nounwind\n");
            for k in 0..3 {
                shared_src += &format!(
                    "func @leaf{k}(i64, i64) -> i64 local noinline {{\nblock0(x: i64, y: i64):\n  c = iconst.i64 {}\n  scaled = imul x, c\n  diff = isub scaled, y\n  z = call @effect(diff)\n  return z\n}}\n",
                    k + 1
                );
            }
            for k in 0..3 {
                shared_src += &format!("func @{prefix}{k}(i64) -> i64 local cold {{\nblock0(x: i64):\n  k = iconst.i64 {}\n", (k + 1) * 11);
                shared_src += "  v0 = iadd x, k\n";
                for j in 1..10 {
                    shared_src += &format!("  t{j} = imul v{}, v{}\n  v{j} = iadd t{j}, k\n", j - 1, j - 1);
                }
                shared_src += &format!("  a = call @leaf{k}(k, v9)\n  r = call @leaf{k}(a, k)\n  return r\n}}\n");
            }
            shared_src += &format!(
                "func @driver(i64) -> i64 export {{\nblock0(x: i64):\n  a = call @{prefix}0(x)\n  b = call @{prefix}1(a)\n  c = call @{prefix}2(b)\n  return c\n}}\n"
            );
            let mut m = forge_ir::parse::parse_module(&shared_src).unwrap();
            m.decls.whole_program = true;
            m
        };

        // Baseline: normal cold functions merge in both passes.
        let mut base_param = variant_module(4, "i64", "cold", "cold", false);
        assert!(merge_parameterized(&mut base_param));
        let mut base_shared = build_shared("cold_fn_");
        merge_shared_callees(&mut base_shared);
        assert_eq!(
            base_shared
                .defined_funcs()
                .filter(|(id, _)| base_shared.decls.func(*id).name.starts_with("forge.shared."))
                .count(),
            1
        );

        for prefix in ["forge_cold_return_", "forge_cold_args_"] {
            let src = variant_source(4, "i64", "cold", "cold", false).replace("@fmt", &format!("@{prefix}"));
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            assert!(!merge_parameterized(&mut m), "{prefix} should be excluded from merge_parameterized:\n{m}");
            assert!(shared_bodies(&m).is_empty(), "{m}");

            let mut m = build_shared(prefix);
            merge_shared_callees(&mut m);
            let helpers = m
                .defined_funcs()
                .filter(|(id, _)| m.decls.func(*id).name.starts_with("forge.shared."))
                .count();
            assert_eq!(helpers, 0, "{prefix} should be excluded from merge_shared_callees:\n{m}");
        }
    }

    #[test]
    fn non_cold_vtable_entries_avoid_shared_callee_indirect_calls() {
        let make = |attrs: &str, same_callee: bool| {
            let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for k in 0..2 {
                src += &format!(
                    "func @inner{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                    k + 3
                );
            }
            for k in 0..2 {
                let target = if same_callee { 0 } else { k };
                src += &format!("func @poll{k}(i64) -> i64 local {attrs} {{\nblock0(v0: i64):\n");
                for j in 1..40 {
                    src += &format!("  v{j} = iadd v{}, v0\n", j - 1);
                }
                src += &format!("  r = call @inner{target}(v39)\n  return r\n}}\n");
            }
            src += "data @vtable local rodata align 8 zero 16 reloc 0 @poll0 reloc 8 @poll1\n";
            src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  t = symbol_addr @vtable
  p0 = load.i64 t
  p1 = load.i64 t+8
  r0 = call_indirect sig0, p0(x)
  r1 = call_indirect sig0, p1(r0)
  return r1
}
"#;
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            m
        };
        let eval = |m: &Module, x: i64| {
            let mut interp = Interpreter::new(m);
            interp.register_host("sink", |_, args| Ok(vec![Val::i64(args[0].bits as i64 ^ 7)]));
            interp.call("driver", &[Val::i64(x)]).unwrap()
        };

        // Non-cold vtable entries calling different inner functions must NOT get
        // turned into `forge.shared.*` indirect-call thunks at O2/O3.
        let mut m = make("", false);
        let before = eval(&m, 5);
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 0, "non-cold vtable entry should stay direct:\n{m}");
        assert_eq!(eval(&m, 5), before);

        // Under -Oz (`size_level = 2`), warm shared merging is allowed.
        run_sized(&mut m, 2);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 1, "-Oz may merge vtable entries:\n{m}");
        assert_eq!(eval(&m, 5), before);

        // Explicitly cold vtable entries still share a body at `size_level = 0`.
        let mut cold_m = make("cold", false);
        let cold_before = eval(&cold_m, 5);
        run_sized(&mut cold_m, 0);
        forge_ir::verify::verify_module(&cold_m).unwrap();
        assert_eq!(shared_callee_helpers(&cold_m), 1, "cold vtable entries should still merge:\n{cold_m}");
        assert_eq!(eval(&cold_m, 5), cold_before);

        // Identical vtable entries still deduplicate via exact ICF.
        let mut exact_m = make("", true);
        let exact_before = eval(&exact_m, 5);
        let old_size = live_size(&exact_m);
        run_sized(&mut exact_m, 0);
        forge_ir::verify::verify_module(&exact_m).unwrap();
        assert_eq!(shared_callee_helpers(&exact_m), 0);
        assert!(live_size(&exact_m) < old_size, "identical vtable entries must still ICF:\n{exact_m}");
        assert_eq!(eval(&exact_m, 5), exact_before);
    }

    #[test]
    fn shared_callee_merge_keeps_loop_calls_direct_in_non_cold_bodies() {
        let make = |attrs: &str, loop_differs: bool, after_differs: bool| {
            let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for name in ["common", "elem0", "elem1", "fin0", "fin1"] {
                let c = match name {
                    "common" => 1,
                    "elem0" => 2,
                    "elem1" => 3,
                    "fin0" => 5,
                    _ => 7,
                };
                src += &format!(
                    "func @{name}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {c}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n"
                );
            }
            for k in 0..2 {
                let loop_callee = if loop_differs { format!("elem{k}") } else { "common".to_string() };
                let fin_callee = if after_differs { format!("fin{k}") } else { "fin0".to_string() };
                src += &format!(
                    r#"func @drop{k}(i64) -> i64 local {attrs} {{
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, n)
block1(i: i64, acc: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  v0 = iadd acc, i
  v1 = imul v0, v0
  v2 = bxor v1, i
  v3 = iadd v2, v0
  v4 = imul v3, v2
  v5 = iadd v4, acc
  v6 = bxor v5, v1
  v7 = iadd v6, i
  v8 = imul v7, v0
  v9 = iadd v8, v6
  step = call @{loop_callee}(v9)
  ni = iadd i, one
  jump block1(ni, step)
block3:
  done = call @{fin_callee}(acc)
  return done
}}
"#
                );
            }
            src += "func @driver(i64) -> i64 export {\nblock0(n: i64):\n  a = call @drop0(n)\n  b = call @drop1(n)\n  s = iadd a, b\n  return s\n}\n";
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            m
        };
        let eval = |m: &Module, n: i64| {
            let mut interp = Interpreter::new(m);
            interp.register_host("sink", |_, args| Ok(vec![Val::i64(args[0].bits as i64 + 1)]));
            interp.call("driver", &[Val::i64(n)]).unwrap()
        };

        // Differing call inside a warm loop must NOT become `call_indirect`.
        let mut m = make("dropglue", true, false);
        let before = eval(&m, 4);
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 0, "loop call must stay direct:\n{m}");
        assert_eq!(eval(&m, 4), before);

        // Identical loop call stays direct while a differing outside-loop call
        // still merges cleanly.
        let mut m = make("dropglue", false, true);
        let before = eval(&m, 4);
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 1, "outside-loop callee should still merge:\n{m}");
        let common_id = m.decls.func_by_name("common").unwrap();
        let helper = m
            .defined_funcs()
            .find(|(id, _)| m.decls.func(*id).name.starts_with("forge.shared."))
            .unwrap()
            .1;
        assert!(
            helper.layout_insts().any(|(_, i)| matches!(*helper.inst(i), InstData::Call { callee, .. } if callee == common_id)),
            "loop call to @common must remain direct in shared helper:\n{helper}"
        );
        assert_eq!(eval(&m, 4), before);

        // Explicitly cold functions may still merge differing loop calls.
        let mut cold_m = make("cold", true, false);
        let cold_before = eval(&cold_m, 4);
        run_sized(&mut cold_m, 0);
        forge_ir::verify::verify_module(&cold_m).unwrap();
        assert_eq!(shared_callee_helpers(&cold_m), 1, "cold function loop calls may still merge:\n{cold_m}");
        assert_eq!(eval(&cold_m, 4), cold_before);

        // Non-cold bodies only called from cold code (`cold_only`) may still merge differing loop calls.
        let mut cold_caller_m = make("", true, false);
        let driver_id = cold_caller_m.decls.func_by_name("driver").unwrap();
        cold_caller_m.decls.funcs[driver_id.index()].cold = true;
        let cc_before = eval(&cold_caller_m, 4);
        run_sized(&mut cold_caller_m, 0);
        forge_ir::verify::verify_module(&cold_caller_m).unwrap();
        assert_eq!(shared_callee_helpers(&cold_caller_m), 1, "cold-only caller loop calls may still merge:\n{cold_caller_m}");
        assert_eq!(eval(&cold_caller_m, 4), cc_before);

        // PGO-cold (`Some(0)`) drop_glue bodies may still merge differing loop calls.
        let mut pgo_cold_m = make("dropglue", true, false);
        for name in ["drop0", "drop1"] {
            let id = pgo_cold_m.decls.func_by_name(name).unwrap();
            pgo_cold_m.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(0);
        }
        let pgo_before = eval(&pgo_cold_m, 4);
        run_sized(&mut pgo_cold_m, 0);
        forge_ir::verify::verify_module(&pgo_cold_m).unwrap();
        assert_eq!(shared_callee_helpers(&pgo_cold_m), 1, "PGO-cold loop calls may still merge:\n{pgo_cold_m}");
        assert_eq!(eval(&pgo_cold_m, 4), pgo_before);

        // Under -Oz (`size_level = 2`), even < 40-inst warm drop_glue may merge differing loop calls.
        let mut oz_m = make("dropglue", true, false);
        let d0 = oz_m.decls.func_by_name("drop0").unwrap();
        assert!(oz_m.body(d0).unwrap().insts.len() < 40);
        let oz_before = eval(&oz_m, 4);
        run_sized(&mut oz_m, 2);
        forge_ir::verify::verify_module(&oz_m).unwrap();
        assert_eq!(shared_callee_helpers(&oz_m), 1, "-Oz may merge loop calls in < 40-inst bodies:\n{oz_m}");
        assert_eq!(eval(&oz_m, 4), oz_before);
    }

    #[test]
    fn oz_still_merges_small_non_cold_vtable_entries_under_40_insts() {
        let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
        for k in 0..2 {
            src += &format!(
                "func @inner{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                k + 3
            );
        }
        for k in 0..2 {
            src += &format!("func @entry{k}(i64) -> i64 local {{\nblock0(v0: i64):\n");
            for j in 1..24 {
                src += &format!("  v{j} = iadd v{}, v0\n", j - 1);
            }
            src += &format!("  r = call @inner{k}(v23)\n  return r\n}}\n");
        }
        src += "data @vtable local rodata align 8 zero 16 reloc 0 @entry0 reloc 8 @entry1\n";
        src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  t = symbol_addr @vtable
  p0 = load.i64 t
  p1 = load.i64 t+8
  r0 = call_indirect sig0, p0(x)
  r1 = call_indirect sig0, p1(r0)
  return r1
}
"#;
        let eval = |m: &Module, x: i64| {
            let mut interp = Interpreter::new(m);
            interp.register_host("sink", |_, args| Ok(vec![Val::i64(args[0].bits as i64 ^ 11)]));
            interp.call("driver", &[Val::i64(x)]).unwrap()
        };

        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.whole_program = true;
        let e0 = m.decls.func_by_name("entry0").unwrap();
        let len = m.body(e0).unwrap().insts.len();
        assert!((16..40).contains(&len), "expected 16..40 insts, got {len}");
        let before = eval(&m, 5);

        // At O2/O3 (`size_level = 0`), non-cold vtable entries stay direct.
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 0, "non-cold vtable entry should stay direct at O2/O3:\n{m}");
        assert_eq!(eval(&m, 5), before);

        // Under -Oz (`size_level = 2`), even < 40-inst non-cold vtable entries still merge.
        run_sized(&mut m, 2);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 1, "-Oz must still merge < 40-inst vtable entries:\n{m}");
        assert_eq!(eval(&m, 5), before);
    }

    #[test]
    fn warm_atomic_drop_glue_and_small_vtable_drop_glue_avoid_shared_merge() {
        // Case A: Atomic refcount drop glue (fast path + cold drop_slow +
        // continuation) avoids indirect-call merging when warm, but still
        // merges when only called from cold code.
        let make_atomic = |driver_attrs: &str| {
            let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for k in 0..2 {
                src += &format!(
                    "func @slow{k}(i64) -> i64 local cold noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                    k + 10
                );
                src += &format!(
                    "func @cont{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                    k + 20
                );
            }
            for k in 0..2 {
                src += &format!(
                    r#"func @arc_drop{k}(ptr, i64) -> i64 local dropglue {{
block0(rc: ptr, x: i64):
  one = iconst.i64 1
  old = atomic_rmw.i64 sub acqrel rc, one
  is_last = icmp eq old, one
  v0 = iadd x, old
  v1 = imul v0, v0
  v2 = bxor v1, x
  v3 = iadd v2, v0
  v4 = imul v3, v2
  v5 = iadd v4, x
  v6 = bxor v5, v1
  v7 = iadd v6, v2
  v8 = imul v7, v3
  v9 = iadd v8, v4
  v10 = bxor v9, v5
  v11 = iadd v10, v6
  v12 = imul v11, v7
  v13 = iadd v12, v8
  v14 = bxor v13, v9
  v15 = iadd v14, x
  brif is_last, block1, block2(v15)
block1: cold
  s = call @slow{k}(v15)
  jump block2(s)
block2(acc: i64):
  r = call @cont{k}(acc)
  return r
}}
"#
                );
            }
            src += &format!(
                r#"func @driver(i64) -> i64 export {driver_attrs} {{
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  two = iconst.i64 2
  store two, p
  a = call @arc_drop0(p, x)
  b = call @arc_drop1(p, a)
  return b
}}
"#
            );
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            m
        };
        let eval = |m: &Module, x: i64| {
            let mut interp = Interpreter::new(m);
            interp.register_host("sink", |_, args| Ok(args.to_vec()));
            interp.call("driver", &[Val::i64(x)]).unwrap()
        };

        let mut warm_m = make_atomic("");
        let before = eval(&warm_m, 7);
        run_sized(&mut warm_m, 0);
        forge_ir::verify::verify_module(&warm_m).unwrap();
        assert_eq!(shared_callee_helpers(&warm_m), 0, "warm atomic drop_glue should stay direct:\n{warm_m}");
        assert_eq!(eval(&warm_m, 7), before);

        let mut cold_caller_m = make_atomic("cold");
        let cold_before = eval(&cold_caller_m, 7);
        run_sized(&mut cold_caller_m, 0);
        forge_ir::verify::verify_module(&cold_caller_m).unwrap();
        assert_eq!(shared_callee_helpers(&cold_caller_m), 1, "cold-only atomic drop_glue may still merge:\n{cold_caller_m}");
        assert_eq!(eval(&cold_caller_m, 7), cold_before);

        // Case B: Small vtable `drop_glue` stays un-merged, while a larger
        // non-atomic vtable `drop_glue` still merges.
        let make_vtable_drop = |extra_ops: usize| {
            let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for k in 0..2 {
                src += &format!(
                    "func @sub{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                    k + 1
                );
            }
            for k in 0..2 {
                src += &format!("func @vdrop{k}(i64) -> i64 local dropglue {{\nblock0(v0: i64):\n");
                for j in 1..=extra_ops {
                    src += &format!("  v{j} = iadd v{}, v0\n", j - 1);
                }
                src += &format!("  r = call @sub{k}(v{extra_ops})\n  return r\n}}\n");
            }
            src += "data @vtable local rodata align 8 zero 16 reloc 0 @vdrop0 reloc 8 @vdrop1\n";
            src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  t = symbol_addr @vtable
  p0 = load.i64 t
  p1 = load.i64 t+8
  a = call_indirect sig0, p0(x)
  b = call_indirect sig0, p1(a)
  return b
}
"#;
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            m
        };

        let mut small_v = make_vtable_drop(16);
        let sb = eval(&small_v, 3);
        run_sized(&mut small_v, 0);
        forge_ir::verify::verify_module(&small_v).unwrap();
        assert_eq!(shared_callee_helpers(&small_v), 0, "small vtable drop_glue should stay direct:\n{small_v}");
        assert_eq!(eval(&small_v, 3), sb);

        let mut large_v = make_vtable_drop(30);
        let lb = eval(&large_v, 3);
        run_sized(&mut large_v, 0);
        forge_ir::verify::verify_module(&large_v).unwrap();
        assert_eq!(shared_callee_helpers(&large_v), 1, "large non-atomic vtable drop_glue may merge:\n{large_v}");
        assert_eq!(eval(&large_v, 3), lb);
    }

    #[test]
    fn pgo_hot_bodies_avoid_parameterized_and_shared_merging_while_pgo_cold_merges() {
        // Parameterized merging: PGO-hot functions stay un-merged; PGO-cold
        // functions (e.g. outlined cold helpers with count 0) still merge.
        let mut hot_param = variant_module(4, "i64", "cold", "cold", false);
        for k in 0..4 {
            let id = hot_param.decls.func_by_name(&format!("fmt{k}")).unwrap();
            hot_param.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(5_000);
        }
        assert!(!merge_parameterized(&mut hot_param), "PGO-hot bodies must not merge:\n{hot_param}");

        let mut cold_param = variant_module(4, "i64", "cold", "cold", false);
        for k in 0..4 {
            let id = cold_param.decls.func_by_name(&format!("fmt{k}")).unwrap();
            cold_param.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(0);
        }
        let before = effect_trace(&cold_param, 5);
        assert!(merge_parameterized(&mut cold_param), "PGO-cold bodies should still merge:\n{cold_param}");
        forge_ir::verify::verify_module(&cold_param).unwrap();
        assert_eq!(effect_trace(&cold_param, 5), before);

        // Shared-callee merging: PGO-hot functions stay un-merged; PGO-cold merge.
        let mut hot_shared = specialized_module();
        for name in ["a", "b"] {
            let id = hot_shared.decls.func_by_name(name).unwrap();
            hot_shared.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(5_000);
        }
        run_sized(&mut hot_shared, 0);
        assert_eq!(shared_callee_helpers(&hot_shared), 0, "PGO-hot bodies must not share indirect callees:\n{hot_shared}");

        let mut cold_shared = specialized_module();
        for name in ["a", "b"] {
            let id = cold_shared.decls.func_by_name(name).unwrap();
            cold_shared.bodies[id.index()].as_mut().unwrap().pgo_entry_count = Some(0);
        }
        let before = Interpreter::new(&cold_shared).call("caller", &[Val::i64(4)]).unwrap();
        run_sized(&mut cold_shared, 0);
        forge_ir::verify::verify_module(&cold_shared).unwrap();
        assert_eq!(shared_callee_helpers(&cold_shared), 1, "PGO-cold bodies should still share callees:\n{cold_shared}");
        assert_eq!(Interpreter::new(&cold_shared).call("caller", &[Val::i64(4)]).unwrap(), before);
    }

    #[test]
    fn vtable_entries_with_warm_atomics_loops_or_cold_padding_avoid_param_merge() {
        // 1) Small warm fast path padded by a cold abort block (> SMALL_TABLE_BODY
        // total live insts, <= SMALL_TABLE_BODY warm live insts).
        let mut cold_pad_src = String::from("decl @abort_cold(i64) import cold noreturn\n");
        for k in 0..3 {
            cold_pad_src += &format!(
                r#"func @t{k}(i64) -> i64 local {{
block0(x: i64):
  off = iconst.i64 {}
  a = iadd x, off
  z = iconst.i64 0
  bad = icmp slt a, z
  brif bad, block1, block2
block2:
  b = imul a, off
  r = bxor b, x
  return r
block1: cold
  c0 = iadd a, off
  c1 = imul c0, off
  c2 = bxor c1, x
  c3 = iadd c2, c0
  c4 = imul c3, c1
  c5 = bxor c4, c2
  c6 = iadd c5, c3
  c7 = imul c6, c4
  call @abort_cold(c7)
  trap
}}
"#,
                8 * (k + 1)
            );
        }
        cold_pad_src += "data @table local rodata align 8 zero 24 reloc 0 @t0 reloc 8 @t1 reloc 16 @t2\n";
        cold_pad_src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  t = symbol_addr @table
  p0 = load.i64 t
  p1 = load.i64 t+8
  p2 = load.i64 t+16
  r0 = call_indirect sig0, p0(x)
  r1 = call_indirect sig0, p1(r0)
  r2 = call_indirect sig0, p2(r1)
  return r2
}
"#;
        let mut m = forge_ir::parse::parse_module(&cold_pad_src).unwrap();
        m.decls.whole_program = true;
        let t0_body = m.body(m.decls.func_by_name("t0").unwrap()).unwrap();
        assert!(t0_body.num_live_insts() > SMALL_TABLE_BODY);
        assert!(warm_live_insts(t0_body) <= SMALL_TABLE_BODY);
        let before = Interpreter::new(&m).call("driver", &[Val::i64(5)]).unwrap();
        assert!(!merge_parameterized(&mut m), "small warm path padded with cold block should stay un-thunked:\n{m}");
        assert!(merge_parameterized_with_uses(&mut m, true).0, "-Os may still merge it:\n{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(5)]).unwrap(), before);

        // 2) Larger vtable entry with a warm atomic RMW (e.g. refcount clone).
        let mut atomic_src = String::new();
        for k in 0..3 {
            atomic_src += &format!(
                r#"func @clone{k}(ptr, i64) -> i64 local {{
block0(p: ptr, x: i64):
  off = iconst.i64 {}
  one = iconst.i64 1
  old = atomic_rmw.i64 add relaxed p, one
  v0 = iadd old, off
"#,
                8 * (k + 1)
            );
            for j in 1..18 {
                atomic_src += &format!("  v{j} = iadd v{}, x\n", j - 1);
            }
            atomic_src += "  return v17\n}\n";
        }
        atomic_src += "data @table local rodata align 8 zero 24 reloc 0 @clone0 reloc 8 @clone1 reloc 16 @clone2\n";
        atomic_src += r#"func @driver(i64) -> i64 export {
  ss0 = slot 8 align 8
  sig0 = (ptr, i64) -> i64
block0(x: i64):
  p = stack_addr ss0
  one = iconst.i64 1
  store one, p
  t = symbol_addr @table
  p0 = load.i64 t
  p1 = load.i64 t+8
  p2 = load.i64 t+16
  r0 = call_indirect sig0, p0(p, x)
  r1 = call_indirect sig0, p1(p, r0)
  r2 = call_indirect sig0, p2(p, r1)
  return r2
}
"#;
        let mut m = forge_ir::parse::parse_module(&atomic_src).unwrap();
        m.decls.whole_program = true;
        let before = Interpreter::new(&m).call("driver", &[Val::i64(3)]).unwrap();
        assert!(!merge_parameterized(&mut m), "vtable entry with warm atomic RMW should stay un-thunked:\n{m}");
        assert!(merge_parameterized_with_uses(&mut m, true).0, "-Os may still merge it:\n{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(3)]).unwrap(), before);

        // 3) Larger vtable entry containing a warm loop.
        let mut loop_src = String::new();
        for k in 0..3 {
            loop_src += &format!(
                r#"func @scan{k}(i64) -> i64 local {{
block0(n: i64):
  off = iconst.i64 {}
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  v0 = iadd acc, off
  v1 = imul v0, off
  v2 = bxor v1, i
  v3 = iadd v2, v0
  v4 = imul v3, v2
  v5 = iadd v4, acc
  v6 = bxor v5, v1
  v7 = iadd v6, i
  v8 = imul v7, v0
  v9 = iadd v8, v6
  ni = iadd i, one
  jump block1(ni, v9)
block3:
  return acc
}}
"#,
                3 + 7 * k
            );
        }
        loop_src += "data @table local rodata align 8 zero 24 reloc 0 @scan0 reloc 8 @scan1 reloc 16 @scan2\n";
        loop_src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(n: i64):
  t = symbol_addr @table
  p0 = load.i64 t
  p1 = load.i64 t+8
  p2 = load.i64 t+16
  r0 = call_indirect sig0, p0(n)
  r1 = call_indirect sig0, p1(n)
  r2 = call_indirect sig0, p2(n)
  s0 = iadd r0, r1
  s1 = iadd s0, r2
  return s1
}
"#;
        let mut m = forge_ir::parse::parse_module(&loop_src).unwrap();
        m.decls.whole_program = true;
        let before = Interpreter::new(&m).call("driver", &[Val::i64(4)]).unwrap();
        assert!(!merge_parameterized(&mut m), "vtable entry with warm loop should stay un-thunked:\n{m}");
        assert!(merge_parameterized_with_uses(&mut m, true).0, "-Os may still merge it:\n{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(4)]).unwrap(), before);
    }

    #[test]
    fn large_param_vtable_bodies_merge_above_size_caps() {
        // 1) Large (> MAX_HOT_PARAM_ATOMIC_INSTS) vtable entry with a warm atomic RMW
        // still merges via `merge_parameterized` (zero indirect calls added).
        let mut atomic_src = String::new();
        for k in 0..3 {
            atomic_src += &format!(
                r#"func @big_clone{k}(ptr, i64) -> i64 local {{
block0(p: ptr, x: i64):
  off = iconst.i64 {}
  one = iconst.i64 1
  old = atomic_rmw.i64 add relaxed p, one
  v0 = iadd old, off
"#,
                8 * (k + 1)
            );
            for j in 1..40 {
                atomic_src += &format!("  v{j} = iadd v{}, x\n", j - 1);
            }
            atomic_src += "  return v39\n}\n";
        }
        atomic_src += "data @table local rodata align 8 zero 24 reloc 0 @big_clone0 reloc 8 @big_clone1 reloc 16 @big_clone2\n";
        atomic_src += r#"func @driver(i64) -> i64 export {
  ss0 = slot 8 align 8
  sig0 = (ptr, i64) -> i64
block0(x: i64):
  p = stack_addr ss0
  one = iconst.i64 1
  store one, p
  t = symbol_addr @table
  p0 = load.i64 t
  p1 = load.i64 t+8
  p2 = load.i64 t+16
  r0 = call_indirect sig0, p0(p, x)
  r1 = call_indirect sig0, p1(p, r0)
  r2 = call_indirect sig0, p2(p, r1)
  return r2
}
"#;
        let mut m = forge_ir::parse::parse_module(&atomic_src).unwrap();
        m.decls.whole_program = true;
        let f0 = m.body(m.decls.func_by_name("big_clone0").unwrap()).unwrap();
        assert!(f0.insts.len() > MAX_HOT_PARAM_ATOMIC_INSTS);
        let before = Interpreter::new(&m).call("driver", &[Val::i64(3)]).unwrap();
        assert!(merge_parameterized(&mut m), "large atomic vtable body should still param-merge:\n{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(3)]).unwrap(), before);

        // 2) Large (> MAX_HOT_PARAM_LOOP_INSTS) vtable entry with a warm loop
        // still merges via `merge_parameterized`.
        let mut big_loop_src = String::new();
        for k in 0..3 {
            big_loop_src += &format!(
                r#"func @big_scan{k}(i64) -> i64 local {{
block0(n: i64):
  off = iconst.i64 {}
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  v0 = imul acc, off
"#,
                3 + 7 * k
            );
            for j in 1..130 {
                big_loop_src += &format!("  v{j} = iadd v{}, i\n", j - 1);
            }
            big_loop_src += "  ni = iadd i, one\n  jump block1(ni, v129)\nblock3:\n  return acc\n}\n";
        }
        big_loop_src += "data @table local rodata align 8 zero 24 reloc 0 @big_scan0 reloc 8 @big_scan1 reloc 16 @big_scan2\n";
        big_loop_src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(n: i64):
  t = symbol_addr @table
  p0 = load.i64 t
  p1 = load.i64 t+8
  p2 = load.i64 t+16
  r0 = call_indirect sig0, p0(n)
  r1 = call_indirect sig0, p1(n)
  r2 = call_indirect sig0, p2(n)
  s0 = iadd r0, r1
  s1 = iadd s0, r2
  return s1
}
"#;
        let mut m = forge_ir::parse::parse_module(&big_loop_src).unwrap();
        m.decls.whole_program = true;
        let f0 = m.body(m.decls.func_by_name("big_scan0").unwrap()).unwrap();
        assert!(f0.insts.len() > MAX_HOT_PARAM_LOOP_INSTS);
        let before = Interpreter::new(&m).call("driver", &[Val::i64(4)]).unwrap();
        assert!(merge_parameterized(&mut m), "large loop vtable body should still param-merge:\n{m}");
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(4)]).unwrap(), before);

        // 3) Medium (<= MAX_HOT_PARAM_LOOP_INSTS) loop-bearing vtable entry whose
        // differing constant is only used outside the loop still merges.
        let mut outside_const_src = String::new();
        for k in 0..3 {
            outside_const_src += &format!(
                r#"func @tag_loop{k}(i64) -> i64 local {{
block0(n: i64):
  tag = iconst.i64 {}
  zero = iconst.i64 0
  one = iconst.i64 1
  step = iconst.i64 5
  jump block1(zero, tag)
block1(i: i64, acc: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  v0 = imul acc, step
  v1 = iadd v0, i
  v2 = bxor v1, acc
  v3 = iadd v2, v0
  v4 = imul v3, step
  v5 = iadd v4, i
  v6 = bxor v5, v1
  v7 = iadd v6, v2
  v8 = iadd v7, v3
  v9 = iadd v8, v4
  ni = iadd i, one
  jump block1(ni, v9)
block3:
  res = iadd acc, tag
  return res
}}
"#,
                11 + 13 * k
            );
        }
        outside_const_src += "data @table local rodata align 8 zero 24 reloc 0 @tag_loop0 reloc 8 @tag_loop1 reloc 16 @tag_loop2\n";
        outside_const_src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(n: i64):
  t = symbol_addr @table
  p0 = load.i64 t
  p1 = load.i64 t+8
  p2 = load.i64 t+16
  r0 = call_indirect sig0, p0(n)
  r1 = call_indirect sig0, p1(n)
  r2 = call_indirect sig0, p2(n)
  s0 = iadd r0, r1
  s1 = iadd s0, r2
  return s1
}
"#;
        let mut m = forge_ir::parse::parse_module(&outside_const_src).unwrap();
        m.decls.whole_program = true;
        let f0 = m.body(m.decls.func_by_name("tag_loop0").unwrap()).unwrap();
        assert!(f0.insts.len() <= MAX_HOT_PARAM_LOOP_INSTS);
        let before = Interpreter::new(&m).call("driver", &[Val::i64(4)]).unwrap();
        assert!(
            merge_parameterized(&mut m),
            "loop vtable entry differing only in outside-loop constant should still merge:\n{m}"
        );
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(Interpreter::new(&m).call("driver", &[Val::i64(4)]).unwrap(), before);
    }

    #[test]
    fn large_warm_atomic_drop_glue_and_vtable_entries_merge_above_caps() {
        // 1) Large (> MAX_HOT_DROP_ATOMIC_INSTS) warm atomic-RMW `drop_glue`
        // merges via `merge_shared_callees` instead of duplicating multi-KB bodies.
        let mut drop_src = String::from("decl @sink(i64) -> i64 import nounwind\n");
        for k in 0..2 {
            drop_src += &format!(
                "func @slow{k}(i64) -> i64 local cold noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                k + 10
            );
            drop_src += &format!(
                "func @cont{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                k + 20
            );
        }
        for k in 0..2 {
            drop_src += &format!(
                r#"func @big_drop{k}(ptr, i64) -> i64 local dropglue {{
block0(rc: ptr, x: i64):
  one = iconst.i64 1
  old = atomic_rmw.i64 sub acqrel rc, one
  is_last = icmp eq old, one
  v0 = iadd x, old
"#
            );
            for j in 1..65 {
                drop_src += &format!("  v{j} = iadd v{}, x\n", j - 1);
            }
            drop_src += &format!(
                r#"  brif is_last, block1, block2(v64)
block1: cold
  s = call @slow{k}(v64)
  jump block2(s)
block2(acc: i64):
  r = call @cont{k}(acc)
  return r
}}
"#
            );
        }
        drop_src += r#"func @driver(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64):
  p = stack_addr ss0
  two = iconst.i64 2
  store two, p
  a = call @big_drop0(p, x)
  b = call @big_drop1(p, a)
  return b
}
"#;
        let eval = |m: &Module, x: i64| {
            let mut interp = Interpreter::new(m);
            interp.register_host("sink", |_, args| Ok(args.to_vec()));
            interp.call("driver", &[Val::i64(x)]).unwrap()
        };
        let mut m = forge_ir::parse::parse_module(&drop_src).unwrap();
        m.decls.whole_program = true;
        assert!(m.body(m.decls.func_by_name("big_drop0").unwrap()).unwrap().insts.len() > MAX_HOT_DROP_ATOMIC_INSTS);
        let before = eval(&m, 7);
        run_sized(&mut m, 0);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(shared_callee_helpers(&m), 1, "large atomic drop_glue should merge above cap:\n{m}");
        assert_eq!(eval(&m, 7), before);

        // 2) Large (> MAX_HOT_SHARED_TABLE_INSTS) non-cold vtable entry merges
        // differing calls outside loops, but still keeps differing direct calls
        // inside a warm loop direct (never turning loop calls into call_indirect).
        let make_large_vtable = |in_loop: bool| {
            let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
            for k in 0..2 {
                src += &format!(
                    "func @inner{k}(i64) -> i64 local noinline {{\nblock0(x: i64):\n  c = iconst.i64 {}\n  y = iadd x, c\n  z = call @sink(y)\n  return z\n}}\n",
                    k + 3
                );
            }
            for k in 0..2 {
                if !in_loop {
                    src += &format!("func @vt{k}(i64) -> i64 local {{\nblock0(v0: i64):\n");
                    for j in 1..55 {
                        src += &format!("  v{j} = iadd v{}, v0\n", j - 1);
                    }
                    src += &format!("  r = call @inner{k}(v54)\n  return r\n}}\n");
                } else {
                    src += &format!(
                        r#"func @vt{k}(i64) -> i64 local {{
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, n)
block1(i: i64, acc: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  v0 = iadd acc, i
"#
                    );
                    for j in 1..50 {
                        src += &format!("  v{j} = iadd v{}, i\n", j - 1);
                    }
                    src += &format!(
                        "  step = call @inner{k}(v49)\n  ni = iadd i, one\n  jump block1(ni, step)\nblock3:\n  return acc\n}}\n"
                    );
                }
            }
            src += "data @vtable local rodata align 8 zero 16 reloc 0 @vt0 reloc 8 @vt1\n";
            src += r#"func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  t = symbol_addr @vtable
  p0 = load.i64 t
  p1 = load.i64 t+8
  r0 = call_indirect sig0, p0(x)
  r1 = call_indirect sig0, p1(r0)
  return r1
}
"#;
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            m
        };

        let mut straight = make_large_vtable(false);
        assert!(straight.body(straight.decls.func_by_name("vt0").unwrap()).unwrap().insts.len() > MAX_HOT_SHARED_TABLE_INSTS);
        let sb = eval(&straight, 5);
        run_sized(&mut straight, 0);
        forge_ir::verify::verify_module(&straight).unwrap();
        assert_eq!(shared_callee_helpers(&straight), 1, "large loop-free vtable entry should merge:\n{straight}");
        assert_eq!(eval(&straight, 5), sb);

        let mut looped = make_large_vtable(true);
        assert!(looped.body(looped.decls.func_by_name("vt0").unwrap()).unwrap().insts.len() > MAX_HOT_SHARED_TABLE_INSTS);
        let lb = eval(&looped, 3);
        run_sized(&mut looped, 0);
        forge_ir::verify::verify_module(&looped).unwrap();
        assert_eq!(
            shared_callee_helpers(&looped),
            0,
            "large non-cold vtable entry must still keep differing loop calls direct:\n{looped}"
        );
        assert_eq!(eval(&looped, 3), lb);
    }

    #[test]
    fn direct_duplicates_merge_across_different_pgo_counts_and_sum_counts() {
        let eval = |m: &Module, x: i64| Interpreter::new(m).call("driver", &[Val::i64(x)]).unwrap();

        // Subcase 1: identical block order, different entry and block counts.
        let same_order_src = r#"
func @a(i64) -> i64 local {
block0(x: i64):
  c0 = iconst.i64 5
  cond = icmp sgt x, c0
  brif cond, block1, block2
block1:
  r1 = imul x, c0
  return r1
block2:
  r2 = iadd x, c0
  return r2
}
func @b(i64) -> i64 local {
block0(x: i64):
  c0 = iconst.i64 5
  cond = icmp sgt x, c0
  brif cond, block1, block2
block1:
  r1 = imul x, c0
  return r1
block2:
  r2 = iadd x, c0
  return r2
}
func @driver(i64) -> i64 export {
block0(x: i64):
  p = call @a(x)
  q = call @b(x)
  s = iadd p, q
  return s
}
"#;
        for pre_late in [true, false] {
            let mut m = forge_ir::parse::parse_module(same_order_src).unwrap();
            m.decls.whole_program = true;
            let a = m.decls.func_by_name("a").unwrap();
            let b = m.decls.func_by_name("b").unwrap();
            {
                let fa = m.bodies[a.index()].as_mut().unwrap();
                fa.pgo_entry_count = Some(700);
                fa.pgo_block_counts = vec![700, 600, 100];
                let fb = m.bodies[b.index()].as_mut().unwrap();
                fb.pgo_entry_count = Some(300);
                fb.pgo_block_counts = vec![300, 50, 250];
                fb.blocks[2].pgo_trust = PgoTrust::Guess;
                m.bodies[a.index()].as_mut().unwrap().blocks[1].pgo_trust = PgoTrust::Rounded;
            }
            let before = [0, 5, 9].map(|x| eval(&m, x));
            if pre_late {
                merge_direct_duplicates_pre_late(&mut m);
            } else {
                merge_direct_duplicates(&mut m);
            }
            forge_ir::verify::verify_module(&m).unwrap();
            let surviving: Vec<_> = [a, b].into_iter().filter(|&id| m.body(id).is_some()).collect();
            assert_eq!(surviving.len(), 1, "pre_late={pre_late}: duplicates should merge:\n{m}");
            let rep = m.body(surviving[0]).unwrap();
            assert_eq!(rep.pgo_entry_count, Some(1000), "pre_late={pre_late}");
            assert_eq!(rep.pgo_block_counts, vec![1000, 650, 350], "pre_late={pre_late}");
            let trust: Vec<_> = rep.blocks.iter().map(|b| b.pgo_trust).collect();
            assert_eq!(trust, [PgoTrust::Exact, PgoTrust::Rounded, PgoTrust::Guess], "pre_late={pre_late}");
            assert_eq!([0, 5, 9].map(|x| eval(&m, x)), before);
        }

        // Subcase 2: structurally identical CFGs with genuinely swapped `Block` IDs
        // (`Block(1)` = else, `Block(2)` = then in `@b`, after `compact`, while
        // `@a` has `Block(1)` = then, `Block(2)` = else). Counts must map by CFG
        // block, never by raw `Block::index()`.
        for (a_hotter, pre_late) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut m = forge_ir::parse::parse_module(same_order_src).unwrap();
            m.decls.whole_program = true;
            let a = m.decls.func_by_name("a").unwrap();
            let b = m.decls.func_by_name("b").unwrap();
            // Swap `b`'s block layout (`[entry, else, then]`) and compact so
            // `b` has `Block(1) = else` and `Block(2) = then` (`brif cond, block2, block1`).
            {
                let fb = m.bodies[b.index()].as_mut().unwrap();
                fb.layout.swap(1, 2);
                crate::compact::compact(fb);
                let term = fb.terminator(fb.entry_block().unwrap()).unwrap();
                let InstData::Brif { then_dest, else_dest, .. } = *fb.inst(term) else {
                    panic!("expected brif");
                };
                assert_eq!(else_dest.block, Block::new(1));
                assert_eq!(then_dest.block, Block::new(2));
            }
            if a_hotter {
                let fa = m.bodies[a.index()].as_mut().unwrap();
                fa.pgo_entry_count = Some(700);
                fa.pgo_block_counts = vec![700, 600, 100]; // entry=700, then=600, else=100
                let fb = m.bodies[b.index()].as_mut().unwrap();
                fb.pgo_entry_count = Some(300);
                fb.pgo_block_counts = vec![300, 250, 50]; // entry=300, else=250, then=50
            } else {
                let fa = m.bodies[a.index()].as_mut().unwrap();
                fa.pgo_entry_count = Some(300);
                fa.pgo_block_counts = vec![300, 50, 250]; // entry=300, then=50, else=250
                let fb = m.bodies[b.index()].as_mut().unwrap();
                fb.pgo_entry_count = Some(700);
                fb.pgo_block_counts = vec![700, 100, 600]; // entry=700, else=100, then=600
            }
            let before = [0, 5, 9].map(|x| eval(&m, x));
            if pre_late {
                merge_direct_duplicates_pre_late(&mut m);
            } else {
                merge_direct_duplicates(&mut m);
            }
            forge_ir::verify::verify_module(&m).unwrap();
            let surviving: Vec<_> = [a, b].into_iter().filter(|&id| m.body(id).is_some()).collect();
            assert_eq!(surviving.len(), 1, "a_hotter={a_hotter} pre_late={pre_late}:\n{m}");
            let rep_id = surviving[0];
            let rep = m.body(rep_id).unwrap();
            assert_eq!(rep.pgo_entry_count, Some(1000));
            if rep_id == a {
                // @a: block0=entry, block1=then(600+50=650), block2=else(100+250=350)
                assert_eq!(rep.pgo_block_counts, vec![1000, 650, 350]);
            } else {
                // @b: block0=entry, block1=else(100+250=350), block2=then(600+50=650)
                assert_eq!(rep.pgo_block_counts, vec![1000, 350, 650]);
            }
            assert_eq!([0, 5, 9].map(|x| eval(&m, x)), before);
        }

        // Subcase 3: saturating arithmetic clamps block counts at `PGO_COUNT_MAX`
        // (never colliding with `PGO_COUNT_UNKNOWN`) and handles `Some + None`.
        {
            let mut m = forge_ir::parse::parse_module(same_order_src).unwrap();
            m.decls.whole_program = true;
            let a = m.decls.func_by_name("a").unwrap();
            let b = m.decls.func_by_name("b").unwrap();
            let fa = m.bodies[a.index()].as_mut().unwrap();
            fa.pgo_entry_count = Some(u64::MAX - 5);
            fa.pgo_block_counts = vec![crate::pgo::PGO_COUNT_MAX - 5, 10, 0];
            let fb = m.bodies[b.index()].as_mut().unwrap();
            fb.pgo_entry_count = Some(100);
            fb.pgo_block_counts = vec![100, 20, 0];
            merge_direct_duplicates_pre_late(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            let rep_id = [a, b].into_iter().find(|&id| m.body(id).is_some()).unwrap();
            let rep = m.body(rep_id).unwrap();
            assert_eq!(rep.pgo_entry_count, Some(u64::MAX));
            assert_eq!(rep.pgo_block_counts, vec![crate::pgo::PGO_COUNT_MAX, 30, 0]);
            assert_ne!(rep.pgo_block_counts[0], crate::pgo::PGO_COUNT_UNKNOWN);
        }
        {
            let mut m = forge_ir::parse::parse_module(same_order_src).unwrap();
            m.decls.whole_program = true;
            let a = m.decls.func_by_name("a").unwrap();
            let b = m.decls.func_by_name("b").unwrap();
            // @a has None, @b has Some with swapped block order (`Block(1)=else, Block(2)=then`).
            let fb = m.bodies[b.index()].as_mut().unwrap();
            fb.layout.swap(1, 2);
            crate::compact::compact(fb);
            fb.pgo_entry_count = Some(400);
            fb.pgo_block_counts = vec![400, 120, 280];
            fb.blocks[1].pgo_trust = PgoTrust::Guess;
            merge_direct_duplicates_pre_late(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            let rep_id = [a, b].into_iter().find(|&id| m.body(id).is_some()).unwrap();
            let rep = m.body(rep_id).unwrap();
            assert_eq!(rep.pgo_entry_count, Some(400));
            if rep_id == b {
                assert_eq!(rep.pgo_block_counts, vec![400, 120, 280]);
            } else {
                assert_eq!(rep.pgo_block_counts, vec![400, 280, 120]);
            }
            for (b, &count) in rep.blocks.iter().zip(&rep.pgo_block_counts) {
                assert_eq!(b.pgo_trust == PgoTrust::Guess, count == 120);
            }
        }
    }

    #[test]
    fn hot_and_cold_identical_duplicates_merge_before_pgo_split_and_stay_hot() {
        let build_module = |whole_program: bool, cold_addr_taken: bool| {
            let mut src = String::from("decl @sink(i64) -> i64 import nounwind\n");
            // Two identical functions whose `block1` has > 12 instructions so
            // `pgo_split` splits it when zero-count inside a hot function, and
            // whose total size + external calls prevent inlining into `@driver`.
            for name in ["f_cold", "f_hot"] {
                src += &format!(
                    r#"
func @{name}(i64) -> i64 local {{
block0(x: i64):
  z = iconst.i64 0
  cond = icmp eq x, z
  brif cond, block1, block2
block1:
  c1 = iconst.i64 17
  t0 = call @sink(x)
  t1 = iadd t0, c1
  t2 = imul t1, c1
  t3 = call @sink(t2)
  t4 = bxor t3, t1
  t5 = iadd t4, c1
  t6 = imul t5, t2
  t7 = call @sink(t6)
  t8 = iadd t7, t4
  t9 = imul t8, c1
  t10 = bxor t9, t6
  t11 = iadd t10, t8
  return t11
block2:
  c2 = iconst.i64 31
  h0 = call @sink(x)
  h1 = iadd h0, c2
  h2 = imul h1, c2
  h3 = call @sink(h2)
  h4 = iadd h3, h1
  h5 = bxor h4, h2
  h6 = iadd h5, c2
  h7 = imul h6, h1
  h8 = call @sink(h7)
  h9 = iadd h8, h5
  return h9
}}
"#
                );
            }
            // Call each helper from multiple call sites so the inliner keeps
            // them out-of-line in both whole-program and single-crate modes.
            if cold_addr_taken {
                src += "data @vtable export rodata align 8 zero 8 reloc 0 @f_cold\n";
                src += r#"
func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  vt = symbol_addr @vtable
  fp = load.i64 vt
  a = call_indirect sig0, fp(x)
  b0 = call @f_hot(x)
  b1 = call @f_hot(b0)
  b2 = call @f_hot(b1)
  b3 = call @f_hot(b2)
  c0 = call @f_cold(x)
  c1 = call @f_cold(c0)
  c2 = call @f_cold(c1)
  c3 = call @f_cold(c2)
  s0 = iadd a, b3
  s1 = iadd s0, c3
  return s1
}
"#;
            } else {
                src += r#"
func @driver(i64) -> i64 export {
block0(x: i64):
  a0 = call @f_cold(x)
  a1 = call @f_cold(a0)
  a2 = call @f_cold(a1)
  a3 = call @f_cold(a2)
  b0 = call @f_hot(x)
  b1 = call @f_hot(b0)
  b2 = call @f_hot(b1)
  b3 = call @f_hot(b2)
  s = iadd a3, b3
  return s
}
"#;
            }
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = whole_program;
            let f_cold = m.decls.func_by_name("f_cold").unwrap();
            let f_hot = m.decls.func_by_name("f_hot").unwrap();
            {
                let fc = m.bodies[f_cold.index()].as_mut().unwrap();
                fc.pgo_entry_count = Some(0);
                fc.pgo_block_counts = vec![0, 0, 0];
                let fh = m.bodies[f_hot.index()].as_mut().unwrap();
                fh.pgo_entry_count = Some(1000);
                fh.pgo_block_counts = vec![1000, 0, 1000];
            }
            m
        };
        let eval = |m: &Module, x: i64| {
            let mut interp = Interpreter::new(m);
            interp.register_host("sink", |_, args| Ok(vec![Val::i64(args[0].bits.wrapping_mul(3).wrapping_add(1) as i64)]));
            interp.call("driver", &[Val::i64(x)]).unwrap()
        };

        for (whole_program, cold_addr_taken, cold_pre_opt) in [
            (true, false, false),
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ] {
            let mut m = build_module(whole_program, cold_addr_taken);
            if cold_pre_opt {
                let f_cold = m.decls.func_by_name("f_cold").unwrap();
                m.bodies[f_cold.index()].as_mut().unwrap().pre_opt = true;
            }
            let before = [0, 7].map(|x| eval(&m, x));

            crate::optimize_module(&mut m, crate::OptLevel::O2);
            forge_ir::verify::verify_module(&m).unwrap();

            let f_cold = m.decls.func_by_name("f_cold").unwrap();
            let f_hot = m.decls.func_by_name("f_hot").unwrap();
            let surviving: Vec<_> = [f_cold, f_hot]
                .into_iter()
                .filter(|&id| m.body(id).is_some())
                .collect();
            assert_eq!(
                surviving.len(),
                1,
                "whole_program={whole_program} cold_addr_taken={cold_addr_taken} cold_pre_opt={cold_pre_opt}: expected merge before pgo_split:\n{m}"
            );
            let rep_id = surviving[0];
            if cold_addr_taken {
                assert_eq!(rep_id, f_cold, "address-taken f_cold must be representative");
            }
            let rep = m.body(rep_id).unwrap();
            assert_eq!(
                rep.pgo_entry_count,
                Some(1000),
                "surviving representative must stay hot (entry_count=1000)"
            );
            // Only one `.cold.` helper should be outlined for the single merged body.
            let cold_helpers = m
                .defined_funcs()
                .filter(|(id, _)| m.decls.func(*id).name.contains(".cold."))
                .count();
            assert_eq!(cold_helpers, 1, "expected 1 split cold helper:\n{m}");

            // Representative must remain in the hot partition of C3/HFSort layout.
            let c3 = crate::pgo::compute_c3_layout(&m);
            assert!(
                !c3.is_cold[rep_id.index()],
                "merged representative must stay hot in C3 layout (whole_program={whole_program}, cold_addr_taken={cold_addr_taken}, cold_pre_opt={cold_pre_opt})"
            );

            assert_eq!([0, 7].map(|x| eval(&m, x)), before);
        }
    }

    #[test]
    fn pgo_insensitive_direct_merge_still_respects_non_pgo_attributes() {
        let src = r#"
func @base(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 9
  y = iadd x, c
  return y
}
func @diff_opt_size(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 9
  y = iadd x, c
  return y
}
func @diff_cold(i64) -> i64 local cold {
block0(x: i64):
  c = iconst.i64 9
  y = iadd x, c
  return y
}
func @diff_features(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 9
  y = iadd x, c
  return y
}
func @diff_abi(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 9
  y = iadd x, c
  return y
}
func @diff_align(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 9
  y = iadd x, c
  return y
}
func @diff_body(i64) -> i64 local {
block0(x: i64):
  c = iconst.i64 11
  y = iadd x, c
  return y
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        m.decls.whole_program = true;
        let fid = |m: &Module, name: &str| m.decls.func_by_name(name).unwrap();
        let names = [
            "base",
            "diff_opt_size",
            "diff_cold",
            "diff_features",
            "diff_abi",
            "diff_align",
            "diff_body",
        ];
        for (i, name) in names.iter().enumerate() {
            let id = fid(&m, name);
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some((i as u64 + 1) * 100);
            f.pgo_block_counts = vec![(i as u64 + 1) * 100];
        }
        let opt_size_id = fid(&m, "diff_opt_size");
        m.bodies[opt_size_id.index()].as_mut().unwrap().opt_size = OptSize::Size;
        let feat_id = fid(&m, "diff_features");
        m.decls.funcs[feat_id.index()].target_features = TargetFeatures::new(vec!["avx2".into()]);
        let abi_id = fid(&m, "diff_abi");
        m.decls.funcs[abi_id.index()].sig.call_conv = CallConv::Win64;
        m.bodies[abi_id.index()].as_mut().unwrap().sig.call_conv = CallConv::Win64;
        let align_id = fid(&m, "diff_align");
        m.decls.funcs[align_id.index()].align = 64;

        let before_count = m.defined_funcs().count();
        merge_direct_duplicates_pre_late(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(
            m.defined_funcs().count(),
            before_count,
            "non-PGO attribute/body differences must still prevent pre-late merge:\n{m}"
        );

        // Post-late merge ignores `opt_size` (late pipeline already ran), so
        // only `diff_opt_size` may fold with `base`; all other differences stay apart.
        merge_direct_duplicates(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.defined_funcs().count(), before_count - 1, "{m}");
        for kept in ["diff_cold", "diff_features", "diff_abi", "diff_align", "diff_body"] {
            assert!(
                m.body(fid(&m, kept)).is_some(),
                "{kept} must not merge with base:\n{m}"
            );
        }
    }

    #[test]
    fn pgo_coarse_bucketing_skips_canonical_clones_for_singletons() {
        let mut src = String::new();
        // Two identical candidates (dup_b will have swapped block IDs).
        for name in ["dup_a", "dup_b"] {
            src += &format!(
                r#"
func @{name}(i64) -> i64 local {{
block0(x: i64):
  c0 = iconst.i64 5
  cond = icmp sgt x, c0
  brif cond, block1, block2
block1:
  r1 = imul x, c0
  return r1
block2:
  r2 = iadd x, c0
  return r2
}}
"#
            );
        }
        // Ten unique singleton candidates whose layouts will also be permuted
        // out of DFS order so `canonicalize_for_merge` would clone every one
        // of them if coarse pre-bucketing did not filter singletons first.
        for i in 0..10 {
            let k = 100 + i;
            src += &format!(
                r#"
func @uniq_{i}(i64) -> i64 local {{
block0(x: i64):
  c0 = iconst.i64 {k}
  cond = icmp sgt x, c0
  brif cond, block1, block2
block1:
  r1 = imul x, c0
  return r1
block2:
  r2 = iadd x, c0
  return r2
}}
"#
            );
        }
        src += r#"
func @driver(i64) -> i64 export {
block0(x: i64):
  a = call @dup_a(x)
  b = call @dup_b(x)
  s = iadd a, b
  return s
}
"#;
        for pre_late in [true, false] {
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            m.decls.whole_program = true;
            let dup_a = m.decls.func_by_name("dup_a").unwrap();
            let dup_b = m.decls.func_by_name("dup_b").unwrap();
            {
                let fa = m.bodies[dup_a.index()].as_mut().unwrap();
                fa.pgo_entry_count = Some(600);
                fa.pgo_block_counts = vec![600, 500, 100];
                let fb = m.bodies[dup_b.index()].as_mut().unwrap();
                fb.layout.swap(1, 2);
                crate::compact::compact(fb);
                fb.pgo_entry_count = Some(400);
                fb.pgo_block_counts = vec![400, 350, 50]; // entry=400, else=350, then=50
            }
            for i in 0..10 {
                let id = m.decls.func_by_name(&format!("uniq_{i}")).unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                f.layout.swap(1, 2);
                crate::compact::compact(f);
                f.pgo_entry_count = Some(10 + i as u64);
                f.pgo_block_counts = vec![10 + i as u64, 5, 5 + i as u64];
            }

            CANON_CLONE_COUNT.with(|c| c.set(0));
            if pre_late {
                merge_direct_duplicates_pre_late(&mut m);
            } else {
                merge_direct_duplicates(&mut m);
            }
            let clones = CANON_CLONE_COUNT.with(|c| c.get());
            forge_ir::verify::verify_module(&m).unwrap();

            assert_eq!(
                clones, 1,
                "pre_late={pre_late}: only non-identity member of multi-member coarse bucket (dup_b) may clone"
            );
            assert!(m.body(dup_a).is_some());
            assert!(m.body(dup_b).is_none());
            let rep = m.body(dup_a).unwrap();
            assert_eq!(rep.pgo_entry_count, Some(1000));
            assert_eq!(rep.pgo_block_counts, vec![1000, 550, 450]);
            for i in 0..10 {
                let id = m.decls.func_by_name(&format!("uniq_{i}")).unwrap();
                assert!(m.body(id).is_some(), "uniq_{i} must remain unmerged");
            }
        }
    }

    #[test]
    fn pgo_merge_preserves_trap_cold_flags_and_fast_opt_size() {
        // Subcase 1: a block marked cold in every member (such as a trap or
        // landing-pad block) must stay cold even with a non-zero combined PGO
        // count, while a block cold in only one member becomes warm.
        let trap_src = r#"
func @t0(i64) -> i64 local {
block0(x: i64):
  z = iconst.i64 0
  c = icmp eq x, z
  brif c, block1, block2
block1:
  trap 1
block2:
  r = iadd x, x
  return r
}
func @t1(i64) -> i64 local {
block0(x: i64):
  z = iconst.i64 0
  c = icmp eq x, z
  brif c, block1, block2
block1:
  trap 1
block2:
  r = iadd x, x
  return r
}
func @driver(i64) -> i64 export {
block0(x: i64):
  a = call @t0(x)
  b = call @t1(a)
  return b
}
"#;
        {
            let mut m = forge_ir::parse::parse_module(trap_src).unwrap();
            m.decls.whole_program = true;
            let t0 = m.decls.func_by_name("t0").unwrap();
            let t1 = m.decls.func_by_name("t1").unwrap();
            {
                let f0 = m.bodies[t0.index()].as_mut().unwrap();
                f0.blocks[1].cold = true;
                f0.blocks[2].cold = true;
                f0.pgo_entry_count = Some(1000);
                f0.pgo_block_counts = vec![1000, 5, 995];
                let f1 = m.bodies[t1.index()].as_mut().unwrap();
                f1.blocks[1].cold = true;
                f1.blocks[2].cold = false;
                f1.pgo_entry_count = Some(200);
                f1.pgo_block_counts = vec![200, 3, 197];
            }
            merge_direct_duplicates(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            let rep = m.body(t0).unwrap();
            assert!(m.body(t1).is_none());
            assert_eq!(rep.pgo_block_counts, vec![1200, 8, 1192]);
            assert!(
                rep.blocks[1].cold,
                "trap block marked cold in every member must stay cold even with count > 0"
            );
            assert!(
                !rep.blocks[2].cold,
                "block warm in a member with count > 0 should not stay cold"
            );
        }

        // Subcase 2: a cold address-taken `-Oz` (`MinSize`) duplicate merging
        // with a hot O2 (`OptSize::None`) peer before `pgo_split` must not
        // leave the surviving representative as `MinSize` (which would block
        // `pgo_split` and downgrade hot codegen).
        let mut oz_src = String::from("decl @sink(i64) -> i64 import nounwind\n");
        for name in ["f_cold_oz", "f_hot_o2"] {
            oz_src += &format!(
                r#"
func @{name}(i64) -> i64 local {{
block0(x: i64):
  z = iconst.i64 0
  cond = icmp eq x, z
  brif cond, block1, block2
block1:
  c1 = iconst.i64 17
  t0 = call @sink(x)
  t1 = iadd t0, c1
  t2 = imul t1, c1
  t3 = call @sink(t2)
  t4 = bxor t3, t1
  t5 = iadd t4, c1
  t6 = imul t5, t2
  t7 = call @sink(t6)
  t8 = iadd t7, t4
  t9 = imul t8, c1
  t10 = bxor t9, t6
  t11 = iadd t10, t8
  return t11
block2:
  c2 = iconst.i64 31
  h0 = call @sink(x)
  h1 = iadd h0, c2
  h2 = imul h1, c2
  h3 = call @sink(h2)
  h4 = iadd h3, h1
  h5 = bxor h4, h2
  h6 = iadd h5, c2
  h7 = imul h6, h1
  h8 = call @sink(h7)
  h9 = iadd h8, h5
  return h9
}}
"#
            );
        }
        oz_src += "data @vtable export rodata align 8 zero 8 reloc 0 @f_cold_oz\n";
        oz_src += r#"
func @driver(i64) -> i64 export {
  sig0 = (i64) -> i64
block0(x: i64):
  vt = symbol_addr @vtable
  fp = load.i64 vt
  a = call_indirect sig0, fp(x)
  b0 = call @f_hot_o2(x)
  b1 = call @f_hot_o2(b0)
  b2 = call @f_hot_o2(b1)
  b3 = call @f_hot_o2(b2)
  c0 = call @f_cold_oz(x)
  c1 = call @f_cold_oz(c0)
  c2 = call @f_cold_oz(c1)
  c3 = call @f_cold_oz(c2)
  s0 = iadd a, b3
  s1 = iadd s0, c3
  return s1
}
"#;
        let mut m = forge_ir::parse::parse_module(&oz_src).unwrap();
        m.decls.whole_program = true;
        let f_cold_oz = m.decls.func_by_name("f_cold_oz").unwrap();
        let f_hot_o2 = m.decls.func_by_name("f_hot_o2").unwrap();
        {
            let fc = m.bodies[f_cold_oz.index()].as_mut().unwrap();
            fc.opt_size = OptSize::MinSize;
            fc.pgo_entry_count = Some(0);
            fc.pgo_block_counts = vec![0, 0, 0];
            let fh = m.bodies[f_hot_o2.index()].as_mut().unwrap();
            fh.opt_size = OptSize::None;
            fh.pgo_entry_count = Some(1000);
            fh.pgo_block_counts = vec![1000, 0, 1000];
        }
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();

        assert!(m.body(f_cold_oz).is_some(), "address-taken f_cold_oz must be representative");
        assert!(m.body(f_hot_o2).is_none(), "f_hot_o2 should fold into f_cold_oz before pgo_split:\n{m}");
        let rep = m.body(f_cold_oz).unwrap();
        assert_eq!(rep.opt_size, OptSize::None, "hot O2 peer must upgrade rep.opt_size from MinSize");
        assert_eq!(rep.pgo_entry_count, Some(1000));
        let cold_helpers = m
            .defined_funcs()
            .filter(|(id, _)| m.decls.func(*id).name.contains(".cold."))
            .count();
        assert_eq!(cold_helpers, 1, "upgraded representative should still split via pgo_split:\n{m}");
        let c3 = crate::pgo::compute_c3_layout(&m);
        assert!(!c3.is_cold[f_cold_oz.index()]);
    }

    /// A function added in front moves every ID. The helpers that merging
    /// makes keep their names, which caches see.
    #[test]
    fn merged_helper_names_do_not_depend_on_function_ids() {
        let mut ops = String::new();
        for i in 0..42 {
            let _ = std::fmt::Write::write_fmt(&mut ops, format_args!("  v{} = iadd v{i}, k\n", i + 1));
        }
        let helpers = |pad: bool| {
            let mut ir = String::new();
            if pad {
                ir.push_str("func @pad() export {\nblock0:\n  return\n}\n");
            }
            ir += &format!(
                r#"
data @vtable_param local rodata align 8 zero 16 reloc 0 @p_a reloc 8 @p_b
decl @leaf_a(i64) -> i64 import
decl @leaf_b(i64) -> i64 import
func @p_a(i64) -> i64 local {{
  opt_size z
block0(v0: i64):
  k = iconst.i64 11
{ops}  return v42
}}
func @p_b(i64) -> i64 local {{
  opt_size z
block0(v0: i64):
  k = iconst.i64 13
{ops}  return v42
}}
func @s_a(i64) -> i64 local {{
  opt_size z
block0(v0: i64):
  k = iconst.i64 3
{ops}  r = call @leaf_a(v42)
  return r
}}
func @s_b(i64) -> i64 local {{
  opt_size z
block0(v0: i64):
  k = iconst.i64 3
{ops}  r = call @leaf_b(v42)
  return r
}}
func @driver(i64) -> i64 export {{
block0(x: i64):
  a = call @s_a(x)
  b = call @s_b(a)
  return b
}}
func @use_param() -> ptr export {{
block0:
  p = symbol_addr @vtable_param
  return p
}}
"#
            );
            let mut m = forge_ir::parse::parse_module(&ir).unwrap();
            m.decls.whole_program = true;
            run_sized(&mut m, 0);
            forge_ir::verify::verify_module(&m).unwrap();
            let mut names: Vec<(String, u32)> = m
                .defined_funcs()
                .map(|(id, _)| (m.decls.func(id).name.clone(), id.0))
                .filter(|(name, _)| name.starts_with("forge."))
                .collect();
            names.sort();
            names
        };
        let (before, after) = (helpers(false), helpers(true));
        assert!(before.iter().any(|(n, _)| n.starts_with("forge.param.")), "{before:?}");
        assert!(before.iter().any(|(n, _)| n.starts_with("forge.shared.")), "{before:?}");
        let names = |h: &[(String, u32)]| h.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        assert_eq!(names(&before), names(&after));
        assert_ne!(before, after, "the IDs move");
    }

    #[test]
    fn merged_helpers_and_thunks_preserve_opt_size_and_opt_cap() {
        // 1. Parameterized merge with escaping vtable entries under size_level = 0
        //    (mixed-profile Default policy): both `forge.param.*` and member thunks
        //    keep `opt_cap = 2` and `opt_size = MinSize`.
        let mut param_ops = String::new();
        for i in 0..20 {
            let _ = std::fmt::Write::write_fmt(&mut param_ops, format_args!("  v{} = iadd v{i}, c\n", i + 1));
        }
        let mut m_param = forge_ir::parse::parse_module(&format!(
            r#"
data @vtable_param local rodata align 8 zero 16 reloc 0 @p_a reloc 8 @p_b
func @p_a(i64) -> i64 local {{
  opt_cap 2
  opt_size z
block0(v0: i64):
  c = iconst.i64 11
{param_ops}  return v20
}}
func @p_b(i64) -> i64 local {{
  opt_cap 2
  opt_size z
block0(v0: i64):
  c = iconst.i64 13
{param_ops}  return v20
}}
func @use_param() -> ptr export {{
block0:
  p = symbol_addr @vtable_param
  return p
}}
"#
        ))
        .unwrap();
        m_param.decls.whole_program = true;
        run_sized(&mut m_param, 0);
        forge_ir::verify::verify_module(&m_param).unwrap();
        let param_helper = m_param
            .defined_funcs()
            .find(|(id, _)| m_param.decls.func(*id).name.starts_with("forge.param."))
            .map(|(_, f)| (f.opt_cap, f.opt_size))
            .expect("expected parameterized merge helper");
        assert_eq!(param_helper, (2, OptSize::MinSize));
        for name in ["p_a", "p_b"] {
            let f = m_param.body(m_param.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!((f.opt_cap, f.opt_size), (2, OptSize::MinSize), "param thunk {name} lost opt_size/opt_cap");
        }

        // 2. Shared-callee merge under size_level = 0 (mixed-profile Default policy):
        //    both `forge.shared.*` and member thunks keep `opt_cap = 2` and `opt_size = MinSize`.
        let mut shared_ops = String::new();
        for i in 0..42 {
            let _ = std::fmt::Write::write_fmt(&mut shared_ops, format_args!("  v{} = iadd v{i}, k\n", i + 1));
        }
        let mut m_shared = forge_ir::parse::parse_module(&format!(
            r#"
decl @leaf_a(i64) -> i64 import
decl @leaf_b(i64) -> i64 import
func @s_a(i64) -> i64 local {{
  opt_cap 2
  opt_size z
block0(v0: i64):
  k = iconst.i64 3
{shared_ops}  r = call @leaf_a(v42)
  return r
}}
func @s_b(i64) -> i64 local {{
  opt_cap 2
  opt_size z
block0(v0: i64):
  k = iconst.i64 3
{shared_ops}  r = call @leaf_b(v42)
  return r
}}
func @driver(i64) -> i64 export {{
block0(x: i64):
  a = call @s_a(x)
  b = call @s_b(a)
  return b
}}
"#
        ))
        .unwrap();
        m_shared.decls.whole_program = true;
        run_sized(&mut m_shared, 0);
        forge_ir::verify::verify_module(&m_shared).unwrap();
        let shared_helper = m_shared
            .defined_funcs()
            .find(|(id, _)| m_shared.decls.func(*id).name.starts_with("forge.shared."))
            .map(|(_, f)| (f.opt_cap, f.opt_size))
            .expect("expected shared-callee merge helper");
        assert_eq!(shared_helper, (2, OptSize::MinSize));
        for name in ["s_a", "s_b"] {
            let f = m_shared.body(m_shared.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!((f.opt_cap, f.opt_size), (2, OptSize::MinSize), "shared thunk {name} lost opt_size/opt_cap");
        }
    }
}
