//! Merge equivalent local monomorphizations, on compact, numbered SSA.
//! In whole-program O2+ builds `merge_direct_duplicates_pre_late` merges
//! direct duplicates before `argfacts` and the late per-function pipeline,
//! keeping only bodies whose `opt_cap`, argument facts and PGO counts agree,
//! so duplicates are optimized and codegen'd once; `run_sized` merges them
//! again after that pipeline, where those facts no longer block a match.
//! `FORGE_NO_ICF` turns both off. Direct-only duplicates can share an entry
//! point. A body specialized on one callee can also be shared through
//! wrappers that bind that callee to an extra pointer argument (on wasm32
//! only a callee the module defines: [`bindable_callee`]). Bodies that
//! differ in a few constants or symbol addresses share one that takes them as
//! arguments. `FORGE_NO_PARAM_MERGE=1` turns off both kinds of shared body.
//! A function that leaves with a guaranteed tail call keeps its body
//! ([`MustTail`]).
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
#[derive(Clone, Copy)]
struct MustTail(Option<FuncId>);

impl MustTail {
    fn new(decls: &ModuleDecls) -> Self {
        Self(decls.func_by_name(forge_ir::wasm_intrinsic::MUSTTAIL).filter(|&id| decls.func(id).linkage == Linkage::Import))
    }

    /// Whether `f` holds a guaranteed tail call.
    fn in_body(self, f: &Function) -> bool {
        self.0.is_some_and(|marker| f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == marker)))
    }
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
    type DataKey<'a> = (&'a [u8], u32, SmallVec<[(u32, Symbol, i64); 4]>);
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
            let relocs: SmallVec<[(u32, Symbol, i64); 4]> = d
                .relocs
                .iter()
                .map(|r| {
                    let sym = match r.target {
                        Symbol::Data(t) => Symbol::Data(DataId::new(canon[t.index()] as usize)),
                        other => other,
                    };
                    (r.offset, sym, r.addend)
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
        && f.aarch64_fp16 == g.aarch64_fp16
        && f.stack_protector == g.stack_protector
        && f.insts.len() == g.insts.len()
        && f.values == g.values
        && f.results == g.results
        && f.pool == g.pool
        && f.layout == g.layout
        && f.blocks == g.blocks
        && f.sigs == g.sigs
        && f.slots == g.slots
        && f.switches == g.switches
}

fn same_pre_late_facts(f: &Function, g: &Function) -> bool {
    f.opt_cap == g.opt_cap
        && f.opt_size == g.opt_size
        && f.pre_opt == g.pre_opt
        && f.ro_args == g.ro_args
        && f.noalias_args == g.noalias_args
        && f.deref_args == g.deref_args
        && f.pgo_entry_count == g.pgo_entry_count
        && f.pgo_block_counts == g.pgo_block_counts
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
    (decl.nounwind, decl.noreturn, decl.drop_glue, decl.align).hash(&mut h);
    if pre_late {
        decl.cold.hash(&mut h);
    }
        decl.target_features.hash(&mut h);
    if pre_late {
        f.opt_cap.hash(&mut h);
        f.opt_size.hash(&mut h);
        f.ro_args.hash(&mut h);
        f.noalias_args.hash(&mut h);
        f.deref_args.hash(&mut h);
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

pub(crate) fn merge_direct_duplicates_pre_late(m: &mut Module) {
    merge_direct_duplicates_impl(m, true);
}

fn merge_direct_duplicates(m: &mut Module) {
    merge_direct_duplicates_impl(m, false);
}

fn merge_direct_duplicates_impl(m: &mut Module, pre_late: bool) {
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
    if addr_threads <= 1 {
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
    let whole = m.decls.whole_program;
    let personality = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"));
    let candidates: Vec<_> = m.defined_funcs().filter_map(|(id, f)| {
        let decl = m.decls.func(id);
        (decl.linkage == Linkage::Local
            && Some(id) != personality
            && decl.name != "rust_eh_personality"
            // Outside whole-program mode, keep individually named no-inline
            // and address-taken entries untouched. In whole-program mode,
            // identical cross-crate monomorphizations (including vtable /
            // drop_glue entries) join the bisimulation: direct calls rewrite to
            // the canonical representative, and address-taken duplicates shrink
            // to tiny forwarding thunks so their addresses stay distinct.
            && (whole || (!address_taken.contains(id.index()) && decl.inline != InlineHint::Never))
            && !decl.name.starts_with("__forge_")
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
    // Step 1: coarse structural partition ignoring which candidate callee a
    // direct call targets (fixed non-candidate callees stay exact).
    let nc = candidates.len();
    let threads = forge_ir::threads::limit().min(nc / 64 + 1);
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
    let all_same: Vec<u32> = is_cand.iter().map(|&c| if c { CAND_PLACEHOLDER } else { NOT_CAND }).collect();
    let mut class: Vec<u32> = vec![NOT_CAND; nf];
    let mut groups: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
    let mut buckets = FxHashMap::<u64, SmallVec<[u32; 1]>>::with_capacity_and_hasher(nc, Default::default());
    for (&id, h) in candidates.iter().zip(hashes) {
        let f = m.body(id).unwrap();
        let decl = m.decls.func(id);
        let bucket = buckets.entry(h).or_default();
        if let Some(&gid) = bucket.iter().find(|&&gid| {
            let rep = groups[gid as usize][0];
            let d = m.decls.func(rep);
            let g = m.body(rep).unwrap();
            // A body merged across different inline hints would hand the
            // call sites of a `never` function to an `always` one (inlined
            // by the late/tiny pass that runs after this merge), or lose an
            // `always` one to a `never` representative.
            (decl.nounwind, decl.noreturn, decl.drop_glue, decl.align, decl.inline) == (d.nounwind, d.noreturn, d.drop_glue, d.align, d.inline)
                && (!pre_late || decl.cold == d.cold)
                && decl.target_features == d.target_features
                && same_tables(f, g)
                && (!pre_late || same_pre_late_facts(f, g))
                && (whole || f.emit_order == g.emit_order)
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
    let mut multi: Vec<SmallVec<[FuncId; 2]>> = groups.into_iter().filter(|g| g.len() > 1).collect();
    if multi.is_empty() {
        return;
    }
    let mut next_class = nc as u32;
    // Pre-extract each non-singleton candidate's sequence of candidate callees
    // (guaranteed to align 1:1 across members of the same structural group).
    let mut callees: FxHashMap<FuncId, SmallVec<[FuncId; 4]>> = FxHashMap::default();
    for grp in &multi {
        for &id in grp {
            let f = m.body(id).unwrap();
            let list: SmallVec<[FuncId; 4]> = f
                .insts
                .iter()
                .filter_map(|d| match *d {
                    InstData::Call { callee, .. } if is_cand[callee.index()] => Some(callee),
                    _ => None,
                })
                .collect();
            callees.insert(id, list);
        }
    }
    // Step 2: partition refinement (bisimulation) to fixpoint. Handles
    // self-recursion, mutual recursion, and arbitrarily deep call chains.
    loop {
        let mut split_any = false;
        let mut next_multi: Vec<SmallVec<[FuncId; 2]>> = Vec::with_capacity(multi.len());
        let mut reclass: Vec<(FuncId, u32)> = Vec::new();
        for grp in multi {
            let first_callees = &callees[&grp[0]];
            if first_callees.is_empty() {
                next_multi.push(grp);
                continue;
            }
            let mut sub: Vec<SmallVec<[FuncId; 2]>> = Vec::new();
            let mut sig_to_sub: FxHashMap<SmallVec<[u32; 4]>, usize> = FxHashMap::default();
            for &id in &grp {
                let sig: SmallVec<[u32; 4]> = callees[&id].iter().map(|c| class[c.index()]).collect();
                match sig_to_sub.entry(sig) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        sub[*e.get()].push(id);
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let idx = sub.len();
                        e.insert(idx);
                        sub.push(SmallVec::from_slice(&[id]));
                    }
                }
            }
            if sub.len() == 1 {
                next_multi.push(grp);
            } else {
                split_any = true;
                for (idx, members) in sub.into_iter().enumerate() {
                    if idx > 0 {
                        let cid = next_class;
                        next_class += 1;
                        for &id in &members {
                            reclass.push((id, cid));
                        }
                    }
                    if members.len() > 1 {
                        next_multi.push(members);
                    }
                }
            }
        }
        for (id, cid) in reclass {
            class[id.index()] = cid;
        }
        multi = next_multi;
        if !split_any || multi.is_empty() {
            break;
        }
    }
    if multi.is_empty() {
        return;
    }
    let mut canonical: Vec<_> = (0..nf).map(FuncId::new).collect();
    let mut thunks: Vec<(FuncId, FuncId)> = Vec::new();
    let musttail = MustTail::new(&m.decls);
    for grp in multi {
        // Prefer an address-taken member (and a hot one over cold) as
        // representative so non-address-taken duplicates can be deleted
        // outright without adding a thunk and cold duplicates share the hot body.
        let rep = grp
            .iter()
            .copied()
            .find(|id| address_taken.contains(id.index()) && !m.decls.func(*id).cold)
            .or_else(|| grp.iter().copied().find(|id| address_taken.contains(id.index())))
            .or_else(|| grp.iter().copied().find(|id| !m.decls.func(*id).cold))
            .unwrap_or(grp[0]);
        let all_cold = grp.iter().all(|id| m.decls.func(*id).cold);
        m.decls.funcs[rep.index()].cold = all_cold;
        let mut combined_pgo = m.body(rep).and_then(|f| f.pgo_entry_count);
        for &dup in &grp {
            if dup == rep {
                continue;
            }
            if let Some(c) = m.body(dup).and_then(|f| f.pgo_entry_count) {
                combined_pgo = Some(combined_pgo.unwrap_or(0).saturating_add(c));
            }
        }
        if let (Some(total), Some(rf)) = (combined_pgo, m.bodies[rep.index()].as_mut()) {
            rf.pgo_entry_count = Some(total);
        }
        for &dup in &grp {
            if dup == rep {
                continue;
            }
            canonical[dup.index()] = rep;
            if !address_taken.contains(dup.index()) {
                m.bodies[dup.index()] = None;
            } else if let Some(f) = m.body(dup)
                && f.num_live_insts() > 10
                && f.sig.variadic_from.is_none()
                && f.sig.call_conv == CallConv::default()
                && !f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
                // Named by its address, a duplicate that leaves with a
                // guaranteed tail call keeps its body.
                && !musttail.in_body(f)
            {
                thunks.push((dup, rep));
            }
        }
    }
    for f in m.bodies.iter_mut().flatten() {
        for d in &mut f.insts {
            if let InstData::Call { callee, .. } = d {
                *callee = canonical[callee.index()];
            }
        }
    }
    for (dup, rep) in thunks {
        let d = m.decls.func(dup);
        let old = m.body(dup).unwrap();
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        thunk.aarch64_fp16 = old.aarch64_fp16;
        thunk.stack_protector = old.stack_protector;
        thunk.opt_cap = old.opt_cap;
        thunk.opt_size = old.opt_size;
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
pub fn run_sized(m: &mut Module, size_level: u8) {
    let timing = crate::options().time;
    let t0 = timing.then(std::time::Instant::now);
    if std::env::var_os("FORGE_NO_ICF").is_none() {
        merge_direct_duplicates(m);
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
fn merge_parameterized(m: &mut Module) -> bool {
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
            let size_opt = allow_warm || f.opt_size.level() >= 2;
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
                // Every member becomes a thunk.
                || musttail.in_body(f)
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
    let build = |&(id, f, decl, allow_loop_indirect): &(FuncId, &Function, &FuncDecl, bool)| {
        let mode = if allow_loop_indirect { BlankCalls::All } else { BlankCalls::OutsideLoops };
        (id, Skeleton::build(f, decl, decls, mode, false))
    };
    let threads = forge_ir::threads::limit().min(candidates.len() / 32).max(1);
    let skels: Vec<(FuncId, Skeleton)> = if threads > 1 {
        let slots: Vec<_> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                slots[index].get_or_init(|| build(candidate));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        candidates.iter().map(build).collect()
    };
    let mut buckets = Vec::<Vec<usize>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (si, (_, sk)) in skels.iter().enumerate() {
        if sk.calls.is_empty() {
            continue;
        }
        let h = sk.hash;
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(si);
    }
    const MAX_SHARED_CALLEES: usize = 2;
    type SharedPlan = (Vec<usize>, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module| -> Vec<SharedPlan> {
        let mut out = Vec::new();
        let mut done = vec![false; bucket.len()];
        const MAX_MISSES: usize = 128;
        for (k, &rep_si) in bucket.iter().enumerate() {
            if done[k] {
                continue;
            }
            let (rep, ref rep_sk) = skels[rep_si];
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let size = f.num_live_insts() as isize;
            let ncalls = rep_sk.calls.len();
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![rep_si];
            type ParamCandidate = (isize, usize, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
            let mut call_varies = vec![false; ncalls];
            let mut const_varies = vec![false; nconsts];
            let mut best: ParamCandidate = (0, 0, Vec::new(), Vec::new());
            let mut misses = 0usize;
            for j in k + 1..bucket.len() {
                if done[j] {
                    continue;
                }
                let cand_si = bucket[j];
                let (cid, ref cand_sk) = skels[cand_si];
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
                group_si.push(cand_si);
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
                done[bucket.iter().position(|&x| x == si).unwrap()] = true;
            }
            out.push((group_si, call_slots, const_slots));
        }
        out
    };
    let multi: Vec<_> = buckets.iter().filter(|b| b.len() > 1).collect();
    let b_threads = forge_ir::threads::limit().min(multi.len()).max(1);
    let plans: Vec<SharedPlan> = if b_threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        forge_ir::threads::run(b_threads, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(multi[index], module));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        multi.into_iter().flat_map(|bucket| match_bucket(bucket, m)).collect()
    };
    for (group_si, call_slots, const_slots) in plans {
        let rep = skels[group_si[0]].0;
        let rep_sk = &skels[group_si[0]].1;
        let mut body = m.body(rep).unwrap().clone();
        body.ro_args.clear();
        body.noalias_args.clear();
        body.deref_args.clear();
        body.name = format!("forge.shared.{}", rep.0);
        while m.decls.func_by_name(&body.name).is_some() || m.decls.data_by_name(&body.name).is_some() {
            body.name.push('_');
        }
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
        let all_cold = group_si.iter().all(|&si| m.decls.func(skels[si].0).cold);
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
        for &si in &group_si {
            let (id, ref sk) = skels[si];
            let d = m.decls.func(id);
            let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
            (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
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

struct Skeleton {
    hash: u64,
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
    fn build(f: &Function, decl: &FuncDecl, decls: &ModuleDecls, blank_mode: BlankCalls, keep_loop_consts: bool) -> Self {
        let nb = f.blocks.len();
        let mut block_idx = vec![u32::MAX; nb];
        for (idx, &b) in f.layout.iter().enumerate() {
            block_idx[b.index()] = idx as u32;
        }
        // Lowering uses a literal length to expand small memory operations inline,
        // and x86-64 inline `asm!` `sym` operands require literal `symbol_addr`s.
        // (No candidate holds the marker of a guaranteed WebAssembly tail call,
        // which names its callee by one too: [`MustTail`].)
        let mut fixed = BitSet::new(f.insts.len());
        let check_loop_calls = matches!(blank_mode, BlankCalls::OutsideLoops);
        let mut has_warm_bindable_call = false;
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
                    } else if check_loop_calls
                        && !has_warm_bindable_call
                        && !f.blocks[b.index()].cold
                        && bindable_callee(decls, callee)
                    {
                        has_warm_bindable_call = true;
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
        let is_const_inst = |i: Inst| !fixed.contains(i.index()) && variant_slot(*f.inst(i));
        let mut val_id = vec![u32::MAX; f.values.len()];
        let mut next_id = 0u32;
        let mut block_shapes = Vec::with_capacity(f.layout.len());
        let mut insts = Vec::with_capacity(f.insts.len());
        let mut inst_in_loop = Vec::new();
        if loop_blks.is_some() {
            inst_in_loop.reserve(f.insts.len());
        }
        for &b in &f.layout {
            let in_loop = loop_blks.as_ref().is_some_and(|l| l.contains(b.index()));
            let p_tys: SmallVec<[Type; 4]> = f.block_params(b).iter().map(|&p| {
                val_id[p.index()] = next_id;
                next_id += 1;
                f.value_type(p)
            }).collect();
            let mut count = 0u32;
            for &i in f.block_insts(b) {
                if is_const_inst(i) {
                    continue;
                }
                insts.push(i);
                if loop_blks.is_some() {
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
        let mut ops = Vec::with_capacity(insts.len());
        let mut args = Vec::with_capacity(insts.len() * 2);
        let mut sigs = Vec::new();
        let mut call_meta = Vec::new();
        let mut switches = Vec::new();
        let mut consts = Vec::new();
        let mut calls = Vec::new();
        for (si, &i) in insts.iter().enumerate() {
            let blank_call = match *f.inst(i) {
                InstData::Call { callee, .. } => match blank_mode {
                    BlankCalls::None => false,
                    BlankCalls::All => bindable_callee(decls, callee),
                    BlankCalls::OutsideLoops => {
                        !inst_in_loop.get(si).copied().unwrap_or(false) && bindable_callee(decls, callee)
                    }
                },
                _ => false,
            };
            let op = skel_op(f, i, &block_idx, blank_call);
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
                    && is_const_inst(def)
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
        let mut h = FxHasher::default();
        f.sig.hash(&mut h);
        f.aarch64_fp16.hash(&mut h);
        f.stack_protector.hash(&mut h);
        (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue, decl.align).hash(&mut h);
        decl.target_features.hash(&mut h);
        f.slots.hash(&mut h);
        block_shapes.hash(&mut h);
        ops.hash(&mut h);
        args.hash(&mut h);
        sigs.hash(&mut h);
        call_meta.hash(&mut h);
        switches.hash(&mut h);
        Self { hash: h.finish(), block_shapes, ops, args, sigs, call_meta, switches, insts, consts, calls }
    }

    fn same_structure(&self, other: &Self, f: &Function, g: &Function) -> bool {
        f.sig == g.sig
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
        let cold_func: Vec<bool> = (0..n)
            .map(|i| {
                let d = &m.decls.funcs[i];
                d.cold || d.noreturn || m.bodies[i].as_ref().is_some_and(|b| crate::inline::returns_through_cold(b, &m.decls))
            })
            .collect();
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
            let warm_ok = allow_warm || f.opt_size.level() >= 1;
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
                // A member whose address escapes becomes a thunk.
                || musttail.in_body(f)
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
    let build = |&(id, f, decl, keep_loop_consts): &(FuncId, &Function, &FuncDecl, bool)| {
        (id, Skeleton::build(f, decl, decls, BlankCalls::None, keep_loop_consts))
    };
    let threads = forge_ir::threads::limit().min(candidates.len() / 32).max(1);
    let skels: Vec<_> = if threads > 1 {
        let slots: Vec<_> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                slots[index].get_or_init(|| build(candidate));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        candidates.iter().map(build).collect()
    };
    let mut buckets = Vec::<Vec<usize>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (si, (_, sk)) in skels.iter().enumerate() {
        if sk.consts.is_empty() {
            continue;
        }
        let h = sk.hash;
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(si);
    }
    // Each planned merge: `(members, param_slots_by_const_idx)` where each
    // entry in `param_groups` is the list of const-slot indices that share one
    // extra parameter (identical constant tuple across all members of the group).
    type ParamPlan = (Vec<usize>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module| {
        let mut groups = Vec::<ParamPlan>::new();
        let mut done = vec![false; bucket.len()];
        const MAX_MISSES: usize = 128;
        for (k, &rep_si) in bucket.iter().enumerate() {
            if done[k] {
                continue;
            }
            let (rep, ref rep_sk) = skels[rep_si];
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let mut size = None;
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![rep_si];
            let mut group_ids = vec![rep];
            let mut const_varies = vec![false; nconsts];
            let mut best: (isize, usize, Vec<SmallVec<[usize; 2]>>) = (0, 0, Vec::new());
            let mut misses = 0usize;
            for j in k + 1..bucket.len() {
                if done[j] {
                    continue;
                }
                let cand_si = bucket[j];
                let (cid, ref cand_sk) = skels[cand_si];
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
                group_si.push(cand_si);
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
                done[bucket.iter().position(|&x| x == si).unwrap()] = true;
            }
            groups.push((group_si, param_slots));
        }
        groups
    };
    let multi: Vec<_> = buckets.iter().filter(|bucket| bucket.len() > 1).collect();
    let threads = forge_ir::threads::limit().min(multi.len()).max(1);
    let groups: Vec<_> = if threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(multi[index], module));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        multi.into_iter().flat_map(|bucket| match_bucket(bucket, m)).collect()
    };
    // A group that calls or passes the address of a claimed member waits for
    // the next round, so the planned rewrites remain independent.
    let mut claimed = BitSet::new(m.decls.funcs.len());
    for si in groups.iter().flat_map(|(g, _)| g) {
        claimed.insert(skels[*si].0.index());
    }
    let mut changed = false;
    let mut call_rewrites = FxHashMap::default();
    let mut deferred_thunks = Vec::new();
    for (group_si, param_slots) in groups {
        let group: Vec<FuncId> = group_si.iter().map(|&si| skels[si].0).collect();
        let conflict = group_si.iter().any(|&si| {
            let (a, ref sk) = skels[si];
            let f = m.body(a).unwrap();
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if claimed.contains(callee.index())))
                || param_slots.iter().any(|slots| {
                    matches!(sk.consts[slots[0]].2, InstData::SymbolAddr { sym: Symbol::Func(t), .. } if claimed.contains(t.index()))
                })
        });
        if !conflict {
            prepare_parameterized(m, &group, &group_si, &skels, &param_slots, &uses.referenced, &mut call_rewrites, &mut deferred_thunks);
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
    for (id, helper, extra_args, returns, fp16) in deferred_thunks {
        let d = m.decls.func(id);
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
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

type ParamArgs = SmallVec<[(InstData, Type); MAX_EXTRA]>;
type DeferredThunk = (FuncId, FuncId, ParamArgs, Vec<Type>, (Option<bool>, forge_ir::StackProtector));

#[allow(clippy::too_many_arguments)]
fn prepare_parameterized(
    m: &mut Module,
    group: &[FuncId],
    group_si: &[usize],
    skels: &[(FuncId, Skeleton)],
    param_slots: &[SmallVec<[usize; 2]>],
    referenced: &BitSet,
    call_rewrites: &mut FxHashMap<FuncId, (FuncId, ParamArgs)>,
    deferred_thunks: &mut Vec<DeferredThunk>,
) {
    let rep = group[0];
    let rep_sk = &skels[group_si[0]].1;
    // What each member passes, in `param_slots` order.
    let args: Vec<SmallVec<[(InstData, Type); MAX_EXTRA]>> = group_si
        .iter()
        .map(|&si| {
            let sk = &skels[si].1;
            param_slots.iter().map(|slots| (sk.consts[slots[0]].2, sk.consts[slots[0]].3)).collect()
        })
        .collect();
    let mut body = m.body(rep).unwrap().clone();
    // Facts about one member's arguments need not hold for the others'.
    body.ro_args.clear();
    body.noalias_args.clear();
    body.deref_args.clear();
    body.name = format!("forge.param.{}", rep.0);
    while m.decls.func_by_name(&body.name).is_some() || m.decls.data_by_name(&body.name).is_some() {
        body.name.push('_');
    }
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
            deferred_thunks.push((id, helper, extra_args.clone(), returns.clone(), fp16));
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
        m.decls.define_data(cell, 8, vec![0; 8], vec![DataReloc { offset: 0, target, addend: 0 }]);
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
    /// The pre-late merge keeps `opt_cap`, `opt_size`, argument facts and
    /// PGO counts apart for the same reason; `pre_opt`, which the late
    /// inliner reads, was not in that list.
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
}
