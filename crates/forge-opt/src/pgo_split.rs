//! Intra-function PGO Hot/Cold Splitting.
//!
//! Outlines maximal single-entry zero-count cold regions from hot functions
//! (`pgo_entry_count > 0`) into separate internal cold functions (`*.cold.<N>`)
//! placed in the cold text section (`__TEXT,__text_cold` on Mach-O,
//! `.text.unlikely.<sym>` on ELF, `.text$z` on COFF).
//!
//! Handles both:
//! * **Terminal cold regions** (panics, assertions, error returns, traps) with
//!   zero normal edges back to hot code.
//! * **Rejoining SESE cold regions** (slow paths, `Vec::grow`, cold `match`
//!   arms) whose normal exits all target a single hot merge block with scalar
//!   register-returnable block parameters.
//!
//! Unwinding soundness: `LandingPad`, `VariadicStart`, `_Unwind_Resume`, and
//! inline assembly calls are never outlined. When a cold region contains
//! `Invoke` instructions whose unwind edges all target a single common landing
//! pad outside the region, the outlined helper uses ordinary `Call`s (with
//! `nounwind = false`) and the caller's stub calls the helper via `Invoke`
//! targeting that landing pad. Every `*.cold.<N>` function is a standard
//! function with standard prologue/epilogue/FDE/compact-unwind and normal
//! `bl`/`call rel32` calls, eliminating cross-section branch-range hazards on
//! AArch64 (`b.cond`/`tbz`/`cbz`) and x86-64.
//!
//! The name says where the code is from. Later passes can still merge or
//! rename `<fn>` and its fragments, so the object writer decides the final
//! symbol: `<fn>.cold.<N>` only while `<fn>` exists and alone enters it.

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

/// Minimum live instructions in a cold region to justify outlining.
const MIN_REGION_INSTS: usize = 10;
/// Maximum live-in arguments passed from the hot caller to `*.cold.<N>`.
/// Capped at 6 to bound stub-call overhead; targets with fewer argument
/// registers pass the remainder on the stack.
const MAX_OUTLINE_ARGS: usize = 6;
/// Maximum live-in arguments for a rejoining SESE region (keeps hot regalloc pressure low).
const MAX_REJOIN_ARGS: usize = 4;
/// Maximum integer/pointer return values for a rejoining SESE region.
const MAX_REJOIN_INT_RETS: usize = 4;
/// Maximum float return values for a rejoining SESE region.
const MAX_REJOIN_FP_RETS: usize = 2;

/// Statistics returned by [`run`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PgoSplitStats {
    pub funcs_split: usize,
    pub regions_outlined: usize,
    pub insts_moved: usize,
}

fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("FORGE_NO_PGO_SPLIT").is_some_and(|v| v != "0"))
}

#[inline]
fn is_rematerializable(d: &InstData) -> bool {
    matches!(
        d,
        InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::SymbolAddr { .. }
    )
}

#[inline]
fn is_rejoin_returnable_type(ty: Type) -> bool {
    matches!(
        ty,
        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F32 | Type::F64
    )
}

#[inline]
fn is_outline_param_type(ty: Type) -> bool {
    !ty.is_vector()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitKind {
    /// No normal edges leave `R`; all returns match `f.sig.returns`.
    Return,
    /// No normal edges leave `R` and no `Return` instructions exist (trap / noreturn).
    Diverge,
    /// All normal edges leaving `R` target a single block `X` outside `R`, and `R` has no `Return`.
    Rejoin(Block),
}

struct RegionPlan {
    entry: Block,
    blocks: Vec<Block>,
    exit: ExitKind,
    outside_unwind: Option<(Block, bool)>,
    /// Live-in values defined outside `R` (excluding rematerializable constants/symbols).
    live_ins: Vec<Value>,
    /// Caller stack slots referenced via `StackAddr` inside `R` that are also used
    /// outside `R` (or in non-diverging regions); passed as extra `PTR` arguments.
    shared_slots: SmallVec<[StackSlot; 4]>,
    /// Rematerializable values defined outside `R` that are cloned into `c_entry`.
    remats: Vec<Value>,
    /// Stack slots used exclusively inside `R` (moved into `*.cold.<N>` for diverging
    /// regions with no outside unwind edge).
    private_slots: SmallVec<[StackSlot; 2]>,
    /// Number of non-trivial instructions moved out of the hot function.
    moved_insts: usize,
    /// Whether the outlined helper can safely be marked `nounwind`.
    nounwind: bool,
}

/// Outlines qualifying zero-count cold regions from hot functions across `m`,
/// skipping `OptSize::MinSize` (`-Oz`) functions while preserving splitting for
/// `OptSize::None` and `OptSize::Size` (`-Os`) functions.
pub fn run(m: &mut Module) -> PgoSplitStats {
    let mut stats = PgoSplitStats::default();
    if disabled() || m.decls.ptr_32 {
        return stats;
    }

    let hot_funcs: Vec<FuncId> = m
        .bodies
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let f = b.as_ref()?;
            if crate::pgo::has_hot_pgo(f)
                && f.opt_size.level() < 2
                && f.layout.len() >= 3
                && f.sig.variadic_from.is_none()
                && !m.decls.funcs[i].name.contains(".cold.")
                && !crate::is_forge_cold_helper(&m.decls.funcs[i].name)
            {
                Some(FuncId::new(i))
            } else {
                None
            }
        })
        .collect();

    if hot_funcs.is_empty() {
        return stats;
    }

    // Prove which local defined functions cannot unwind so plain calls to
    // non-unwinding local helpers (e.g. trivial drop glue on a cold return path)
    // do not falsely block outlining a cold region with an `Invoke`.
    let proven_nounwind = if m.decls.unwind {
        crate::fnattr::solve_nounwind(&m.bodies, &m.decls, true, &[])
    } else {
        Vec::new()
    };

    let mut next_suffix: FxHashMap<String, usize> = FxHashMap::default();
    let mut debug_at: Option<FxHashMap<FuncId, usize>> = None;

    for fid in hot_funcs {
        let mut f = match m.bodies[fid.index()].take() {
            Some(f) => f,
            None => continue,
        };
        if f.has_aliases() {
            crate::util::resolve_aliases(&mut f);
        }
        crate::pgo::repair_block_counts(&mut f);
        let plans = find_cold_regions(&f, &m.decls, &proven_nounwind);
        if plans.is_empty() {
            m.bodies[fid.index()] = Some(f);
            continue;
        }

        let parent_name = m.decls.func(fid).name.clone();
        let parent_features = m.decls.func(fid).target_features.clone();
        let mut any_outlined = false;
        for plan in plans {
            let suffix = next_suffix.entry(parent_name.clone()).or_insert(0);
            let cold_name = loop {
                let cand = format!("{parent_name}.cold.{}", *suffix);
                *suffix += 1;
                if m.decls.func_by_name(&cand).is_none() && m.decls.data_by_name(&cand).is_none() {
                    break cand;
                }
            };

            let (mut cold_fn, cold_sig, noreturn) = build_cold_function(&f, &plan, &cold_name);
            let cold_id = m.declare_func(&cold_name, cold_sig, Linkage::Local);
            {
                let decl = &mut m.decls.funcs[cold_id.index()];
                decl.cold = true;
                decl.inline = InlineHint::Never;
                decl.nounwind = plan.nounwind;
                decl.noreturn = noreturn;
                decl.target_features = parent_features.clone();
            }
            crate::layout::layout(&mut cold_fn, Some(&m.decls));
            crate::compact::compact(&mut cold_fn);
            cold_fn.pgo_entry_count = Some(0);
            cold_fn.pgo_block_counts = vec![0; cold_fn.blocks.len()];
            m.define_func(cold_id, cold_fn);
            if let Some(dbg) = m.decls.debug.as_deref_mut() {
                let at = debug_at.get_or_insert_with(|| {
                    dbg.funcs.iter().enumerate().map(|(i, d)| (d.func, i)).collect()
                });
                if let Some(&i) = at.get(&fid) {
                    let entry = DebugFunc {
                        func: cold_id,
                        linkage_name: cold_name.clone(),
                        ..dbg.funcs[i].clone()
                    };
                    dbg.funcs.push(entry);
                }
            }

            rewrite_caller_for_region(&mut f, &plan, cold_id);
            stats.regions_outlined += 1;
            stats.insts_moved += plan.moved_insts;
            any_outlined = true;
        }

        if any_outlined {
            if m.decls.unwind {
                forge_ir::unwind::split_unwind_edges(&mut f);
            }
            crate::layout::layout(&mut f, Some(&m.decls));
            crate::compact::compact(&mut f);
            stats.funcs_split += 1;
        }
        m.bodies[fid.index()] = Some(f);
    }

    stats
}

fn find_cold_regions(f: &Function, decls: &ModuleDecls, proven_nounwind: &[bool]) -> Vec<RegionPlan> {
    let Some(fn_entry) = f.entry_block() else {
        return Vec::new();
    };
    let nb = f.blocks.len();
    let cfg = Cfg::compute(f);
    let dt = DomTree::compute(f, &cfg);
    let li = LoopInfo::compute(f, &cfg, &dt);

    // Precompute defining block for every value and StackAddr counts per slot.
    let mut home = vec![Block::INVALID; f.values.len()];
    let mut slot_uses = vec![0u32; f.slots.len()];
    let mut is_pad_block = vec![false; nb];
    let mut has_forbidden = vec![false; nb];
    let mut has_any_call = false;

    for &b in &f.layout {
        if !dt.is_reachable(b) {
            continue;
        }
        for &p in f.block_params(b) {
            home[p.index()] = b;
        }
        for &i in f.block_insts(b) {
            for v in f.inst_results(i) {
                home[v.index()] = b;
            }
            match *f.inst(i) {
                InstData::StackAddr { slot, .. } => {
                    slot_uses[slot.index()] += 1;
                }
                InstData::LandingPad => {
                    is_pad_block[b.index()] = true;
                    has_forbidden[b.index()] = true;
                }
                InstData::VariadicStart => {
                    has_forbidden[b.index()] = true;
                }
                InstData::Call { callee, .. } => {
                    has_any_call = true;
                    let d = decls.func(callee);
                    if d.name == "_Unwind_Resume"
                        || d.name.contains(".cold.")
                        || crate::is_forge_cold_helper(&d.name)
                        || crate::util::is_inline_asm_call(decls, callee)
                    {
                        has_forbidden[b.index()] = true;
                    }
                }
                InstData::CallIndirect { .. } | InstData::Invoke { .. } => {
                    has_any_call = true;
                }
                _ => {}
            }
        }
    }

    // Never turn a frameless leaf function (no calls and no stack slots) into a
    // non-leaf function: inserting a cold `Call` would force frame prologue/epilogue
    // saves on every hot execution and undo `fastpath` frameless splits.
    if !has_any_call && f.slots.is_empty() {
        return Vec::new();
    }

    // Build top-down dominator preorder so we try largest maximal cold regions first.
    let mut dom_order = Vec::with_capacity(f.layout.len());
    let mut stack = vec![fn_entry];
    while let Some(b) = stack.pop() {
        dom_order.push(b);
        for &child in dt.children[b.index()].iter().rev() {
            stack.push(child);
        }
    }

    let mut claimed = vec![false; nb];
    let mut plans = Vec::new();

    for &root in &dom_order {
        if root == fn_entry || claimed[root.index()] || is_pad_block[root.index()] || has_forbidden[root.index()] {
            continue;
        }
        let root_cnt = f.pgo_block_counts.get(root.index()).copied().unwrap_or(0);
        if root_cnt != 0 {
            continue;
        }
        if let Some(plan) = try_build_region(
            f,
            root,
            decls,
            proven_nounwind,
            &cfg,
            &dt,
            &li,
            &home,
            &slot_uses,
            &is_pad_block,
            &has_forbidden,
            &claimed,
        ) {
            for &b in &plan.blocks {
                claimed[b.index()] = true;
            }
            plans.push(plan);
        }
    }

    plans
}

/// If `pad` is a trivial split landing pad (`lp = landingpad; jump target(lp)` with
/// no other instructions), returns `Some(target)` so multiple `Invoke`s in a cold region
/// that unwind to equivalent forwarding pads can share one pad at the stub call site.
fn trivial_pad_target(f: &Function, pad: Block) -> Option<Block> {
    if !f.block_params(pad).is_empty() {
        return None;
    }
    let insts = f.block_insts(pad);
    if insts.len() != 2 {
        return None;
    }
    if !matches!(f.inst(insts[0]), InstData::LandingPad) {
        return None;
    }
    let lp_val = f.first_result(insts[0]);
    if let InstData::Jump { dest } = *f.inst(insts[1]) {
        let args = f.list(dest.args);
        if args.is_empty() || (args.len() == 1 && f.resolve(args[0]) == lp_val) {
            return Some(dest.block);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn try_build_region(
    f: &Function,
    root: Block,
    decls: &ModuleDecls,
    proven_nounwind: &[bool],
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    home: &[Block],
    slot_uses: &[u32],
    is_pad_block: &[bool],
    has_forbidden: &[bool],
    claimed: &[bool],
) -> Option<RegionPlan> {
    let nb = f.blocks.len();

    // Collect `R`: all zero-count non-pad blocks in `root`'s dominator subtree
    // reachable through zero-count non-pad dominator paths.
    let mut in_r = vec![false; nb];
    let mut blocks = Vec::new();
    let mut work = vec![root];
    in_r[root.index()] = true;
    while let Some(b) = work.pop() {
        if has_forbidden[b.index()] || claimed[b.index()] {
            return None;
        }
        blocks.push(b);
        for &child in &dt.children[b.index()] {
            if is_pad_block[child.index()] || claimed[child.index()] {
                continue;
            }
            let cnt = f.pgo_block_counts.get(child.index()).copied().unwrap_or(0);
            if cnt == 0 && !in_r[child.index()] {
                in_r[child.index()] = true;
                work.push(child);
            }
        }
    }

    // Verify single-entry invariant: no block in `R \ {root}` may have a predecessor outside `R`.
    for &b in &blocks {
        if b == root {
            continue;
        }
        for &p in cfg.preds(b) {
            if !in_r[p.index()] {
                return None;
            }
        }
    }
    // Root itself must have at least one predecessor outside `R` (so it's reachable from outside).
    if !cfg.preds(root).iter().any(|&p| !in_r[p.index()]) {
        return None;
    }

    // Classify exits, check unwind compatibility, count instructions & check `nounwind`.
    let mut has_return = false;
    let mut rejoin_target: Option<Block> = None;
    // `(representative_pad, catch, optional_canonical_forwarding_target)`
    let mut outside_unwind: Option<(Block, bool, Option<Block>)> = None;
    let mut moved_insts = 0usize;
    let mut nounwind = true;
    let mut has_plain_unwinding_call = false;

    for &b in &blocks {
        let invoking = f.invoking_call(b);
        let insts = f.block_insts(b);
        for &i in insts {
            match *f.inst(i) {
                InstData::Jump { .. } | InstData::Return { .. } | InstData::Trap { .. } | InstData::Invoke { .. } => {}
                InstData::Call { callee, .. } => {
                    moved_insts += 2;
                    let is_nounwind = decls.func(callee).nounwind
                        || proven_nounwind.get(callee.index()).copied().unwrap_or(false);
                    if decls.unwind && !is_nounwind {
                        nounwind = false;
                        if Some(i) != invoking {
                            has_plain_unwinding_call = true;
                        }
                    }
                }
                InstData::CallIndirect { .. } => {
                    moved_insts += 2;
                    if decls.unwind {
                        nounwind = false;
                        if Some(i) != invoking {
                            has_plain_unwinding_call = true;
                        }
                    }
                }
                _ => {
                    moved_insts += 1;
                }
            }
        }
        let term = f.terminator(b)?;
        match *f.inst(term) {
            InstData::Return { .. } => {
                has_return = true;
            }
            InstData::Trap { .. } => {}
            InstData::Invoke { normal, unwind, catch } => {
                if !in_r[normal.block.index()] {
                    match rejoin_target {
                        None => rejoin_target = Some(normal.block),
                        Some(prev) if prev == normal.block => {}
                        Some(_) => return None,
                    }
                }
                if in_r[unwind.block.index()] {
                    return None;
                }
                if !f.list(unwind.args).is_empty() {
                    return None;
                }
                let fwd = trivial_pad_target(f, unwind.block);
                match outside_unwind {
                    None => outside_unwind = Some((unwind.block, catch, fwd)),
                    Some((prev_pad, prev_catch, prev_fwd)) => {
                        let same = prev_catch == catch
                            && (prev_pad == unwind.block
                                || (prev_fwd.is_some() && prev_fwd == fwd));
                        if !same {
                            return None;
                        }
                    }
                }
            }
            _ => {
                let mut ok = true;
                f.for_each_dest(term, |bc| {
                    if !in_r[bc.block.index()] {
                        match rejoin_target {
                            None => rejoin_target = Some(bc.block),
                            Some(prev) if prev == bc.block => {}
                            Some(_) => ok = false,
                        }
                    }
                });
                if !ok {
                    return None;
                }
            }
        }
    }

    // If the outlined helper will be invoked with an outside landing pad, every call
    // that can unwind inside `R` MUST be covered by an `Invoke` targeting that pad;
    // a plain unwinding `Call` / `CallIndirect` would otherwise be misrouted into the
    // stub's landing pad instead of unwinding straight through the caller.
    if outside_unwind.is_some() && has_plain_unwinding_call {
        return None;
    }

    let exit = match (has_return, rejoin_target) {
        (true, Some(_)) => return None, // Mix of Return and Rejoin: skip.
        (true, None) => ExitKind::Return,
        (false, None) => ExitKind::Diverge,
        (false, Some(x)) => {
            // Do not insert a rejoining `Call` inside a hot loop: it clobbers all
            // caller-saved registers across loop-carried live values.
            if li.block_loop[root.index()].is_some() {
                return None;
            }
            // Check that `X`'s block params fit comfortably in portable scalar return regs.
            let mut n_int = 0usize;
            let mut n_fp = 0usize;
            for &p in f.block_params(x) {
                let ty = f.value_type(p);
                if !is_rejoin_returnable_type(ty) {
                    return None;
                }
                if ty.uses_fp_regs() {
                    n_fp += 1;
                } else {
                    n_int += 1;
                }
            }
            if n_int > MAX_REJOIN_INT_RETS || n_fp > MAX_REJOIN_FP_RETS {
                return None;
            }
            ExitKind::Rejoin(x)
        }
    };

    if moved_insts < MIN_REGION_INSTS {
        return None;
    }

    // Ensure NO instruction outside `R` uses any value defined inside `R`.
    for &b in &f.layout {
        if in_r[b.index()] || !dt.is_reachable(b) {
            continue;
        }
        for &i in f.block_insts(b) {
            let mut escapes = false;
            f.for_each_arg(i, |v| {
                let rv = f.resolve(v);
                let hb = home[rv.index()];
                if hb.is_valid() && in_r[hb.index()] {
                    escapes = true;
                }
            });
            if escapes {
                return None;
            }
        }
    }

    // Partition stack slots referenced via `StackAddr` inside `R`:
    // - For diverging regions (`ExitKind::Diverge`) with no outside unwind edge, slots
    //   referenced ONLY inside `R` move directly into `*.cold.<N>` (reducing caller frame
    //   size too). When `outside_unwind.is_some()`, a cold-only slot's address can escape
    //   (e.g. via a shared slot) and be read by the caller's landing pad after `*.cold.<N>`
    //   unwinds, so it MUST stay in the caller's frame.
    // - All other slots referenced via `StackAddr` inside `R` stay in the caller and
    //   their base address is passed as a `PTR` argument to `*.cold.<N>`.
    let mut private_slots: SmallVec<[StackSlot; 2]> = SmallVec::new();
    let mut shared_slots: SmallVec<[StackSlot; 4]> = SmallVec::new();
    if !f.slots.is_empty() {
        let mut local_uses: SmallVec<[(StackSlot, u32); 4]> = SmallVec::new();
        for &b in &blocks {
            for &i in f.block_insts(b) {
                if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                    if let Some(e) = local_uses.iter_mut().find(|e| e.0 == slot) {
                        e.1 += 1;
                    } else {
                        local_uses.push((slot, 1));
                    }
                }
            }
        }
        for (slot, count) in local_uses {
            if exit == ExitKind::Diverge
                && outside_unwind.is_none()
                && count == slot_uses[slot.index()]
            {
                private_slots.push(slot);
            } else {
                shared_slots.push(slot);
            }
        }
    }

    // Collect live-ins (values defined outside `R` used inside `R`, plus `root`'s block params).
    let mut live_ins: Vec<Value> = Vec::new();
    let mut remats: Vec<Value> = Vec::new();
    let mut seen_in: FxHashSet<Value> = FxHashSet::default();

    for &p in f.block_params(root) {
        let rp = f.resolve(p);
        if !is_outline_param_type(f.value_type(rp)) {
            return None;
        }
        if seen_in.insert(rp) {
            live_ins.push(rp);
        }
    }

    let mut bad_param = false;
    for &b in &blocks {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                if bad_param {
                    return;
                }
                let rv = f.resolve(v);
                let hb = home[rv.index()];
                if !hb.is_valid() || in_r[hb.index()] {
                    return;
                }
                if !seen_in.insert(rv) {
                    return;
                }
                if let Some(def_data) = f.value_inst_data(rv) && is_rematerializable(def_data) {
                    remats.push(rv);
                    return;
                }
                if !is_outline_param_type(f.value_type(rv)) {
                    bad_param = true;
                    return;
                }
                live_ins.push(rv);
            });
            if bad_param {
                return None;
            }
        }
    }

    let total_args = live_ins.len() + shared_slots.len();
    let max_args = match exit {
        ExitKind::Rejoin(_) => MAX_REJOIN_ARGS,
        ExitKind::Return | ExitKind::Diverge => MAX_OUTLINE_ARGS,
    };
    if total_args > max_args {
        return None;
    }
    // Profitability guard: must save substantially more instructions than the stub call adds.
    let stub_cost = 2 + total_args + shared_slots.len();
    if moved_insts < stub_cost + 6 {
        return None;
    }

    Some(RegionPlan {
        entry: root,
        blocks,
        exit,
        outside_unwind: outside_unwind.map(|(pad, catch, _)| (pad, catch)),
        live_ins,
        shared_slots,
        remats,
        private_slots,
        moved_insts,
        nounwind,
    })
}

fn build_cold_function(f: &Function, plan: &RegionPlan, cold_name: &str) -> (Function, Signature, bool) {
    let ptr_ty = f.ptr_ty();
    let mut sig = Signature {
        params: plan
            .live_ins
            .iter()
            .map(|&v| AbiParam::new(f.value_type(v)))
            .chain(plan.shared_slots.iter().map(|_| AbiParam::new(ptr_ty)))
            .collect(),
        ..Signature::default()
    };
    match plan.exit {
        ExitKind::Return => {
            sig.returns = f.sig.returns.clone();
            sig.call_conv = f.sig.call_conv;
        }
        ExitKind::Diverge => {
            sig.returns = Vec::new();
            sig.call_conv = if f.sig.call_conv == CallConv::Win64 { CallConv::Win64 } else { CallConv::default() };
        }
        ExitKind::Rejoin(x) => {
            sig.returns = f.block_params(x).iter().map(|&p| AbiParam::new(f.value_type(p))).collect();
            sig.call_conv = if f.sig.call_conv == CallConv::Win64 { CallConv::Win64 } else { CallConv::default() };
        }
    }

    let mut cold = Function::new_with_ptr(cold_name, sig.clone(), f.ptr_32);
    cold.aarch64_fp16 = f.aarch64_fp16;
    cold.stack_protector = f.stack_protector;
    cold.opt_cap = f.opt_cap;
    cold.opt_size = f.opt_size;

    let mut slot_map: SmallVec<[(StackSlot, StackSlot); 2]> = SmallVec::new();
    for &slot in &plan.private_slots {
        let sd = f.slots[slot.index()];
        let ns = cold.create_stack_slot(sd.size, sd.align);
        slot_map.push((slot, ns));
    }

    // Dedicated entry block `c_entry` holds function params + rematerialized constants
    // and jumps to cloned `plan.entry` (preserving entry-has-no-predecessors even if
    // `plan.entry` is a cold loop header).
    let c_entry = cold.append_block();
    let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
    for &lv in &plan.live_ins {
        let p = cold.append_block_param(c_entry, f.value_type(lv));
        vmap.insert(lv, p);
    }
    let mut shared_slot_param: SmallVec<[(StackSlot, Value); 4]> = SmallVec::new();
    for &slot in &plan.shared_slots {
        let p = cold.append_block_param(c_entry, ptr_ty);
        shared_slot_param.push((slot, p));
    }
    for &rv in &plan.remats {
        let data = *f.value_inst_data(rv).expect("remat value has defining inst");
        let ni = cold.make_inst(data, &[f.value_type(rv)]);
        cold.append_inst(c_entry, ni);
        vmap.insert(rv, cold.first_result(ni));
    }

    // Create cloned blocks for every block in `plan.blocks`.
    let mut bmap: FxHashMap<Block, Block> = FxHashMap::default();
    for &b in &plan.blocks {
        let nb = cold.append_block();
        bmap.insert(b, nb);
        for &p in f.block_params(b) {
            let np = cold.append_block_param(nb, f.value_type(p));
            if b != plan.entry {
                vmap.insert(f.resolve(p), np);
            }
        }
    }

    // Forward `plan.entry`'s block params from `c_entry` -> `bmap[plan.entry]`.
    let c_root = bmap[&plan.entry];
    let root_param_args: SmallVec<[Value; 4]> = f
        .block_params(plan.entry)
        .iter()
        .map(|&p| vmap[&f.resolve(p)])
        .collect();
    // Now rebind `plan.entry`'s block params inside the cloned body to `c_root`'s params
    // so loop backedges to `c_root` read the updated phi values!
    for (&old_p, &new_p) in f.block_params(plan.entry).iter().zip(cold.block_params(c_root).iter()) {
        vmap.insert(f.resolve(old_p), new_p);
    }
    let jump_dest = cold.block_call(c_root, &root_param_args);
    let entry_jump = cold.make_inst(InstData::Jump { dest: jump_dest }, &[]);
    cold.append_inst(c_entry, entry_jump);

    // Optional return trampoline block for `ExitKind::Rejoin(x)`.
    let rejoin_ret_blk = match plan.exit {
        ExitKind::Rejoin(x) => {
            let rb = cold.append_block();
            let mut rvals: SmallVec<[Value; 4]> = SmallVec::new();
            for &p in f.block_params(x) {
                rvals.push(cold.append_block_param(rb, f.value_type(p)));
            }
            let rlist = cold.make_list(&rvals);
            let ret = cold.make_inst(InstData::Return { args: rlist }, &[]);
            cold.append_inst(rb, ret);
            Some((x, rb))
        }
        _ => None,
    };

    // Pass 1: allocate every instruction and result value so forward SSA references resolve cleanly.
    let mut inst_map: Vec<(Block, Block, Inst, Inst)> = Vec::new();
    let mut sig_map: FxHashMap<SigRef, SigRef> = FxHashMap::default();
    for &b in &plan.blocks {
        let nb = bmap[&b];
        for &oi in f.block_insts(b) {
            // Shared caller-slot `StackAddr`: materialize from the passed base pointer param.
            if let InstData::StackAddr { slot, offset } = *f.inst(oi)
                && let Some(&(_, base_param)) = shared_slot_param.iter().find(|&&(s, _)| s == slot)
            {
                let ov = f.first_result(oi);
                if offset == 0 {
                    vmap.insert(ov, base_param);
                } else {
                    let off_i = cold.make_inst(InstData::Iconst { ty: ptr_ty, imm: i64::from(offset) }, &[ptr_ty]);
                    let off_v = cold.first_result(off_i);
                    let add_i = cold.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [base_param, off_v] }, &[ptr_ty]);
                    cold.append_inst(nb, off_i);
                    cold.append_inst(nb, add_i);
                    vmap.insert(ov, cold.first_result(add_i));
                }
                continue;
            }
            // Lifetime markers stay with the caller's slots, which
            // `rewrite_caller_for_region` unscopes; a moved slot is unscoped
            // in `*.cold.<N>`.
            if matches!(f.inst(oi), InstData::Lifetime { .. }) {
                continue;
            }
            let tys: SmallVec<[Type; 2]> = f.inst_results(oi).map(|v| f.value_type(v)).collect();
            let placeholder = InstData::Trap { code: TrapCode(0) };
            let ni = cold.make_inst(placeholder, &tys);
            for (ov, nv) in f.inst_results(oi).zip(cold.inst_results(ni)) {
                vmap.insert(ov, nv);
            }
            cold.append_inst(nb, ni);
            inst_map.push((b, nb, oi, ni));
        }
    }

    let map_val = |v: Value| -> Value {
        let rv = f.resolve(v);
        *vmap.get(&rv).unwrap_or_else(|| panic!("pgo_split: unmapped value {v} (resolved {rv})"))
    };
    let map_list = |cold: &mut Function, l: ValueList| -> ValueList {
        if l.is_empty() {
            return ValueList::EMPTY;
        }
        let mapped: SmallVec<[Value; 8]> = f.list(l).iter().map(|&v| map_val(v)).collect();
        cold.make_list(&mapped)
    };
    let map_bc = |cold: &mut Function, bc: BlockCall| -> BlockCall {
        let target = if let Some(&nb) = bmap.get(&bc.block) {
            nb
        } else if let Some((x, rb)) = rejoin_ret_blk
            && bc.block == x
        {
            rb
        } else {
            panic!("pgo_split: unexpected outside block target {:?}", bc.block);
        };
        let args = map_list(cold, bc.args);
        BlockCall { block: target, args }
    };

    // Pass 2: populate real instruction data with remapped operands, blocks, slots, switches, sigs.
    for (_, _, oi, ni) in inst_map {
        let data = match f.insts[oi.index()] {
            InstData::Call { callee, args } => InstData::Call { callee, args: map_list(&mut cold, args) },
            InstData::CallIndirect { sig, callee, args } => {
                let nsig = *sig_map.entry(sig).or_insert_with(|| {
                    let s = f.sigs[sig.index()].clone();
                    let idx = SigRef::new(cold.sigs.len());
                    cold.sigs.push(s);
                    idx
                });
                InstData::CallIndirect { sig: nsig, callee: map_val(callee), args: map_list(&mut cold, args) }
            }
            InstData::Jump { dest } => InstData::Jump { dest: map_bc(&mut cold, dest) },
            InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
                cond: map_val(cond),
                then_dest: map_bc(&mut cold, then_dest),
                else_dest: map_bc(&mut cold, else_dest),
            },
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                let cases = sw.cases.iter().map(|&(k, bc)| (k, map_bc(&mut cold, bc))).collect();
                let default = map_bc(&mut cold, sw.default);
                let ntable = cold.create_switch(SwitchData { cases, default });
                InstData::Switch { arg: map_val(arg), table: ntable }
            }
            InstData::Return { args } => InstData::Return { args: map_list(&mut cold, args) },
            InstData::Invoke { normal, .. } => {
                // The outside unwind edge is handled by the caller's stub `Invoke`.
                InstData::Jump { dest: map_bc(&mut cold, normal) }
            }
            InstData::StackAddr { slot, offset } => {
                let ns = slot_map.iter().find(|&&(os, _)| os == slot).expect("private slot mapped").1;
                InstData::StackAddr { slot: ns, offset }
            }
            mut d => {
                // Remap fixed value operands via `cold.map_args` after writing.
                cold.insts[ni.index()] = d;
                cold.map_args(ni, &map_val);
                d = cold.insts[ni.index()];
                d
            }
        };
        cold.insts[ni.index()] = data;
        if let Some(&loc) = f.locs.get(oi.index())
            && loc != 0
        {
            if cold.locs.len() <= ni.index() {
                cold.locs.resize(ni.index() + 1, 0);
            }
            cold.locs[ni.index()] = loc;
        }
    }

    let noreturn = plan.exit == ExitKind::Diverge && plan.nounwind;
    (cold, sig, noreturn)
}

fn rewrite_caller_for_region(f: &mut Function, plan: &RegionPlan, cold_id: FuncId) {
    // The region's lifetime markers go with it: the caller's slots they
    // were about are made unscoped (`*.cold.<N>` reaches them through
    // pointers, wherever they begin or end).
    let mut unscope: SmallVec<[StackSlot; 4]> = SmallVec::new();
    for &b in &plan.blocks {
        for &i in f.block_insts(b) {
            if let Some(s) = f.inst(i).lifetime_slot()
                && !plan.private_slots.contains(&s)
                && !unscope.contains(&s)
            {
                unscope.push(s);
            }
        }
    }
    if !unscope.is_empty() {
        crate::util::drop_lifetimes_where(f, |s| unscope.contains(&s));
    }
    let stub = plan.entry;
    let ptr_ty = f.ptr_ty();
    let ret_tys: SmallVec<[Type; 4]> = match plan.exit {
        ExitKind::Return => f.sig.returns.iter().map(|r| r.ty).collect(),
        ExitKind::Diverge => SmallVec::new(),
        ExitKind::Rejoin(x) => f.block_params(x).iter().map(|&p| f.value_type(p)).collect(),
    };

    let mut stub_prefix: SmallVec<[Inst; 4]> = SmallVec::new();
    let mut args_vec: SmallVec<[Value; 10]> = plan.live_ins.iter().copied().collect();
    for &slot in &plan.shared_slots {
        let sa = f.make_inst(InstData::StackAddr { slot, offset: 0 }, &[ptr_ty]);
        stub_prefix.push(sa);
        args_vec.push(f.first_result(sa));
    }

    let call_args = f.make_list(&args_vec);
    let call_inst = f.make_inst(InstData::Call { callee: cold_id, args: call_args }, &ret_tys);
    let call_results: SmallVec<[Value; 4]> = f.inst_results(call_inst).collect();

    let mut extra_blocks: SmallVec<[Block; 1]> = SmallVec::new();
    let term_inst = match (plan.exit, plan.outside_unwind) {
        (ExitKind::Return, None) => {
            let rlist = f.make_list(&call_results);
            f.make_inst(InstData::Return { args: rlist }, &[])
        }
        (ExitKind::Return, Some((pad, catch))) => {
            let ret_blk = f.create_block();
            f.blocks[ret_blk.index()].cold = true;
            if !f.pgo_block_counts.is_empty() {
                if f.pgo_block_counts.len() <= ret_blk.index() {
                    f.pgo_block_counts.resize(ret_blk.index() + 1, 0);
                }
                f.pgo_block_counts[ret_blk.index()] = 0;
            }
            let mut rparams: SmallVec<[Value; 4]> = SmallVec::new();
            for &ty in &ret_tys {
                rparams.push(f.append_block_param(ret_blk, ty));
            }
            let rlist = f.make_list(&rparams);
            let ri = f.make_inst(InstData::Return { args: rlist }, &[]);
            f.append_inst(ret_blk, ri);
            extra_blocks.push(ret_blk);

            let normal = f.block_call(ret_blk, &call_results);
            let unwind = f.block_call(pad, &[]);
            f.make_inst(InstData::Invoke { normal, unwind, catch }, &[])
        }
        (ExitKind::Diverge, None) => f.make_inst(InstData::Trap { code: TrapCode(1) }, &[]),
        (ExitKind::Diverge, Some((pad, catch))) => {
            let trap_blk = f.create_block();
            f.blocks[trap_blk.index()].cold = true;
            if !f.pgo_block_counts.is_empty() {
                if f.pgo_block_counts.len() <= trap_blk.index() {
                    f.pgo_block_counts.resize(trap_blk.index() + 1, 0);
                }
                f.pgo_block_counts[trap_blk.index()] = 0;
            }
            let ti = f.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
            f.append_inst(trap_blk, ti);
            extra_blocks.push(trap_blk);

            let normal = f.block_call(trap_blk, &[]);
            let unwind = f.block_call(pad, &[]);
            f.make_inst(InstData::Invoke { normal, unwind, catch }, &[])
        }
        (ExitKind::Rejoin(x), None) => {
            let dest = f.block_call(x, &call_results);
            f.make_inst(InstData::Jump { dest }, &[])
        }
        (ExitKind::Rejoin(x), Some((pad, catch))) => {
            let normal = f.block_call(x, &call_results);
            let unwind = f.block_call(pad, &[]);
            f.make_inst(InstData::Invoke { normal, unwind, catch }, &[])
        }
    };

    f.blocks[stub.index()].insts.clear();
    f.blocks[stub.index()].insts.extend(stub_prefix);
    f.blocks[stub.index()].insts.push(call_inst);
    f.blocks[stub.index()].insts.push(term_inst);
    f.blocks[stub.index()].cold = true;

    // Drop outlined non-entry blocks from `f.layout` and `f.emit_order`.
    let mut dropped = vec![false; f.blocks.len()];
    for &b in &plan.blocks {
        if b != stub {
            dropped[b.index()] = true;
        }
    }
    f.layout.retain(|b| !dropped[b.index()]);
    f.layout.extend(extra_blocks.iter().copied());
    if !f.emit_order.is_empty() {
        f.emit_order.retain(|b| !dropped[b.index()]);
        f.emit_order.extend(extra_blocks.iter().copied());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Trap, Val};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    #[test]
    fn outlines_terminal_and_rejoining_cold_regions_preserving_semantics() {
        let ir = r#"
func @hot_with_cold_regions(i64, i8, i8) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64, slow_rejoin: i8, slow_ret: i8):
  p0 = stack_addr ss0
  store x, p0
  brif slow_rejoin, block1, block2
block1:
  p1 = stack_addr ss0
  v0 = load.i64 p1
  k1 = iconst.i64 3
  a1 = iadd v0, k1
  a2 = imul a1, k1
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k1
  a6 = isub a5, v0
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k1
  store a9, p1
  jump block2
block2:
  brif slow_ret, block3, block4
block3:
  p3 = stack_addr ss0
  w0 = load.i64 p3
  c1 = iconst.i64 7
  b1 = imul w0, c1
  b2 = iadd b1, x
  b3 = bxor b2, c1
  b4 = imul b3, c1
  b5 = iadd b4, b1
  b6 = isub b5, w0
  b7 = bxor b6, b2
  b8 = imul b7, c1
  b9 = iadd b8, b4
  return b9
block4:
  p4 = stack_addr ss0
  r = load.i64 p4
  return r
}
"#;
        let mut m = parse_module(ir).unwrap();
        let eval = |m: &Module| -> Vec<i64> {
            let mut interp = Interpreter::new(m);
            [(5, 0, 0), (5, 1, 0), (5, 0, 1), (5, 1, 1)]
                .into_iter()
                .map(|(x, r1, r2)| {
                    interp
                        .call("hot_with_cold_regions", &[Val::i64(x), Val::i8(r1), Val::i8(r2)])
                        .unwrap()[0]
                        .bits as i64
                })
                .collect()
        };
        let expected = eval(&m);
        let fid = m.decls.func_by_name("hot_with_cold_regions").unwrap();
        let insts_before = m.body(fid).unwrap().num_live_insts();
        {
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(5000);
            // block0, block2, block4 are hot; block1 (rejoin) and block3 (return) are cold (0).
            f.pgo_block_counts = vec![5000, 0, 5000, 0, 5000];
        }
        let stats = run(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(stats.funcs_split, 1);
        assert_eq!(stats.regions_outlined, 2, "expected both rejoining & returning cold regions outlined");
        let insts_after = m.body(fid).unwrap().num_live_insts();
        assert!(insts_after < insts_before, "hot function must shrink: {insts_before} -> {insts_after}");

        let cold_helpers: Vec<_> = m
            .defined_funcs()
            .filter(|(id, _)| m.decls.func(*id).name.contains(".cold."))
            .collect();
        assert_eq!(cold_helpers.len(), 2);
        for (cid, cf) in cold_helpers {
            assert!(m.decls.func(cid).cold);
            assert_eq!(cf.pgo_entry_count, Some(0));
        }
        assert_eq!(eval(&m), expected);
    }

    #[test]
    fn outlines_cold_region_with_invoke_preserving_unwind_landing_pad() {
        let ir = r#"
unwind
decl @cold_throw(i64) -> i64 import
func @hot_unwind(i64, i8) -> i64 export {
block0(x: i64, fail: i8):
  brif fail, block1, block4
block1:
  k = iconst.i64 5
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  r = call @cold_throw(a9)
  invoke block2(r), catch block3
block2(rv: i64):
  return rv
block3:
  lp = landingpad
  return lp
block4:
  return x
}
"#;
        let mut m = parse_module(ir).unwrap();
        let fid = m.decls.func_by_name("hot_unwind").unwrap();
        {
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            // block0 and block4 hot; block1, block2, block3 cold.
            f.pgo_block_counts = vec![1000, 0, 0, 0, 1000];
        }
        let run_cases = |m: &Module| -> Vec<i64> {
            let mut interp = Interpreter::new(m);
            interp.register_host("cold_throw", |_, args| {
                let v = args[0].bits as i64;
                if v % 2 == 0 {
                    Ok(vec![Val::i64(v + 1)])
                } else {
                    Err(Trap::Unwind(777))
                }
            });
            [(10, 0), (10, 1), (11, 1)]
                .into_iter()
                .map(|(x, fail)| interp.call("hot_unwind", &[Val::i64(x), Val::i8(fail)]).unwrap()[0].bits as i64)
                .collect()
        };
        let expected = run_cases(&m);
        assert!(expected.contains(&777), "unwind catch path must trigger in test");
        let stats = run(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(stats.regions_outlined, 1);
        assert_eq!(run_cases(&m), expected);
    }

    #[test]
    fn skips_region_mixing_plain_unwinding_call_and_invoke() {
        let ir = r#"
unwind
decl @maythrow(i64) -> i64 import
decl @cold_throw(i64) -> i64 import
func @hot_route(i64, i8) -> i64 export {
block0(x: i64, fail: i8):
  brif fail, block1, block4
block1:
  z = call @maythrow(x)
  k = iconst.i64 5
  a1 = iadd z, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  jump block5(a9)
block5(w: i64):
  r = call @cold_throw(w)
  invoke block2(r), catch block3
block2(rv: i64):
  return rv
block3:
  lp = landingpad
  return lp
block4:
  return x
}
"#;
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        let eval = |m: &Module| -> Vec<Result<i64, Trap>> {
            let mut interp = Interpreter::new(m);
            interp.register_host("maythrow", |_, a| {
                let v = a[0].bits as i64;
                if v == 13 { Err(Trap::Unwind(555)) } else { Ok(vec![Val::i64(v)]) }
            });
            interp.register_host("cold_throw", |_, a| Ok(vec![Val::i64(a[0].bits as i64 + 1)]));
            [(13i64, 1i8), (12, 1), (13, 0)]
                .into_iter()
                .map(|(x, fl)| {
                    interp
                        .call("hot_route", &[Val::i64(x), Val::i8(fl)])
                        .map(|r| r[0].bits as i64)
                })
                .collect()
        };
        let before = eval(&m);
        assert_eq!(before[0], Err(Trap::Unwind(555)), "plain call must unwind out of hot_route");
        {
            let fid = m.decls.func_by_name("hot_route").unwrap();
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            let by_layout = [1000, 0, 0, 0, 0, 1000];
            for (i, &b) in f.layout.iter().enumerate() {
                counts[b.index()] = by_layout[i];
            }
            f.pgo_block_counts = counts;
        }
        let stats = run(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(stats.regions_outlined, 0, "must not misroute plain call unwind into stub invoke");
        assert_eq!(eval(&m), before);
    }

    #[test]
    fn skips_region_mixing_plain_call_indirect_and_invoke() {
        let ir = r#"
unwind
decl @cold_throw(i64) -> i64 import
func @hot_indirect(i64, i64, i8) -> i64 export {
  sig0 = (i64) -> i64
block0(fp: i64, x: i64, fail: i8):
  brif fail, block1, block4
block1:
  z = call_indirect sig0, fp(x)
  k = iconst.i64 5
  a1 = iadd z, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  jump block5(a9)
block5(w: i64):
  r = call @cold_throw(w)
  invoke block2(r), catch block3
block2(rv: i64):
  return rv
block3:
  lp = landingpad
  return lp
block4:
  return x
}
"#;
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        {
            let fid = m.decls.func_by_name("hot_indirect").unwrap();
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            let by_layout = [1000, 0, 0, 0, 0, 1000];
            for (i, &b) in f.layout.iter().enumerate() {
                counts[b.index()] = by_layout[i];
            }
            f.pgo_block_counts = counts;
        }
        let stats = run(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(stats.regions_outlined, 0, "must not misroute plain call_indirect unwind");
    }

    #[test]
    fn keeps_cold_only_slot_in_caller_when_diverging_region_unwinds_to_pad() {
        let ir = r#"
unwind
decl @thrower(i64) -> i64 import
func @hot_priv(i64, i8) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(x: i64, fail: i8):
  p0 = stack_addr ss0
  z = iconst.i64 0
  store z, p0
  brif fail, block1, block4
block1:
  p1 = stack_addr ss1
  k = iconst.i64 5
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  store a9, p1
  q0 = stack_addr ss0
  store p1, q0
  r = call @thrower(a9)
  invoke block2(r), catch block3
block2(rv: i64):
  trap
block3:
  lp = landingpad
  q = stack_addr ss0
  ptr = load.i64 q
  val = load.i64 ptr
  return val
block4:
  return x
}
"#;
        let mut m = parse_module(ir).unwrap();
        verify_module(&m).unwrap();
        let eval = |m: &Module| -> Vec<Result<i64, Trap>> {
            let mut interp = Interpreter::new(m);
            interp.register_host("thrower", |_, _| Err(Trap::Unwind(777)));
            [(3i64, 1i8), (3, 0)]
                .into_iter()
                .map(|(x, fl)| {
                    interp
                        .call("hot_priv", &[Val::i64(x), Val::i8(fl)])
                        .map(|r| r[0].bits as i64)
                })
                .collect()
        };
        let before = eval(&m);
        assert!(before[0].is_ok(), "landing pad must read valid value from ss1");
        {
            let fid = m.decls.func_by_name("hot_priv").unwrap();
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            let by_layout = [1000, 0, 0, 0, 1000];
            for (i, &b) in f.layout.iter().enumerate() {
                counts[b.index()] = by_layout[i];
            }
            f.pgo_block_counts = counts;
        }
        let stats = run(&mut m);
        verify_module(&m).unwrap();
        assert_eq!(stats.regions_outlined, 1, "region still outlines with shared caller slot");
        let cid = m.decls.func_by_name("hot_priv.cold.0").unwrap();
        assert!(m.body(cid).unwrap().slots.is_empty(), "cold helper must not privatize ss1");
        assert_eq!(eval(&m), before);
    }

    #[test]
    fn skips_forge_cold_helpers_as_split_targets_and_callees() {
        let make_ir = |func_name: &str, callee_name: &str| {
            format!(
                r#"
decl @{callee_name}(i64) -> i64 import
func @{func_name}(i64, i8) -> i64 export {{
block0(x: i64, fail: i8):
  brif fail, block1, block2
block1:
  k = iconst.i64 5
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  r = call @{callee_name}(a9)
  return r
block2:
  return x
}}
"#
            )
        };
        let run_case = |func_name: &str, callee_name: &str| -> PgoSplitStats {
            let mut m = parse_module(&make_ir(func_name, callee_name)).unwrap();
            verify_module(&m).unwrap();
            let fid = m.decls.func_by_name(func_name).unwrap();
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            let by_layout = [1000, 0, 1000];
            for (i, &b) in f.layout.iter().enumerate() {
                counts[b.index()] = by_layout[i];
            }
            f.pgo_block_counts = counts;
            let stats = run(&mut m);
            verify_module(&m).unwrap();
            stats
        };

        // Baseline: normal names outline the cold region.
        assert_eq!(run_case("hot_fn", "cold_sink").regions_outlined, 1);

        // Standalone forge cold helpers must neither be split nor re-outlined as callees.
        for helper in ["forge_cold_return_0", "forge_cold_args_0"] {
            assert_eq!(
                run_case(helper, "cold_sink").regions_outlined,
                0,
                "{helper} must not be split by pgo_split"
            );
            assert_eq!(
                run_case("hot_fn", helper).regions_outlined,
                0,
                "cold block calling {helper} must not be re-outlined by pgo_split"
            );
        }
    }

    #[test]
    fn skips_minsize_functions_while_splitting_speed_functions() {
        let ir = r#"
decl @cold_sink(i64) -> i64 import
func @hot_fn(i64, i8) -> i64 export {
block0(x: i64, fail: i8):
  brif fail, block1, block2
block1:
  k = iconst.i64 5
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  r = call @cold_sink(a9)
  return r
block2:
  return x
}
"#;
        let run_direct = |opt_size: OptSize| -> (PgoSplitStats, bool) {
            let mut m = parse_module(ir).unwrap();
            verify_module(&m).unwrap();
            let fid = m.decls.func_by_name("hot_fn").unwrap();
            let f = m.bodies[fid.index()].as_mut().unwrap();
            f.opt_size = opt_size;
            f.pgo_entry_count = Some(1000);
            let mut counts = vec![0u64; f.blocks.len()];
            let by_layout = [1000, 0, 1000];
            for (i, &b) in f.layout.iter().enumerate() {
                counts[b.index()] = by_layout[i];
            }
            f.pgo_block_counts = counts;
            let stats = run(&mut m);
            verify_module(&m).unwrap();
            (stats, m.decls.func_by_name("hot_fn.cold.0").is_some())
        };

        let (speed_stats, speed_has_cold) = run_direct(OptSize::None);
        assert_eq!(speed_stats.funcs_split, 1, "OptSize::None hot function must still split");
        assert_eq!(speed_stats.regions_outlined, 1);
        assert!(speed_has_cold);

        // `pgo_split` only skips `-Oz` (`OptSize::MinSize`); `-Os` (`OptSize::Size`) still splits.
        let (size_stats, size_has_cold) = run_direct(OptSize::Size);
        assert_eq!(size_stats.funcs_split, 1, "OptSize::Size (-Os) hot function must still split");
        assert_eq!(size_stats.regions_outlined, 1);
        assert!(size_has_cold);

        let (minsize_stats, minsize_has_cold) = run_direct(OptSize::MinSize);
        assert_eq!(minsize_stats.funcs_split, 0, "OptSize::MinSize hot function must not split");
        assert_eq!(minsize_stats.regions_outlined, 0);
        assert!(!minsize_has_cold);

        // Mixed-profile module under Default/Size policy splits OptSize::None and OptSize::Size
        // while skipping OptSize::MinSize; whole-module MinSize policy (-Oz) skips splitting on all functions.
        let mixed_ir = r#"
decl @hot_work(i64) -> i64 import
decl @cold_sink(i64) -> i64 import
func @hot_speed(i64, i8) -> i64 export {
block0(x: i64, fail: i8):
  brif fail, block1, block2
block1:
  k = iconst.i64 5
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  r = call @cold_sink(a9)
  return r
block2:
  h = call @hot_work(x)
  return h
}
func @hot_size(i64, i8) -> i64 export {
  opt_size s
block0(x: i64, fail: i8):
  brif fail, block1, block2
block1:
  k = iconst.i64 6
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  r = call @cold_sink(a9)
  return r
block2:
  h = call @hot_work(x)
  return h
}
func @hot_minsize(i64, i8) -> i64 export {
  opt_size z
block0(x: i64, fail: i8):
  brif fail, block1, block2
block1:
  k = iconst.i64 7
  a1 = iadd x, k
  a2 = imul a1, k
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k
  r = call @cold_sink(a9)
  return r
block2:
  h = call @hot_work(x)
  return h
}
"#;
        let run_pipeline = |policy: crate::InlinePolicy| -> (bool, bool, bool) {
            let mut m = parse_module(mixed_ir).unwrap();
            for name in ["hot_speed", "hot_size", "hot_minsize"] {
                let fid = m.decls.func_by_name(name).unwrap();
                let f = m.bodies[fid.index()].as_mut().unwrap();
                f.pgo_entry_count = Some(1000);
                let mut counts = vec![0u64; f.blocks.len()];
                for (i, &b) in f.layout.iter().enumerate() {
                    counts[b.index()] = [1000, 0, 1000][i];
                }
                f.pgo_block_counts = counts;
            }
            crate::optimize_module_hooked_for_target(
                &mut m,
                crate::OptLevel::O2,
                None,
                "x86_64-unknown-linux-gnu",
                policy,
            );
            verify_module(&m).unwrap();
            (
                m.decls.func_by_name("hot_speed.cold.0").is_some(),
                m.decls.func_by_name("hot_size.cold.0").is_some(),
                m.decls.func_by_name("hot_minsize.cold.0").is_some(),
            )
        };

        assert_eq!(
            run_pipeline(crate::InlinePolicy::Default),
            (true, true, false),
            "mixed module at O2 must split OptSize::None and OptSize::Size and skip OptSize::MinSize"
        );
        assert_eq!(
            run_pipeline(crate::InlinePolicy::Size),
            (true, true, false),
            "Size (-Os) policy must still split non-MinSize functions and skip OptSize::MinSize"
        );
        assert_eq!(
            run_pipeline(crate::InlinePolicy::MinSize),
            (false, false, false),
            "whole-module MinSize (-Oz) must skip pgo_split on all functions"
        );
    }
}
