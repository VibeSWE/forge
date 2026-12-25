//! Interprocedural function attributes, inferred bottom-up.
//!
//! A [`Summary`] says what a call of a function can do to the memory its
//! caller knows about, *if the call returns*:
//! * `no_write`: nothing the caller can observe is written (the function
//!   stores only into its own stack slots), nothing is freed, and no atomic
//!   operation or fence runs (those synchronize with other threads, which
//!   may have written). Memory facts of the caller survive the call. The
//!   call is NOT pure: it may read memory, trap, abort or never return, so
//!   it is never removed, duplicated or moved.
//! * `nocapture` (bit per parameter): the pointer passed there is only used
//!   during the call. It is not stored, returned, turned into anything but
//!   an address (compares aside), or handed to a callee that might keep it.
//!   A stack slot whose address only goes to such parameters is accessed by
//!   the function's own loads/stores and by those calls, nothing else.
//! * `readonly` (bit per parameter, implies `nocapture`): additionally
//!   nothing is written through the pointer.
//!
//! The summary of a function is computed from its body once the early
//! pipeline has run on it (so after its callees were inlined), in the
//! bottom-up order of [`crate::inline`]. A callee without a summary
//! (imported, indirect, or a cycle member that is not final yet) is assumed
//! to do anything; self-recursion is solved optimistically (greatest
//! fixpoint). A `noreturn` call is ignored only when it cannot unwind:
//! nothing runs after it. A call that may unwind hands control to the
//! cleanup code of the caller (a panic formats its message, runs hooks and
//! drops values), so its writes and captures count like any other call.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use forge_ir::*;

use crate::alias::{Base, decompose};
use crate::util::{edge, iconst_of, num_edges};

/// Parameters beyond this index are never `nocapture`/`readonly`.
pub const MAX_ARGS: usize = forge_ir::NOCAPTURE_MAX_ARGS;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Summary {
    pub no_write: bool,
    /// The (single, pointer) result is memory allocated by this call: an
    /// object that did not exist before it.
    pub ret_fresh: bool,
    pub nocapture: u32,
    pub readonly: u32,
    /// Subset of `nocapture` parameters whose value may be compared against
    /// null (or tested via `brif`/`select`, or forwarded to a callee's
    /// `null_tested` parameter). Passing a shifted pointer `p + k` (not
    /// `null_safe`) to a `null_tested` parameter tests `p == -k` and captures
    /// `p`.
    pub null_tested: u32,
}

impl Summary {
    #[inline]
    pub fn arg_nocapture(&self, k: usize) -> bool {
        k < MAX_ARGS && self.nocapture >> k & 1 != 0
    }
    /// Argument `k` may be tested against null (requires a `null_safe`
    /// argument at call sites to stay non-capturing).
    #[inline]
    pub fn arg_null_tested(&self, k: usize) -> bool {
        k < MAX_ARGS && self.null_tested >> k & 1 != 0
    }
    /// Nothing is written through argument `k` (and it is not captured).
    #[inline]
    pub fn arg_readonly(&self, k: usize) -> bool {
        self.no_write && self.arg_nocapture(k) || k < MAX_ARGS && self.readonly >> k & 1 != 0
    }
    fn encode_lo(self) -> u64 {
        VALID | (self.no_write as u64) << 62 | (self.ret_fresh as u64) << 61 | (self.nocapture as u64) | (self.readonly as u64) << MAX_ARGS
    }
    pub(crate) fn encode(self) -> u128 {
        u128::from(self.encode_lo()) | (u128::from(self.null_tested) << 64)
    }
    fn decode(x: u64, null_tested: u32) -> Option<Summary> {
        let m = (1u64 << MAX_ARGS) - 1;
        let nocapture = (x & m) as u32;
        (x & VALID != 0).then_some(Summary {
            no_write: x >> 62 & 1 != 0,
            ret_fresh: x >> 61 & 1 != 0,
            nocapture,
            readonly: (x >> MAX_ARGS & m) as u32,
            null_tested: null_tested & nocapture,
        })
    }
}

const VALID: u64 = 1 << 63;

/// One summary slot per function of a module, filled as functions finish.
pub struct Summaries {
    v: Vec<AtomicU64>,
    /// Per-function [`Summary::null_tested`] masks, published before `v`
    /// transitions to `VALID` (Release/Acquire on `v`).
    null_tested: Vec<AtomicU32>,
    /// What the signature alone promises ([`abi_nocapture`]).
    abi: Vec<u32>,
    /// Functions inferred never to unwind ([`body_nounwind`]); only filled
    /// in for modules with `panic=unwind`.
    nounwind: Vec<std::sync::atomic::AtomicBool>,
}

/// `f` cannot unwind into its caller: every call that is not an invoking
/// call (those unwind into a landing pad of `f`, whose own calls count) is
/// a direct call of a function that does not unwind (`known`, or `f`
/// itself). The landing pad of an invoking call that does not unwind is
/// never entered, and what only such pads lead to (their
/// `_Unwind_Resume`) is not looked at: drop glue that calls itself for a
/// boxed field invokes itself, to free the box if the inner drop unwinds.
pub fn body_nounwind(f: &Function, me: FuncId, decls: &ModuleDecls, known: &dyn Fn(FuncId) -> bool) -> bool {
    if decls.func(me).linkage == Linkage::Weak {
        return false;
    }
    let quiet = |callee: FuncId| callee == me || decls.func(callee).nounwind || known(callee);
    let Some(entry) = f.entry_block() else { return true };
    let mut seen = vec![false; f.blocks.len()];
    seen[entry.index()] = true;
    let mut stack = vec![entry];
    while let Some(b) = stack.pop() {
        let invoking = f.invoking_call(b);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if Some(i) != invoking && !quiet(callee) {
                        return false;
                    }
                }
                InstData::CallIndirect { .. } if Some(i) != invoking => return false,
                _ => {}
            }
        }
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push(s);
            }
        };
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. } => {
                reach(normal.block);
                if has_unwind_edge(f, invoking, &quiet) {
                    reach(unwind.block);
                }
            }
            _ => f.for_each_dest(t, |bc| reach(bc.block)),
        }
    }
    true
}

fn has_unwind_edge(f: &Function, invoking: Option<Inst>, quiet: &impl Fn(FuncId) -> bool) -> bool {
    invoking.is_some_and(|c| !matches!(*f.inst(c), InstData::Call { callee, .. } if quiet(callee)))
}

/// Evaluate [`body_nounwind`] and collect every non-self, non-declared-nounwind
/// callee encountered on blocks reachable under `known` (both non-invoking and
/// invoking calls). Only changes to those callees can ever flip a `true` result
/// to `false`.
fn body_nounwind_deps(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    known: &dyn Fn(FuncId) -> bool,
    deps: &mut Vec<u32>,
) -> bool {
    let quiet = |callee: FuncId| callee == me || decls.func(callee).nounwind || known(callee);
    let Some(entry) = f.entry_block() else { return true };
    let mut seen = vec![false; f.blocks.len()];
    seen[entry.index()] = true;
    let mut stack = vec![entry];
    while let Some(b) = stack.pop() {
        let invoking = f.invoking_call(b);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if Some(i) != invoking {
                        if !quiet(callee) {
                            return false;
                        }
                        if callee != me && !decls.func(callee).nounwind {
                            deps.push(callee.index() as u32);
                        }
                    } else if callee != me && !decls.func(callee).nounwind {
                        deps.push(callee.index() as u32);
                    }
                }
                InstData::CallIndirect { .. } if Some(i) != invoking => return false,
                _ => {}
            }
        }
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push(s);
            }
        };
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. } => {
                reach(normal.block);
                if has_unwind_edge(f, invoking, &quiet) {
                    reach(unwind.block);
                }
            }
            _ => f.for_each_dest(t, |bc| reach(bc.block)),
        }
    }
    true
}

/// [`body_nounwind`] for a whole module, cycles included (greatest fixpoint).
/// `proven` holds any already settled proofs for this set of bodies.
pub(crate) fn solve_nounwind(bodies: &[Option<Function>], decls: &ModuleDecls, locals_only: bool, proven: &[bool]) -> Vec<bool> {
    let n = decls.funcs.len();
    if !decls.unwind {
        return vec![false; n];
    }
    let mut nu: Vec<bool> = (0..n)
        .map(|i| {
            bodies.get(i).is_some_and(|b| b.is_some())
                && decls.funcs[i].linkage != Linkage::Weak
                && (!locals_only || decls.funcs[i].linkage == Linkage::Local)
        })
        .collect();
    let check_ids: Vec<usize> = (0..n)
        .filter(|&i| nu[i] && !proven.get(i).copied().unwrap_or(false))
        .collect();
    let nc = check_ids.len();
    if nc == 0 {
        return nu;
    }
    // Round 1 in parallel: check every candidate against the initial optimistic
    // `nu` and record the callees that each surviving candidate depends on.
    let threads = forge_ir::threads::limit().min(nc / 64 + 1);
    let mut per_cand_deps: Vec<Option<Vec<u32>>> = vec![None; nc];
    if threads <= 1 {
        for (pos, &fi) in check_ids.iter().enumerate() {
            let b = bodies[fi].as_ref().unwrap();
            let mut deps = Vec::new();
            if body_nounwind_deps(b, FuncId::new(fi), decls, &|g| nu[g.index()], &mut deps) {
                deps.sort_unstable();
                deps.dedup();
                per_cand_deps[pos] = Some(deps);
            }
        }
    } else {
        type DepSlot = Vec<(usize, Option<Vec<u32>>)>;
        let chunk = nc.div_ceil(threads);
        let slots: Vec<std::sync::Mutex<DepSlot>> =
            (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let nu_ref = &nu;
        let ids_ref = &check_ids;
        forge_ir::threads::run(threads, || {
            loop {
                let cid = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cid >= threads {
                    break;
                }
                let start = (cid * chunk).min(nc);
                let end = (start + chunk).min(nc);
                let mut local = Vec::with_capacity(end - start);
                for (off, &fi) in ids_ref[start..end].iter().enumerate() {
                    let b = bodies[fi].as_ref().unwrap();
                    let mut deps = Vec::new();
                    if body_nounwind_deps(b, FuncId::new(fi), decls, &|g| nu_ref[g.index()], &mut deps) {
                        deps.sort_unstable();
                        deps.dedup();
                        local.push((start + off, Some(deps)));
                    } else {
                        local.push((start + off, None));
                    }
                }
                *slots[cid].lock().unwrap() = local;
            }
        });
        for slot in slots {
            for (pos, res) in slot.into_inner().unwrap() {
                per_cand_deps[pos] = res;
            }
        }
    }
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    for (pos, &fi) in check_ids.iter().enumerate() {
        match &per_cand_deps[pos] {
            Some(deps) => {
                for &g in deps {
                    callers[g as usize].push(fi as u32);
                }
            }
            None => {
                nu[fi] = false;
                queue.push_back(fi as u32);
            }
        }
    }
    // Propagate `false` backwards along recorded dependency edges. If a caller
    // remains `true` after an invoking callee flips (opening its unwind pad),
    // record any newly exposed callees from that pad too.
    let mut new_deps = Vec::new();
    while let Some(g) = queue.pop_front() {
        let list = std::mem::take(&mut callers[g as usize]);
        for caller in list {
            let ci = caller as usize;
            if !nu[ci] {
                continue;
            }
            new_deps.clear();
            let b = bodies[ci].as_ref().unwrap();
            if !body_nounwind_deps(b, FuncId::new(ci), decls, &|x| nu[x.index()], &mut new_deps) {
                nu[ci] = false;
                queue.push_back(caller);
            } else {
                new_deps.sort_unstable();
                new_deps.dedup();
                for &dep in &new_deps {
                    if nu[dep as usize] && !callers[dep as usize].contains(&caller) {
                        callers[dep as usize].push(caller);
                    }
                }
            }
        }
    }
    nu
}

/// Publish final local proofs for the machine unwind-table writer.
pub(crate) fn mark_local_nounwind(m: &mut Module) {
    let proofs = solve_nounwind(&m.bodies, &m.decls, true, &[]);
    for (d, proven) in m.decls.funcs.iter_mut().zip(proofs) {
        d.nounwind |= proven;
    }
}

/// Persists inferred per-parameter `nocapture` masks on [`FuncDecl::nocapture`]
/// so codegen can prove local stack addresses do not escape across earlier
/// calls before a tail call. Excludes `null_tested` parameters because
/// `tail_call` trusts `FuncDecl::nocapture` for arbitrary stack-derived
/// arguments (including shifted `p + k` probes).
pub(crate) fn mark_nocapture(m: &mut Module) {
    let Some(sums) = solve_module(&m.bodies, &m.decls) else { return };
    for (i, d) in m.decls.funcs.iter_mut().enumerate() {
        let abi = abi_nocapture(&d.sig);
        d.nocapture = if d.linkage == Linkage::Weak {
            abi
        } else if let Some(s) = sums.get(FuncId::new(i)) {
            (s.nocapture & !s.null_tested) | abi
        } else {
            abi
        };
    }
}

/// The parameters the ABI says are not captured: the return slot and
/// values passed by reference (`ArgPurpose`). This holds for any callee,
/// known or not.
pub fn abi_nocapture(sig: &Signature) -> u32 {
    let mut m = 0;
    for (k, p) in sig.params.iter().enumerate().take(MAX_ARGS) {
        if matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef) {
            m |= 1 << k;
        }
    }
    m
}

impl Summaries {
    /// Empty table with the well-known imports filled in.
    pub fn new(decls: &ModuleDecls) -> Summaries {
        let mut v = Vec::with_capacity(decls.funcs.len());
        let mut null_tested = Vec::with_capacity(decls.funcs.len());
        for d in &decls.funcs {
            match well_known(d) {
                Some(s) => {
                    v.push(AtomicU64::new(s.encode_lo()));
                    null_tested.push(AtomicU32::new(s.null_tested));
                }
                None => {
                    v.push(AtomicU64::new(0));
                    null_tested.push(AtomicU32::new(0));
                }
            }
        }
        let abi = decls.funcs.iter().map(|d| abi_nocapture(&d.sig) | d.nocapture).collect();
        let nounwind = decls.funcs.iter().map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        Summaries { v, null_tested, abi, nounwind }
    }
    pub fn set_nounwind(&self, f: FuncId) {
        self.nounwind[f.index()].store(true, Ordering::Release);
    }
    #[inline]
    pub fn nounwind(&self, f: FuncId) -> bool {
        self.nounwind.get(f.index()).is_some_and(|b| b.load(Ordering::Acquire))
    }
    /// Publishes the summary for `f`. Each `FuncId` must be published at most
    /// once so concurrent readers observing `VALID` with `Acquire` cannot mix
    /// `null_tested` and `v` halves from different writes.
    pub fn set(&self, f: FuncId, mut s: Summary) {
        let abi = self.abi[f.index()];
        let forced_abi = abi & !s.nocapture;
        s.nocapture |= abi;
        s.null_tested = (s.null_tested | forced_abi) & s.nocapture;
        self.null_tested[f.index()].store(s.null_tested, Ordering::Relaxed);
        self.v[f.index()].store(s.encode_lo(), Ordering::Release);
    }
    /// The summary of `f`, or what its signature promises.
    #[inline]
    pub fn get(&self, f: FuncId) -> Option<Summary> {
        let lo = self.v.get(f.index())?.load(Ordering::Acquire);
        if lo & VALID != 0 {
            let nt = self.null_tested[f.index()].load(Ordering::Relaxed);
            Summary::decode(lo, nt)
        } else {
            self.abi_only(f)
        }
    }
    #[inline]
    pub fn abi_only(&self, f: FuncId) -> Option<Summary> {
        let m = *self.abi.get(f.index())?;
        (m != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: m, readonly: 0, null_tested: m })
    }
}

/// A nonreturning call has no continuation only when it cannot unwind.
/// A panic can run user formatting, hooks and cleanups with observable effects.
pub fn ignores_noreturn_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    decls.func(callee).noreturn && !decls.may_unwind(callee)
}

/// Imported functions with known behaviour (exact symbols, see
/// `heapfwd::callee_is`): the libc readers, and the Rust allocation entry
/// points, which hand out fresh memory and write nothing a caller can name.
/// (`__rust_dealloc`/`__rust_realloc` free memory: not `no_write`.)
fn well_known(d: &FuncDecl) -> Option<Summary> {
    if d.linkage != Linkage::Import {
        return None;
    }
    let all = (1u32 << d.sig.params.len().min(MAX_ARGS)) - 1;
    if crate::util::is_pure_backend_intrinsic(d) {
        // Pure value-transforming intrinsics do not write memory, but their
        // results can carry input bits (e.g. `pext`/`pdep`/`crc32`), so do
        // not mark their inputs `nocapture`.
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    if let Some((spec, _)) = forge_ir::x86_intrinsic::lookup_x86_intrinsic(&d.name)
        && matches!(
            spec.kind,
            forge_ir::x86_intrinsic::X86IntrinsicKind::AvxBroadcastMem
                | forge_ir::x86_intrinsic::X86IntrinsicKind::AvxMaskLoad
                | forge_ir::x86_intrinsic::X86IntrinsicKind::Avx2Gather
                | forge_ir::x86_intrinsic::X86IntrinsicKind::EvexMaskLoad
        )
    {
        // A gather's pointer follows its passthrough vector.
        let gather = spec.kind == forge_ir::x86_intrinsic::X86IntrinsicKind::Avx2Gather;
        let ptrs = all & if gather { 0b10 } else { 0b1 };
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 });
    }
    let n = d.name.as_str();
    if matches!(n, "memcmp" | "bcmp") {
        let ptrs = all & 0b11;
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 });
    }
    if n == "strlen" {
        let ptrs = all & 0b1;
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 });
    }
    let rustc = |name: &str| n == name || n.starts_with("_R") && n.contains("7___rustc") && n.ends_with(&format!("{}_{}", name.len(), name));
    if rustc("__rust_alloc") || rustc("__rust_alloc_zeroed") {
        return Some(Summary { no_write: true, ret_fresh: true, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    if rustc("__rust_no_alloc_shim_is_unstable_v2") {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    if rustc("__rust_realloc") {
        // The old block is gone; the result is a new object.
        return Some(Summary { no_write: false, ret_fresh: true, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    None
}

/// What a pass may read of the table. During the bottom-up phase only
/// summaries that are guaranteed final are visible, so that the result does
/// not depend on thread timing: not the function's own, and not those of
/// functions the scheduler does not order (recursion heads: calls to them
/// from their cycle are not dependencies, and inlining spreads such calls).
#[derive(Copy, Clone)]
pub struct AttrView<'a> {
    pub table: &'a Summaries,
    /// `(unordered functions, the function being optimized)`; `None` once
    /// every summary is final.
    pub hidden: Option<(&'a BitSet, FuncId)>,
}

thread_local! {
    static QUERIES: std::cell::RefCell<Option<rustc_hash::FxHashSet<FuncId>>> = const { std::cell::RefCell::new(None) };
}

/// Track precisely which summaries a cached bottom-up pass consulted,
/// including indirect calls it resolved while rewriting the function.
pub(crate) fn track_queries<R>(f: impl FnOnce() -> R) -> (R, Vec<FuncId>) {
    struct Restore(Option<rustc_hash::FxHashSet<FuncId>>);
    impl Drop for Restore {
        fn drop(&mut self) { QUERIES.replace(self.0.take()); }
    }
    let _guard = Restore(QUERIES.replace(Some(Default::default())));
    let result = f();
    let reads = QUERIES.take().unwrap().into_iter().collect();
    (result, reads)
}

#[inline]
fn note_query(id: FuncId) {
    QUERIES.with_borrow_mut(|reads| {
        if let Some(reads) = reads { reads.insert(id); }
    });
}

impl AttrView<'_> {
    #[inline]
    pub fn get(&self, g: FuncId) -> Option<Summary> {
        note_query(g);
        if let Some((unordered, me)) = self.hidden
            && (g == me || unordered.contains(g.index()))
        {
            return self.table.abi_only(g);
        }
        self.table.get(g)
    }
    /// `g` was inferred never to unwind (same visibility rule).
    #[inline]
    pub fn nounwind(&self, g: FuncId) -> bool {
        note_query(g);
        if let Some((unordered, me)) = self.hidden
            && (g == me || unordered.contains(g.index()))
        {
            return false;
        }
        self.table.nounwind(g)
    }
}

/// The summary of `callee` for a pass (none without module context).
#[inline]
pub fn summary_of(cx: &crate::PassCtx, callee: FuncId) -> Option<Summary> {
    cx.attrs.as_ref().and_then(|a| a.get(callee))
}

/// Whether instruction `d` may write memory the function's caller-visible
/// facts are about, or synchronize with another thread: `writes_memory`
/// minus calls of `no_write` functions and lifetime markers. Its callers
/// carry known values over what does not clobber: past a marker the slot
/// holds no defined value, so the one carried over refines it.
#[inline]
pub fn inst_clobbers(cx: &crate::PassCtx, d: &InstData) -> bool {
    match *d {
        InstData::Call { callee, .. } => !summary_of(cx, callee).is_some_and(|s| s.no_write),
        InstData::Lifetime { .. } => false,
        _ => d.writes_memory(),
    }
}

/// [`inst_clobbers`] for any instruction of a block.
pub fn block_clobbers(f: &Function, cx: &crate::PassCtx, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| inst_clobbers(cx, f.inst(i)))
}

/// The reachable CFG after ignoring unwind edges that cannot be taken.
struct EffectPaths {
    live: BitSet,
    no_unwind: BitSet,
}

impl EffectPaths {
    fn new(f: &Function, quiet: &impl Fn(FuncId) -> bool) -> Option<Self> {
        if !f.has_invoke() {
            return None;
        }
        let entry = f.entry_block()?;
        let mut paths = Self { live: BitSet::new(f.blocks.len()), no_unwind: BitSet::new(f.blocks.len()) };
        let mut stack = vec![entry];
        let mut pruned = false;
        while let Some(b) = stack.pop() {
            if !paths.live.insert(b.index()) {
                continue;
            }
            let Some(t) = f.terminator(b) else { continue };
            match *f.inst(t) {
                InstData::Invoke { normal, .. } if !has_unwind_edge(f, f.invoking_call(b), quiet) => {
                    paths.no_unwind.insert(b.index());
                    stack.push(normal.block);
                    pruned = true;
                }
                _ => f.for_each_dest(t, |dest| stack.push(dest.block)),
            }
        }
        pruned.then_some(paths)
    }
}

/// Computes the summary of `f` (function `me`); `lookup` gives the
/// summaries of its callees that are final.
pub fn summarize(f: &Function, me: FuncId, decls: &ModuleDecls, lookup: &dyn Fn(FuncId) -> Option<Summary>) -> Option<Summary> {
    summarize_on_paths(f, me, decls, lookup, None)
}

#[derive(Default)]
struct FnAttrScratch {
    taint: Vec<u32>,
    taint2: Vec<u32>,
    affine: Vec<u32>,
    null_safe: Vec<u32>,
    seen: Vec<bool>,
    /// The instructions a round of [`compute_affine_and_null_safe`] goes
    /// through, with their blocks.
    work: Vec<(Block, Inst)>,
}

thread_local! {
    static FNATTR_SCRATCH: std::cell::RefCell<FnAttrScratch> = std::cell::RefCell::new(FnAttrScratch::default());
}

fn recycle_scratch(sc: FnAttrScratch) {
    if sc.taint.capacity() <= 1 << 16
        && sc.taint2.capacity() <= 1 << 16
        && sc.affine.capacity() <= 1 << 16
        && sc.null_safe.capacity() <= 1 << 16
        && sc.seen.capacity() <= 1 << 16
        && sc.work.capacity() <= 1 << 16
    {
        let _ = FNATTR_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

/// Sentinel for an unvisited block parameter during `affine` / `null_safe`
/// intersection. Valid masks only use bits `0..MAX_ARGS` (`MAX_ARGS == 30`).
const FNATTR_MASK_UNSET: u32 = u32::MAX;

#[inline]
fn meet_fnattr_mask(a: u32, b: u32) -> u32 {
    if a == FNATTR_MASK_UNSET {
        b
    } else if b == FNATTR_MASK_UNSET {
        a
    } else {
        a & b
    }
}

/// Computes `sc.affine` and `sc.null_safe` from the conservative raw `sc.taint`:
/// * `affine[v]` has bit `k` set iff `v` is cleanly `param_k + offset` where
///   `offset` is independent of `param_k` (`nonnull`, `iadd`, `isub`, `select`,
///   block params).
/// * `null_safe[v]` has bit `k` set iff `v` is always `param_k` itself or `0`
///   (`nonnull`, `iconst 0`, `select`, block params), so testing `v == 0` or
///   `v != 0` reveals no address bits of a non-null `param_k`.
///
/// The walk that sets the starting values also finds whether a branch goes
/// back to a block already walked, and lists the instructions a round can
/// change a mask at, in walk order; the rounds go through that list only.
/// Any other instruction leaves both masks as they are: no rule reads it,
/// an `iadd`/`isub` that carries no taint only ever has operands whose
/// `affine` is 0 (it writes the 0 it has), and a branch without arguments
/// merges nothing. A round over the list is a round over the body.
fn compute_affine_and_null_safe(
    f: &Function,
    entry: Block,
    ptrs: u32,
    paths: Option<&EffectPaths>,
    sc: &mut FnAttrScratch,
) {
    let nv = f.values.len();
    sc.affine.clear();
    sc.affine.resize(nv, 0);
    sc.null_safe.clear();
    sc.null_safe.resize(nv, 0);
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            sc.affine[p.index()] = 1 << k;
            sc.null_safe[p.index()] = 1 << k;
        }
    }
    sc.work.clear();
    sc.seen.fill(false);
    let mut has_back = false;
    for &b in &f.layout {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        sc.seen[b.index()] = true;
        if b != entry {
            for &pv in f.block_params(b) {
                if sc.taint[pv.index()] != 0 {
                    sc.affine[pv.index()] = FNATTR_MASK_UNSET;
                    sc.null_safe[pv.index()] = FNATTR_MASK_UNSET;
                }
            }
        }
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { ty, imm } if crate::util::mask(ty, imm as i128 as u128) == 0 => {
                    sc.null_safe[f.first_result(i).index()] = ptrs;
                }
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Select { .. } => {
                    let dst = f.first_result(i).index();
                    if sc.taint[dst] != 0 {
                        sc.affine[dst] = FNATTR_MASK_UNSET;
                        sc.null_safe[dst] = FNATTR_MASK_UNSET;
                    }
                    sc.work.push((b, i));
                }
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {
                    let dst = f.first_result(i).index();
                    if sc.taint[dst] != 0 {
                        sc.affine[dst] = FNATTR_MASK_UNSET;
                        sc.work.push((b, i));
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                    let mut merges = false;
                    for e in 0..affine_edges(f, b, i, paths) {
                        let bc = edge(f, i, e);
                        has_back |= sc.seen[bc.block.index()];
                        merges |= !f.list(bc.args).is_empty();
                    }
                    if merges {
                        sc.work.push((b, i));
                    }
                }
                _ => {}
            }
        }
    }
    let mut converged = false;
    for round in 0..32 {
        let mut changed = false;
        for &(b, i) in &sc.work {
            changed |= affine_step(f, b, i, paths, &sc.taint, &mut sc.affine, &mut sc.null_safe);
        }
        if !changed || (round == 0 && !has_back) {
            converged = true;
            break;
        }
    }
    if !converged {
        sc.affine.fill(0);
        sc.null_safe.fill(0);
        return;
    }
    if cfg!(debug_assertions) {
        let mut listed = vec![false; f.insts.len()];
        for &(_, i) in &sc.work {
            listed[i.index()] = true;
        }
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            for &i in f.block_insts(b) {
                assert!(
                    listed[i.index()] || !affine_step(f, b, i, paths, &sc.taint, &mut sc.affine, &mut sc.null_safe),
                    "forge-opt: an instruction left out of the affine rounds moves a mask in {}",
                    f.name
                );
            }
        }
    }
    for m in &mut sc.affine {
        if *m == FNATTR_MASK_UNSET {
            *m = 0;
        }
    }
    for m in &mut sc.null_safe {
        if *m == FNATTR_MASK_UNSET {
            *m = 0;
        }
    }
}

/// The edges of terminator `i` of block `b` that [`compute_affine_and_null_safe`]
/// merges along: the normal one alone when the unwind edge cannot be taken.
#[inline]
fn affine_edges(f: &Function, b: Block, i: Inst, paths: Option<&EffectPaths>) -> usize {
    if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) }
}

/// One instruction of a round of [`compute_affine_and_null_safe`]; returns
/// whether a mask changed.
#[inline]
fn affine_step(
    f: &Function,
    b: Block,
    i: Inst,
    paths: Option<&EffectPaths>,
    taint: &[u32],
    affine: &mut [u32],
    null_safe: &mut [u32],
) -> bool {
    let mut changed = false;
    match *f.inst(i) {
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
            for e in 0..affine_edges(f, b, i, paths) {
                let bc = edge(f, i, e);
                for (k, &a) in f.list(bc.args).iter().enumerate() {
                    let av = f.resolve(a).index();
                    let pv = f.block_params(bc.block)[k].index();
                    let ma = meet_fnattr_mask(affine[pv], affine[av]);
                    if ma != affine[pv] {
                        affine[pv] = ma;
                        changed = true;
                    }
                    let mn = meet_fnattr_mask(null_safe[pv], null_safe[av]);
                    if mn != null_safe[pv] {
                        null_safe[pv] = mn;
                        changed = true;
                    }
                }
            }
        }
        InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
            let av = f.resolve(arg).index();
            let dst = f.first_result(i).index();
            let ma = affine[av];
            if affine[dst] != ma {
                affine[dst] = ma;
                changed = true;
            }
            let mn = null_safe[av];
            if null_safe[dst] != mn {
                null_safe[dst] = mn;
                changed = true;
            }
        }
        InstData::Select { args: [a, b_val], .. } => {
            let (ai, bi) = (f.resolve(a).index(), f.resolve(b_val).index());
            let dst = f.first_result(i).index();
            let ma = meet_fnattr_mask(affine[ai], affine[bi]);
            if affine[dst] != ma {
                affine[dst] = ma;
                changed = true;
            }
            let mn = meet_fnattr_mask(null_safe[ai], null_safe[bi]);
            if null_safe[dst] != mn {
                null_safe[dst] = mn;
                changed = true;
            }
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
            let (xi, yi) = (f.resolve(x).index(), f.resolve(y).index());
            let (ax, ay) = (affine[xi], affine[yi]);
            if ax != FNATTR_MASK_UNSET && ay != FNATTR_MASK_UNSET {
                let (tx, ty) = (taint[xi], taint[yi]);
                let ma = (ax & !ty) | (ay & !tx);
                let dst = f.first_result(i).index();
                if affine[dst] != ma {
                    affine[dst] = ma;
                    changed = true;
                }
            }
        }
        InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
            let (xi, yi) = (f.resolve(x).index(), f.resolve(y).index());
            let ax = affine[xi];
            if ax != FNATTR_MASK_UNSET {
                let ma = ax & !taint[yi];
                let dst = f.first_result(i).index();
                if affine[dst] != ma {
                    affine[dst] = ma;
                    changed = true;
                }
            }
        }
        _ => {}
    }
    changed
}

/// Returns `(leaked, null_tested)`:
/// * `leaked`: pointer parameters whose numeric address bits may leak through
///   comparison, control-flow, or non-affine memory addressing in `d`.
/// * `null_tested`: pointer parameters tested for null via a `null_safe` value
///   in `Icmp` (`== 0` / `!= 0`), `Brif`, or `Select`.
#[inline]
fn inst_address_leak(f: &Function, d: &InstData, t: &dyn Fn(Value) -> u32, affine: &[u32], null_safe: &[u32]) -> (u32, u32) {
    let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
    match *d {
        InstData::Icmp { cc, args: [x, y] } => {
            let (xr, yr) = (f.resolve(x), f.resolve(y));
            let (tx, ty) = (t(xr), t(yr));
            let tab = tx | ty;
            if tab == 0 {
                return (0, 0);
            }
            let mut nt = 0u32;
            let safe = if matches!(cc, IntCC::Eq | IntCC::Ne) {
                let mut s = affine[xr.index()] & affine[yr.index()];
                if ty == 0 && is_zero(yr) {
                    let n = tx & null_safe[xr.index()];
                    s |= n;
                    nt |= n;
                }
                if tx == 0 && is_zero(xr) {
                    let n = ty & null_safe[yr.index()];
                    s |= n;
                    nt |= n;
                }
                s
            } else {
                0
            };
            (tab & !safe, nt)
        }
        InstData::Fcmp { args: [x, y], .. } => (t(x) | t(y), 0),
        InstData::Brif { cond, .. } | InstData::Select { cond, .. } => {
            let cr = f.resolve(cond);
            let tc = t(cr);
            let nt = tc & null_safe[cr.index()];
            (tc & !nt, nt)
        }
        InstData::Switch { arg, .. } => (t(arg), 0),
        InstData::Load { addr, .. }
        | InstData::AtomicLoad { addr, .. }
        | InstData::Store { addr, .. }
        | InstData::AtomicStore { addr, .. }
        | InstData::AtomicRmw { addr, .. }
        | InstData::AtomicCas { addr, .. } => {
            let ar = f.resolve(addr);
            (t(ar) & !(affine[ar.index()] | null_safe[ar.index()]), 0)
        }
        InstData::MemOp { kind, args: [dst, src, _] } => {
            let dr = f.resolve(dst);
            let mut leak = t(dr) & !(affine[dr.index()] | null_safe[dr.index()]);
            if kind != MemOpKind::Set {
                let sr = f.resolve(src);
                leak |= t(sr) & !(affine[sr.index()] | null_safe[sr.index()]);
            }
            (leak, 0)
        }
        _ => (0, 0),
    }
}

/// Refines `taint` when a function subtracts two pointers cleanly derived from
/// the same pointer parameter (`p_end - p_start`, e.g. slice length passed to
/// `memcpy`). Shifting `param_k` by `+delta` shifts both operands by `+delta`,
/// so `p_end - p_start` is invariant under `param_k` as long as `param_k`'s
/// numeric address is not leaked into comparisons, control flow, or non-affine
/// memory addressing.
fn cancel_same_root_subs(
    f: &Function,
    entry: Block,
    ptrs: u32,
    paths: Option<&EffectPaths>,
    sc: &mut FnAttrScratch,
) {
    let nv = f.values.len();
    // 1. Check which pointer params may leak numeric address bits via compares,
    //    control flow, or non-affine memory indexing.
    let mut leaked = 0u32;
    {
        let t = |v: Value| sc.taint[f.resolve(v).index()];
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            for &i in f.block_insts(b) {
                leaked |= inst_address_leak(f, f.inst(i), &t, &sc.affine, &sc.null_safe).0;
            }
        }
    }
    // Verify at least one `isub` actually cancels a non-leaked param bit.
    let mut can_cancel = false;
    for &b in &f.layout {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        for &i in f.block_insts(b) {
            if let InstData::Binary { op: BinaryOp::Isub, args: [x, y] } = *f.inst(i) {
                let common = sc.affine[f.resolve(x).index()] & sc.affine[f.resolve(y).index()] & !leaked;
                if common != 0 {
                    can_cancel = true;
                    break;
                }
            }
        }
        if can_cancel {
            break;
        }
    }
    if !can_cancel {
        return;
    }
    // 2. Recompute monotone taint with same-root `isub` cancellation applied.
    sc.taint2.clear();
    sc.taint2.resize(nv, 0);
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            sc.taint2[p.index()] = 1 << k;
        }
    }
    for round in 0..=32 {
        if round == 32 {
            return;
        }
        let mut changed = false;
        let mut has_back = false;
        if round == 0 {
            sc.seen.fill(false);
        }
        for &b in &f.layout {
            if paths.is_some_and(|p| !p.live.contains(b.index())) {
                continue;
            }
            if round == 0 {
                sc.seen[b.index()] = true;
            }
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                match *d {
                    InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                        let count = if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) };
                        for e in 0..count {
                            let bc = edge(f, i, e);
                            if round == 0 && sc.seen[bc.block.index()] {
                                has_back = true;
                            }
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                let t = sc.taint2[f.resolve(a).index()];
                                let pv = f.block_params(bc.block)[k];
                                if t & !sc.taint2[pv.index()] != 0 {
                                    sc.taint2[pv.index()] |= t;
                                    changed = true;
                                }
                            }
                        }
                    }
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::VariadicStart
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::Trap { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. }
                    | InstData::Load { .. }
                    | InstData::AtomicLoad { .. }
                    | InstData::AtomicRmw { .. }
                    | InstData::AtomicCas { .. }
                    | InstData::Call { .. }
                    | InstData::CallIndirect { .. } => {}
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let mut t = sc.taint2[x.index()] | sc.taint2[y.index()];
                        let cancel = sc.affine[x.index()] & sc.affine[y.index()] & !leaked;
                        t &= !cancel;
                        if t != 0 {
                            let r = f.first_result(i);
                            if t & !sc.taint2[r.index()] != 0 {
                                sc.taint2[r.index()] |= t;
                                changed = true;
                            }
                        }
                    }
                    _ => {
                        if f.num_results(i) == 0 {
                            continue;
                        }
                        let mut t = 0;
                        f.for_each_arg(i, |v| t |= sc.taint2[f.resolve(v).index()]);
                        if t != 0 {
                            for r in f.inst_results(i) {
                                if t & !sc.taint2[r.index()] != 0 {
                                    sc.taint2[r.index()] |= t;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed || (round == 0 && !has_back) {
            break;
        }
    }
    std::mem::swap(&mut sc.taint, &mut sc.taint2);
}

fn summarize_on_paths(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    paths: Option<&EffectPaths>,
) -> Option<Summary> {
    let entry = f.entry_block()?;
    let d = decls.func(me);
    if d.linkage == Linkage::Weak {
        return None;
    }
    let params = f.block_params(entry);
    if f.sig.variadic_from.is_some() || f.sig != d.sig || params.len() != f.sig.params.len() {
        return None;
    }
    let mut ptrs = 0u32;
    let ptr_ty = f.ptr_ty();
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if f.value_type(p) == ptr_ty {
            ptrs |= 1 << k;
        }
    }
    let ret_fresh = ret_fresh_of(f, me, decls, lookup, paths);
    if ptrs == 0 {
        let assume = Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0, null_tested: 0 };
        let s = effects(f, me, decls, lookup, &|_| 0, &[], &[], assume, paths);
        return Some(Summary { no_write: s.no_write, ret_fresh, nocapture: 0, readonly: 0, null_tested: 0 });
    }
    let mut sc = FNATTR_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    // Taint: which pointer params each value is computed from.
    sc.taint.clear();
    sc.taint.resize(f.values.len(), 0);
    let taint = &mut sc.taint;
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            taint[p.index()] = 1 << k;
        }
    }
    let mut recursive = false;
    let mut has_tainted_sub = false;
    {
        sc.seen.clear();
        sc.seen.resize(f.blocks.len(), false);
        let seen = &mut sc.seen;
        let mut rounds = 0;
        loop {
            let mut changed = false;
            let mut has_back = false;
            for &b in &f.layout {
                if paths.is_some_and(|p| !p.live.contains(b.index())) {
                    continue;
                }
                if rounds == 0 {
                    seen[b.index()] = true;
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    match d {
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                            let count = if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) };
                            for e in 0..count {
                                let bc = edge(f, i, e);
                                if rounds == 0 && seen[bc.block.index()] {
                                    has_back = true;
                                }
                                for (k, &a) in f.list(bc.args).iter().enumerate() {
                                    let t = taint[f.resolve(a).index()];
                                    let pv = f.block_params(bc.block)[k];
                                    if t & !taint[pv.index()] != 0 {
                                        taint[pv.index()] |= t;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        // Comparisons, loads and calls do not directly carry
                        // pointer bits here; `effects` checks them for address
                        // leaks and captures.
                        InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Vconst { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::TlsAddr { .. }
                        | InstData::VariadicStart
                        | InstData::LandingPad
                        | InstData::Fence { .. }
                        | InstData::Trap { .. }
                        | InstData::Icmp { .. }
                        | InstData::Fcmp { .. }
                        | InstData::Load { .. }
                        | InstData::AtomicLoad { .. }
                        | InstData::AtomicRmw { .. }
                        | InstData::AtomicCas { .. }
                        | InstData::CallIndirect { .. } => {}
                        InstData::Call { callee, .. } => {
                            recursive |= *callee == me;
                        }
                        _ => {
                            if f.num_results(i) == 0 {
                                continue;
                            }
                            if let InstData::Binary { op: BinaryOp::Isub, args: [x, y] } = *d {
                                let (tx, ty) = (taint[f.resolve(x).index()], taint[f.resolve(y).index()]);
                                if tx & ty != 0 {
                                    has_tainted_sub = true;
                                }
                            }
                            let mut t = 0;
                            f.for_each_arg(i, |v| t |= taint[f.resolve(v).index()]);
                            if t != 0 {
                                for r in f.inst_results(i) {
                                    if t & !taint[r.index()] != 0 {
                                        taint[r.index()] |= t;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !changed || (rounds == 0 && !has_back) {
                break;
            }
            rounds += 1;
            if rounds > 32 {
                recycle_scratch(sc);
                return Some(Summary::default());
            }
        }
    }
    compute_affine_and_null_safe(f, entry, ptrs, paths, &mut sc);
    if has_tainted_sub {
        cancel_same_root_subs(f, entry, ptrs, paths, &mut sc);
    }
    // Self-recursion: assume the best and shrink until stable.
    let mut assume = Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs, null_tested: 0 };
    let mut res = Summary::default();
    for _ in 0..(3 * MAX_ARGS + 2) {
        let s = {
            let t = |v: Value| sc.taint[f.resolve(v).index()];
            effects(f, me, decls, lookup, &t, &sc.affine, &sc.null_safe, assume, paths)
        };
        let nocapture = s.nocapture & assume.nocapture;
        let s = Summary {
            no_write: s.no_write && assume.no_write,
            ret_fresh: false,
            nocapture,
            readonly: s.readonly & assume.readonly & nocapture,
            null_tested: (s.null_tested | assume.null_tested) & nocapture,
        };
        if !recursive || s == assume {
            res = s;
            break;
        }
        assume = s;
    }
    recycle_scratch(sc);
    res.ret_fresh = ret_fresh;
    Some(res)
}

/// The signature returns exactly one pointer: the only shape `ret_fresh`
/// describes.
fn returns_one_ptr(sig: &Signature, ptr_ty: Type) -> bool {
    sig.returns.len() == 1 && sig.returns[0].ty == ptr_ty && sig.returns[0].purpose == ArgPurpose::Normal
}

/// Most values of the returned pointer set [`ret_fresh_of`] follows.
const RET_FRESH_MAX_VALUES: usize = 64;

/// Wave 32 (Lean N3.3): the result of `f` is memory allocated during the
/// call, an object the caller cannot name otherwise (`Box::new` and
/// `Vec::with_capacity` wrappers once inlined into a shim).
///
/// * Every live `return` returns one value; resolving it through `nonnull`
///   and block parameters whose every incoming value qualifies reaches a
///   direct call whose summary is `ret_fresh` (the allocator entry points
///   are, see [`well_known`]). Self calls use the current summary of `f`
///   (greatest fixpoint, like the other properties: a call that returns
///   returned fresh memory by induction on the call depth).
/// * No pointer of that object leaks: every value equal to it (the set
///   closed forward under `nonnull` and edges into block parameters) is
///   only returned, null-tested (`brif`, `Eq`/`Ne` against 0), used as a
///   load/store/`memcpy` address (also at constant offsets), or passed to a
///   `nocapture` parameter (a `null_tested` one only at offset 0). It is
///   never a stored value, never a capturing argument, never otherwise
///   computed with: the callee or something else could keep it, and the
///   caller's facts about "memory that existed before the call" would then
///   cover it.
fn ret_fresh_of(f: &Function, me: FuncId, decls: &ModuleDecls, lookup: &dyn Fn(FuncId) -> Option<Summary>, paths: Option<&EffectPaths>) -> bool {
    let ptr_ty = f.ptr_ty();
    if !returns_one_ptr(&decls.func(me).sig, ptr_ty) || !returns_one_ptr(&f.sig, ptr_ty) {
        return false;
    }
    let live = |b: Block| paths.is_none_or(|p| p.live.contains(b.index()));
    let edges_of = |b: Block, t: Inst| if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, t) };
    // Incoming arguments of block parameter `k` of `pb`, over live edges.
    let incoming_args = |pb: Block, k: usize| -> Vec<Value> {
        let mut v = Vec::new();
        for &b in &f.layout {
            if !live(b) {
                continue;
            }
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..edges_of(b, t) {
                let bc = edge(f, t, e);
                if bc.block == pb {
                    v.push(f.resolve(f.list(bc.args)[k]));
                }
            }
        }
        v
    };
    // 1. Backward: the returned values all come from fresh calls.
    let mut must: Vec<Value> = Vec::new();
    let mut work: Vec<Value> = Vec::new();
    let mut any_return = false;
    for &b in &f.layout {
        if !live(b) {
            continue;
        }
        for &i in f.block_insts(b) {
            if let InstData::Return { args } = *f.inst(i) {
                let a = f.list(args);
                if a.len() != 1 {
                    return false;
                }
                any_return = true;
                work.push(f.resolve(a[0]));
            }
        }
    }
    if !any_return {
        return false;
    }
    while let Some(v) = work.pop() {
        if must.contains(&v) {
            continue;
        }
        if must.len() >= RET_FRESH_MAX_VALUES {
            return false;
        }
        must.push(v);
        match f.value_def(v) {
            ValueDef::Result(i, 0) => match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => work.push(f.resolve(arg)),
                InstData::Call { callee, .. } if f.num_results(i) == 1 => {
                    if !lookup(callee).is_some_and(|s| s.ret_fresh) {
                        return false;
                    }
                }
                _ => return false,
            },
            ValueDef::Param(pb, k) => {
                let k = k as usize;
                if Some(pb) == f.entry_block() {
                    return false;
                }
                let inc = incoming_args(pb, k);
                if inc.is_empty() {
                    return false;
                }
                work.extend(inc);
            }
            _ => return false,
        }
    }
    // 2. Forward: every value equal to (or at a constant offset from) the
    //    object is used only in the ways listed above. `(value, offset 0)`.
    let mut alias: Vec<(Value, bool)> = must.iter().map(|&v| (v, true)).collect();
    // Close forward under the value-producing uses, then check all uses.
    let mut grew = true;
    let mut rounds = 0;
    while grew {
        grew = false;
        rounds += 1;
        if rounds > 16 || alias.len() > 2 * RET_FRESH_MAX_VALUES {
            return false;
        }
        for &b in &f.layout {
            if !live(b) {
                continue;
            }
            for &i in f.block_insts(b) {
                let base_of = |v: Value| alias.iter().find(|x| x.0 == f.resolve(v)).map(|x| x.1);
                let mut add: Vec<(Value, bool)> = Vec::new();
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                        if let Some(bs) = base_of(arg) {
                            add.push((f.first_result(i), bs));
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        let k = |v: Value| f.iconst_value(f.resolve(v)).is_some();
                        if (base_of(x).is_some() && k(y)) || (base_of(y).is_some() && k(x)) {
                            add.push((f.first_result(i), false));
                        }
                    }
                    ref d if d.is_terminator() => {
                        let t = i;
                        for e in 0..edges_of(b, t) {
                            let bc = edge(f, t, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if let Some(bs) = base_of(a) {
                                    add.push((f.block_params(bc.block)[k], bs));
                                }
                            }
                        }
                    }
                    _ => {}
                }
                for (v, bs) in add {
                    match alias.iter_mut().find(|x| x.0 == v) {
                        Some(x) => {
                            if x.1 && !bs {
                                x.1 = false;
                                grew = true;
                            }
                        }
                        None => {
                            alias.push((v, bs));
                            grew = true;
                        }
                    }
                }
            }
        }
    }
    let base_of = |v: Value| alias.iter().find(|x| x.0 == f.resolve(v)).map(|x| x.1);
    let in_set = |v: Value| base_of(v).is_some();
    let is_zero = |v: Value| iconst_of(f, f.resolve(v)).is_some_and(|(_, k)| k == 0);
    for &b in &f.layout {
        if !live(b) {
            continue;
        }
        for &i in f.block_insts(b) {
            let ok = match *f.inst(i) {
                InstData::Return { args } => f.list(args).iter().all(|&a| !in_set(a) || must.contains(&f.resolve(a))),
                InstData::Unary { op: UnaryOp::NonNull, .. } => true,
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    // Only constant offsets (the result joined the set above).
                    !(in_set(x) || in_set(y)) || in_set(f.first_result(i))
                }
                InstData::Icmp { cc, args: [x, y] } => match (base_of(x), base_of(y)) {
                    (None, None) => true,
                    (Some(true), None) => matches!(cc, IntCC::Eq | IntCC::Ne) && is_zero(y),
                    (None, Some(true)) => matches!(cc, IntCC::Eq | IntCC::Ne) && is_zero(x),
                    _ => false,
                },
                InstData::Brif { cond, .. } => base_of(cond) != Some(false),
                InstData::Load { .. } => true,
                InstData::Store { value, .. } => !in_set(value),
                InstData::MemOp { kind, args: [_, src, n] } => !in_set(n) && !(kind == MemOpKind::Set && in_set(src)),
                InstData::Call { callee, args } => {
                    let s = lookup(callee);
                    f.list(args).iter().enumerate().all(|(j, &a)| match base_of(a) {
                        None => true,
                        Some(bs) => s.is_some_and(|s| s.arg_nocapture(j) && (bs || !s.arg_null_tested(j))),
                    })
                }
                ref d if d.is_terminator() => true,
                _ => {
                    let mut uses = false;
                    f.for_each_arg(i, |v| uses |= in_set(v));
                    !uses
                }
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// One evaluation of the body with `me_sum` assumed for self calls.
#[allow(clippy::too_many_arguments)]
fn effects(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    t: &dyn Fn(Value) -> u32,
    affine: &[u32],
    null_safe: &[u32],
    me_sum: Summary,
    paths: Option<&EffectPaths>,
) -> Summary {
    let entry = f.entry_block().unwrap();
    let mut ptrs = 0u32;
    let ptr_ty = f.ptr_ty();
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if f.value_type(p) == ptr_ty {
            ptrs |= 1 << k;
        }
    }
    let mut captured = 0u32;
    let mut null_tested = 0u32;
    let mut written = 0u32;
    let mut writes = false;
    let own_slot = |addr: Value| matches!(decompose(f, addr, 0).0, Base::Slot(_));
    let null_safe_of = |v: Value| null_safe.get(f.resolve(v).index()).copied().unwrap_or(0);
    let clean_ptr = |v: Value| {
        let idx = f.resolve(v).index();
        affine.get(idx).copied().unwrap_or(0) | null_safe.get(idx).copied().unwrap_or(0)
    };
    for (b, i) in f.layout_insts() {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        let d = f.inst(i);
        if ptrs != 0 {
            let (leak, nt) = inst_address_leak(f, d, t, affine, null_safe);
            captured |= leak;
            null_tested |= nt;
        }
        match *d {
            InstData::Load { .. } => {}
            InstData::Store { value, addr, .. } => {
                captured |= t(value);
                written |= t(addr);
                writes |= !own_slot(addr);
            }
            InstData::MemOp { kind, args: [dst, src, len] } => {
                written |= t(dst);
                captured |= t(len);
                if kind == MemOpKind::Set {
                    captured |= t(src);
                }
                writes |= !own_slot(dst);
            }
            InstData::AtomicLoad { .. } | InstData::Fence { .. } => writes = true,
            InstData::AtomicStore { value, addr, .. } | InstData::AtomicRmw { value, addr, .. } => {
                captured |= t(value);
                written |= t(addr);
                writes = true;
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                captured |= t(expected) | t(replacement);
                written |= t(addr);
                writes = true;
            }
            InstData::Call { callee, args } => {
                // Nothing of this function runs after a call that neither
                // returns nor unwinds (with unwinding, the caller's cleanup
                // code runs after a panicking callee wrote or kept pointers).
                if ignores_noreturn_call(decls, callee) {
                    continue;
                }
                let s = if callee == me { Some(me_sum) } else { lookup(callee) };
                match s {
                    Some(s) => {
                        writes |= !s.no_write;
                        for (j, &a) in f.list(args).iter().enumerate() {
                            let ta = t(a);
                            if ta == 0 {
                                continue;
                            }
                            if !s.arg_nocapture(j) {
                                captured |= ta;
                            } else if s.arg_null_tested(j) {
                                // A `null_tested` callee tests `arg == 0`: passing an
                                // affine offset `p + k` leaks `p == -k` and captures `p`,
                                // while a `null_safe` argument keeps `nocapture` and
                                // propagates `null_tested`.
                                let ns = null_safe_of(a);
                                captured |= ta & !ns;
                                null_tested |= ta & ns;
                            } else {
                                // Passing a non-affine integer computed from a
                                // pointer (e.g. `p & mask` or `table[p & 1]`)
                                // to a `nocapture` callee can leak address bits.
                                captured |= ta & !clean_ptr(a);
                            }
                            if !s.arg_readonly(j) {
                                written |= ta;
                            }
                        }
                    }
                    None => {
                        writes = true;
                        for &a in f.list(args) {
                            captured |= t(a);
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                writes = true;
                captured |= t(callee);
                let abi = abi_nocapture(&f.sigs[sig.index()]);
                for (j, &a) in f.list(args).iter().enumerate() {
                    let ta = t(a);
                    if ta == 0 {
                        continue;
                    }
                    if j < MAX_ARGS && abi >> j & 1 != 0 {
                        written |= ta;
                        let ns = null_safe_of(a);
                        captured |= ta & !ns;
                        null_tested |= ta & ns;
                    } else {
                        captured |= ta;
                    }
                }
            }
            InstData::Return { args } => {
                for &a in f.list(args) {
                    captured |= t(a);
                }
            }
            _ => {}
        }
        if writes && captured == ptrs {
            break;
        }
    }
    let nocapture = ptrs & !captured;
    Summary { no_write: !writes, ret_fresh: false, nocapture, readonly: nocapture & !written, null_tested: null_tested & nocapture }
}

/// Summaries of a whole module at once, cycles included: every function
/// starts with the best summary and loses what its body (given the current
/// summaries of its callees) does not support, until nothing changes — the
/// greatest fixpoint. It is sound because each property fails at one
/// instruction of one body (a store, a kept pointer), which the summary of
/// that body reports whatever is assumed of its callees, and the callers'
/// summaries follow.
///
/// If parallel initialization leads to too many visits, restart with the
/// serial callee-first order. Both orders converge to the same fixpoint.
pub fn solve_module(bodies: &[Option<Function>], decls: &ModuleDecls) -> Option<Summaries> {
    solve_module_with_threads(bodies, decls, forge_ir::threads::limit())
}

fn solve_module_with_threads(bodies: &[Option<Function>], decls: &ModuleDecls, thread_limit: usize) -> Option<Summaries> {
    let n = decls.funcs.len();
    let all = (1u32 << MAX_ARGS) - 1;
    let top = |i: usize| Summary {
        no_write: true,
        ret_fresh: returns_one_ptr(&decls.funcs[i].sig, decls.ptr_ty()),
        nocapture: all,
        readonly: all,
        null_tested: 0,
    };
    let abi: Vec<u32> = decls.funcs.iter().map(|d| abi_nocapture(&d.sig)).collect();
    let abi_only = |i: usize| (abi[i] != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: abi[i], readonly: 0, null_tested: abi[i] });
    let merge = |fi: usize, s: Option<Summary>, old: Option<Summary>| match (s, old) {
        (Some(s), Some(o)) => {
            let kept_nc = s.nocapture & o.nocapture;
            let nocapture = kept_nc | abi[fi];
            let forced_abi = abi[fi] & !kept_nc;
            Some(Summary {
                no_write: s.no_write && o.no_write,
                ret_fresh: s.ret_fresh && o.ret_fresh,
                nocapture,
                readonly: s.readonly & o.readonly & nocapture,
                null_tested: (s.null_tested | o.null_tested | forced_abi) & nocapture,
            })
        }
        _ => abi_only(fi),
    };
    // Weak definitions may be replaced by a strong override at link time, so
    // their local bodies cannot prove any summary or nounwind property.
    let analyzable = |i: usize| {
        bodies.get(i).is_some_and(|b| b.is_some()) && decls.funcs[i].linkage != Linkage::Weak
    };
    let mut cur: Vec<Option<Summary>> =
        (0..n).map(|i| if analyzable(i) { Some(top(i)) } else { well_known(&decls.funcs[i]).or(abi_only(i)) }).collect();
    // Effects in a dead cleanup should not prevent proving readonly or
    // nocapture. Infer nounwind from local bodies because a call to an
    // interposable definition might behave differently at runtime.
    let local_nounwind = if decls.unwind { solve_nounwind(bodies, decls, true, &[]) } else { Vec::new() };
    let quiet = |g: FuncId| decls.func(g).nounwind || local_nounwind[g.index()];
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut callees: Vec<Vec<u32>> = vec![Vec::new(); n];
    let defined: Vec<usize> = (0..n).filter(|&i| analyzable(i)).collect();
    let nd = defined.len();
    let threads = thread_limit.min(nd / 32 + 1);
    let mut queued = BitSet::new(n);
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    if threads <= 1 {
        for &i in &defined {
            let b = bodies[i].as_ref().unwrap();
            for (_, inst) in b.layout_insts() {
                if let InstData::Call { callee, .. } = *b.inst(inst) {
                    let g = callee.index();
                    if g != i && analyzable(g) && !callees[i].contains(&(g as u32)) {
                        callees[i].push(g as u32);
                        callers[g].push(i as u32);
                    }
                }
            }
        }
        // Callees first (DFS post-order), so that most functions are final
        // after one visit.
        let mut order: Vec<u32> = Vec::with_capacity(nd);
        let mut state = vec![0u8; n];
        let mut stack: Vec<(u32, usize)> = Vec::new();
        for &root in &defined {
            if state[root] != 0 {
                continue;
            }
            state[root] = 1;
            stack.push((root as u32, 0));
            while let Some(&mut (v, ref mut k)) = stack.last_mut() {
                if let Some(&w) = callees[v as usize].get(*k) {
                    *k += 1;
                    if state[w as usize] == 0 {
                        state[w as usize] = 1;
                        stack.push((w, 0));
                    }
                } else {
                    order.push(v);
                    stack.pop();
                }
            }
        }
        for f in order {
            queued.insert(f as usize);
            queue.push_back(f);
        }
    } else {
        // Round 1 in parallel: compute each function's initial summary against
        // the `top` lattice (plus known/ABI imports) and extract direct callees
        // in one pass. Because the fixpoint operator is monotone on a finite
        // lattice, only callers of functions whose summary changed from `top`
        // can change in subsequent rounds.
        let init_cur = &cur;
        type Round1Result = (Option<Summary>, Vec<u32>);
        let round1: Vec<std::sync::Mutex<Option<Round1Result>>> =
            (0..nd).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= nd {
                    break;
                }
                let fi = defined[k];
                let body = bodies[fi].as_ref().unwrap();
                let mut f_callees: Vec<u32> = Vec::new();
                for (_, inst) in body.layout_insts() {
                    if let InstData::Call { callee, .. } = *body.inst(inst) {
                        let g = callee.index();
                        if g != fi && analyzable(g) && !f_callees.contains(&(g as u32)) {
                            f_callees.push(g as u32);
                        }
                    }
                }
                let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| init_cur.get(g.index()).copied().flatten(), paths.as_ref());
                let new = merge(fi, s, init_cur[fi]);
                *round1[k].lock().unwrap() = Some((new, f_callees));
            }
        });
        let mut wave: Vec<u32> = Vec::new();
        let mut changed_r1 = Vec::new();
        for (k, slot) in round1.into_iter().enumerate() {
            let fi = defined[k];
            let (new, f_callees) = slot.into_inner().unwrap().unwrap();
            for &g in &f_callees {
                callers[g as usize].push(fi as u32);
            }
            callees[fi] = f_callees;
            if new != cur[fi] {
                cur[fi] = new;
                changed_r1.push(fi);
            }
        }
        for fi in changed_r1 {
            for &c in &callers[fi] {
                let ci = c as usize;
                if cur[ci] != abi_only(ci) && queued.insert(ci) {
                    wave.push(c);
                }
            }
        }
        // Wave-parallel Jacobi refinement while enough functions are dirty.
        // Because the operator is monotone on a finite lattice, synchronous
        // waves converge to the exact same greatest fixpoint.
        let mut wave_budget = 16 * nd + 1024;
        while wave.len() >= 16 {
            if wave_budget < wave.len() {
                return solve_module_with_threads(bodies, decls, 1);
            }
            wave_budget -= wave.len();
            for &c in &wave {
                queued.remove(c as usize);
            }
            let nw = wave.len();
            let w_threads = threads.min(nw / 8 + 1);
            let cur_ref = &cur;
            let wave_ref = &wave;
            let out_wave: Vec<std::sync::Mutex<Option<Option<Summary>>>> =
                (0..nw).map(|_| std::sync::Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            forge_ir::threads::run(w_threads, || {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= nw {
                        break;
                    }
                    let fi = wave_ref[k] as usize;
                    let old = cur_ref[fi];
                    if old == abi_only(fi) {
                        continue;
                    }
                    let body = bodies[fi].as_ref().unwrap();
                    let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                    let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| cur_ref.get(g.index()).copied().flatten(), paths.as_ref());
                    let new = merge(fi, s, old);
                    if new != old {
                        *out_wave[k].lock().unwrap() = Some(new);
                    }
                }
            });
            let mut next_wave: Vec<u32> = Vec::new();
            for (k, slot) in out_wave.into_iter().enumerate() {
                if let Some(new) = slot.into_inner().unwrap() {
                    let fi = wave[k] as usize;
                    cur[fi] = new;
                    for &c in &callers[fi] {
                        let ci = c as usize;
                        if cur[ci] != abi_only(ci) && queued.insert(ci) {
                            next_wave.push(c);
                        }
                    }
                }
            }
            wave = next_wave;
        }
        for c in wave {
            queue.push_back(c);
        }
    }
    let mut budget = 16 * nd + 1024;
    while let Some(fi) = queue.pop_front() {
        let fi = fi as usize;
        queued.remove(fi);
        let old = cur[fi];
        if old == abi_only(fi) {
            continue;
        }
        if threads > 1 {
            if budget == 0 {
                return solve_module_with_threads(bodies, decls, 1);
            }
            budget -= 1;
        }
        let body = bodies[fi].as_ref().unwrap();
        let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
        let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| cur.get(g.index()).copied().flatten(), paths.as_ref());
        let new = merge(fi, s, old);
        if new != old {
            cur[fi] = new;
            for &c in &callers[fi] {
                let ci = c as usize;
                if cur[ci] != abi_only(ci) && queued.insert(ci) {
                    queue.push_back(c);
                }
            }
        }
    }
    let nounwind = solve_nounwind(bodies, decls, false, &local_nounwind).into_iter().map(std::sync::atomic::AtomicBool::new).collect();
    let out = Summaries {
        v: (0..n).map(|_| AtomicU64::new(0)).collect(),
        null_tested: (0..n).map(|_| AtomicU32::new(0)).collect(),
        abi,
        nounwind,
    };
    for (i, s) in cur.iter().enumerate() {
        if let Some(s) = s {
            out.set(FuncId::new(i), *s);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const RECURSION: &str = r#"
unwind
decl @opaque(i64) import
data @word local rodata align 8 = "\2a\00\00\00\00\00\00\00"
func @a(i64, i8) -> i64 local noinline {
block0(v0: i64, v1: i8):
  brif v1, block1, block4
block1:
  v2 = iconst.i8 0
  v3 = call @relay(v0, v2)
  invoke block2, catch block3
block2:
  return v3
block3: cold
  v4 = landingpad
  call @opaque(v0)
  return v4
block4:
  v5 = load.i64 v0
  return v5
}
func @relay(i64, i8) -> i64 local noinline {
block0(v0: i64, v1: i8):
  v2 = call @b(v0, v1)
  return v2
}
func @b(i64, i8) -> i64 local noinline {
block0(v0: i64, v1: i8):
  v2 = call @a(v0, v1)
  return v2
}
func @f(i64, i8) -> i64 export {
block0(v0: i64, v1: i8):
  v2 = load.i64 v0
  v3 = call @a(v0, v1)
  v4 = load.i64 v0
  v5 = iadd v2, v3
  v6 = iadd v5, v4
  return v6
}
"#;

    #[test]
    fn dead_catch_in_recursive_readers_does_not_clobber_memory() {
        let orig = parse_module(RECURSION).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        for name in ["a", "relay", "b"] {
            let func = m.decls.func_by_name(name).unwrap();
            let s = table.get(func).unwrap();
            assert!(table.nounwind(func) && s.no_write && s.arg_nocapture(0) && s.arg_readonly(0), "{name}: {s:?}");
        }
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: Some(AttrView { table: &table, hidden: None }) };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::run_pass("cse", f, &cx));
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        let word = orig.decls.data_by_name("word").unwrap();
        let addr = Interpreter::new(&orig).symbol_addr(Symbol::Data(word));
        for recurse in [0, 1] {
            let args = [Val::u64(addr), Val::i8(recurse)];
            let before = run_outcome(&orig, id, &args, 100);
            assert_eq!(before.result, Ok(vec![Val::u64(126)]));
            check_refines(&before, &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn unwind_effects_remain_if_a_local_wrapper_calls_an_interposable_function() {
        let src = RECURSION.replace("func @b(i64, i8) -> i64 local", "func @b(i64, i8) -> i64 weak");
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let s = table.get(m.decls.func_by_name("a").unwrap()).unwrap();
        assert!(!s.no_write && !s.arg_nocapture(0) && !s.arg_readonly(0), "{s:?}");
    }

    #[test]
    fn invoke_without_a_call_cannot_reach_its_pad() {
        let m = parse_module(r#"
unwind
decl @opaque(i64) import
func @f(i64) -> i64 local {
block0(v0: i64):
  invoke block1, catch block2
block1:
  v1 = load.i64 v0
  return v1
block2: cold
  v2 = landingpad
  call @opaque(v0)
  return v2
}
"#).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let s = table.get(id).unwrap();
        assert!(table.nounwind(id) && s.no_write && s.arg_readonly(0), "{s:?}");
    }

    #[test]
    fn same_root_ptr_diff_memcpy_len_preserves_nocapture_and_hoists_pivot() {
        // Mirrors `stable::drift::sort` + `stable::quicksort`:
        // `drift` computes `len = end - start` on `scratch` (arg 1) and passes
        // it to `memcpy`, and mutually recurses with `qsort`. Because both
        // pointers derive cleanly from `scratch` without leaking its address,
        // `scratch` stays `nocapture` in both functions so `qsort` does not
        // taint its pivot load with `scratch` across the recursive call.
        let src = r#"
decl @pick_pivot(i64) -> i64 import
func @drift(i64, i64, i64) local noinline {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 8
  v4 = iadd v1, v2
  jump block1(v1, v4, v0)
block1(v5: i64, v6: i64, v7: i64):
  v8 = icmp ne v6, v5
  brif v8, block2, block3
block2:
  v9 = load.i64 v5
  store v9, v7
  v10 = iadd v5, v3
  v11 = iadd v7, v3
  v12 = icmp eq v10, v6
  brif v12, block3, block4
block4:
  call @qsort(v11, v1, v2)
  jump block1(v10, v6, v11)
block3:
  v13 = isub v6, v5
  memcpy v7, v5, v13
  return
}
func @qsort(i64, i64, i64) local noinline {
  noalias_args 0 1
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 8
  v4 = iconst.i64 0
  jump block1(v0, v2)
block1(v5: i64, v6: i64):
  v7 = icmp ule v6, v3
  brif v7, block2, block3
block2:
  call @drift(v5, v1, v6)
  return
block3:
  v8 = call @pick_pivot(v5)
  v9 = isub v8, v5
  v10 = iadd v5, v9
  v11 = load.i32 notrap v10
  jump block4(v4)
block4(v12: i64):
  v13 = icmp ult v12, v6
  brif v13, block5, block6
block5:
  v14 = load.i32 notrap v10
  v15 = iadd v1, v12
  store v14, v15
  v16 = iadd v12, v3
  jump block4(v16)
block6:
  v17 = isub v6, v3
  call @qsort(v5, v1, v17)
  jump block1(v5, v17)
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let drift = m.decls.func_by_name("drift").unwrap();
        let qsort = m.decls.func_by_name("qsort").unwrap();
        assert!(table.get(drift).unwrap().arg_nocapture(1), "drift scratch must be nocapture: {:?}", table.get(drift));
        assert!(table.get(qsort).unwrap().arg_nocapture(1), "qsort scratch must be nocapture: {:?}", table.get(qsort));

        let cx = crate::PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O3,
            attrs: Some(AttrView { table: &table, hidden: None }),
        };
        let f = m.bodies[qsort.index()].as_mut().unwrap();
        crate::run_passes(&["licm", "cse"], f, &cx);
        let loads = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count();
        assert_eq!(loads, 1, "redundant pivot load inside loop should be eliminated:\n{f}");
    }

    #[test]
    fn leaked_or_cross_param_ptr_diff_still_captures() {
        // Negative 1: leaking an address bit into control flow before `q - p`
        // prevents canceling `p`'s taint on `isub`.
        let leaked_src = r#"
func @leaked(i64, i64) local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 1
  v3 = iconst.i64 0
  v4 = band v1, v2
  v5 = icmp ne v4, v3
  v6 = iadd v1, v2
  v7 = select v5, v6, v1
  v8 = isub v7, v1
  memcpy v0, v1, v8
  return
}
"#;
        let m = parse_module(leaked_src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let id = m.decls.func_by_name("leaked").unwrap();
        assert!(!table.get(id).unwrap().arg_nocapture(1), "leaked address diff must not be nocapture: {:?}", table.get(id));

        // Negative 2: subtracting two different pointer params does not cancel either.
        let cross_src = r#"
func @cross(i64, i64) local {
block0(v0: i64, v1: i64):
  v2 = isub v1, v0
  memcpy v0, v1, v2
  return
}
"#;
        let m2 = parse_module(cross_src).unwrap();
        verify_module(&m2).unwrap();
        let table2 = solve_module(&m2.bodies, &m2.decls).unwrap();
        let id2 = m2.decls.func_by_name("cross").unwrap();
        assert!(!table2.get(id2).unwrap().arg_nocapture(0), "cross-param diff must not be nocapture(0): {:?}", table2.get(id2));
        assert!(!table2.get(id2).unwrap().arg_nocapture(1), "cross-param diff must not be nocapture(1): {:?}", table2.get(id2));
    }

    #[test]
    fn solve_nounwind_worklist_propagates_chains_cycles_and_invoke_pads() {
        let src = r#"
unwind
decl @ext_unwind(i64) -> i64 import
decl @ext_quiet(i64) -> i64 import nounwind

func @clean_a(i64) -> i64 local {
block0(x: i64):
  r = call @clean_b(x)
  return r
}
func @clean_b(i64) -> i64 local {
block0(x: i64):
  z = iconst.i64 0
  done = icmp eq x, z
  brif done, block1, block2
block1:
  q = call @ext_quiet(x)
  return q
block2:
  r = call @clean_a(x)
  return r
}

func @chain1(i64) -> i64 local {
block0(x: i64):
  r = call @ext_unwind(x)
  return r
}
func @chain2(i64) -> i64 local {
block0(x: i64):
  r = call @chain1(x)
  return r
}
func @chain3(i64) -> i64 local {
block0(x: i64):
  r = call @chain2(x)
  return r
}

func @bad_cyc_a(i64) -> i64 local {
block0(x: i64):
  r = call @bad_cyc_b(x)
  return r
}
func @bad_cyc_b(i64) -> i64 local {
block0(x: i64):
  z = iconst.i64 0
  done = icmp eq x, z
  brif done, block1, block2
block1:
  r = call @chain2(x)
  return r
block2:
  r2 = call @bad_cyc_a(x)
  return r2
}

func @inv_catches(i64) -> i64 local {
block0(x: i64):
  r = call @chain2(x)
  invoke block1(r), catch block2
block1(v: i64):
  return v
block2: cold
  _exc = landingpad
  q = call @clean_a(x)
  return q
}

func @inv_pad_unwinds_delayed(i64) -> i64 local {
block0(x: i64):
  r = call @chain1(x)
  invoke block1(r), catch block2
block1(v: i64):
  return v
block2: cold
  _exc = landingpad
  u = call @chain3(x)
  return u
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let nu = solve_nounwind(&m.bodies, &m.decls, true, &[]);
        let is_nu = |name: &str| nu[m.decls.func_by_name(name).unwrap().index()];
        assert!(is_nu("clean_a"), "clean cycle must stay nounwind");
        assert!(is_nu("clean_b"), "clean cycle must stay nounwind");
        assert!(!is_nu("chain1"), "direct unwinding callee");
        assert!(!is_nu("chain2"), "1-hop chain propagation");
        assert!(!is_nu("chain3"), "2-hop chain propagation");
        assert!(!is_nu("bad_cyc_a"), "cycle calling unwinding chain");
        assert!(!is_nu("bad_cyc_b"), "cycle calling unwinding chain");
        assert!(is_nu("inv_catches"), "invoke landingpad catches and only calls nounwind");
        assert!(!is_nu("inv_pad_unwinds_delayed"), "newly exposed pad calling chain3 must flip to unwinding");
    }

    #[test]
    fn parallel_solve_nounwind_matches_single_threaded() {
        use std::fmt::Write;
        const CHILD: &str = "FORGE_TEST_PARALLEL_NOUNWIND_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "fnattr::tests::parallel_solve_nounwind_matches_single_threaded", "--nocapture"])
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

        let mut src = String::from("unwind\ndecl @ext_unwind(i64) -> i64 import\n");
        // 48 clean 2-cycles (96 functions) + 48 unwinding chain nodes = 144 local candidates (>= 128).
        for i in 0..48 {
            writeln!(
                src,
                "func @c_a_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @c_b_{i}(x)\n  return r\n}}"
            ).unwrap();
            writeln!(
                src,
                "func @c_b_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  z = iconst.i64 0\n  d = icmp eq x, z\n  brif d, block1, block2\nblock1:\n  return x\nblock2:\n  r = call @c_a_{i}(x)\n  return r\n}}"
            ).unwrap();
        }
        writeln!(
            src,
            "func @u_0(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @ext_unwind(x)\n  return r\n}}"
        ).unwrap();
        for i in 1..48 {
            writeln!(
                src,
                "func @u_{i}(i64) -> i64 local {{\nblock0(x: i64):\n  r = call @u_{}(x)\n  return r\n}}",
                i - 1
            ).unwrap();
        }
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let nu = solve_nounwind(&m.bodies, &m.decls, true, &[]);
        for i in 0..48 {
            assert!(nu[m.decls.func_by_name(&format!("c_a_{i}")).unwrap().index()]);
            assert!(nu[m.decls.func_by_name(&format!("c_b_{i}")).unwrap().index()]);
            assert!(!nu[m.decls.func_by_name(&format!("u_{i}")).unwrap().index()]);
        }
        println!("===BEGIN==={nu:?}===END===");
    }

    #[test]
    fn control_flow_compare_and_table_leaks_capture_pointer_params() {
        // 1. Direct bit-extraction via `band` + `brif` and via `icmp ne 0` + `brif`,
        //    plus end-to-end execution through O2/O3 verifying the store to the
        //    exposed address is NOT lost.
        for use_icmp in [false, true] {
            let cond = if use_icmp {
                "  bit = band p, mask\n  nz = icmp ne bit, z\n  brif nz, block2, block3"
            } else {
                "  bit = band p, mask\n  brif bit, block2, block3"
            };
            let src = format!(r#"
func @expose_bits(i64) -> i64 local noinline {{
block0(p: i64):
  z = iconst.i64 0
  k64 = iconst.i64 64
  k1 = iconst.i64 1
  jump block1(z, z)
block1(b: i64, out: i64):
  lt = icmp ult b, k64
  brif lt, block5, block6
block5:
  nb = iadd b, k1
  mask = ishl k1, b
{cond}
block2:
  nout = bor out, mask
  jump block4(nout)
block3:
  jump block4(out)
block4(acc: i64):
  jump block1(nb, acc)
block6:
  return out
}}
func @bug_fnattr_icmp() -> i64 export {{
  ss0 = slot 8 align 8
block0:
  x = stack_addr ss0
  k10 = iconst.i64 10
  store notrap stack k10, x
  addr = call @expose_bits(x)
  k99 = iconst.i64 99
  store notrap k99, addr
  v = load.i64 notrap stack x
  return v
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let table = solve_module(&orig.bodies, &orig.decls).unwrap();
            let expose_id = orig.decls.func_by_name("expose_bits").unwrap();
            assert!(
                !table.get(expose_id).unwrap().arg_nocapture(0),
                "use_icmp={use_icmp}: expose_bits must capture arg 0: {:?}",
                table.get(expose_id)
            );
            let bug_id = orig.decls.func_by_name("bug_fnattr_icmp").unwrap();
            let base = run_outcome(&orig, bug_id, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(99)]));
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                verify_module(&m).unwrap();
                let got = run_outcome(&m, bug_id, &[], 50_000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("use_icmp={use_icmp} {level:?}: {e}\n{m}"));
                assert_eq!(got.result, Ok(vec![Val::i64(99)]));
            }
        }

        // 2. Comprehensive negative cases (must NOT be nocapture) and positive
        //    cases (must STAY nocapture so safe patterns are not pessimized).
        let src = r#"
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00"

func @bsearch_cmp(i64, i64) -> i8 local {
block0(p: i64, mid: i64):
  c = icmp ugt p, mid
  return c
}
func @same_root_ult(i64, i64) -> i8 local {
block0(p: i64, mid: i64):
  q = iadd p, mid
  c = icmp ult q, p
  return c
}
func @sub_zero_cmp(i64, i64) -> i8 local {
block0(p: i64, guess: i64):
  d = isub p, guess
  z = iconst.i64 0
  c = icmp eq d, z
  return c
}
func @nonzero_const_cmp(i64) -> i8 local {
block0(p: i64):
  k = iconst.i64 4096
  c = icmp eq p, k
  return c
}
func @table_lookup(i64) -> i64 local {
block0(p: i64):
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  b = band p, k1
  off = ishl b, k3
  tbl = symbol_addr @tbl
  addr = iadd tbl, off
  v = load.i64 addr
  return v
}
func @is_nonzero(i64) -> i8 local noinline {
block0(p: i64):
  z = iconst.i64 0
  c = icmp ne p, z
  return c
}
func @bit_via_helper(i64) -> i8 local {
block0(p: i64):
  k1 = iconst.i64 1
  b = band p, k1
  c = call @is_nonzero(b)
  return c
}
func @fcmp_leak(i64) -> i8 local {
block0(p: i64):
  f = bitcast.f64 p
  z = fconst.f64 0x0
  c = fcmp eq f, z
  return c
}
func @safe_null_brif(i64) -> i64 local {
block0(p: i64):
  brif p, block1, block2
block1:
  v = load.i64 p
  return v
block2:
  z = iconst.i64 0
  return z
}
func @safe_null_select(i64, i64) -> i64 local {
block0(p: i64, c: i64):
  z = iconst.i64 0
  q = select c, p, z
  nn = icmp ne q, z
  brif nn, block1, block2
block1:
  v = load.i64 q
  return v
block2:
  return z
}
func @safe_same_root_eq(i64, i64) -> i64 local {
block0(p: i64, n: i64):
  end = iadd p, n
  z = iconst.i64 0
  k8 = iconst.i64 8
  jump block1(p, z)
block1(cur: i64, acc: i64):
  done = icmp eq cur, end
  brif done, block3, block2
block2:
  v = load.i64 cur
  nacc = iadd acc, v
  ncur = iadd cur, k8
  jump block1(ncur, nacc)
block3:
  return acc
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        let nc0 = |name: &str| table.get(m.decls.func_by_name(name).unwrap()).unwrap().arg_nocapture(0);

        for capturing in ["bsearch_cmp", "same_root_ult", "sub_zero_cmp", "nonzero_const_cmp", "table_lookup", "bit_via_helper", "fcmp_leak"] {
            assert!(!nc0(capturing), "{capturing} must capture arg 0");
        }
        for safe in ["is_nonzero", "safe_null_brif", "safe_null_select", "safe_same_root_eq"] {
            assert!(nc0(safe), "{safe} must stay nocapture on arg 0");
        }
    }

    #[test]
    fn null_tested_propagation_and_shifted_call_capture() {
        let src = r#"
func @is_null(i64) -> i8 local noinline {
block0(p: i64):
  z = iconst.i64 0
  c = icmp eq p, z
  return c
}
func @is_null_brif(i64) -> i64 local noinline {
block0(p: i64):
  brif p, block1, block2
block1:
  k1 = iconst.i64 1
  return k1
block2:
  z = iconst.i64 0
  return z
}
func @is_null_fwd(i64) -> i8 local noinline {
block0(p: i64):
  c = call @is_null(p)
  return c
}
func @is_null_select_fwd(i64, i64) -> i8 local noinline {
block0(p: i64, cond: i64):
  z = iconst.i64 0
  q = select cond, p, z
  c = call @is_null(q)
  return c
}
func @same_addr(i64, i64) -> i8 local noinline {
block0(p: i64, k: i64):
  q = iadd p, k
  c = call @is_null(q)
  return c
}
func @same_addr_via_fwd(i64, i64) -> i8 local noinline {
block0(p: i64, k: i64):
  q = iadd p, k
  c = call @is_null_fwd(q)
  return c
}
func @rec_null_shift(i64, i64) -> i8 local noinline {
block0(p: i64, n: i64):
  z = iconst.i64 0
  done = icmp eq n, z
  brif done, block1, block2
block1:
  c = icmp eq p, z
  return c
block2:
  k1 = iconst.i64 1
  p1 = iadd p, k1
  n1 = isub n, k1
  r = call @rec_null_shift(p1, n1)
  return r
}
func @read_only(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 p
  return v
}
func @read_shifted(i64, i64) -> i64 local noinline {
block0(p: i64, k: i64):
  q = iadd p, k
  v = call @read_only(q)
  return v
}
func @scan_slot() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  x = stack_addr ss0
  y = stack_addr ss1
  k10 = iconst.i64 10
  store notrap stack k10, x
  k64 = iconst.i64 64
  base = isub y, k64
  k128 = iconst.i64 128
  z = iconst.i64 0
  k1 = iconst.i64 1
  jump block1(z)
block1(off: i64):
  done = icmp uge off, k128
  brif done, block4, block2
block2:
  guess = iadd base, off
  neg = isub z, guess
  hit = call @same_addr(x, neg)
  brif hit, block3, block5
block3:
  k99 = iconst.i64 99
  store notrap k99, guess
  jump block4
block5:
  noff = iadd off, k1
  jump block1(noff)
block4:
  v = load.i64 notrap stack x
  return v
}
func @scan_noalias(i64, i64) -> i64 local noinline {
  noalias_args 0
block0(p: i64, hint: i64):
  k10 = iconst.i64 10
  store notrap k10, p
  k64 = iconst.i64 64
  base = isub hint, k64
  k128 = iconst.i64 128
  z = iconst.i64 0
  k1 = iconst.i64 1
  jump block1(z)
block1(off: i64):
  done = icmp uge off, k128
  brif done, block4, block2
block2:
  guess = iadd base, off
  neg = isub z, guess
  hit = call @same_addr(p, neg)
  brif hit, block3, block5
block3:
  k99 = iconst.i64 99
  store notrap k99, guess
  jump block4
block5:
  noff = iadd off, k1
  jump block1(noff)
block4:
  v = load.i64 notrap p
  return v
}
func @run_scan_noalias() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  x = stack_addr ss0
  y = stack_addr ss1
  v = call @scan_noalias(x, y)
  return v
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let table = solve_module(&orig.bodies, &orig.decls).unwrap();
        let sum = |name: &str| table.get(orig.decls.func_by_name(name).unwrap()).unwrap();

        for nt_name in ["is_null", "is_null_brif", "is_null_fwd", "is_null_select_fwd"] {
            let s = sum(nt_name);
            assert!(s.arg_nocapture(0) && s.arg_null_tested(0), "{nt_name} must be nocapture + null_tested: {s:?}");
        }
        for cap_name in ["same_addr", "same_addr_via_fwd", "rec_null_shift"] {
            let s = sum(cap_name);
            assert!(!s.arg_nocapture(0), "{cap_name} must capture arg 0: {s:?}");
        }
        for clean_name in ["read_only", "read_shifted"] {
            let s = sum(clean_name);
            assert!(s.arg_nocapture(0) && !s.arg_null_tested(0), "{clean_name} must be nocapture & !null_tested: {s:?}");
        }

        for entry in ["scan_slot", "run_scan_noalias"] {
            let id = orig.decls.func_by_name(entry).unwrap();
            let base = run_outcome(&orig, id, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(99)]), "{entry} baseline");
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                verify_module(&m).unwrap();
                let got = run_outcome(&m, id, &[], 50_000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("{entry} {level:?}: {e}\n{m}"));
                assert_eq!(got.result, Ok(vec![Val::i64(99)]), "{entry} {level:?}");
            }
        }
    }

    #[test]
    fn weak_callees_are_opaque_for_summaries_and_nounwind() {
        let src = r#"
unwind
decl @cleanup(i64) import
func @weak_hook(i64) weak {
block0(v0: i64):
  return
}
func @call_weak_write() -> i64 export {
  ss0 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  v1 = iconst.i64 0
  store notrap aligned v1, v0
  call @weak_hook(v0)
  v2 = load.i64 notrap aligned v0
  return v2
}
func @call_weak_unwind(i64) -> i64 export {
block0(v0: i64):
  call @weak_hook(v0)
  invoke block1, catch block2
block1:
  v1 = iconst.i64 1
  return v1
block2: cold
  v2 = landingpad
  call @cleanup(v2)
  v3 = iconst.i64 2
  return v3
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let weak_id = orig.decls.func_by_name("weak_hook").unwrap();
        let write_id = orig.decls.func_by_name("call_weak_write").unwrap();
        let unwind_id = orig.decls.func_by_name("call_weak_unwind").unwrap();

        // Direct helpers must refuse to summarize or prove nounwind for weak bodies.
        assert!(summarize(orig.body(weak_id).unwrap(), weak_id, &orig.decls, &|_| None).is_none());
        assert!(!body_nounwind(orig.body(weak_id).unwrap(), weak_id, &orig.decls, &|_| false));

        for threads in [1, 4] {
            let table = solve_module_with_threads(&orig.bodies, &orig.decls, threads).unwrap();
            assert!(table.get(weak_id).is_none(), "threads={threads}: weak callee must not have a summary");
            assert!(!table.nounwind(weak_id), "threads={threads}: weak callee must not be inferred nounwind");
            assert!(!table.nounwind(unwind_id), "threads={threads}: caller of weak callee must not be inferred nounwind");
            assert!(
                !table.get(write_id).is_some_and(|s| s.no_write),
                "threads={threads}: caller of weak callee must not be inferred no_write"
            );
        }

        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut m = orig.clone();
            crate::optimize_module(&mut m, level);
            verify_module(&m).unwrap();

            // Store before the weak call and reload after it must survive (not folded to 0).
            let write_fn = m.body(m.decls.func_by_name("call_weak_write").unwrap()).unwrap();
            let weak_opt_id = m.decls.func_by_name("weak_hook").unwrap();
            let mut saw_store = false;
            let mut saw_call = false;
            let mut saw_load_after_call = false;
            for (_, i) in write_fn.layout_insts() {
                match *write_fn.inst(i) {
                    InstData::Store { .. } if !saw_call => saw_store = true,
                    InstData::Call { callee, .. } if callee == weak_opt_id => saw_call = true,
                    InstData::Load { .. } if saw_call => saw_load_after_call = true,
                    _ => {}
                }
            }
            assert!(saw_store && saw_call && saw_load_after_call, "{level:?}: store/call/reload around weak callee must be preserved:\n{m}");

            // Unwind edge and cleanup landing pad around the weak call must survive.
            let unwind_fn = m.body(m.decls.func_by_name("call_weak_unwind").unwrap()).unwrap();
            let cleanup_opt_id = m.decls.func_by_name("cleanup").unwrap();
            let has_invoke = unwind_fn.layout_insts().any(|(_, i)| matches!(unwind_fn.inst(i), InstData::Invoke { .. }));
            let has_cleanup = unwind_fn.layout_insts().any(|(_, i)| matches!(*unwind_fn.inst(i), InstData::Call { callee, .. } if callee == cleanup_opt_id));
            assert!(has_invoke && has_cleanup, "{level:?}: invoke and cleanup pad around weak callee must be preserved:\n{m}");
        }
    }

    #[test]
    fn avx_float_fma_and_maskmov_summaries() {
        let m = parse_module(r#"
decl @__forge_x86_vfmadd_ps_256(v256, v256, v256) -> v256 import
decl @__forge_x86_minps_256(v256, v256) -> v256 import
decl @__forge_x86_cmpps_256_17(v256, v256) -> v256 import
decl @__forge_x86_vtestz_ps_256(v256, v256) -> i32 import
decl @__forge_x86_broadcastss_256(i64) -> v256 import
decl @__forge_x86_maskload_ps_256(i64, v256) -> v256 import
decl @__forge_x86_maskstore_ps_256(i64, v256, v256) import

func @caller(i64, v256) -> i32 local {
block0(p: i64, m: v256):
  a = call @__forge_x86_broadcastss_256(p)
  b = call @__forge_x86_maskload_ps_256(p, m)
  c = call @__forge_x86_vfmadd_ps_256(a, b, m)
  d = call @__forge_x86_minps_256(c, a)
  e = call @__forge_x86_cmpps_256_17(d, b)
  r = call @__forge_x86_vtestz_ps_256(e, m)
  return r
}
"#).unwrap();
        verify_module(&m).unwrap();
        let table = solve_module(&m.bodies, &m.decls).unwrap();
        for pure_sym in [
            "__forge_x86_vfmadd_ps_256",
            "__forge_x86_minps_256",
            "__forge_x86_cmpps_256_17",
            "__forge_x86_vtestz_ps_256",
        ] {
            let s = table.get(m.decls.func_by_name(pure_sym).unwrap()).unwrap();
            assert!(s.no_write, "{pure_sym} must be no_write: {s:?}");
        }
        for ro_sym in ["__forge_x86_broadcastss_256", "__forge_x86_maskload_ps_256"] {
            let s = table.get(m.decls.func_by_name(ro_sym).unwrap()).unwrap();
            assert!(s.no_write && s.arg_readonly(0) && s.arg_nocapture(0), "{ro_sym} must be no_write+readonly+nocapture: {s:?}");
        }
        let store_id = m.decls.func_by_name("__forge_x86_maskstore_ps_256").unwrap();
        assert!(table.get(store_id).is_none_or(|s| !s.no_write), "maskstore must not be no_write");
        let caller = table.get(m.decls.func_by_name("caller").unwrap()).unwrap();
        assert!(caller.no_write && caller.arg_readonly(0) && caller.arg_nocapture(0), "caller: {caller:?}");
    }

    /// The raw taint [`summarize_on_paths`] computes, to its fixed point.
    fn raw_taint(f: &Function, entry: Block, ptrs: u32) -> Vec<u32> {
        let mut taint = vec![0u32; f.values.len()];
        for (k, &p) in f.block_params(entry).iter().enumerate() {
            if ptrs >> k & 1 != 0 {
                taint[p.index()] = 1 << k;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (_, i) in f.layout_insts() {
                let d = f.inst(i);
                let mut flows: Vec<(u32, Value)> = Vec::new();
                match d {
                    InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                        for e in 0..num_edges(f, i) {
                            let bc = edge(f, i, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                flows.push((taint[f.resolve(a).index()], f.block_params(bc.block)[k]));
                            }
                        }
                    }
                    InstData::Iconst { .. }
                    | InstData::Icmp { .. }
                    | InstData::Load { .. }
                    | InstData::Call { .. }
                    | InstData::CallIndirect { .. } => {}
                    _ => {
                        let mut t = 0;
                        f.for_each_arg(i, |v| t |= taint[f.resolve(v).index()]);
                        flows.extend(f.inst_results(i).map(|r| (t, r)));
                    }
                }
                for (t, r) in flows {
                    if t & !taint[r.index()] != 0 {
                        taint[r.index()] |= t;
                        changed = true;
                    }
                }
            }
        }
        taint
    }

    /// `affine` and `null_safe` as rounds over every instruction of the body
    /// give them, as [`compute_affine_and_null_safe`] did before it listed the
    /// instructions a round can change a mask at.
    fn affine_over_the_whole_body(f: &Function, entry: Block, ptrs: u32, taint: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let nv = f.values.len();
        let (mut affine, mut null_safe) = (vec![0u32; nv], vec![0u32; nv]);
        for (k, &p) in f.block_params(entry).iter().enumerate() {
            if ptrs >> k & 1 != 0 {
                affine[p.index()] = 1 << k;
                null_safe[p.index()] = 1 << k;
            }
        }
        for (b, i) in f.layout_insts() {
            if b != entry && f.block_insts(b).first() == Some(&i) {
                for &pv in f.block_params(b) {
                    if taint[pv.index()] != 0 {
                        affine[pv.index()] = FNATTR_MASK_UNSET;
                        null_safe[pv.index()] = FNATTR_MASK_UNSET;
                    }
                }
            }
            match *f.inst(i) {
                InstData::Iconst { ty, imm } if crate::util::mask(ty, imm as i128 as u128) == 0 => {
                    null_safe[f.first_result(i).index()] = ptrs;
                }
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Select { .. } => {
                    let dst = f.first_result(i).index();
                    if taint[dst] != 0 {
                        affine[dst] = FNATTR_MASK_UNSET;
                        null_safe[dst] = FNATTR_MASK_UNSET;
                    }
                }
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {
                    let dst = f.first_result(i).index();
                    if taint[dst] != 0 {
                        affine[dst] = FNATTR_MASK_UNSET;
                    }
                }
                _ => {}
            }
        }
        let mut seen = vec![false; f.blocks.len()];
        let mut converged = false;
        for round in 0..32 {
            let (mut changed, mut has_back) = (false, false);
            for &b in &f.layout {
                seen[b.index()] = true;
                for &i in f.block_insts(b) {
                    if round == 0 && matches!(f.inst(i), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. }) {
                        has_back |= (0..num_edges(f, i)).any(|e| seen[edge(f, i, e).block.index()]);
                    }
                    changed |= affine_step(f, b, i, None, taint, &mut affine, &mut null_safe);
                }
            }
            if !changed || (round == 0 && !has_back) {
                converged = true;
                break;
            }
        }
        if !converged {
            affine.fill(0);
            null_safe.fill(0);
        }
        for m in affine.iter_mut().chain(null_safe.iter_mut()) {
            if *m == FNATTR_MASK_UNSET {
                *m = 0;
            }
        }
        (affine, null_safe)
    }

    #[test]
    fn affine_rounds_over_the_listed_instructions_match_rounds_over_the_body() {
        let m = parse_module(r#"
decl @opaque(i64) import
func @walk(i64, i64, i64) -> i64 local {
block0(p: i64, n: i64, q: i64):
  end = iadd p, n
  z = iconst.i64 0
  k8 = iconst.i64 8
  jump block1(p, z)
block1(cur: i64, acc: i64):
  done = icmp eq cur, end
  brif done, block3, block2
block2:
  v = load.i64 cur
  acc2 = iadd acc, v
  next = iadd cur, k8
  nn = nonnull.i64 next
  jump block1(nn, acc2)
block3:
  c = icmp ne acc, z
  s = select c, q, z
  call @opaque(s)
  d = isub end, cur
  j = iadd k8, n
  jj = isub j, k8
  r = iadd d, jj
  return r
}
func @backward_layout(i64, i64) -> i64 local {
block0(p: i64, c: i64):
  brif c, block2, block1(p)
block1(x: i64):
  y = nonnull.i64 x
  return y
block2:
  k = iconst.i64 16
  r = iadd p, k
  jump block1(r)
}
func @swap(i64, i64, i64) -> i64 local {
block0(p: i64, q: i64, i: i64):
  jump block1(p, q)
block1(a: i64, b: i64):
  switch i, block3 [1: block2, 2: block4]
block2:
  jump block1(b, a)
block4:
  l = load.i64 a
  jump block1(a, l)
block3:
  s = iadd a, b
  t = isub s, q
  return t
}
func @chain(i64, i64) -> i64 local {
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block4(p, n)
block1(a: i64, k: i64):
  one = iconst.i64 1
  k1 = isub k, one
  more = icmp ne k1, z
  brif more, block2(a, k1), block3(a)
block2(b: i64, kb: i64):
  e = iadd b, z
  jump block1(e, kb)
block3(r: i64):
  w = select r, r, z
  return w
block4(x: i64, kx: i64):
  jump block1(x, kx)
}
"#).unwrap();
        verify_module(&m).unwrap();
        let mut sc = FnAttrScratch::default();
        for (name, body) in m.bodies.iter().enumerate().filter_map(|(k, b)| b.as_ref().map(|b| (k, b))) {
            let f = body;
            let entry = f.entry_block().unwrap();
            let ptrs = (1u32 << f.block_params(entry).len()) - 1;
            sc.taint = raw_taint(f, entry, ptrs);
            sc.seen.clear();
            sc.seen.resize(f.blocks.len(), false);
            compute_affine_and_null_safe(f, entry, ptrs, None, &mut sc);
            let (affine, null_safe) = affine_over_the_whole_body(f, entry, ptrs, &sc.taint);
            assert_eq!(sc.affine, affine, "affine of body {name}");
            assert_eq!(sc.null_safe, null_safe, "null_safe of body {name}");
            assert!(sc.work.len() < f.layout_insts().count(), "body {name}: the list leaves out the instructions no round changes");
        }
        // The walk keeps the masks the rules give: the loop pointer stays `p`
        // plus an offset, the select of `q` and 0 stays null-safe for `q`.
        let walk = m.bodies[m.decls.func_by_name("walk").unwrap().index()].as_ref().unwrap();
        let entry = walk.entry_block().unwrap();
        sc.taint = raw_taint(walk, entry, 0b111);
        compute_affine_and_null_safe(walk, entry, 0b111, None, &mut sc);
        let cur = walk.block_params(walk.layout[1])[0];
        assert_eq!(sc.affine[cur.index()], 0b001);
        let sel = walk.layout_insts().find(|&(_, i)| matches!(walk.inst(i), InstData::Select { .. })).unwrap().1;
        assert_eq!(sc.null_safe[walk.first_result(sel).index()], 0b100);
    }

    #[test]
    fn summaries_preserves_persisted_decl_nocapture() {
        let mut m = parse_module(r#"
decl @ext(i64, i64) -> i64 import
func @caller(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  r = call @ext(a, b)
  return r
}
"#).unwrap();
        let ext = m.decls.func_by_name("ext").unwrap();
        m.decls.funcs[ext.index()].nocapture = 0b10;
        let s = Summaries::new(&m.decls);
        assert_eq!(s.abi[ext.index()] & 0b11, 0b10);
    }

    const RET_FRESH: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @keep(i64) import
decl @look(i64) -> i64 import
data @G local bss align 8 zero 8

func @reader(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 p
  return v
}

func @mk() -> i64 local noinline {
block0:
  n = iconst.i64 16
  a = iconst.i64 8
  p = call @__rust_alloc(n, a)
  brif p, block1, block2
block1:
  q = nonnull.i64 p
  k = iconst.i64 7
  store k, q
  store k, q+8
  r = call @reader(q)
  return q
block2:
  trap 1
}

func @mk_init(i64) -> i64 local noinline {
block0(src: i64):
  n = iconst.i64 16
  a = iconst.i64 8
  p = call @__rust_alloc(n, a)
  store src, p
  return p
}

func @outer() -> i64 local noinline {
block0:
  p = call @mk()
  q = nonnull.i64 p
  return q
}

func @either(i64) -> i64 local noinline {
block0(c: i64):
  brif c, block1, block2
block1:
  p = call @mk()
  jump block3(p)
block2:
  q = call @outer()
  jump block3(q)
block3(r: i64):
  return r
}

func @to_global() -> i64 local noinline {
block0:
  p = call @mk()
  g = symbol_addr @G
  store p, g
  return p
}

func @to_keep() -> i64 local noinline {
block0:
  p = call @mk()
  call @keep(p)
  return p
}

func @to_param(i64) -> i64 local noinline {
block0(out: i64):
  p = call @mk()
  store p, out
  return p
}

func @maybe_dangling(i64) -> i64 local noinline {
block0(c: i64):
  brif c, block1, block2
block1:
  p = call @mk()
  jump block3(p)
block2:
  d = iconst.i64 8
  jump block3(d)
block3(r: i64):
  return r
}

func @passthru(i64) -> i64 local noinline {
block0(x: i64):
  return x
}

func @shifted() -> i64 local noinline {
block0:
  p = call @mk()
  k = iconst.i64 8
  q = iadd p, k
  return q
}

func @leaks_bits() -> i64 local noinline {
block0:
  p = call @mk()
  m = iconst.i64 255
  b = band p, m
  r = call @look(b)
  return p
}
"#;

    #[test]
    fn wave32_ret_fresh_wrappers_and_escapes() {
        let m = parse_module(RET_FRESH).unwrap();
        verify_module(&m).unwrap();
        let t = solve_module(&m.bodies, &m.decls).unwrap();
        let fresh = |name: &str| t.get(m.decls.func_by_name(name).unwrap()).is_some_and(|s| s.ret_fresh);
        // Positive: allocation wrappers (also with pointer params and nested).
        assert!(fresh("mk"), "Box::new-like wrapper is ret_fresh");
        assert!(fresh("mk_init"), "a wrapper storing a param INTO the box stays ret_fresh");
        assert!(fresh("outer"), "a wrapper of a wrapper is ret_fresh");
        assert!(fresh("either"), "a block param of fresh results is ret_fresh");
        // Negative (Lean N3.3): any escape of the object, or a result that may be no new object.
        assert!(!fresh("to_global"), "stored to a global: not fresh for the caller");
        assert!(!fresh("to_keep"), "passed to a capturing callee");
        assert!(!fresh("to_param"), "stored through a caller pointer");
        assert!(!fresh("maybe_dangling"), "merged with a constant");
        assert!(!fresh("passthru"), "returns its argument");
        assert!(!fresh("shifted"), "returns an interior pointer");
        assert!(!fresh("leaks_bits"), "address bits computed with");
        assert!(!fresh("reader"), "returns a loaded value");
    }

    #[test]
    fn wave32_ret_fresh_summarize_matches_module_solve() {
        let m = parse_module(RET_FRESH).unwrap();
        let t = solve_module(&m.bodies, &m.decls).unwrap();
        for name in ["mk", "mk_init", "outer", "to_global", "to_keep", "maybe_dangling"] {
            let id = m.decls.func_by_name(name).unwrap();
            let s = summarize(m.body(id).unwrap(), id, &m.decls, &|g| t.get(g)).unwrap();
            assert_eq!(s.ret_fresh, t.get(id).unwrap().ret_fresh, "{name}");
        }
        // The summary round-trips through the table encoding.
        let id = m.decls.func_by_name("mk").unwrap();
        let s = t.get(id).unwrap();
        assert_eq!(Summary::decode(s.encode() as u64, s.null_tested), Some(s));
    }
}
