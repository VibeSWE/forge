//! Heap allocations that never leave the function: removed, or moved to
//! the stack.
//!
//! ```text
//! p = call __rust_alloc(40, 8)          s = stack_addr ss      (40 bytes)
//! brif p, ok, oom                       (folds: s is not null)
//! store x, p+8                     =>   store x, s+8
//! y = load p+8                          y = load s+8           (sroa: y = x)
//! call __rust_dealloc(p, 40, 8)         (removed)
//! ```
//! syn's speculative parsing builds an `Error` (a `Vec` of one message and
//! the message `String`) for every failed attempt and drops it at once;
//! `Rc`s and `Box`es of temporaries are the same. Rust lets a compiler
//! remove a matched allocation and deallocation, so when the pointer (through
//! `nonnull`, constant offsets and block parameters that only ever hold it)
//!
//! * is only loaded from, stored to, used by `memcpy`/`memmove`/`memset`,
//!   read by `memcmp`/`bcmp`, tested against null, handed to parameters a
//!   callee does not capture ([`crate::fnattr`]: it is then neither kept nor
//!   freed nor reallocated there), and passed to `__rust_dealloc`,
//!
//! the allocation is private to this activation of the function:
//!
//! * never read: the allocation, its writes and its deallocations are
//!   removed, whatever the size (a `String` built for an error message that
//!   is dropped unread). Here a block parameter may also hold a constant
//!   (the dangling pointer of the empty string): nothing is written or
//!   freed through that one in a program without undefined behavior;
//! * constant size of at most [`MAX_ONE`] bytes: it becomes a stack slot
//!   (at most [`MAX_TOTAL`] bytes per function, so frames of recursive
//!   parsers stay small). One slot is enough even in a loop: without a
//!   block parameter merging it with something else, a use always names the
//!   latest allocation, and the earlier ones are unreachable.
//!
//! Allocations that meet in a block parameter (the two `Error`s of a
//! constructor with two paths, dropped by one piece of code) are handled as
//! a group: removed together when none is read; given one slot when they
//! have the same size and no member is allocated while a pointer of the
//! group is still live.
//!
//! An allocation that is not freed on some path is promoted as well: the
//! pointer does not outlive the call, so the leak is not observable.
//! `__rust_realloc` is an unknown use: growable buffers stay on the heap.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::heapfwd::callee_is;
use crate::util::*;

/// Largest allocation moved to the stack.
pub const MAX_ONE: u32 = 512;
/// Bytes of allocations moved to the stack per function.
pub const MAX_TOTAL: u32 = 4096;

#[derive(Default)]
struct Users {
    head: Vec<usize>,
    entries: Vec<(Block, Inst, usize)>,
}

impl Users {
    fn get(&self, v: Value) -> impl Iterator<Item = (Block, Inst)> + '_ {
        let mut next = self.head[v.index()];
        std::iter::from_fn(move || {
            let &(b, i, tail) = self.entries.get(next)?;
            next = tail;
            Some((b, i))
        })
    }
}

#[derive(Default)]
struct Heap2StackScratch {
    users: Users,
    incoming: crate::util::IncomingEdges,
}

thread_local! {
    static H2S_SCRATCH: std::cell::RefCell<Heap2StackScratch> = std::cell::RefCell::new(Heap2StackScratch::default());
}

fn build_users(f: &Function, sc: &mut Heap2StackScratch) {
    sc.users.head.clear();
    sc.users.head.resize(f.values.len(), usize::MAX);
    sc.users.entries.clear();
    let ptr_ty = f.ptr_ty();
    macro_rules! record {
        ($b:expr, $i:expr, $v:expr) => {{
            let raw = $v;
            if f.values[raw.index()].ty == ptr_ty {
                let rv = f.resolve(raw);
                let head = &mut sc.users.head[rv.index()];
                if !matches!(sc.users.entries.get(*head), Some(&(ub, ui, _)) if (ub, ui) == ($b, $i)) {
                    sc.users.entries.push(($b, $i, *head));
                    *head = sc.users.entries.len() - 1;
                }
            }
        }};
    }
    // Prepend in reverse layout order so each chain retains forward use order.
    for &b in f.layout.iter().rev() {
        for &i in f.block_insts(b).iter().rev() {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => record!(b, i, arg),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    record!(b, i, a);
                    record!(b, i, b2);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    record!(b, i, cond);
                    record!(b, i, a);
                    record!(b, i, b2);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        record!(b, i, v);
                    }
                }
                _ => f.for_each_arg(i, |v| record!(b, i, v)),
            }
        }
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    // A promoted buffer exposes what was stored in it (the message of the
    // error): clean up and look again.
    for _ in 0..3 {
        if !run_once(f, cx) {
            break;
        }
        changed = true;
        crate::run_passes(&["sroa", "instcombine", "cse", "dse", "dce", "cfg_simplify"], f, cx);
    }
    changed
}

/// Whether `callee` is a promotable Rust allocator entry point; returns
/// `Some(true)` for `__rust_alloc_zeroed` and `Some(false)` for `__rust_alloc`.
fn is_alloc_callee(decls: &ModuleDecls, callee: FuncId) -> Option<bool> {
    if callee_is(decls, callee, "__rust_alloc") {
        Some(false)
    } else if callee_is(decls, callee, "__rust_alloc_zeroed") {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn run_once(f: &mut Function, cx: &PassCtx) -> bool {
    let mut allocs = SmallVec::<[(Block, Inst); 4]>::new();
    let mut has_dealloc = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Call { callee, args } = *f.inst(i) else { continue };
            if args.len == 2 && f.num_results(i) == 1 && is_alloc_callee(cx.decls, callee).is_some() {
                allocs.push((b, i));
            } else if !has_dealloc && args.len == 3 && f.num_results(i) == 0 && callee_is(cx.decls, callee, "__rust_dealloc") {
                has_dealloc = true;
            }
        }
    }
    if allocs.is_empty() || !has_dealloc {
        return false;
    }
    let mut sc = H2S_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut built = false;
    let mut has_incoming = false;
    let mut changed = false;
    for (ab, ai) in allocs {
        // A previous rewrite may have promoted this allocation in a group.
        if changed && !f.block_insts(ab).contains(&ai) {
            continue;
        }
        if !built {
            build_users(f, &mut sc);
            built = true;
            has_incoming = false;
        }
        if try_one(f, cx, &sc.users, &mut sc.incoming, &mut has_incoming, ab, ai) {
            changed = true;
            built = false;
        }
    }
    if sc.users.entries.capacity() > 1 << 16 {
        sc.users.entries = Vec::new();
    }
    if sc.users.head.capacity() <= 1 << 16 && sc.users.entries.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 {
        let _ = H2S_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

/// One promotable allocation site in a group: `(block, call, size, align, zeroed)`.
type AllocSite = (Block, Inst, Option<u128>, Option<u128>, bool);

/// Provenance of a pointer derived from the allocation group (Wave 27.1, Lean T9–T16).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Origin {
    /// Exact known signed constant byte offset from the allocation base.
    Exact(i64),
    /// Dynamic byte offset proven to lie in `[lo, hi]` with `0 <= lo <= hi <= size`
    /// for a single dominating allocation instance. When `guarded_body` is
    /// `Some((body_blk, body_hi))`, this value is a top-tested pointer IV that may
    /// reach `hi` (up to one-past-end `size`) at its header, and is proven `<= body_hi`
    /// only in blocks dominated by `body_blk`.
    Dynamic { lo: i64, hi: i64, guarded_body: Option<(Block, i64)> },
}

impl Origin {
    fn is_dynamic(self) -> bool {
        matches!(self, Origin::Dynamic { .. })
    }

    fn exact_offset(self) -> Option<i64> {
        match self {
            Origin::Exact(o) => Some(o),
            Origin::Dynamic { .. } => None,
        }
    }

    fn effective_bounds(self, use_blk: Block, dt: Option<&forge_ir::analysis::DomTree>) -> (i128, i128) {
        match self {
            Origin::Exact(o) => (o as i128, o as i128),
            Origin::Dynamic { lo, hi, guarded_body } => {
                if let Some((body_blk, body_hi)) = guarded_body
                    && dt.is_some_and(|d| d.dominates(body_blk, use_blk))
                {
                    (lo as i128, body_hi as i128)
                } else {
                    (lo as i128, hi as i128)
                }
            }
        }
    }

    fn header_bounds(self) -> (i128, i128) {
        match self {
            Origin::Exact(o) => (o as i128, o as i128),
            Origin::Dynamic { lo, hi, .. } => (lo as i128, hi as i128),
        }
    }
}

fn strip_nonnull_h2s(f: &Function, mut v: Value) -> Value {
    for _ in 0..8 {
        v = f.resolve(v);
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = arg;
        } else {
            break;
        }
    }
    v
}

fn swap_cc_h2s(cc: IntCC) -> IntCC {
    match cc {
        IntCC::Eq => IntCC::Eq,
        IntCC::Ne => IntCC::Ne,
        IntCC::Ult => IntCC::Ugt,
        IntCC::Ule => IntCC::Uge,
        IntCC::Ugt => IntCC::Ult,
        IntCC::Uge => IntCC::Ule,
        IntCC::Slt => IntCC::Sgt,
        IntCC::Sle => IntCC::Sge,
        IntCC::Sgt => IntCC::Slt,
        IntCC::Sge => IntCC::Sle,
    }
}

/// Checks if `val` computes `base + stride` with `1 <= stride <= 64` (unwrapping `NonNull`).
fn match_pos_stride(f: &Function, val: Value, base: Value, ty: Type) -> Option<i64> {
    let val = strip_nonnull_h2s(f, val);
    let inst = f.value_inst(val)?;
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a, b) = (strip_nonnull_h2s(f, a), strip_nonnull_h2s(f, b));
    if a == base
        && let Some((kt, k)) = iconst_of(f, b)
        && kt == ty
        && (1..=64).contains(&k)
    {
        return Some(k as i64);
    }
    if b == base
        && let Some((kt, k)) = iconst_of(f, a)
        && kt == ty
        && (1..=64).contains(&k)
    {
        return Some(k as i64);
    }
    None
}

/// Evaluates a proven unsigned integer byte-offset range `[lo, hi] ⊆ [0, max_sz]`
/// at `use_blk` (Lean Wave 27 T9–T12: `band`, `urem`, scaled index, guarded loop IV).
#[allow(clippy::too_many_arguments)]
fn eval_dyn_int_range(
    f: &Function,
    v: Value,
    use_blk: Block,
    max_sz: i64,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    incoming: &crate::util::IncomingEdges,
    iblock: &[Block],
    depth: u8,
) -> Option<(i64, i64)> {
    if depth > 8 {
        return None;
    }
    let v = f.resolve(v);
    let v_ty = f.value_type(v);
    let ty_max: i128 = match v_ty {
        Type::I8 => u8::MAX as i128,
        Type::I16 => u16::MAX as i128,
        Type::I32 => u32::MAX as i128,
        Type::I64 => i64::MAX as i128,
        _ => return None,
    };
    let cap: i64 = (max_sz as i128).min(ty_max) as i64;
    if let Some((_, k)) = iconst_of(f, v) {
        let k = i64::try_from(k).ok()?;
        return (0..=cap).contains(&k).then_some((k, k));
    }
    let Some(inst) = f.value_inst(v) else {
        // Check if `v` is a guarded constant-stride loop index IV block parameter.
        return eval_guarded_index_iv(f, v, use_blk, cap, cfg, dt, incoming, iblock);
    };
    match *f.inst(inst) {
        InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
            // Lean T9: `(x & mask) <= mask`.
            for c in [a, b] {
                if let Some((_, k)) = iconst_of(f, c)
                    && let Ok(ki) = i64::try_from(k)
                    && (0..=cap).contains(&ki)
                {
                    return Some((0, ki));
                }
            }
            None
        }
        InstData::Binary { op: BinaryOp::Urem, args: [_, b] } => {
            // Lean T10: `0 < d => (x % d) <= d - 1`.
            let (_, d) = iconst_of(f, b)?;
            let di = i64::try_from(d).ok()?;
            (di > 0 && di - 1 <= cap).then_some((0, di - 1))
        }
        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
            let arg = f.resolve(arg);
            if let Some(r) = eval_dyn_int_range(f, arg, use_blk, cap, cfg, dt, incoming, iblock, depth + 1) {
                return Some(r);
            }
            let src_ty = f.value_type(arg);
            if src_ty == Type::I8 && 255 <= cap {
                return Some((0, 255));
            }
            None
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [a, sh] } => {
            // Lean T11: checked scaling `lo << sh .. hi << sh` without intermediate width wrap.
            let (_, s) = iconst_of(f, sh)?;
            if s > 6 || s >= v_ty.bits() as u128 {
                return None;
            }
            let shift = s as u32;
            let (lo, hi) = eval_dyn_int_range(f, a, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let nlo = (lo as i128).checked_shl(shift)?;
            let nhi = (hi as i128).checked_shl(shift)?;
            (nlo >= 0 && nhi <= cap as i128).then_some((nlo as i64, nhi as i64))
        }
        InstData::Binary { op: BinaryOp::Imul, args: [a, b] } => {
            // Lean T11: checked scaling `lo * s .. hi * s` without intermediate width wrap.
            let (x, sc) = if let Some((_, k)) = iconst_of(f, b) {
                (a, k)
            } else {
                let (_, k) = iconst_of(f, a)?;
                (b, k)
            };
            if sc == 0 || sc > 64 {
                return None;
            }
            let (lo, hi) = eval_dyn_int_range(f, x, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let nlo = (lo as i128).checked_mul(sc as i128)?;
            let nhi = (hi as i128).checked_mul(sc as i128)?;
            (nlo >= 0 && nhi <= cap as i128).then_some((nlo as i64, nhi as i64))
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let (x, c) = if let Some(k) = f.iconst_value(b) {
                (a, k)
            } else {
                let k = f.iconst_value(a)?;
                (b, k)
            };
            if (c as i128).unsigned_abs() > ty_max as u128 {
                return None;
            }
            let (lo, hi) = eval_dyn_int_range(f, x, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let nlo = (lo as i128).checked_add(c as i128)?;
            let nhi = (hi as i128).checked_add(c as i128)?;
            (nlo >= 0 && nhi <= cap as i128).then_some((nlo as i64, nhi as i64))
        }
        InstData::Select { args: [a, b], .. } => {
            let (lo1, hi1) = eval_dyn_int_range(f, a, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let (lo2, hi2) = eval_dyn_int_range(f, b, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            Some((lo1.min(lo2), hi1.max(hi2)))
        }
        _ => None,
    }
}

/// Checks if `pv` is a guarded constant-stride loop index IV `c0, c0+stride, ... < end_c`
/// (top-tested or bottom-tested, Lean Wave 27 T11–T12) dominating `use_blk`.
#[allow(clippy::too_many_arguments)]
fn eval_guarded_index_iv(
    f: &Function,
    pv: Value,
    use_blk: Block,
    max_sz: i64,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    incoming: &crate::util::IncomingEdges,
    iblock: &[Block],
) -> Option<(i64, i64)> {
    let ty = f.value_type(pv);
    if !matches!(ty, Type::I32 | Type::I64) {
        return None;
    }
    // Locate the block defining parameter `pv`.
    let (hdr, p_idx) = f.layout.iter().find_map(|&b| {
        f.block_params(b).iter().position(|&v| v == pv).map(|idx| (b, idx))
    })?;
    if !dt.dominates(hdr, use_blk) {
        return None;
    }
    let inc = &incoming[hdr.index()];
    if inc.len() != 2 {
        return None;
    }
    let mut entry_init: Option<i64> = None;
    let mut back_info: Option<(Block, Inst, Value, i64)> = None;
    for &(t, e) in inc {
        let src_b = iblock[t.index()];
        if src_b == Block::INVALID {
            return None;
        }
        let arg = f.resolve(f.list(edge(f, t, e as usize).args)[p_idx]);
        if dt.dominates(hdr, src_b) {
            let stride = match_pos_stride(f, arg, pv, ty)?;
            if back_info.is_some() {
                return None;
            }
            back_info = Some((src_b, t, arg, stride));
        } else {
            let (kt, k) = iconst_of(f, arg)?;
            if kt != ty {
                return None;
            }
            let ki = i64::try_from(k).ok()?;
            if ki < 0 || ki >= max_sz || entry_init.is_some() {
                return None;
            }
            entry_init = Some(ki);
        }
    }
    let (c0, (latch, back_term, next_v, stride)) = (entry_init?, back_info?);

    // Helper: parse `cmp_v <u end_c`, `cmp_v <=u end_c - 1`, or `cmp_v != end_c` (with divisibility).
    let match_end = |cond: Value, cmp_v: Value, cont_on_true: bool| -> Option<i64> {
        let ci = f.value_inst(f.resolve(cond))?;
        let InstData::Icmp { cc, args: [a, b] } = *f.inst(ci) else { return None };
        let (a, b) = (f.resolve(a), f.resolve(b));
        let (cc, end_raw) = if a == cmp_v {
            (cc, b)
        } else if b == cmp_v {
            (swap_cc_h2s(cc), a)
        } else {
            return None;
        };
        let (kt, k) = iconst_of(f, end_raw)?;
        if kt != ty {
            return None;
        }
        let end_val = i64::try_from(k).ok()?;
        let eff_cc = if cont_on_true {
            cc
        } else {
            match cc {
                IntCC::Eq => IntCC::Ne,
                IntCC::Ne => IntCC::Eq,
                IntCC::Ult => IntCC::Uge,
                IntCC::Ule => IntCC::Ugt,
                IntCC::Ugt => IntCC::Ule,
                IntCC::Uge => IntCC::Ult,
                _ => return None,
            }
        };
        let excl_end = match eff_cc {
            IntCC::Ult => end_val,
            IntCC::Ule => end_val.checked_add(1)?,
            IntCC::Ne => {
                if end_val <= c0 || (end_val - c0) % stride != 0 {
                    return None;
                }
                end_val
            }
            _ => return None,
        };
        if excl_end <= c0 || excl_end > max_sz {
            return None;
        }
        let body_hi = c0 + ((excl_end - 1 - c0) / stride) * stride;
        // Require nonwrapping next step `body_hi + stride <= max_sz` (also keeps inductive closure tight).
        let hdr_hi = body_hi.checked_add(stride)?;
        (hdr_hi <= max_sz).then_some(body_hi)
    };

    // Case 1: Top-tested at `hdr` (`hdr` branches to distinct `cont_blk` dominating
    // BOTH `use_blk` AND the backedge source `latch`, establishing inductive closure).
    if let Some(ht) = f.terminator(hdr)
        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht)
        && then_dest.block != else_dest.block
    {
        for (cont_blk, cont_on_true) in [(then_dest.block, true), (else_dest.block, false)] {
            if cfg.preds(cont_blk) == [hdr]
                && dt.dominates(cont_blk, latch)
                && dt.dominates(cont_blk, use_blk)
                && let Some(body_hi) = match_end(cond, pv, cont_on_true)
            {
                return Some((c0, body_hi));
            }
        }
    }

    // Case 2: Bottom-tested at `latch` (`latch` branches back to `hdr` on `next_v < end_c`).
    if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(back_term) {
        let cont_on_true = if then_dest.block == hdr && else_dest.block != hdr {
            Some(true)
        } else if else_dest.block == hdr && then_dest.block != hdr {
            Some(false)
        } else {
            None
        };
        if let Some(cot) = cont_on_true
            && let Some(body_hi) = match_end(cond, next_v, cot)
        {
            return Some((c0, body_hi));
        }
    }
    None
}

/// Checks if a block parameter `(pv, hdr, p_idx)` is a bounded loop-carried pointer IV
/// for a single allocation (`0 <= c0 < end_off <= max_sz`, positive stride, nonwrapping,
/// Lean Wave 27 T12). Returns `Some(Origin::Dynamic { .. })` when proven.
#[allow(clippy::too_many_arguments)]
fn try_match_ptr_iv(
    f: &Function,
    pv: Value,
    hdr: Block,
    p_idx: usize,
    max_sz: i64,
    ty: Type,
    set: &FxHashMap<Value, Origin>,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    incoming: &crate::util::IncomingEdges,
    iblock: &[Block],
) -> Option<Origin> {
    let inc = &incoming[hdr.index()];
    if inc.len() != 2 {
        return None;
    }
    let mut entry_off: Option<i64> = None;
    let mut back_info: Option<(Block, Inst, Value, i64)> = None;
    for &(t, e) in inc {
        let src_b = iblock[t.index()];
        if src_b == Block::INVALID {
            return None;
        }
        let arg = f.resolve(f.list(edge(f, t, e as usize).args)[p_idx]);
        if dt.dominates(hdr, src_b) {
            let stride = match_pos_stride(f, arg, pv, ty)?;
            if back_info.is_some() {
                return None;
            }
            back_info = Some((src_b, t, arg, stride));
        } else {
            let Some(Origin::Exact(c0)) = set.get(&arg).copied() else {
                return None;
            };
            if c0 < 0 || c0 >= max_sz || entry_off.is_some() {
                return None;
            }
            entry_off = Some(c0);
        }
    }
    let (c0, (latch, back_term, next_v, stride)) = (entry_off?, back_info?);

    // Match `cmp_v <u end_ptr` or `cmp_v != end_ptr` where `end_ptr` has `Origin::Exact(end_off)`.
    let match_ptr_end = |cond: Value, cmp_v: Value, cont_on_true: bool| -> Option<(i64, i64)> {
        let ci = f.value_inst(f.resolve(cond))?;
        let InstData::Icmp { cc, args: [a, b] } = *f.inst(ci) else { return None };
        let (a, b) = (strip_nonnull_h2s(f, a), strip_nonnull_h2s(f, b));
        let cmp_clean = strip_nonnull_h2s(f, cmp_v);
        let (cc, end_v) = if a == cmp_clean {
            (cc, b)
        } else if b == cmp_clean {
            (swap_cc_h2s(cc), a)
        } else {
            return None;
        };
        let Origin::Exact(end_off) = set.get(&end_v).copied()? else {
            return None;
        };
        let eff_cc = if cont_on_true {
            cc
        } else {
            match cc {
                IntCC::Eq => IntCC::Ne,
                IntCC::Ne => IntCC::Eq,
                IntCC::Ult => IntCC::Uge,
                IntCC::Ule => IntCC::Ugt,
                IntCC::Ugt => IntCC::Ule,
                IntCC::Uge => IntCC::Ult,
                _ => return None,
            }
        };
        let excl_end = match eff_cc {
            IntCC::Ult => end_off,
            IntCC::Ne => {
                if end_off <= c0 || (end_off - c0) % stride != 0 {
                    return None;
                }
                end_off
            }
            _ => return None,
        };
        if excl_end <= c0 || excl_end > max_sz {
            return None;
        }
        let body_hi = c0 + ((excl_end - 1 - c0) / stride) * stride;
        let hdr_hi = body_hi.checked_add(stride)?;
        (hdr_hi <= max_sz).then_some((body_hi, hdr_hi))
    };

    // Case 1: Top-tested at `hdr`: `cont_blk` must be distinct from the exit target
    // and dominate the backedge source `latch` (inductive closure, Astra 6 P0-1).
    if let Some(ht) = f.terminator(hdr)
        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht)
        && then_dest.block != else_dest.block
    {
        for (cont_blk, cont_on_true) in [(then_dest.block, true), (else_dest.block, false)] {
            if cfg.preds(cont_blk) == [hdr]
                && dt.dominates(cont_blk, latch)
                && let Some((body_hi, hdr_hi)) = match_ptr_end(cond, pv, cont_on_true)
            {
                return Some(Origin::Dynamic { lo: c0, hi: hdr_hi, guarded_body: Some((cont_blk, body_hi)) });
            }
        }
    }

    // Case 2: Bottom-tested at `latch`: backedge runs only when `next_v < end_ptr`,
    // so `pv` at `hdr` always satisfies `c0 <= pv <= body_hi` (while `next_v <= hdr_hi`).
    if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(back_term) {
        let cont_on_true = if then_dest.block == hdr && else_dest.block != hdr {
            Some(true)
        } else if else_dest.block == hdr && then_dest.block != hdr {
            Some(false)
        } else {
            None
        };
        if let Some(cot) = cont_on_true
            && let Some((body_hi, _hdr_hi)) = match_ptr_end(cond, next_v, cot)
        {
            return Some(Origin::Dynamic { lo: c0, hi: body_hi, guarded_body: None });
        }
    }
    None
}

fn try_one(f: &mut Function, cx: &PassCtx, us: &Users, incoming: &mut crate::util::IncomingEdges, has_incoming: &mut bool, ab: Block, ai: Inst) -> bool {
    let decls = cx.decls;
    let InstData::Call { callee, args } = *f.inst(ai) else { return false };
    let Some(ai_zeroed) = is_alloc_callee(decls, callee) else { return false };
    let aargs: SmallVec<[Value; 2]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    if aargs.len() != 2 || f.num_results(ai) != 1 {
        return false;
    }
    let p = f.first_result(ai);
    let ty = f.value_type(p);
    let ptr_ty = if f.ptr_32 { Type::I32 } else { Type::I64 };
    let ai_size = iconst_of(f, aargs[0]).map(|(_, s)| s);
    let ai_align = iconst_of(f, aargs[1]).map(|(_, a)| a);
    // Dynamic-offset promotion requires a single constant-layout allocation `<= MAX_ONE`.
    let dyn_size: Option<i64> = if ty == ptr_ty
        && let (Some(s), Some(a)) = (ai_size, ai_align)
        && s > 0
        && s <= MAX_ONE as u128
        && a <= 16
        && a.is_power_of_two()
    {
        Some(s as i64)
    } else {
        None
    };

    let mut group: Vec<AllocSite> = vec![(ab, ai, ai_size, ai_align, ai_zeroed)];
    // `all_params` tracks EVERY block param in `set` for exclusivity liveness;
    // `exact_params` tracks ONLY exact-offset params that can be replaced with `StackAddr`
    // and removed from block param lists.
    let mut all_params: Vec<(Value, Block)> = Vec::new();
    let mut exact_params: Vec<(Value, Block)> = Vec::new();
    // Some param also holds a constant (the dangling pointer of an empty
    // `String`): fine for an allocation that is removed, not for a slot.
    let mut const_merge = false;
    let mut has_dynamic = false;
    // Lazily computed CFG/DomTree/iblock only when dynamic analysis is needed.
    let mut lazy_ana: Option<(std::rc::Rc<crate::util::Analyses>, Vec<Block>)> = None;
    let ensure_ana = |f: &Function,
                      lazy_ana: &mut Option<(std::rc::Rc<crate::util::Analyses>, Vec<Block>)>,
                      incoming: &mut crate::util::IncomingEdges,
                      has_incoming: &mut bool| {
        if !*has_incoming {
            incoming_edges_with_args_into(f, incoming);
            *has_incoming = true;
        }
        if lazy_ana.is_none() {
            let ana = crate::util::analyses_dom(f);
            let mut iblock = vec![Block::INVALID; f.insts.len()];
            for &b in &f.layout {
                for &i in f.block_insts(b) {
                    iblock[i.index()] = b;
                }
            }
            *lazy_ana = Some((ana, iblock));
        }
    };

    // The pointer set, with exact or bounded dynamic offset provenance from `p`.
    let mut set: FxHashMap<Value, Origin> = Default::default();
    set.insert(p, Origin::Exact(0));
    let mut work: Vec<Value> = vec![p];
    let mut cand: Vec<(Value, Block, usize)> = Vec::new();
    loop {
        while let Some(v) = work.pop() {
            let orig = set[&v];
            for (ib, i) in us.get(v) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } => {
                        let r = f.first_result(i);
                        let derived = match orig {
                            Origin::Exact(o) => Origin::Exact(o),
                            Origin::Dynamic { lo, hi, guarded_body } => {
                                if let Some((body_blk, body_hi)) = guarded_body {
                                    ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                                    let dt = lazy_ana.as_ref().unwrap().0.dt();
                                    if dt.dominates(body_blk, ib) {
                                        Origin::Dynamic { lo, hi: body_hi, guarded_body: None }
                                    } else {
                                        Origin::Dynamic { lo, hi, guarded_body }
                                    }
                                } else {
                                    Origin::Dynamic { lo, hi, guarded_body: None }
                                }
                            }
                        };
                        if set.insert(r, derived).is_none() {
                            work.push(r);
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let other = if x == v { y } else { x };
                        let r = f.first_result(i);
                        if let Some(k) = f.iconst_value(other) {
                            let derived = match orig {
                                Origin::Exact(off) => {
                                    let Some(o) = off.checked_add(k) else { return false };
                                    Origin::Exact(o)
                                }
                                Origin::Dynamic { .. } => {
                                    let Some(max_sz) = dyn_size else { return false };
                                    ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                                    let dt = lazy_ana.as_ref().unwrap().0.dt();
                                    let (blo, bhi) = orig.effective_bounds(ib, Some(dt));
                                    let Some(nlo) = blo.checked_add(k as i128) else { return false };
                                    let Some(nhi) = bhi.checked_add(k as i128) else { return false };
                                    if nlo < 0 || nhi > max_sz as i128 {
                                        return false;
                                    }
                                    Origin::Dynamic { lo: nlo as i64, hi: nhi as i64, guarded_body: None }
                                }
                            };
                            if set.insert(r, derived).is_none() {
                                work.push(r);
                            }
                        } else {
                            // Dynamic offset addition: `p + dyn_off` (Wave 27.1, Lean T9–T11).
                            let Some(max_sz) = dyn_size else { return false };
                            if group.len() > 1 || const_merge {
                                return false;
                            }
                            ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                            let (ana, iblock) = lazy_ana.as_ref().unwrap();
                            let dt = ana.dt();
                            let Some((dlo, dhi)) =
                                eval_dyn_int_range(f, other, ib, max_sz, &ana.cfg, dt, incoming, iblock, 0)
                            else {
                                return false;
                            };
                            let (blo, bhi) = orig.effective_bounds(ib, Some(dt));
                            let Some(nlo) = blo.checked_add(dlo as i128) else { return false };
                            let Some(nhi) = bhi.checked_add(dhi as i128) else { return false };
                            if nlo < 0 || nhi > max_sz as i128 {
                                return false;
                            }
                            has_dynamic = true;
                            let derived = Origin::Dynamic { lo: nlo as i64, hi: nhi as i64, guarded_body: None };
                            if set.insert(r, derived).is_none() {
                                work.push(r);
                            }
                        }
                    }
                    ref d if d.is_terminator() => {
                        for e in 0..num_edges(f, i) {
                            let bc = edge(f, i, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if f.resolve(a) == v {
                                    let pv = f.block_params(bc.block)[k];
                                    if !set.contains_key(&pv) && !cand.iter().any(|c| c.0 == pv) {
                                        cand.push((pv, bc.block, k));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut grew = false;
        if !cand.is_empty() && !*has_incoming {
            incoming_edges_with_args_into(f, incoming);
            *has_incoming = true;
        }
        cand.retain(|&(pv, b, k)| {
            // 1. Existing exact-offset merge (all incoming values have the same exact offset,
            //    or constant for unread `const_merge`).
            let mut off: Option<i64> = None;
            let mut with_const = false;
            let exact_ok = incoming[b.index()].iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                if a == pv {
                    return true;
                }
                match set.get(&a).copied() {
                    Some(Origin::Exact(o)) if off.is_none_or(|x| x == o) => {
                        off = Some(o);
                        true
                    }
                    Some(_) => false,
                    None => {
                        let is_k = iconst_of(f, a).is_some();
                        with_const |= is_k;
                        is_k
                    }
                }
            });
            if exact_ok && let Some(o) = off && i32::try_from(o).is_ok() && (!has_dynamic || !with_const) {
                const_merge |= with_const;
                set.insert(pv, Origin::Exact(o));
                all_params.push((pv, b));
                exact_params.push((pv, b));
                work.push(pv);
                grew = true;
                return false;
            }

            // 2. Wave 27.1: Dynamic pointer IV or acyclic dynamic interval merge
            //    (single dominating allocation, no constant merges, Lean T12).
            if let Some(max_sz) = dyn_size
                && group.len() == 1
                && !const_merge
            {
                ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                let (ana, iblock) = lazy_ana.as_ref().unwrap();
                let dt = ana.dt();
                if let Some(iv_orig) =
                    try_match_ptr_iv(f, pv, b, k, max_sz, ty, &set, &ana.cfg, dt, incoming, iblock)
                {
                    has_dynamic = true;
                    set.insert(pv, iv_orig);
                    all_params.push((pv, b));
                    work.push(pv);
                    grew = true;
                    return false;
                }
                // Acyclic dynamic merge: every incoming edge is already settled in `set`
                // with `0 <= lo <= hi <= max_sz` (no self-loop, no constants, no unresolved edges).
                let mut mlo = i128::MAX;
                let mut mhi = i128::MIN;
                let mut all_settled = !incoming[b.index()].is_empty();
                for &(t, e) in &incoming[b.index()] {
                    let src_b = iblock[t.index()];
                    let a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                    if a == pv || src_b == Block::INVALID {
                        all_settled = false;
                        break;
                    }
                    let Some(ao) = set.get(&a).copied() else {
                        all_settled = false;
                        break;
                    };
                    let (alo, ahi) = ao.effective_bounds(src_b, Some(dt));
                    if alo < 0 || ahi > max_sz as i128 {
                        all_settled = false;
                        break;
                    }
                    mlo = mlo.min(alo);
                    mhi = mhi.max(ahi);
                }
                if all_settled && mlo <= mhi {
                    has_dynamic = true;
                    set.insert(pv, Origin::Dynamic { lo: mlo as i64, hi: mhi as i64, guarded_body: None });
                    all_params.push((pv, b));
                    work.push(pv);
                    grew = true;
                    return false;
                }
            }
            true
        });
        if !grew && !has_dynamic {
            // A param also fed by another allocation: that one joins (exact path only).
            for &(pv, b, k) in &cand {
                for &(t, e) in &incoming[b.index()] {
                    let mut a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                    if a == pv || set.contains_key(&a) {
                        continue;
                    }
                    let root = loop {
                        match f.value_inst_data(a) {
                            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => a = f.resolve(arg),
                            Some(&InstData::Call { callee, args })
                                if is_alloc_callee(decls, callee).is_some() && f.list(args).len() == 2 =>
                            {
                                break Some(a);
                            }
                            _ => break None,
                        }
                    };
                    let Some(root) = root else { return false };
                    if set.contains_key(&root) {
                        // Reached through a view of it that is not in the set yet.
                        continue;
                    }
                    let ri = f.value_inst(root).unwrap();
                    let Some(rb) = f.layout.iter().copied().find(|&x| f.block_insts(x).contains(&ri)) else { return false };
                    let InstData::Call { callee: rcallee, args } = *f.inst(ri) else { unreachable!() };
                    let Some(r_zeroed) = is_alloc_callee(decls, rcallee) else { return false };
                    let (sz, al) = (f.list(args)[0], f.list(args)[1]);
                    if group.len() >= 4 || f.num_results(ri) != 1 {
                        return false;
                    }
                    group.push((rb, ri, iconst_of(f, sz).map(|(_, s)| s), iconst_of(f, al).map(|(_, a)| a), r_zeroed));
                    set.insert(root, Origin::Exact(0));
                    work.push(root);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    // The common size and alignment, if there is one.
    let size = group[0].2.filter(|_| group.iter().all(|g| g.2 == group[0].2));
    let align = group[0].3.filter(|_| group.iter().all(|g| g.3 == group[0].3));
    if !cand.is_empty() {
        // Merged with another pointer somewhere.
        return false;
    }
    if has_dynamic && (group.len() != 1 || const_merge || dyn_size.is_none()) {
        return false;
    }

    // Classify every use.
    let in_set = |f: &Function, v: Value| set.contains_key(&f.resolve(v));
    let orig_of = |f: &Function, v: Value| set.get(&f.resolve(v)).copied();
    let exact_of = |f: &Function, v: Value| orig_of(f, v).and_then(Origin::exact_offset);
    let dt_opt = lazy_ana.as_ref().map(|(a, _)| a.dt());
    let interval_in_bounds = |orig: Origin, use_blk: Block, disp: i64, width: u64| -> bool {
        let (blo, bhi) = orig.effective_bounds(use_blk, dt_opt);
        let Some(lo_byte) = blo.checked_add(disp as i128) else { return false };
        let Some(hi_byte) = bhi.checked_add(disp as i128).and_then(|x| x.checked_add(width as i128)) else {
            return false;
        };
        if orig.is_dynamic() {
            let Some(s) = size else { return false };
            blo >= 0 && lo_byte >= 0 && hi_byte <= s as i128
        } else {
            size.is_none_or(|s| lo_byte >= 0 && hi_byte <= s as i128)
        }
    };

    let mut read = false;
    let mut nonnull_off_nonzero = false;
    let mut nonnull_oob = false;
    let mut has_same_inst_cmp = false;
    let mut has_ordered_cmp = false;
    let mut writes: Vec<(Block, Inst)> = Vec::new();
    let mut deallocs: Vec<(Block, Inst)> = Vec::new();
    let mut seen: Vec<(Block, Inst)> = Vec::new();
    for v in set.keys() {
        for u in us.get(*v) {
            if !seen.contains(&u) {
                seen.push(u);
            }
        }
    }
    // (Hash order above: sort for determinism of the removal order.)
    seen.sort_unstable_by_key(|&(b, i)| (b.index(), i.index()));

    // For dynamic-offset promotion, verify the single allocation `(ab, ai)` strictly
    // dominates EVERY use (including intra-block instruction order, Astra 6 guard).
    if has_dynamic {
        let dt = dt_opt.unwrap();
        let alloc_pos = f.block_insts(ab).iter().position(|&x| x == ai).unwrap();
        for &(ub, ui) in &seen {
            if ub == ab {
                let Some(upos) = f.block_insts(ub).iter().position(|&x| x == ui) else { return false };
                if upos <= alloc_pos {
                    return false;
                }
            } else if !dt.dominates(ab, ub) {
                return false;
            }
        }
    }

    for &(b, i) in &seen {
        if group.iter().any(|g| g.1 == i) {
            return false;
        }
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                if exact_of(f, arg) != Some(0) {
                    nonnull_off_nonzero = true;
                }
                // On real-slot promotion, every in-bounds `[0, size]` offset on a
                // nonwrapping stack slot is guaranteed non-null (Lean T15b), whereas
                // negative or past-end offsets lack a non-null guarantee (P1-2).
                let Some(orig) = orig_of(f, arg) else { return false };
                if let Some(s) = size {
                    let (lo, hi) = orig.header_bounds();
                    if lo < 0 || hi > s as i128 {
                        nonnull_oob = true;
                    }
                }
            }
            InstData::Binary { op: BinaryOp::Iadd, .. } => {}
            InstData::Load { flags, ty, addr, offset, .. } => {
                // A volatile access is observable however private the
                // allocation is: promoting it would drop or reorder it.
                if flags.contains(MemFlags::VOLATILE) {
                    return false;
                }
                let Some(orig) = orig_of(f, addr) else { return false };
                if !interval_in_bounds(orig, b, offset as i64, ty.bytes() as u64) {
                    return false;
                }
                read = true;
            }
            InstData::Store { flags, value, addr, offset } => {
                // Same for a volatile store, even one that is never read:
                // the never-read case below removes the writes.
                if flags.contains(MemFlags::VOLATILE) || in_set(f, value) {
                    return false;
                }
                let Some(orig) = orig_of(f, addr) else { return false };
                if !interval_in_bounds(orig, b, offset as i64, f.value_type(value).bytes() as u64) {
                    return false;
                }
                writes.push((b, i));
            }
            InstData::MemOp { kind, args: [dst, src, n] } => {
                if in_set(f, n) || (kind == MemOpKind::Set && in_set(f, src)) {
                    return false;
                }
                let len = iconst_of(f, n).map(|(_, n)| n as u64);
                for a in [dst, src] {
                    if let Some(orig) = orig_of(f, a) {
                        // Dynamic pointers MUST have a statically proven constant length
                        // (never `unwrap_or(0)`, Astra 6 mandatory guard).
                        let eff_len = if orig.is_dynamic() {
                            let Some(l) = len else { return false };
                            l
                        } else {
                            len.unwrap_or(0)
                        };
                        if !interval_in_bounds(orig, b, 0, eff_len) {
                            return false;
                        }
                    }
                }
                if kind != MemOpKind::Set && in_set(f, src) {
                    read = true;
                }
                if in_set(f, dst) {
                    writes.push((b, i));
                }
            }
            InstData::Icmp { cc, args: [x, y] } => {
                let (ox, oy) = (orig_of(f, x), orig_of(f, y));
                match (ox, oy) {
                    (Some(oa), Some(ob)) => {
                        // Same-instance pointer comparison (Wave 27.1, Lean T14–T15):
                        // requires a single dominating allocation and no constant merges.
                        if group.len() != 1 || const_merge {
                            return false;
                        }
                        match cc {
                            IntCC::Eq | IntCC::Ne => {
                                has_same_inst_cmp = true;
                            }
                            IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge => {
                                // Unsigned ordering requires BOTH operands in `[0, size]`
                                // (including one-past-end) AND a real stack slot (never unread
                                // constant substitution, Lean T15).
                                let Some(s) = size else { return false };
                                let (lo1, hi1) = oa.header_bounds();
                                let (lo2, hi2) = ob.header_bounds();
                                if lo1 < 0 || hi1 > s as i128 || lo2 < 0 || hi2 > s as i128 {
                                    return false;
                                }
                                has_same_inst_cmp = true;
                                has_ordered_cmp = true;
                            }
                            // Signed ordering is not translation-invariant; always reject.
                            _ => return false,
                        }
                    }
                    (Some(optr), None) | (None, Some(optr)) => {
                        let other = if ox.is_some() { y } else { x };
                        // External comparison: ONLY Eq/Ne against null, ONLY at exact offset 0.
                        if !matches!(cc, IntCC::Eq | IntCC::Ne)
                            || optr != Origin::Exact(0)
                            || iconst_of(f, other).is_none_or(|(_, k)| k != 0)
                        {
                            return false;
                        }
                    }
                    (None, None) => return false,
                }
            }
            InstData::Call { callee, args } => {
                let a: SmallVec<[Value; 4]> = f.list(args).iter().copied().collect();
                if callee_is(decls, callee, "__rust_dealloc") {
                    if a.len() != 3 || exact_of(f, a[0]) != Some(0) || a[1..].iter().any(|&v| in_set(f, v)) {
                        return false;
                    }
                    if has_dynamic {
                        let (Some(sz), Some(al)) = (size, align) else { return false };
                        if iconst_of(f, a[1]).map(|(_, s)| s) != Some(sz)
                            || iconst_of(f, a[2]).map(|(_, al_v)| al_v) != Some(al)
                        {
                            return false;
                        }
                    }
                    deallocs.push((b, i));
                } else if is_mem_compare(decls, callee) {
                    if a.len() != 3 || in_set(f, a[2]) {
                        return false;
                    }
                    let len = iconst_of(f, a[2]).map(|(_, n)| n as u64);
                    for &ptr in &a[..2] {
                        if let Some(orig) = orig_of(f, ptr)
                            && orig.is_dynamic()
                        {
                            let Some(l) = len else { return false };
                            if !interval_in_bounds(orig, b, 0, l) {
                                return false;
                            }
                        }
                    }
                    read = true;
                } else {
                    let Some(s) = crate::fnattr::summary_of(cx, callee) else { return false };
                    for (k, &v) in a.iter().enumerate() {
                        if let Some(orig) = orig_of(f, v) {
                            // Reject dynamic arguments to general `nocapture` calls without
                            // a proven footprint (Astra 6 mandatory guard).
                            if orig.is_dynamic()
                                || !s.arg_nocapture(k)
                                || (s.arg_null_tested(k) && orig != Origin::Exact(0))
                            {
                                return false;
                            }
                        }
                    }
                    read = true;
                }
            }
            InstData::Brif { cond, .. } => {
                // A null test must test the exact base pointer (offset 0); the
                // edges may pass any set member on to params of the set.
                if in_set(f, cond) && exact_of(f, cond) != Some(0) {
                    return false;
                }
            }
            // (An `invoke` only passes the pointer on, like a jump: its
            // call is a use of its own.)
            InstData::Jump { .. } | InstData::Invoke { .. } => {}
            _ => return false,
        }
    }

    // Unsigned same-instance pointer comparisons require a real nonwrapping stack slot (Lean T15).
    if has_ordered_cmp {
        read = true;
    }

    // Invoking-call adjacency & unwind-edge guard (`verify.rs:543`, `unwind.rs:19`):
    // validate the COMPLETE set of removed calls (allocs, adjacent shims, and
    // deallocs) before mutating. If removing them erases the invoking call of an
    // `Invoke` block while another call in that block survives, that earlier call
    // would either violate adjacency or inherit the wrong unwind edge.
    let mut removed_calls: SmallVec<[(Block, Inst); 8]> = SmallVec::new();
    for &(gb, gi, _, _, _) in &group {
        removed_calls.push((gb, gi));
        let insts = f.block_insts(gb);
        if let Some(at) = insts.iter().position(|&x| x == gi)
            && at > 0
        {
            let prev = insts[at - 1];
            if matches!(*f.inst(prev), InstData::Call { callee, args } if f.list(args).is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2")) {
                removed_calls.push((gb, prev));
            }
        }
    }
    for &(db, di) in &deallocs {
        removed_calls.push((db, di));
    }
    let mut checked_inv_blks: SmallVec<[Block; 4]> = SmallVec::new();
    for &(cb, _) in &removed_calls {
        if checked_inv_blks.contains(&cb) {
            continue;
        }
        checked_inv_blks.push(cb);
        let insts = f.block_insts(cb);
        if !matches!(insts.last().map(|&t| f.inst(t)), Some(InstData::Invoke { .. })) {
            continue;
        }
        let Some(last_call_pos) = insts.iter().rposition(|&x| f.inst(x).is_call()) else {
            continue;
        };
        let last_call = insts[last_call_pos];
        let last_removed = removed_calls.iter().any(|&(b, i)| b == cb && i == last_call);
        if last_removed {
            let has_surviving_call = insts.iter().any(|&x| {
                f.inst(x).is_call() && !removed_calls.iter().any(|&(b, i)| b == cb && i == x)
            });
            if has_surviving_call {
                return false;
            }
        }
    }

    let mut slot_size = 0u32;
    let slot = if !read {
        if nonnull_off_nonzero {
            return false;
        }
        // When same-instance pointer comparisons exist on an unread allocation,
        // verify allocation-instance exclusivity so an older live epoch never
        // collides with a newer one on the same constant (Astra 6 guard).
        if has_same_inst_cmp && !group_is_exclusive(f, us, &set, &all_params, &group) {
            return false;
        }
        // Never read: drop the writes too; what is left of the pointers
        // are null tests at offset 0 (and same-instance Eq/Ne), and they are not null.
        for &(b, i) in &writes {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
        None
    } else {
        if const_merge || nonnull_oob {
            return false;
        }
        let (Some(size), Some(align)) = (size, align) else { return false };
        if size == 0 || size > MAX_ONE as u128 || align > 16 || !align.is_power_of_two() {
            return false;
        }
        let size = size as u32;
        if f.heap_promoted + size > MAX_TOTAL {
            return false;
        }
        if (group.len() > 1 || !all_params.is_empty() || has_dynamic)
            && !group_is_exclusive(f, us, &set, &all_params, &group)
        {
            return false;
        }
        // Zeroed allocations need valid pointer-sized `MemOp::Set` operands,
        // and the `memset` is a call a `no_builtins` crate may not make.
        if group.iter().any(|g| g.4) && (ty != ptr_ty || decls.no_builtins) {
            return false;
        }
        slot_size = size;
        f.heap_promoted += size;
        Some(f.create_stack_slot(size, (align as u32).max(8)))
    };
    for &(gb, gi, _, galign, gzeroed) in &group {
        let at = f.block_insts(gb).iter().position(|&x| x == gi).unwrap();
        let shim = (at > 0)
            .then(|| f.block_insts(gb)[at - 1])
            .filter(|&x| matches!(*f.inst(x), InstData::Call { callee, args } if f.list(args).is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2")));
        let (ni, nv) = match slot {
            Some(slot) => make1(f, InstData::StackAddr { slot, offset: 0 }, ty),
            None => {
                let Some(c) = make_const(f, ty, galign.filter(|&a| a != 0).unwrap_or(1)) else { return false };
                c
            }
        };
        f.copy_loc(gi, ni);
        f.blocks[gb.index()].insts[at] = ni;
        // For each read zeroed allocation site, zero the entire promoted slot
        // right at the original allocation point (Lean Wave 26 T13–T16, Wave 27 T16):
        // handles loops (reallocation reset) and mixed plain+zeroed groups.
        if slot.is_some() && gzeroed {
            let (zbyte_i, zbyte_v) = make_const(f, Type::I8, 0).unwrap();
            let (zlen_i, zlen_v) = make_const(f, ty, slot_size as u128).unwrap();
            let set_i = f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [nv, zbyte_v, zlen_v] }, &[]);
            f.copy_loc(gi, zbyte_i);
            f.copy_loc(gi, zlen_i);
            f.copy_loc(gi, set_i);
            f.blocks[gb.index()].insts.splice(at + 1..at + 1, [zbyte_i, zlen_i, set_i]);
        }
        f.blocks[gb.index()].insts.retain(|&x| Some(x) != shim);
        let gp = f.first_result(gi);
        f.replace_uses(gp, nv);
    }
    if let Some(slot) = slot {
        // Replace ONLY exact-offset params with `StackAddr` and drop them from block
        // parameter lists; dynamic loop-carried pointer IV params remain intact!
        for &(pv, pb) in &exact_params {
            let off = set[&pv].exact_offset().unwrap() as i32;
            let (ni, nv) = make1(f, InstData::StackAddr { slot, offset: off }, ty);
            f.blocks[pb.index()].insts.insert(0, ni);
            f.replace_uses(pv, nv);
        }
        let mut done: SmallVec<[Block; 2]> = SmallVec::new();
        for &(_, pb) in &exact_params {
            if done.contains(&pb) {
                continue;
            }
            done.push(pb);
            let keep: SmallVec<[bool; 8]> =
                f.block_params(pb).iter().map(|v| !exact_params.iter().any(|p| p.0 == *v)).collect();
            let inc: SmallVec<[(Inst, u32); 4]> = incoming[pb.index()].iter().copied().collect();
            remove_block_params(f, pb, &keep, &inc);
        }
    }
    for (b, i) in deallocs {
        f.blocks[b.index()].insts.retain(|&x| x != i);
    }
    resolve_aliases(f);
    true
}

/// No allocation of the group runs while a pointer of the group may still
/// be used: one slot can then hold whichever of them was made last.
fn group_is_exclusive(f: &Function, us: &Users, set: &FxHashMap<Value, Origin>, params: &[(Value, Block)], group: &[AllocSite]) -> bool {
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let mut pos: FxHashMap<Inst, (Block, usize)> = Default::default();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            pos.insert(i, (b, k));
        }
    }
    let allocs: SmallVec<[(Block, usize); 4]> = group.iter().map(|g| pos[&g.1]).collect();
    for &v in set.keys() {
        // Definition point: after instruction `dk` of `db` (params: before
        // everything, encoded as position 0 with `param` set).
        let (db, dk, param) = match f.value_inst(v) {
            Some(i) => match pos.get(&i) {
                Some(&(b, k)) => (b, k, false),
                None => return false,
            },
            None => match params.iter().find(|p| p.0 == v) {
                Some(&(_, b)) => (b, 0, true),
                None => return false,
            },
        };
        let after_def = |k: usize| param || k > dk;
        let mut live_in = vec![false; f.blocks.len()];
        let mut live_out_def = false;
        let mut last_use_in_def = None::<usize>;
        let mut work: Vec<Block> = Vec::new();
        for (ub, ui) in us.get(v) {
            let Some(&(_, uk)) = pos.get(&ui) else { return false };
            if ub == db && after_def(uk) {
                last_use_in_def = Some(last_use_in_def.map_or(uk, |x: usize| x.max(uk)));
            } else if !live_in[ub.index()] {
                live_in[ub.index()] = true;
                work.push(ub);
            }
        }
        while let Some(b) = work.pop() {
            for &p in cfg.preds(b) {
                if p == db {
                    live_out_def = true;
                } else if !live_in[p.index()] {
                    live_in[p.index()] = true;
                    work.push(p);
                }
            }
        }
        if live_in[db.index()] {
            // Live around a loop into its own definition: not strict SSA.
            return false;
        }
        for &(xb, xk) in &allocs {
            if xb != db {
                if live_in[xb.index()] {
                    return false;
                }
            } else if after_def(xk) && (live_out_def || last_use_in_def.is_some_and(|u| u > xk)) {
                return false;
            }
        }
    }
    true
}

/// libc `memcmp`/`bcmp`: read their two pointers, keep neither.
fn is_mem_compare(decls: &ModuleDecls, callee: FuncId) -> bool {
    callee_is(decls, callee, "memcmp") || callee_is(decls, callee, "bcmp")
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse, verify};

    fn run_h2s(src: &str, name: &str) -> (Module, bool) {
        let mut m = parse::parse_module(src).expect("parse");
        let id = m.decls.func_by_name(name).unwrap();
        let changed = {
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            run_once(f, &cx)
        };
        verify::verify_module(&m).expect("verify");
        (m, changed)
    }

    fn body_of<'a>(m: &'a Module, name: &str) -> &'a Function {
        let id = m.decls.func_by_name(name).unwrap();
        m.bodies[id.index()].as_ref().unwrap()
    }

    #[test]
    fn wave26_alloc_zeroed_single_promotes_and_zero_fills() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 32
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = iconst.i64 8
  v5 = iadd v3, v4
  store v0, v5
  v6 = load.i64 v3
  v7 = load.i64 v5
  v8 = iadd v6, v7
  call @__rust_dealloc(v3, v1, v2)
  return v8
}
"#;
        let (m, changed) = run_h2s(src, "f");
        let f = body_of(&m, "f");
        assert!(changed, "expected __rust_alloc_zeroed to promote to stack");
        assert_eq!(f.slots.len(), 1);
        assert_eq!(f.slots[0].size, 32);
        let has_memset = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. }));
        assert!(has_memset, "promoted __rust_alloc_zeroed must emit MemOp::Set");
        let has_call = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Call { .. }));
        assert!(!has_call, "heap alloc/dealloc calls should be eliminated");
        // `no_builtins` (`ModuleDecls::no_builtins`): the zeroing would be a
        // `memset` call the crate may not make; the allocation stays.
        let (m, changed) = run_h2s(&format!("no_builtins\n{src}"), "f");
        let f = body_of(&m, "f");
        assert!(!changed && !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { .. })), "{f}");
    }

    #[test]
    fn wave26_alloc_zeroed_in_loop_rezeroes_every_iteration() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @loop_zero(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 0
  jump block1(v1, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = iconst.i64 16
  v7 = iconst.i64 8
  v8 = call @__rust_alloc_zeroed(v6, v7)
  v9 = load.i64 v8
  v10 = iadd v4, v9
  v11 = iconst.i64 42
  store v11, v8
  call @__rust_dealloc(v8, v6, v7)
  v12 = iconst.i64 1
  v13 = iadd v3, v12
  jump block1(v13, v10)
block3:
  return v4
}
"#;
        let (m, changed) = run_h2s(src, "loop_zero");
        let f = body_of(&m, "loop_zero");
        assert!(changed);
        // MemOp::Set must be placed inside the loop body (block2), not hoisted out.
        let bb2 = f.layout[2];
        let set_in_loop = f.block_insts(bb2).iter().any(|&i| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. }));
        assert!(set_in_loop, "reallocated zeroed slot in loop must re-zero inside loop body");
    }

    #[test]
    fn wave26_mixed_plain_and_zeroed_group_zeroes_only_zeroed_site() {
        let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @mixed(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = iconst.i64 0
  v4 = icmp ne v0, v3
  brif v4, block1, block2
block1:
  v5 = call @__rust_alloc(v1, v2)
  v6 = iconst.i64 99
  store v6, v5
  jump block3(v5)
block2:
  v7 = call @__rust_alloc_zeroed(v1, v2)
  jump block3(v7)
block3(v8: i64):
  v9 = load.i64 v8
  call @__rust_dealloc(v8, v1, v2)
  return v9
}
"#;
        let (m, changed) = run_h2s(src, "mixed");
        let f = body_of(&m, "mixed");
        assert!(changed);
        let bb1 = f.layout[1];
        let bb2 = f.layout[2];
        assert!(
            !f.block_insts(bb1).iter().any(|&i| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })),
            "plain __rust_alloc branch must NOT receive spurious memset"
        );
        assert!(
            f.block_insts(bb2).iter().any(|&i| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })),
            "__rust_alloc_zeroed branch must receive MemOp::Set"
        );
    }

    #[test]
    fn wave26_unread_alloc_zeroed_eliminated_without_memset() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @unread(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 64
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  store v0, v3
  call @__rust_dealloc(v3, v1, v2)
  v4 = iconst.i64 7
  return v4
}
"#;
        let (m, changed) = run_h2s(src, "unread");
        let f = body_of(&m, "unread");
        assert!(changed);
        assert!(f.slots.is_empty(), "unread zeroed allocation should need no stack slot");
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { .. })),
            "unread zeroed allocation should emit no memset"
        );
    }

    #[test]
    fn wave26_pipeline_prefilter_runs_heap2stack_for_zeroed_only() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @only_zeroed() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = load.i64 v3
  call @__rust_dealloc(v3, v1, v2)
  return v4
}
"#;
        let mut m = parse::parse_module(src).expect("parse");
        let id = m.decls.func_by_name("only_zeroed").unwrap();
        {
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::optimize_function(f, &m.decls, crate::OptLevel::O3);
        }
        verify::verify_module(&m).expect("verify");
        let f = body_of(&m, "only_zeroed");
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Call { .. })),
            "full O2/O3 pipeline must promote __rust_alloc_zeroed-only functions (prefilter fix)"
        );
    }

    #[test]
    fn wave26_alloc_zeroed_invoke_adjacency_guard() {
        let src = r#"
decl @other() import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @inv_guard() -> i64 export {
block0:
  call @other()
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  invoke block1, unwind block2
block1:
  v4 = load.i64 v3
  call @__rust_dealloc(v3, v1, v2)
  return v4
block2:
  v5 = iconst.i64 0
  return v5
}
"#;
        // Must not violate verifier's invoking-call adjacency when an earlier call precedes the alloc before `invoke`.
        let (_, changed) = run_h2s(src, "inv_guard");
        assert!(!changed, "must reject promoting the invoking call when an earlier call exists in the same block");
    }

    #[test]
    fn wave26_rejects_dealloc_invoke_adjacency_and_derived_offset_null_test() {
        // P0-3: removing `__rust_dealloc` before `invoke` would strand earlier `call @other()`.
        let dealloc_inv = r#"
decl @other() import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @dealloc_inv() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = load.i64 v3
  call @other()
  call @__rust_dealloc(v3, v1, v2)
  invoke block1, unwind block2
block1:
  return v4
block2:
  v5 = iconst.i64 0
  return v5
}
"#;
        assert!(!run_h2s(dealloc_inv, "dealloc_inv").1, "must reject removing invoking dealloc with earlier surviving call");

        // P0-2: unread elimination must reject derived-pointer null comparison `(p - 8) == 0`.
        let derived_null = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @derived_null() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = iconst.i64 -8
  v5 = iadd v3, v4
  v6 = iconst.i64 0
  v7 = icmp eq v5, v6
  v8 = uext.i64 v7
  call @__rust_dealloc(v3, v1, v2)
  return v8
}
"#;
        assert!(!run_h2s(derived_null, "derived_null").1, "must reject derived-offset null comparison");

        // P0 (re-audit): unread elimination must reject derived `nonnull(p - 8)` (would become `nonnull(0)`).
        let derived_nonnull = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @derived_nonnull() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = iconst.i64 -8
  v5 = iadd v3, v4
  v6 = nonnull.i64 v5
  call @__rust_dealloc(v3, v1, v2)
  v7 = iconst.i64 1
  return v7
}
"#;
        assert!(!run_h2s(derived_nonnull, "derived_nonnull").1, "must reject unread elimination with derived-offset NonNull");
    }

    #[test]
    fn wave27_dynamic_offset_index_iv_band_urem_and_ptr_iv_promote_to_stack() {
        // 1. Bounded `band` + `ishl` dynamic indexing into 64B `alloc_zeroed`.
        let band_src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @band_dyn(i64, i64) -> i64 export {
block0(idx: i64, val: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 7
  k = band idx, m
  sh = iconst.i64 3
  off = ishl k, sh
  q = iadd p, off
  store val, q
  r = load.i64 q
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        let (m, ch) = run_h2s(band_src, "band_dyn");
        assert!(ch, "bounded band+ishl dynamic offset should promote to stack");
        let txt = format!("{m}");
        assert!(!txt.contains("call @__rust_alloc_zeroed") && !txt.contains("call @__rust_dealloc"), "{txt}");
        assert!(txt.contains("stack_addr") && txt.contains("memset"), "{txt}");

        // 2. Bounded `urem` dynamic indexing into 16B `alloc`.
        let urem_src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @urem_dyn(i64, i8) -> i8 export {
block0(idx: i64, val: i8):
  sz = iconst.i64 16
  al = iconst.i64 1
  p = call @__rust_alloc(sz, al)
  d = iconst.i64 16
  off = urem idx, d
  q = iadd p, off
  store val, q
  r = load.i8 q
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        let (m, ch) = run_h2s(urem_src, "urem_dyn");
        assert!(ch, "bounded urem dynamic offset should promote to stack");
        assert!(!format!("{m}").contains("call @__rust_alloc"));

        // 3. Bottom-tested rotated index loop `for i in 0..32 { p[i] = i; }` on 256B `alloc_zeroed`.
        let idx_loop = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @idx_loop() -> i64 export {
block0:
  sz = iconst.i64 256
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  sh = iconst.i64 3
  off = ishl i, sh
  q = iadd p, off
  store i, q
  one = iconst.i64 1
  i2 = iadd i, one
  lim = iconst.i64 32
  c = icmp ult i2, lim
  brif c, block1(i2), block2
block2:
  r = load.i64 p
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        let (m, ch) = run_h2s(idx_loop, "idx_loop");
        assert!(ch, "bottom-tested bounded index IV loop should promote to stack");
        let txt = format!("{m}");
        assert!(!txt.contains("call @__rust_alloc_zeroed") && !txt.contains("call @__rust_dealloc"), "{txt}");

        // 4. Top-tested pointer IV loop `p..p+256` stepping `+8` with `ptr != end` + `ptr <u end`:
        //    must promote to stack slot while preserving the loop-carried pointer IV block param!
        let ptr_iv = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @ptr_iv() -> i64 export {
block0:
  sz = iconst.i64 256
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  end = iadd p, sz
  z = iconst.i64 0
  jump block1(p, z)
block1(cur: i64, acc: i64):
  c = icmp ult cur, end
  brif c, block2, block3
block2:
  v = load.i64 cur
  acc2 = iadd acc, v
  st = iconst.i64 8
  nxt = iadd cur, st
  jump block1(nxt, acc2)
block3:
  call @__rust_dealloc(p, sz, al)
  return acc
}
"#;
        let (m, ch) = run_h2s(ptr_iv, "ptr_iv");
        assert!(ch, "guarded pointer IV loop should promote to stack");
        let txt = format!("{m}");
        assert!(!txt.contains("call @__rust_alloc_zeroed") && !txt.contains("call @__rust_dealloc"), "{txt}");
        assert!(txt.contains("stack_addr"), "{txt}");
    }

    #[test]
    fn wave27_dynamic_offset_soundness_rejections() {
        // 1. Astra 6 counterexample: `size = 10, stride = 4, ptr != end` skips endpoint -> REJECT.
        let skip_end = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @skip_end() -> i64 export {
block0:
  sz = iconst.i64 10
  al = iconst.i64 4
  p = call @__rust_alloc(sz, al)
  end = iadd p, sz
  jump block1(p)
block1(cur: i64):
  c = icmp ne cur, end
  brif c, block2, block3
block2:
  v = load.i8 cur
  st = iconst.i64 4
  nxt = iadd cur, st
  jump block1(nxt)
block3:
  call @__rust_dealloc(p, sz, al)
  r = iconst.i64 0
  return r
}
"#;
        assert!(!run_h2s(skip_end, "skip_end").1, "must reject unreachable != endpoint (size=10, stride=4)");

        // 2. Dereferencing pointer IV in header BEFORE guard (may be one-past-end `size`) -> REJECT.
        let hdr_deref = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @hdr_deref() -> i64 export {
block0:
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  end = iadd p, sz
  jump block1(p)
block1(cur: i64):
  v = load.i64 cur
  c = icmp ult cur, end
  brif c, block2, block3
block2:
  st = iconst.i64 8
  nxt = iadd cur, st
  jump block1(nxt)
block3:
  call @__rust_dealloc(p, sz, al)
  return v
}
"#;
        assert!(!run_h2s(hdr_deref, "hdr_deref").1, "must reject header load before loop guard");

        // 3. Signed pointer comparison (`slt`) -> REJECT.
        let signed_cmp = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @signed_cmp() -> i64 export {
block0:
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  end = iadd p, sz
  c = icmp slt p, end
  r = uext.i64 c
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(signed_cmp, "signed_cmp").1, "must reject signed pointer comparison");

        // 4. Dynamic `MemOp` with unknown runtime length -> REJECT (must NOT use unwrap_or(0)).
        let dyn_memop_unk = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @dyn_memop_unk(i64, i64) -> i8 export {
block0(idx: i64, n: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 7
  off = band idx, m
  q = iadd p, off
  z = iconst.i8 1
  memset q, z, n
  r = load.i8 p
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(dyn_memop_unk, "dyn_memop_unk").1, "must reject dynamic MemOp with unknown length");

        // 5. Dynamic pointer passed to general `nocapture` call -> REJECT.
        let dyn_nocap = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @inspect(i64) -> i64 import

func @dyn_nocap(i64) -> i64 export {
block0(idx: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 7
  off = band idx, m
  q = iadd p, off
  r = call @inspect(q)
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(dyn_nocap, "dyn_nocap").1, "must reject dynamic pointer passed to nocapture call");

        // 6. Dynamic offset out of bounds (`idx & 63` + 8-byte load in 64B buffer -> max byte 71 > 64) -> REJECT.
        let dyn_oob = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @dyn_oob(i64) -> i64 export {
block0(idx: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 63
  off = band idx, m
  q = iadd p, off
  r = load.i64 q
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(dyn_oob, "dyn_oob").1, "must reject dynamic load whose max end byte exceeds size");

        // 7. Overlapping live allocation epochs on unread allocation with pointer equality -> REJECT.
        //    Carrying `prev` across the next iteration's `alloc` and comparing `cur == prev`
        //    must NOT collapse both epochs onto the same alignment constant!
        let overlap_eq = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @overlap_eq() -> i64 export {
block0:
  sz = iconst.i64 16
  al = iconst.i64 8
  p0 = call @__rust_alloc(sz, al)
  z = iconst.i64 0
  jump block1(p0, z)
block1(prev: i64, i: i64):
  p = call @__rust_alloc(sz, al)
  eq = icmp eq p, prev
  call @__rust_dealloc(prev, sz, al)
  one = iconst.i64 1
  i2 = iadd i, one
  lim = iconst.i64 2
  c = icmp ult i2, lim
  brif c, block1(p, i2), block2(p, eq)
block2(last: i64, res: i8):
  call @__rust_dealloc(last, sz, al)
  r = uext.i64 res
  return r
}
"#;
        assert!(!run_h2s(overlap_eq, "overlap_eq").1, "must reject unread pointer equality across overlapping epochs");

        // 8. Astra 6 P0-1a: top-tested index IV where bound-failure branch still advances the latch -> REJECT.
        let bad_idx_closure = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @bad_idx_closure() -> i8 export {
block0:
  sz = iconst.i64 8
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  one = iconst.i64 1
  c = icmp ne i, one
  brif c, block2, block3
block2:
  q = iadd p, i
  v = load.i8 q
  jump block3
block3:
  i2 = iadd i, one
  lim = iconst.i64 100
  done = icmp ult i2, lim
  brif done, block1(i2), block4
block4:
  call @__rust_dealloc(p, sz, al)
  r = iconst.i8 0
  return r
}
"#;
        assert!(!run_h2s(bad_idx_closure, "bad_idx_closure").1, "must reject top-tested index IV without latch dominance");

        // 9. Astra 6 P0-1b: top-tested pointer IV where bound-failure branch still advances the latch
        //    (using an independent iteration counter at the latch so bottom-tested matching cannot fire) -> REJECT.
        let bad_ptr_closure = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @bad_ptr_closure() -> i8 export {
block0:
  sz = iconst.i64 8
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  one = iconst.i64 1
  z = iconst.i64 0
  end1 = iadd p, one
  jump block1(p, z)
block1(cur: i64, cnt: i64):
  c = icmp ne cur, end1
  brif c, block2, block3
block2:
  v = load.i8 cur
  jump block3
block3:
  nxt = iadd cur, one
  cnt2 = iadd cnt, one
  lim = iconst.i64 100
  more = icmp ult cnt2, lim
  brif more, block1(nxt, cnt2), block4
block4:
  call @__rust_dealloc(p, sz, al)
  r = iconst.i8 0
  return r
}
"#;
        assert!(!run_h2s(bad_ptr_closure, "bad_ptr_closure").1, "must reject top-tested pointer IV without latch dominance");

        // 10. Astra 6 P0-2: intermediate `i8` width wrapping (`imul.i8` 129*2 wraps to 2, not 258!) -> REJECT.
        let i8_wrap = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @i8_wrap(i8) -> i64 export {
block0(cond: i8):
  sz = iconst.i64 512
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  a = iconst.i8 128
  b = iconst.i8 129
  x = select cond, a, b
  two = iconst.i8 2
  y = imul x, two
  z = uext.i64 y
  neg = iconst.i64 -256
  d = iadd z, neg
  c64 = iconst.i64 64
  off = imul d, c64
  q = iadd p, off
  lt = icmp ult q, p
  r = uext.i64 lt
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(i8_wrap, "i8_wrap").1, "must reject intermediate i8 overflow in dynamic range analysis");

        // 11. Astra 6 P1-2: real-slot promotion must reject out-of-bounds negative-offset `nonnull(p - 8)`.
        let oob_nonnull_read = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @oob_nonnull_read() -> i64 export {
block0:
  sz = iconst.i64 16
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  v = load.i64 p
  m8 = iconst.i64 -8
  q = iadd p, m8
  nn = nonnull.i64 q
  eq = icmp eq nn, p
  call @__rust_dealloc(p, sz, al)
  return v
}
"#;
        assert!(!run_h2s(oob_nonnull_read, "oob_nonnull_read").1, "must reject negative-offset NonNull on real-slot promotion");
    }
}
