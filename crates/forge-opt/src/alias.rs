//! Simple, fast alias analysis.
//!
//! An address is decomposed into `base + constant offset` by following
//! `iadd`/`isub` with constants and the offsets of `stack_addr` /
//! `symbol_addr`. Rules:
//! * distinct stack slots never alias; distinct data/function symbols never
//!   alias; a stack slot never aliases a symbol or TLS object;
//! * a stack slot whose address never escapes (only used as a load/store/
//!   memop address, possibly through constant offsets) aliases nothing but
//!   accesses to the same slot, and is not touched by calls;
//!   A slot whose address is only computed on (indexed, selected, carried
//!   in block params) and used as an address or handed to `nocapture`
//!   parameters is not captured either: see `slot_objects`;
//! * the same base with non-overlapping constant ranges does not alias, nor
//!   with bounded dynamic offsets (`spans`) whose ranges do not overlap;
//! * everything else may alias.

use forge_ir::*;
use smallvec::SmallVec;

/// [`crate::util::iconst_of`], inlined: the walks below ask it of most
/// additions.
#[inline(always)]
fn iconst_of(f: &Function, v: Value) -> Option<(Type, u128)> {
    match f.value_inst_data(v)? {
        &InstData::Iconst { ty, imm } => Some((ty, crate::util::mask(ty, imm as i128 as u128))),
        _ => None,
    }
}

/// Whether `v` is an `iconst` (`iconst_of(f, v).is_some()`).
#[inline(always)]
fn is_iconst(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Iconst { .. }))
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Base {
    Slot(StackSlot),
    Sym(Symbol),
    Tls(DataId),
    Val(Value),
    /// Address chain too long to analyze: may alias anything.
    Unknown,
}

/// A memory range: `base + off .. base + off + size` (`size == u64::MAX`
/// means unknown).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Loc {
    pub base: Base,
    pub off: i64,
    pub size: u64,
}

impl Loc {
    pub fn overlaps(&self, o: &Loc, ptr_32: bool) -> bool {
        if self.size == u64::MAX || o.size == u64::MAX {
            return true;
        }
        // Compare both distances modulo the pointer width, including ranges
        // that straddle the boundary between the largest and smallest offsets.
        let distance = |from: i64, to: i64| {
            let d = to.wrapping_sub(from);
            if ptr_32 { u64::from(d as u32) } else { d as u64 }
        };
        self.size != 0 && o.size != 0
            && (distance(self.off, o.off) < self.size || distance(o.off, self.off) < o.size)
    }
    /// True if `self` fully contains `o`.
    pub fn covers(&self, o: &Loc) -> bool {
        self.base == o.base
            && self.size != u64::MAX
            && o.size != u64::MAX
            && self.off <= o.off
            && o.off as i128 + o.size as i128 <= self.off as i128 + self.size as i128
    }
}

/// Decomposes `addr + off` into a base and a constant offset.
pub fn decompose(f: &Function, addr: Value, off: i64) -> (Base, i64) {
    let normalize = |off: i64| if f.ptr_32 { i64::from(off as i32) } else { off };
    let mut v = addr;
    let mut off = off;
    let values = &f.values;
    let insts = &f.insts;
    let mut steps = 0u32;
    loop {
        if steps == 64 {
            return (Base::Unknown, 0);
        }
        match values[v.index()].def {
            ValueDef::Alias(t) => {
                v = t;
                continue;
            }
            ValueDef::Param(..) => break,
            ValueDef::Result(i, _) => {
                steps += 1;
                match insts[i.index()] {
                    InstData::StackAddr { slot, offset } => return (Base::Slot(slot), normalize(off.wrapping_add(i64::from(offset)))),
                    InstData::SymbolAddr { sym, offset } => return (Base::Sym(sym), normalize(off.wrapping_add(i64::from(offset)))),
                    InstData::TlsAddr { data } => return (Base::Tls(data), normalize(off)),
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        if let Some((_, k)) = iconst_of(f, y) {
                            off = off.wrapping_add(k as u64 as i64);
                            v = x;
                        } else if let Some((_, k)) = iconst_of(f, x) {
                            off = off.wrapping_add(k as u64 as i64);
                            v = y;
                        } else {
                            break;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                        if let Some((_, k)) = iconst_of(f, y) {
                            off = off.wrapping_sub(k as u64 as i64);
                            v = x;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }
    }
    (Base::Val(v), normalize(off))
}

pub fn loc(f: &Function, addr: Value, off: i64, size: u64) -> Loc {
    let (base, off) = decompose(f, addr, off);
    Loc { base, off, size }
}

/// Lower-bound address facts: per value, a root it is computed from by
/// `nonnull`, constant offsets and non-negative offsets (`exact` when only
/// constants), so that the value is at least `root + off`; and per loop
/// param, a root it never goes below (an induction pointer that starts at
/// `root + lo` and only moves up).
#[derive(Default, PartialEq)]
struct LowerBounds {
    walk: Vec<(Value, i64, bool)>,
    iv: rustc_hash::FxHashMap<Value, (Value, i64)>,
    /// The `stack_addr`s, as roots: their slot and offset.
    slots: rustc_hash::FxHashMap<Value, (StackSlot, i64)>,
}

/// Whether `f` has a loop pointer, the param of a block other than the
/// entry that its edges feed both from elsewhere and back from itself by
/// pointer arithmetic (`nonnull`, `iadd`, `isub`): the shape
/// [`lower_bounds`] gives its facts for (std's sort partition stores
/// through one that starts past `v[0]` and reads `v[0]` in the loop).
/// Without one, the walk is not made. One look at the edges.
fn has_loop_pointer(f: &Function, rpo: &[Block]) -> bool {
    let Some(&entry) = rpo.first() else { return false };
    // Whether `a` is `p` plus or minus some amounts.
    let fed_back = |p: Value, a: Value| -> bool {
        let mut stack: SmallVec<[Value; 8]> = SmallVec::new();
        stack.push(f.resolve(a));
        let mut budget = 16;
        while let Some(v) = stack.pop() {
            if v == p {
                return true;
            }
            budget -= 1;
            if budget == 0 {
                // Conservatively treat a deep chain as a possible induction pointer.
                return true;
            }
            match f.value_inst_data(v) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => stack.push(f.resolve(arg)),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    stack.push(f.resolve(x));
                    stack.push(f.resolve(y));
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, _] }) => stack.push(f.resolve(x)),
                _ => {}
            }
        }
        false
    };
    // Per loop param: fed back from itself (1), from elsewhere (2).
    let mut fed: rustc_hash::FxHashMap<Value, u8> = rustc_hash::FxHashMap::default();
    for &b in rpo {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..crate::util::num_edges(f, t) {
            let bc = crate::util::edge(f, t, e);
            if bc.block == entry {
                continue;
            }
            for (&p, &a) in f.block_params(bc.block).iter().zip(f.list(bc.args)) {
                if f.value_type(p) == f.ptr_ty() {
                    let bits = fed.entry(p).or_default();
                    *bits |= if fed_back(p, a) { 1 } else { 2 };
                    if *bits == 3 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Lower bounds of addresses (see [`LowerBounds`]). A non-negative offset
/// is a "small" integer (a constant below 2^32, a zero-extended 32-bit
/// value, or a counter that only grows by constants up to 2^16 or by
/// zero-extended 16-bit values), possibly scaled by a constant up to 128:
/// such a counter cannot reach 2^56 in any real run, so the scaled offset
/// never wraps (and a valid address does not wrap around the address
/// space).
///
/// With 32-bit addresses no count of turns is out of reach, so nothing
/// rests on one: a small integer is a constant below 2^16 or a zero-extended
/// 16-bit value (no counters, no sums), scaled by up to 128; every offset
/// from a root is at most [`MAX_SPAN_32`] in magnitude, its largest value
/// included; and there are no induction pointers. Whatever is compared then
/// lies within 2^27 bytes, where integer order is address order modulo 2^32.
fn lower_bounds(f: &Function, rpo: &[Block]) -> LowerBounds {
    let p32 = f.ptr_32;
    // A constant from 0 to `max` (a signed `i32` with 32-bit addresses).
    let const_upto = |v: Value, max: u64| -> bool {
        if p32 {
            crate::util::iconst_sext(f, v).is_some_and(|k| (0..=max as i64).contains(&k))
        } else {
            iconst_of(f, v).is_some_and(|(_, k)| k <= u128::from(max))
        }
    };
    let Some(entry) = f.entry_block() else { return LowerBounds::default() };
    if !rpo.iter().any(|&b| b != entry && !f.block_params(b).is_empty()) {
        return LowerBounds::default();
    }
    let n = f.values.len();
    // Incoming edge arguments per block param; params of blocks whose
    // edges do not map one argument per param are left out.
    let mut incoming: rustc_hash::FxHashMap<Value, SmallVec<[Value; 2]>> = rustc_hash::FxHashMap::default();
    let mut bad: rustc_hash::FxHashSet<Block> = rustc_hash::FxHashSet::default();
    for &b in rpo {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..crate::util::num_edges(f, t) {
            let bc = crate::util::edge(f, t, e);
            let ps = f.block_params(bc.block);
            let args = f.list(bc.args);
            if args.len() != ps.len() || matches!(f.inst(t), InstData::Invoke { .. }) {
                bad.insert(bc.block);
                continue;
            }
            for (&p, &a) in ps.iter().zip(args) {
                incoming.entry(p).or_default().push(f.resolve(a));
            }
        }
    }
    incoming.retain(|p, _| matches!(f.value_def(*p), ValueDef::Param(b, _) if b != entry && !bad.contains(&b)));
    if incoming.is_empty() {
        return LowerBounds::default();
    }
    let tiny = |v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => f.value_type(arg).bits() <= 16,
        _ => const_upto(v, 1 << 16),
    };
    // Which values are small: only a sum of two non-constants asks, and
    // most functions have none, so the fixpoint runs when the first one
    // does.
    let compute_small = || -> Vec<bool> {
        let mut small = vec![false; n];
        let inst_small = |small: &[bool], i: Inst| -> bool {
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::Uext, arg, .. } => f.value_type(arg).bits() <= if p32 { 16 } else { 32 },
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } if !p32 => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    (small[x.index()] && tiny(y)) || (tiny(x) && small[y.index()])
                }
                InstData::Binary { .. } => false,
                _ => const_upto(f.first_result(i), if p32 { (1 << 16) - 1 } else { (1 << 32) - 1 }),
            }
        };
        // Only an addition depends on other values (hence on the params): the
        // first walk computes every instruction and lists the additions, in
        // order, for the walks after it.
        let mut adds: Vec<Inst> = Vec::new();
        let mut first = true;
        let mut recompute = |small: &mut Vec<bool>| {
            if !first {
                for &i in &adds {
                    let r = f.first_result(i);
                    small[r.index()] = inst_small(small, i);
                }
                return;
            }
            first = false;
            for &b in rpo {
                for &i in f.block_insts(b) {
                    if f.num_results(i) == 1 {
                        let r = f.first_result(i);
                        small[r.index()] = inst_small(small, i);
                        if matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. }) {
                            adds.push(i);
                        }
                    }
                }
            }
        };
        // Optimistic fixpoint: params start small and only lose it (with
        // 32-bit addresses, a param is never small).
        for p in incoming.keys() {
            small[p.index()] = !p32 && f.value_type(*p).is_int();
        }
        let mut converged = false;
        for _ in 0..16 {
            recompute(&mut small);
            let mut changed = false;
            for (p, args) in &incoming {
                if small[p.index()] && !args.iter().all(|a| small[a.index()]) {
                    small[p.index()] = false;
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            for p in incoming.keys() {
                small[p.index()] = false;
            }
            recompute(&mut small);
        }
        small
    };
    let mut small: Option<Vec<bool>> = None;
    let nonneg = |small: &[bool], v: Value| -> bool {
        if small[v.index()] {
            return true;
        }
        match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, c] }) => small[f.resolve(x).index()] && iconst_of(f, c).is_some_and(|(_, k)| k <= 7),
            Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                let (x, y) = (f.resolve(x), f.resolve(y));
                (small[x.index()] && iconst_of(f, y).is_some_and(|(_, k)| k <= 128)) || (small[y.index()] && iconst_of(f, x).is_some_and(|(_, k)| k <= 128))
            }
            _ => false,
        }
    };
    let mut slots: rustc_hash::FxHashMap<Value, (StackSlot, i64)> = rustc_hash::FxHashMap::default();
    let mut walk = vec![(Value::INVALID, 0i64, true); n];
    // The largest offset from the root (the smallest is in `walk`), which
    // bounds what the walk follows so no sum can wrap around the address space.
    let mut top = vec![0i64; n];
    // Upper-bound budget charged for each dynamic non-negative offset: on
    // 32-bit, a small integer (below 2^16 + 1) times 128 is proven <= NONNEG_32;
    // on 64-bit, loop counters are only assumed not to reach 2^48 in practice,
    // so charging NONNEG_64 caps chained dynamic additions well below 2^64.
    const NONNEG_32: i64 = ((1 << 16) + 1) * 128;
    const NONNEG_64: i64 = 1 << 48;
    // Maximum constant per-iteration step allowed for a 64-bit induction
    // pointer (one 4 KiB page): stepping from within +-MAX_SPAN would need >2^51
    // iterations to wrap around 2^64.
    const MAX_IV_STEP: i64 = 1 << 12;
    let max_off = max_span(p32);
    let max_hi = if p32 { MAX_SPAN_32 } else { 1 << 56 };
    let nonneg_hi = if p32 { NONNEG_32 } else { NONNEG_64 };
    let mut defb = vec![Block::INVALID; n];
    let get = |walk: &[(Value, i64, bool)], v: Value| -> (Value, i64, bool) {
        let w = walk[v.index()];
        if w.0.is_valid() { w } else { (v, 0, true) }
    };
    for &b in rpo {
        for &p in f.block_params(b) {
            defb[p.index()] = b;
        }
        for &i in f.block_insts(b) {
            if f.num_results(i) != 1 {
                continue;
            }
            let r = f.first_result(i);
            defb[r.index()] = b;
            if f.value_type(r) != f.ptr_ty() {
                continue;
            }
            let off = |w: (Value, i64, bool), k: Option<i64>| match k {
                Some(o) => (w.0, o, w.2),
                None => (r, 0, true),
            };
            // An added constant (a signed `i32` with 32-bit addresses).
            let k_of = |k: u128| if p32 { i64::from(k as u32 as i32) } else { k as u64 as i64 };
            let top_of = |top: &[i64], v: Value| if walk[v.index()].0.is_valid() { top[v.index()] } else { 0 };
            let mut hi = 0i64;
            let w = match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    let arg = f.resolve(arg);
                    hi = top_of(&top, arg);
                    get(&walk, arg)
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some((_, k)) = iconst_of(f, y) {
                        let w = get(&walk, x);
                        hi = top_of(&top, x).saturating_add(k_of(k));
                        off(w, w.1.checked_add(k_of(k)))
                    } else if let Some((_, k)) = iconst_of(f, x) {
                        let w = get(&walk, y);
                        hi = top_of(&top, y).saturating_add(k_of(k));
                        off(w, w.1.checked_add(k_of(k)))
                    } else {
                        let small = small.get_or_insert_with(&compute_small);
                        let base = if nonneg(small, y) {
                            Some(x)
                        } else if nonneg(small, x) {
                            Some(y)
                        } else {
                            None
                        };
                        match base {
                            Some(base) => {
                                let w = get(&walk, base);
                                hi = top_of(&top, base).saturating_add(nonneg_hi);
                                (w.0, w.1, false)
                            }
                            None => (r, 0, true),
                        }
                    }
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match iconst_of(f, y) {
                    Some((_, k)) => {
                        let x = f.resolve(x);
                        let w = get(&walk, x);
                        hi = top_of(&top, x).saturating_sub(k_of(k));
                        off(w, w.1.checked_sub(k_of(k)))
                    }
                    None => (r, 0, true),
                },
                InstData::StackAddr { slot, offset } => {
                    slots.insert(r, (slot, i64::from(offset)));
                    (r, 0, true)
                }
                _ => (r, 0, true),
            };
            // Every offset from the root stays within the non-wrapping window.
            if w.0 == r || w.1 < -max_off || w.1 > max_off || hi > max_hi || hi < w.1 {
                walk[r.index()] = (r, 0, true);
                top[r.index()] = 0;
            } else {
                walk[r.index()] = w;
                top[r.index()] = hi;
            }
        }
    }
    // A pointer that only moves up in a loop can wrap around 32 bits.
    if p32 {
        return LowerBounds { walk, iv: rustc_hash::FxHashMap::default(), slots };
    }
    // Induction pointers: every incoming value is either the param itself plus
    // a small exact constant step (0..=MAX_IV_STEP, so it cannot wrap around
    // 2^64 back below its start), or at least one common root (defined in a
    // block that strictly dominates the param's) plus an offset within
    // [-MAX_SPAN, MAX_SPAN], possibly through a sibling param already known to
    // be such a pointer (rounds, so that only established facts are used).
    let mut iv: rustc_hash::FxHashMap<Value, (Value, i64)> = rustc_hash::FxHashMap::default();
    let mut ana = None;
    for _ in 0..3 {
        let mut added = false;
        for (&p, args) in &incoming {
            if iv.contains_key(&p) {
                continue;
            }
            let mut root = None;
            let mut lo = i64::MAX;
            let mut ok = true;
            for &a in args {
                let (mut r, mut o, exact) = get(&walk, a);
                if r == p {
                    ok &= exact && (0..=MAX_IV_STEP).contains(&o);
                    continue;
                }
                // Through a sibling (a param of the same block): a root
                // defined outside stays, so that accesses based on it
                // directly compare exactly.
                if let Some(&(r2, lo2)) = iv.get(&r).filter(|_| defb[r.index()] == defb[p.index()]) {
                    match lo2.checked_add(o).filter(|x| (-MAX_SPAN..=MAX_SPAN).contains(x)) {
                        Some(x) => (r, o) = (r2, x),
                        None => ok = false,
                    }
                }
                if root.is_some_and(|x| x != r) {
                    ok = false;
                }
                if !ok {
                    break;
                }
                root = Some(r);
                lo = lo.min(o);
            }
            let Some(root) = root else { continue };
            if !ok || !(-MAX_SPAN..=MAX_SPAN).contains(&lo) {
                continue;
            }
            let (pb, rb) = (defb[p.index()], defb[root.index()]);
            if !pb.is_valid() || !rb.is_valid() || rb == pb {
                continue;
            }
            let a = ana.get_or_insert_with(|| crate::util::analyses_dom(f));
            if a.dt().dominates(rb, pb) {
                iv.insert(p, (root, lo));
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    LowerBounds { walk, iv, slots }
}

/// A dynamic address: it is `base + o` for some `lo <= o <= hi`.
type Span = (Base, i64, i64);
type Spans = rustc_hash::FxHashMap<Value, Span>;

/// Offsets past this are not followed: sums of two of them and an access
/// size stay far from the width of an address.
const MAX_SPAN: i64 = 1 << 48;

/// [`MAX_SPAN`] for 32-bit addresses. Every span, offset and size compared
/// is at most 2^24 in magnitude, so two ranges that are apart as integers
/// lie within 2^27 bytes of each other and stay apart modulo 2^32: a
/// wrapping address is never taken for a distant one.
const MAX_SPAN_32: i64 = 1 << 24;

/// The largest span, offset or size followed for `f`'s address width.
#[inline]
fn max_span(ptr_32: bool) -> i64 {
    if ptr_32 { MAX_SPAN_32 } else { MAX_SPAN }
}

fn span_of(f: &Function, spans: &Spans, v: Value) -> Option<Span> {
    let max = max_span(f.ptr_32);
    let (base, off) = decompose(f, v, 0);
    let (base, lo, hi) = match base {
        Base::Unknown => return None,
        Base::Val(r) => spans.get(&r).copied().unwrap_or((base, 0, 0)),
        _ => (base, 0, 0),
    };
    let (lo, hi) = (lo.checked_add(off)?, hi.checked_add(off)?);
    (lo >= -max && hi <= max).then_some((base, lo, hi))
}

/// The bounded dynamic addresses of `f`: a base plus or minus an integer
/// that its own definition bounds (`(x & 7) << 3`, a zero-extended narrow
/// integer times a constant), and selects and block params (but not loop
/// headers) of addresses over one base. Only arithmetic is used: nothing is
/// assumed of the object the base points to.
///
/// The walk goes one block and instruction at a time, along with the other
/// walks of [`AliasInfo::compute_with_order_cx`].
struct SpanWalk {
    spans: Spans,
    /// Per block: the edges into it seen so far and their number (empty
    /// when no block but the entry has an `i64` param).
    edges: Vec<(u32, u32)>,
    /// Per param (indexed by `Value::index()`): 0 = unseen, 1 = Some(span), 2 = None.
    joined_state: Vec<u8>,
    joined_val: Vec<Span>,
    joined_dirty: Vec<u32>,
    /// Single-predecessor dominating unsigned upper bound `(v, max)` per block
    /// (from `brif (icmp ult/ule/ugt/uge v, K)`).
    guard_ub: Vec<Option<(Value, u128)>>,
    guard_preds: Vec<u8>,
    cur_ub: Option<(Value, u128)>,
    entry: Option<Block>,
}

#[derive(Default)]
struct AliasScratch {
    taint_seen: Vec<bool>,
    taint_entry_cap: Vec<u32>,
    slot_taint: Vec<u32>,
    slot_entry_cap: Vec<u32>,
    span_edges: Vec<(u32, u32)>,
    joined_state: Vec<u8>,
    joined_val: Vec<Span>,
    joined_dirty: Vec<u32>,
    guard_ub: Vec<Option<(Value, u128)>>,
    guard_preds: Vec<u8>,
    slot_of: Vec<StackSlot>,
    root: Vec<u32>,
    taint: Vec<u32>,
    spans: Spans,
    /// The `iadd`/`isub` instructions in `rpo` order (see [`sanitize_roots_with_taint`]).
    addsub: Vec<Inst>,
}

thread_local! {
    static ALIAS_SCRATCH: std::cell::RefCell<AliasScratch> = std::cell::RefCell::new(AliasScratch::default());
}

impl SpanWalk {
    #[allow(clippy::too_many_arguments)]
    fn new(
        f: &Function,
        rpo: &[Block],
        mut spans: Spans,
        mut edges: Vec<(u32, u32)>,
        mut joined_state: Vec<u8>,
        mut joined_val: Vec<Span>,
        mut joined_dirty: Vec<u32>,
        mut guard_ub: Vec<Option<(Value, u128)>>,
        mut guard_preds: Vec<u8>,
    ) -> SpanWalk {
        let entry = rpo.first().copied();
        spans.clear();
        edges.clear();
        guard_ub.clear();
        guard_preds.clear();
        for &idx in &joined_dirty {
            if let Some(s) = joined_state.get_mut(idx as usize) {
                *s = 0;
            }
        }
        joined_dirty.clear();
        if rpo.len() > 1 {
            guard_preds.resize(f.blocks.len(), 0);
            guard_ub.resize(f.blocks.len(), None);
            let mut any_guard = false;
            let branch_ub = |cc: IntCC, x: Value, y: Value, taken: bool| -> Option<(Value, u128)> {
                if let Some((_, k)) = iconst_of(f, y) {
                    let max = match (cc, taken) {
                        (IntCC::Ult, true) | (IntCC::Uge, false) if k > 0 => k - 1,
                        (IntCC::Ule, true) | (IntCC::Ugt, false) => k,
                        _ => return None,
                    };
                    Some((f.resolve(x), max))
                } else if let Some((_, k)) = iconst_of(f, x) {
                    let max = match (cc, taken) {
                        (IntCC::Ugt, true) | (IntCC::Ule, false) if k > 0 => k - 1,
                        (IntCC::Uge, true) | (IntCC::Ult, false) => k,
                        _ => return None,
                    };
                    Some((f.resolve(y), max))
                } else {
                    None
                }
            };
            for &b in rpo {
                let Some(t) = f.terminator(b) else { continue };
                let mut inc = |dest: Block| {
                    let p = &mut guard_preds[dest.index()];
                    *p = p.saturating_add(1);
                };
                match *f.inst(t) {
                    InstData::Jump { dest } => inc(dest.block),
                    InstData::Brif { cond, then_dest, else_dest } => {
                        inc(then_dest.block);
                        inc(else_dest.block);
                        if then_dest.block != else_dest.block
                            && let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond))
                        {
                            if Some(then_dest.block) != entry
                                && let Some(ub) = branch_ub(cc, x, y, true)
                            {
                                guard_ub[then_dest.block.index()] = Some(ub);
                                any_guard = true;
                            }
                            if Some(else_dest.block) != entry
                                && let Some(ub) = branch_ub(cc, x, y, false)
                            {
                                guard_ub[else_dest.block.index()] = Some(ub);
                                any_guard = true;
                            }
                        }
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        inc(normal.block);
                        inc(unwind.block);
                    }
                    InstData::Switch { table, .. } => {
                        let sw = &f.switches[table.index()];
                        for &(_, bc) in &sw.cases {
                            inc(bc.block);
                        }
                        inc(sw.default.block);
                    }
                    _ => {}
                }
            }
            if any_guard {
                for &b in rpo {
                    if guard_preds[b.index()] != 1 || Some(b) == entry {
                        guard_ub[b.index()] = None;
                    }
                }
                for &b in rpo {
                    if let Some(ub) = guard_ub[b.index()]
                        && let Some(t) = f.terminator(b)
                        && let InstData::Jump { dest } = *f.inst(t)
                        && Some(dest.block) != entry
                        && guard_preds[dest.block.index()] == 1
                        && guard_ub[dest.block.index()].is_none()
                    {
                        guard_ub[dest.block.index()] = Some(ub);
                    }
                }
            } else {
                guard_ub.clear();
            }
        }
        if rpo.iter().any(|&b| Self::carries(f, entry, b)) {
            edges.resize(f.blocks.len(), (0, 0));
            for &b in rpo {
                if let Some(t) = f.terminator(b) {
                    match *f.inst(t) {
                        InstData::Jump { dest } => edges[dest.block.index()].1 += 1,
                        InstData::Brif { then_dest, else_dest, .. } => {
                            edges[then_dest.block.index()].1 += 1;
                            edges[else_dest.block.index()].1 += 1;
                        }
                        InstData::Invoke { normal, unwind, .. } => {
                            edges[normal.block.index()].1 += 1;
                            edges[unwind.block.index()].1 += 1;
                        }
                        InstData::Switch { table, .. } => {
                            let sw = &f.switches[table.index()];
                            for &(_, bc) in &sw.cases {
                                edges[bc.block.index()].1 += 1;
                            }
                            edges[sw.default.block.index()].1 += 1;
                        }
                        _ => {}
                    }
                }
            }
            if joined_state.len() < f.values.len() {
                joined_state.resize(f.values.len(), 0);
                joined_val.resize(f.values.len(), (Base::Unknown, 0, 0));
            }
        }
        SpanWalk { spans, edges, joined_state, joined_val, joined_dirty, guard_ub, guard_preds, cur_ub: None, entry }
    }

    #[inline]
    fn carries(f: &Function, entry: Option<Block>, b: Block) -> bool {
        Some(b) != entry && f.block_params(b).iter().any(|&p| f.value_type(p) == f.ptr_ty())
    }

    #[inline]
    fn umax_with_guard(f: &Function, v: Value, ub: Option<(Value, u128)>, depth: u32) -> u128 {
        let v = f.resolve(v);
        let mut m = crate::instcombine::umax_upto(f, v, depth, 3);
        if let Some((gv, gmax)) = ub {
            if v == gv {
                m = m.min(gmax);
            } else if let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v)
                && f.resolve(arg) == gv
            {
                m = m.min(gmax);
            }
        }
        m
    }

    fn bound(f: &Function, v: Value, ub: Option<(Value, u128)>) -> Option<i64> {
        let v = f.resolve(v);
        if let Some((gv, gmax)) = ub
            && v == gv
        {
            return (gmax <= max_span(f.ptr_32) as u128).then_some(gmax as i64);
        }
        let m = match f.value_inst_data(v) {
            None
            | Some(
                InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Overflow { .. },
            ) => return None,
            Some(&InstData::Load { flags, .. }) if !flags.contains(MemFlags::BOOL) => return None,
            Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                let (x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                    (_, Some((_, k))) => (x, k),
                    (Some((_, k)), _) => (y, k),
                    _ => return None,
                };
                Self::umax_with_guard(f, x, ub, 0).checked_mul(k)?
            }
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, y] }) if ub.is_some() => {
                let (_, sh) = iconst_of(f, y)?;
                if sh >= u128::from(f.value_type(v).bits()) {
                    return None;
                }
                Self::umax_with_guard(f, x, ub, 1).checked_shl(sh as u32)?
            }
            _ => Self::umax_with_guard(f, v, ub, 0),
        };
        (m <= max_span(f.ptr_32) as u128).then_some(m as i64)
    }

    #[inline]
    fn hull(a: Span, b: Span) -> Option<Span> {
        (a.0 == b.0).then(|| (a.0, a.1.min(b.1), a.2.max(b.2)))
    }

    #[inline(always)]
    fn block_start(&mut self, f: &Function, b: Block) {
        self.cur_ub = self.guard_ub.get(b.index()).copied().flatten();
        if !self.edges.is_empty() && self.edges[b.index()].0 == self.edges[b.index()].1 && Self::carries(f, self.entry, b) {
            for &p in f.block_params(b) {
                if self.joined_state[p.index()] == 1 {
                    self.spans.insert(p, self.joined_val[p.index()]);
                }
            }
        }
    }

    #[inline(always)]
    fn inst(&mut self, f: &Function, i: Inst, d: &InstData) {
        let s = match *d {
            InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                let r = f.first_result(i);
                if f.value_type(r) != f.ptr_ty() || is_iconst(f, y) || is_iconst(f, x) {
                    return;
                }
                let (root, m) = match (Self::bound(f, y, self.cur_ub), op) {
                    (Some(m), _) => (x, m),
                    (None, BinaryOp::Iadd) => match Self::bound(f, x, self.cur_ub) {
                        Some(m) => (y, m),
                        None => return,
                    },
                    _ => return,
                };
                let (down, up) = if op == BinaryOp::Iadd { (0, m) } else { (m, 0) };
                // (Both bounds are at most twice the largest span in
                // magnitude here.)
                span_of(f, &self.spans, root).map(|(base, lo, hi)| (base, lo - down, hi + up))
            }
            InstData::Select { args: [x, y], .. } if f.value_type(f.first_result(i)) == f.ptr_ty() => {
                match (span_of(f, &self.spans, x), span_of(f, &self.spans, y)) {
                    (Some(x), Some(y)) => Self::hull(x, y),
                    _ => None,
                }
            }
            _ => return,
        };
        let max = max_span(f.ptr_32);
        if let Some(s) = s.filter(|s| s.1 >= -max && s.2 <= max) {
            self.spans.insert(f.first_result(i), s);
        }
    }

    #[inline(always)]
    fn edge_dest(&mut self, f: &Function, bc: BlockCall) {
        if self.edges.is_empty() {
            return;
        }
        self.edges[bc.block.index()].0 += 1;
        if Some(bc.block) == self.entry {
            return;
        }
        let ps = f.block_params(bc.block);
        if ps.is_empty() {
            return;
        }
        for (k, &a) in f.list(bc.args).iter().enumerate() {
            let Some(&p) = ps.get(k) else { continue };
            let pi = p.index();
            let st = self.joined_state[pi];
            if st == 2 || f.value_type(p) != f.ptr_ty() {
                continue;
            }
            let s = span_of(f, &self.spans, a);
            if st == 0 {
                self.joined_dirty.push(pi as u32);
                match s {
                    Some(sp) => {
                        self.joined_state[pi] = 1;
                        self.joined_val[pi] = sp;
                    }
                    None => self.joined_state[pi] = 2,
                }
            } else {
                match s.and_then(|y| Self::hull(self.joined_val[pi], y)) {
                    Some(sp) => self.joined_val[pi] = sp,
                    None => self.joined_state[pi] = 2,
                }
            }
        }
    }
}

/// True iff `v` resolves (through aliases and `nonnull` only, with no
/// arithmetic offset) to `stack_addr slot` at offset 0.
#[inline]
fn is_unmodified_slot_addr<const RESOLVED: bool>(f: &Function, mut v: Value, slot: StackSlot) -> bool {
    v = res::<RESOLVED>(f, v);
    let mut steps = 0;
    while steps < 8 {
        match f.values[v.index()].def {
            ValueDef::Result(i, _) => match f.insts[i.index()] {
                InstData::StackAddr { slot: s, offset } => return s == slot && offset == 0,
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    v = res::<RESOLVED>(f, arg);
                    steps += 1;
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

#[inline(always)]
fn res<const RESOLVED: bool>(f: &Function, v: Value) -> Value {
    if RESOLVED {
        debug_assert!(!matches!(f.values[v.index()].def, ValueDef::Alias(_)));
        v
    } else {
        f.resolve(v)
    }
}

const ROOT_NONE: u32 = u32::MAX; // not computed / not derived
const ROOT_MIXED: u32 = u32::MAX - 1; // several roots, or a root and something else
/// High tag distinguishing `StackSlot` roots (`ROOT_SLOT_BASE | slot.index()`)
/// from `noalias` entry-parameter roots (`0..ROOT_SLOT_BASE`).
const ROOT_SLOT_BASE: u32 = 1 << 30;

/// For each value: the `noalias` entry param it is derived from by pointer
/// arithmetic (`nonnull`, `iadd`/`isub` with a non-pointer operand,
/// `select` and block params agreeing on one root), as a param index.
///
/// The rounds go one block and instruction at a time: the first one along
/// with the other walks of [`AliasInfo::compute_with_order_cx`], the others
/// (if any) in [`RootWalk::finish`].
struct RootWalk {
    root: Vec<u32>,
    /// Whether some edge carries to a param that has a root (the recheck
    /// in [`Self::finish`] has nothing to do otherwise).
    rooted: bool,
    changed: bool,
    param_changed: bool,
}

impl RootWalk {
    /// `Err` holds the result when there is no walk to make.
    fn new(f: &Function, mut root: Vec<u32>) -> Result<RootWalk, Vec<u32>> {
        // (`root_of` reads a missing entry as `ROOT_NONE`.)
        if f.noalias_args.is_empty() && f.slots.is_empty() {
            root.clear();
            return Err(root);
        }
        root.clear();
        root.resize(f.values.len(), ROOT_NONE);
        let Some(entry) = f.entry_block() else { return Err(root) };
        let params = f.block_params(entry);
        for &i in &f.noalias_args {
            if i < ROOT_SLOT_BASE
                && let Some(&p) = params.get(i as usize)
            {
                root[p.index()] = i;
            }
        }
        Ok(RootWalk { root, rooted: false, changed: false, param_changed: false })
    }

    // A value is "plain" (no root) unless it is computed from a root; plain
    // values never change, so only rooted ones need the fixpoint.
    #[inline]
    fn join(a: u32, b: u32) -> u32 {
        if a == ROOT_NONE { b } else if b == ROOT_NONE || a == b { a } else { ROOT_MIXED }
    }

    /// The root of the result of `d`, if it is a stack slot address or pointer arithmetic.
    #[inline(always)]
    fn of<const RESOLVED: bool>(f: &Function, root: &[u32], d: &InstData) -> Option<u32> {
        Some(match *d {
            InstData::StackAddr { slot, .. } if slot.index() < ROOT_SLOT_BASE as usize => {
                ROOT_SLOT_BASE | slot.index() as u32
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => root[res::<RESOLVED>(f, arg).index()],
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                let (rx, ry) = (root[res::<RESOLVED>(f, x).index()], root[res::<RESOLVED>(f, y).index()]);
                match (rx, ry) {
                    (ROOT_NONE, r) | (r, ROOT_NONE) => r,
                    _ => ROOT_MIXED,
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                if root[res::<RESOLVED>(f, y).index()] == ROOT_NONE {
                    root[res::<RESOLVED>(f, x).index()]
                } else {
                    ROOT_MIXED
                }
            }
            InstData::Select { args: [x, y], .. } => {
                let (rx, ry) = (root[res::<RESOLVED>(f, x).index()], root[res::<RESOLVED>(f, y).index()]);
                if rx == ROOT_NONE || ry == ROOT_NONE { if rx == ry { ROOT_NONE } else { ROOT_MIXED } } else { Self::join(rx, ry) }
            }
            _ => return None,
        })
    }

    #[inline(always)]
    fn inst<const RESOLVED: bool>(&mut self, f: &Function, i: Inst, d: &InstData) {
        let Some(r) = Self::of::<RESOLVED>(f, &self.root, d) else { return };
        let v = f.first_result(i);
        let root = &mut self.root;
        if r != root[v.index()] && root[v.index()] != ROOT_MIXED {
            root[v.index()] = if root[v.index()] == ROOT_NONE { r } else { Self::join(root[v.index()], r) };
            self.changed = true;
        }
    }

    /// Block params: all incoming arguments must agree.
    #[inline(always)]
    fn edge_dest<const RESOLVED: bool>(&mut self, f: &Function, bc: BlockCall) {
        if bc.args.is_empty() {
            return;
        }
        let ps = f.block_params(bc.block);
        for (k, &a) in f.list(bc.args).iter().enumerate() {
            let pv = ps[k];
            let ra = self.root[res::<RESOLVED>(f, a).index()];
            let cur = self.root[pv.index()];
            self.rooted |= (cur & ra) != ROOT_NONE;
            if cur == ROOT_MIXED || ra == cur {
                continue;
            }
            self.root[pv.index()] = if cur == ROOT_NONE { ra } else { ROOT_MIXED };
            self.changed = true;
            self.param_changed = true;
        }
    }

    #[inline(always)]
    fn block_end<const RESOLVED: bool>(&mut self, f: &Function, b: Block) {
        let Some(t) = f.terminator(b) else { return };
        f.for_each_dest(t, |bc| self.edge_dest::<RESOLVED>(f, *bc));
    }

    /// The rounds after the first one (made by the caller), and the result.
    fn finish<const RESOLVED: bool>(mut self, f: &Function, rpo: &[Block]) -> Vec<u32> {
        let mut converged = false;
        for round in 0..8 {
            if round > 0 {
                self.changed = false;
                self.param_changed = false;
                for &b in rpo {
                    for &i in f.block_insts(b) {
                        self.inst::<RESOLVED>(f, i, f.inst(i));
                    }
                    self.block_end::<RESOLVED>(f, b);
                }
            }
            if !self.changed || !self.param_changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return Vec::new();
        }
        let mut root = self.root;
        if !self.rooted {
            return root;
        }
        // A param that some edge feeds with a plain value is not rooted: the
        // join above treats "plain" as "unknown yet"; recheck every edge and
        // propagate any newly mixed params to their derived values.
        let mut mixed_any = false;
        for &b in rpo {
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| {
                    for (k, &a) in f.list(bc.args).iter().enumerate() {
                        let pv = f.block_params(bc.block)[k];
                        if root[pv.index()] != ROOT_NONE && root[pv.index()] != ROOT_MIXED && root[res::<RESOLVED>(f, a).index()] == ROOT_NONE {
                            root[pv.index()] = ROOT_MIXED;
                            mixed_any = true;
                        }
                    }
                });
            }
        }
        if mixed_any {
            let mut prop_converged = false;
            for _ in 0..8 {
                let mut changed = false;
                for &b in rpo {
                    for &i in f.block_insts(b) {
                        let Some(r) = Self::of::<RESOLVED>(f, &root, f.inst(i)) else { continue };
                        let v = f.first_result(i);
                        if r == ROOT_MIXED && root[v.index()] != ROOT_MIXED {
                            root[v.index()] = ROOT_MIXED;
                            changed = true;
                        }
                    }
                    if let Some(t) = f.terminator(b) {
                        f.for_each_dest(t, |bc| {
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                let pv = f.block_params(bc.block)[k];
                                if root[res::<RESOLVED>(f, a).index()] == ROOT_MIXED && root[pv.index()] != ROOT_MIXED {
                                    root[pv.index()] = ROOT_MIXED;
                                    changed = true;
                                }
                            }
                        });
                    }
                }
                if !changed {
                    prop_converged = true;
                    break;
                }
            }
            if !prop_converged {
                return Vec::new();
            }
        }
        root
    }
}

/// What the `noalias` entry params (the first 32 of `f.noalias_args`, one
/// bit each) flow into, flow-sensitively across capture sites.
///
/// Returns, per value, the params it may be computed from directly via SSA
/// or indirectly via loads/calls/landing pads reachable from a capture site
/// of that param; the mask of params captured anywhere; and (when non-zero)
/// the pre-call capture mask at each call instruction.
///
/// Before any capture of a `noalias` param `p` on any path reaching a load
/// or call, no copy of `p` created inside this function can exist in memory
/// or in a callee, so values loaded or returned there do not carry `p`'s
/// taint bit. An address without `p`'s bit is not based on `p`, so by
/// `noalias` it does not alias addresses cleanly derived from `p` while one
/// of them writes.
///
/// The rounds go one block and instruction at a time: the first one along
/// with the other walks of [`AliasInfo::compute_with_order_cx`], the others
/// (if any) in [`TaintWalk::finish`].
struct TaintWalk<'a> {
    cx: Option<&'a crate::PassCtx<'a>>,
    entry: Block,
    root: &'a [u32],
    root_bit: &'a [(u32, u32)],
    taint: Vec<u32>,
    seen: Vec<bool>,
    /// Per block: `noalias` params that may have been captured before entry.
    entry_cap: Vec<u32>,
    /// `noalias` params that may have been captured before the current inst.
    cur_cap: u32,
    /// Union of all captures seen anywhere in the function.
    any_captured: u32,
    /// `noalias` params leaked into control flow or non-safe comparisons.
    leaked: u32,
    again: bool,
    /// The capture mask before each call of the current round: after the
    /// last one (see [`TaintWalk::compute`]), the masks of the fixed point.
    call_cap: Vec<(Inst, u32)>,
}

impl<'a> TaintWalk<'a> {
    #[inline]
    fn root_noalias_bit(&self, v: Value) -> u32 {
        let rv = self.root.get(v.index()).copied().unwrap_or(ROOT_NONE);
        if rv < ROOT_SLOT_BASE {
            self.root_bit.iter().find(|x| x.0 == rv).map_or(0, |x| x.1)
        } else {
            0
        }
    }

    /// The taint bits of address `v` (resolved) that are not its own clean
    /// `noalias` root: those of a param it was computed from otherwise.
    #[inline]
    fn unclean(&self, v: Value) -> u32 {
        let tv = self.taint[v.index()];
        if tv == 0 { 0 } else { tv & !self.root_noalias_bit(v) }
    }

    #[inline]
    fn is_unmodified_noalias_param<const RESOLVED: bool>(&self, f: &Function, mut v: Value, tv: u32) -> bool {
        if tv == 0 {
            return false;
        }
        v = res::<RESOLVED>(f, v);
        let mut steps = 0;
        while steps < 8 {
            match f.values[v.index()].def {
                ValueDef::Param(b, idx) if b == self.entry => {
                    return self.root_bit.iter().find(|x| x.0 == u32::from(idx)).is_some_and(|&(_, bit)| bit == tv);
                }
                ValueDef::Result(i, _) => {
                    if let InstData::Unary { op: UnaryOp::NonNull, arg, .. } = f.insts[i.index()] {
                        v = res::<RESOLVED>(f, arg);
                        steps += 1;
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        false
    }

    #[inline]
    fn icmp_leak<const RESOLVED: bool>(&self, f: &Function, cc: IntCC, x: Value, y: Value, tx: u32, ty: u32) -> u32 {
        let tab = tx | ty;
        if tab == 0 {
            return 0;
        }
        if matches!(cc, IntCC::Eq | IntCC::Ne) {
            let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
            let mut safe = 0u32;
            let (rx, ry) = (self.root_noalias_bit(x), self.root_noalias_bit(y));
            if rx != 0 && rx == ry {
                safe |= rx;
            }
            if ty == 0 && is_zero(y) && self.is_unmodified_noalias_param::<RESOLVED>(f, x, tx) {
                safe |= tx;
            }
            if tx == 0 && is_zero(x) && self.is_unmodified_noalias_param::<RESOLVED>(f, y, ty) {
                safe |= ty;
            }
            tab & !safe
        } else {
            tab
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute<const RESOLVED: bool>(
        f: &Function,
        rpo: &[Block],
        cx: Option<&'a crate::PassCtx<'a>>,
        root: &'a [u32],
        root_bit: &'a [(u32, u32)],
        mut taint: Vec<u32>,
        mut seen: Vec<bool>,
        mut entry_cap: Vec<u32>,
    ) -> TaintWalkResult {
        let Some(&entry) = rpo.first() else {
            taint.clear();
            return (taint, u32::MAX, u32::MAX, Vec::new(), seen, entry_cap);
        };
        let params = f.block_params(entry);
        taint.clear();
        taint.resize(f.values.len(), 0u32);
        let mut active = 0u32;
        for &(i, bit) in root_bit {
            if let Some(&p) = params.get(i as usize) {
                taint[p.index()] |= bit;
                active |= bit;
            }
        }
        if active == 0 {
            taint.clear();
            return (taint, u32::MAX, u32::MAX, Vec::new(), seen, entry_cap);
        }
        seen.clear();
        seen.resize(f.blocks.len(), false);
        entry_cap.clear();
        entry_cap.resize(f.blocks.len(), 0u32);
        let mut w = TaintWalk {
            cx,
            entry,
            root,
            root_bit,
            taint,
            seen,
            entry_cap,
            cur_cap: 0,
            any_captured: 0,
            leaked: 0,
            again: false,
            call_cap: Vec::new(),
        };
        for round in 0.. {
            if round == 16 {
                return (Vec::new(), u32::MAX, u32::MAX, Vec::new(), w.seen, w.entry_cap);
            }
            w.again = false;
            w.seen.fill(false);
            w.call_cap.clear();
            for &b in rpo {
                w.block_start(b);
                for &i in f.block_insts(b) {
                    w.inst::<RESOLVED>(f, i, f.inst(i));
                }
            }
            if !w.again {
                break;
            }
        }
        // The last round met each block with its final entry captures and
        // each value with its final taint (a change after its use would have
        // asked for one more round), so the masks it saw before the calls
        // are those of the fixed point: no walk again to collect them.
        let call_cap = if w.any_captured != 0 {
            let mut call_cap = std::mem::take(&mut w.call_cap);
            call_cap.sort_unstable_by_key(|x| x.0);
            debug_assert!(call_cap == w.collect_call_caps::<RESOLVED>(f, rpo), "forge-opt: call captures of the last taint round differ in {}", f.name);
            call_cap
        } else {
            Vec::new()
        };
        (w.taint, w.any_captured, w.leaked, call_cap, w.seen, w.entry_cap)
    }

    #[inline(always)]
    fn block_start(&mut self, b: Block) {
        self.seen[b.index()] = true;
        self.cur_cap = self.entry_cap[b.index()];
    }

    #[inline(always)]
    fn inst<const RESOLVED: bool>(&mut self, f: &Function, i: Inst, d: &InstData) {
        let cx = self.cx;
        let t = |taint: &[u32], v: Value| taint[res::<RESOLVED>(f, v).index()];
        match *d {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::Fence { .. }
            | InstData::Trap { .. }
            | InstData::Return { .. } => {}
            InstData::Icmp { cc, args: [x, y] } => {
                let (xr, yr) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                let (tx, ty) = (self.taint[xr.index()], self.taint[yr.index()]);
                let cap = self.icmp_leak::<RESOLVED>(f, cc, xr, yr, tx, ty);
                if cap != 0 {
                    self.cur_cap |= cap;
                    self.any_captured |= cap;
                    self.leaked |= cap;
                    self.taint[f.first_result(i).index()] |= cap;
                }
            }
            InstData::Fcmp { args: [x, y], .. } => {
                let cap = t(&self.taint, x) | t(&self.taint, y);
                if cap != 0 {
                    self.cur_cap |= cap;
                    self.any_captured |= cap;
                    self.leaked |= cap;
                    self.taint[f.first_result(i).index()] |= cap;
                }
            }
            InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                let ar = res::<RESOLVED>(f, addr);
                let extra = self.unclean(ar);
                if extra != 0 {
                    self.cur_cap |= extra;
                    self.any_captured |= extra;
                }
                let ta = self.cur_cap | extra;
                if ta != 0 {
                    self.taint[f.first_result(i).index()] |= ta;
                }
            }
            InstData::LandingPad => {
                if self.cur_cap != 0 {
                    self.taint[f.first_result(i).index()] |= self.cur_cap;
                }
            }
            InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
                let ar = res::<RESOLVED>(f, addr);
                self.cur_cap |= t(&self.taint, value) | self.unclean(ar);
                self.any_captured |= self.cur_cap;
            }
            InstData::AtomicRmw { value, addr, .. } => {
                let ar = res::<RESOLVED>(f, addr);
                self.cur_cap |= t(&self.taint, value) | self.unclean(ar);
                self.any_captured |= self.cur_cap;
                if self.cur_cap != 0 {
                    self.taint[f.first_result(i).index()] |= self.cur_cap;
                }
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                let ar = res::<RESOLVED>(f, addr);
                self.cur_cap |= t(&self.taint, expected)
                    | t(&self.taint, replacement)
                    | self.unclean(ar);
                self.any_captured |= self.cur_cap;
                if self.cur_cap != 0 {
                    self.taint[f.first_result(i).index()] |= self.cur_cap;
                }
            }
            InstData::MemOp { kind, args: [dst, src, len] } => {
                let dr = res::<RESOLVED>(f, dst);
                self.cur_cap |= t(&self.taint, len) | self.unclean(dr);
                if kind == MemOpKind::Set {
                    self.cur_cap |= t(&self.taint, src);
                } else {
                    let sr = res::<RESOLVED>(f, src);
                    self.cur_cap |= self.unclean(sr);
                }
                self.any_captured |= self.cur_cap;
            }
            InstData::Call { callee, args } => {
                self.call_cap.push((i, self.cur_cap));
                let args = f.list(args);
                // No taint before it or in its arguments: whatever the
                // callee does, nothing changes here.
                if self.cur_cap == 0 && args.iter().all(|&a| self.taint[res::<RESOLVED>(f, a).index()] == 0) {
                    return;
                }
                // Nothing of this function runs after a call that neither
                // returns nor unwinds.
                let noreturn = cx.is_some_and(|c| crate::fnattr::ignores_noreturn_call(c.decls, callee));
                if !noreturn {
                    let s = cx.and_then(|c| crate::fnattr::summary_of(c, callee));
                    for (j, &a) in args.iter().enumerate() {
                        let ar = res::<RESOLVED>(f, a);
                        let ta = self.taint[ar.index()];
                        if ta != 0 {
                            if !s.is_some_and(|s| s.arg_nocapture(j)) {
                                self.cur_cap |= ta;
                            } else if s.is_some_and(|s| s.arg_null_tested(j)) {
                                if !self.is_unmodified_noalias_param::<RESOLVED>(f, ar, ta) {
                                    self.cur_cap |= ta;
                                    self.leaked |= ta;
                                }
                            } else {
                                self.cur_cap |= ta & !self.root_noalias_bit(ar);
                            }
                        }
                    }
                    self.any_captured |= self.cur_cap;
                    if self.cur_cap != 0 {
                        for r in f.inst_results(i) {
                            self.taint[r.index()] |= self.cur_cap;
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                self.call_cap.push((i, self.cur_cap));
                let args = f.list(args);
                if self.cur_cap == 0
                    && t(&self.taint, callee) == 0
                    && args.iter().all(|&a| self.taint[res::<RESOLVED>(f, a).index()] == 0)
                {
                    return;
                }
                let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                self.cur_cap |= t(&self.taint, callee);
                for (j, &a) in args.iter().enumerate() {
                    let ar = res::<RESOLVED>(f, a);
                    let ta = self.taint[ar.index()];
                    if ta != 0 {
                        if j >= crate::fnattr::MAX_ARGS || abi >> j & 1 == 0 {
                            self.cur_cap |= ta;
                        } else if !self.is_unmodified_noalias_param::<RESOLVED>(f, ar, ta) {
                            self.cur_cap |= ta;
                            self.leaked |= ta;
                        }
                    }
                }
                self.any_captured |= self.cur_cap;
                if self.cur_cap != 0 {
                    for r in f.inst_results(i) {
                        self.taint[r.index()] |= self.cur_cap;
                    }
                }
            }
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                match *d {
                    InstData::Brif { cond, .. } => {
                        let tc = t(&self.taint, cond);
                        if tc != 0 && !self.is_unmodified_noalias_param::<RESOLVED>(f, cond, tc) {
                            self.cur_cap |= tc;
                            self.any_captured |= tc;
                            self.leaked |= tc;
                        }
                    }
                    InstData::Switch { arg, .. } => {
                        let ta = t(&self.taint, arg);
                        if ta != 0 {
                            self.cur_cap |= ta;
                            self.any_captured |= ta;
                            self.leaked |= ta;
                        }
                    }
                    _ => {}
                }
                let cur_val = self.cur_cap;
                f.for_each_dest(i, |bc| {
                    let bi = bc.block.index();
                    if cur_val & !self.entry_cap[bi] != 0 {
                        self.entry_cap[bi] |= cur_val;
                        self.again |= self.seen[bi];
                    }
                    let ps = f.block_params(bc.block);
                    for (k, &a) in f.list(bc.args).iter().enumerate() {
                        let ta = self.taint[res::<RESOLVED>(f, a).index()];
                        let Some(&pv) = ps.get(k) else { continue };
                        if ta & !self.taint[pv.index()] != 0 {
                            self.taint[pv.index()] |= ta;
                            // The uses of the param were already
                            // looked at: once more.
                            self.again |= self.seen[bi];
                        }
                    }
                });
            }
            InstData::Unary { arg, .. } => {
                let ta = self.taint[res::<RESOLVED>(f, arg).index()];
                if ta != 0 {
                    self.taint[f.first_result(i).index()] |= ta;
                }
            }
            InstData::Binary { op, args: [a, b] } => {
                let (ta, tb) = (self.taint[res::<RESOLVED>(f, a).index()], self.taint[res::<RESOLVED>(f, b).index()]);
                if matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && (ta & tb) != 0 {
                    let both = ta & tb;
                    self.cur_cap |= both;
                    self.any_captured |= both;
                }
                let tab = ta | tb;
                if tab != 0 {
                    self.taint[f.first_result(i).index()] |= tab;
                }
            }
            InstData::Select { cond, args: [a, b] } => {
                let tc = t(&self.taint, cond);
                if tc != 0 && !self.is_unmodified_noalias_param::<RESOLVED>(f, cond, tc) {
                    self.cur_cap |= tc;
                    self.any_captured |= tc;
                    self.leaked |= tc;
                }
                let ta = tc | self.taint[res::<RESOLVED>(f, a).index()] | self.taint[res::<RESOLVED>(f, b).index()];
                if ta != 0 {
                    self.taint[f.first_result(i).index()] |= ta;
                }
            }
            _ => {
                if f.num_results(i) == 0 {
                    // Any other consumer (a return aside: nothing
                    // runs after it) is taken to keep the value.
                    f.for_each_arg(i, |v| self.cur_cap |= self.taint[res::<RESOLVED>(f, v).index()]);
                    self.any_captured |= self.cur_cap;
                    return;
                }
                let mut ta = 0;
                f.for_each_arg(i, |v| ta |= self.taint[res::<RESOLVED>(f, v).index()]);
                if ta != 0 {
                    for r in f.inst_results(i) {
                        self.taint[r.index()] |= ta;
                    }
                }
            }
        }
    }

    /// Collects the pre-call capture mask for every call instruction in `rpo`
    /// once `taint` and `entry_cap` have converged: what the last round of
    /// [`TaintWalk::compute`] recorded, walked again (debug builds check that
    /// the two agree).
    fn collect_call_caps<const RESOLVED: bool>(&self, f: &Function, rpo: &[Block]) -> Vec<(Inst, u32)> {
        let mut call_cap = Vec::new();
        let cx = self.cx;
        let taint = &self.taint;
        let t = |v: Value| taint[res::<RESOLVED>(f, v).index()];
        for &b in rpo {
            let mut cur = self.entry_cap[b.index()];
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Icmp { cc, args: [x, y] } => {
                        let (xr, yr) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                        cur |= self.icmp_leak::<RESOLVED>(f, cc, xr, yr, taint[xr.index()], taint[yr.index()]);
                    }
                    InstData::Fcmp { args: [x, y], .. } => cur |= t(x) | t(y),
                    InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                        let ar = res::<RESOLVED>(f, addr);
                        cur |= taint[ar.index()] & !self.root_noalias_bit(ar);
                    }
                    InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] } => {
                        cur |= t(a) & t(b);
                    }
                    InstData::Select { cond, .. } | InstData::Brif { cond, .. } => {
                        let tc = t(cond);
                        if tc != 0 && !self.is_unmodified_noalias_param::<RESOLVED>(f, cond, tc) {
                            cur |= tc;
                        }
                    }
                    InstData::Store { value, addr, .. }
                    | InstData::AtomicStore { value, addr, .. }
                    | InstData::AtomicRmw { value, addr, .. } => {
                        let ar = res::<RESOLVED>(f, addr);
                        cur |= t(value) | (taint[ar.index()] & !self.root_noalias_bit(ar));
                    }
                    InstData::AtomicCas { addr, expected, replacement, .. } => {
                        let ar = res::<RESOLVED>(f, addr);
                        cur |= t(expected) | t(replacement) | (taint[ar.index()] & !self.root_noalias_bit(ar));
                    }
                    InstData::MemOp { kind, args: [dst, src, len] } => {
                        let dr = res::<RESOLVED>(f, dst);
                        cur |= t(len) | (taint[dr.index()] & !self.root_noalias_bit(dr));
                        if kind == MemOpKind::Set {
                            cur |= t(src);
                        } else {
                            let sr = res::<RESOLVED>(f, src);
                            cur |= taint[sr.index()] & !self.root_noalias_bit(sr);
                        }
                    }
                    InstData::Call { callee, args } => {
                        call_cap.push((i, cur));
                        let noreturn = cx.is_some_and(|c| crate::fnattr::ignores_noreturn_call(c.decls, callee));
                        if !noreturn {
                            let s = cx.and_then(|c| crate::fnattr::summary_of(c, callee));
                            for (j, &a) in f.list(args).iter().enumerate() {
                                let ar = res::<RESOLVED>(f, a);
                                let ta = taint[ar.index()];
                                if ta != 0 {
                                    if !s.is_some_and(|s| s.arg_nocapture(j)) {
                                        cur |= ta;
                                    } else if s.is_some_and(|s| s.arg_null_tested(j)) {
                                        if !self.is_unmodified_noalias_param::<RESOLVED>(f, ar, ta) {
                                            cur |= ta;
                                        }
                                    } else {
                                        cur |= ta & !self.root_noalias_bit(ar);
                                    }
                                }
                            }
                        }
                    }
                    InstData::CallIndirect { sig, callee, args } => {
                        call_cap.push((i, cur));
                        let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                        cur |= t(callee);
                        for (j, &a) in f.list(args).iter().enumerate() {
                            let ar = res::<RESOLVED>(f, a);
                            let ta = taint[ar.index()];
                            if ta != 0
                                && (j >= crate::fnattr::MAX_ARGS
                                    || abi >> j & 1 == 0
                                    || !self.is_unmodified_noalias_param::<RESOLVED>(f, ar, ta))
                            {
                                cur |= ta;
                            }
                        }
                    }
                    InstData::Switch { arg, .. } => cur |= t(arg),
                    ref d if !matches!(
                        *d,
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
                            | InstData::Jump { .. }
                            | InstData::Invoke { .. }
                            | InstData::Return { .. }
                    ) && f.num_results(i) == 0 =>
                    {
                        f.for_each_arg(i, |v| cur |= t(v));
                    }
                    _ => {}
                }
            }
        }
        call_cap.sort_unstable_by_key(|x| x.0);
        call_cap
    }
}

type TaintWalkResult = (Vec<u32>, u32, u32, Vec<(Inst, u32)>, Vec<bool>, Vec<u32>);

type SlotFlowResult = (
    Vec<(StackSlot, u32)>,
    Vec<u32>,
    u32,
    Vec<(u32, u32)>,
    Vec<(Inst, u32)>,
    Vec<(Inst, u32)>,
    Vec<u32>,
);

/// Disqualifies any `root[v] = r` whose dynamic `iadd`/`isub` offset operand
/// is tainted by `r` (such as `p + (other - p_copy)` after `p` was captured or
/// laundered) or untracked when `r` may have been captured, and propagates
/// `ROOT_MIXED` through derived values and block params.
#[allow(clippy::too_many_arguments)]
fn sanitize_roots_with_taint<const RESOLVED: bool>(
    f: &Function,
    rpo: &[Block],
    addsub: &[Inst],
    root: &mut Vec<u32>,
    taint: &[u32],
    root_bit: &[(u32, u32)],
    noalias_leaked: u32,
    captured: &BitSet,
    slot_taint: &[u32],
    slot_cap_bit: &[(StackSlot, u32)],
    slot_leaked: u32,
) -> bool {
    if root.is_empty() || (f.noalias_args.is_empty() && captured.is_empty()) {
        return false;
    }
    let bit_of = |r: u32| root_bit.iter().find(|x| x.0 == r).map_or(0, |x| x.1);
    let slot_bit_of = |s: StackSlot| {
        slot_cap_bit.binary_search_by_key(&s, |x| x.0).ok().map_or(0, |k| slot_cap_bit[k].1)
    };
    let offset_bad = |off: Value, rv: u32| -> bool {
        if is_iconst(f, off) {
            return false;
        }
        if rv < ROOT_SLOT_BASE {
            let bit = bit_of(rv);
            if bit == 0 || noalias_leaked & bit != 0 {
                return true;
            }
            taint.get(off.index()).is_none_or(|&t| t & bit != 0)
        } else {
            let slot = StackSlot::new((rv & !ROOT_SLOT_BASE) as usize);
            if !captured.contains(slot.index()) {
                return false;
            }
            let bit = slot_bit_of(slot);
            if bit == 0 || slot_leaked & bit != 0 {
                return true;
            }
            slot_taint.get(off.index()).is_none_or(|&t| t & bit != 0)
        }
    };
    let mut mixed_any = false;
    // (Only sums and differences are looked at: those of the walk in
    // `rpo` order that collected them, not the walk again.)
    for &i in addsub {
        match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                let v = f.first_result(i);
                let rv = root[v.index()];
                if rv < ROOT_MIXED {
                    let (x, y) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                    if (root[x.index()] == rv && offset_bad(y, rv))
                        || (root[y.index()] == rv && offset_bad(x, rv))
                    {
                        root[v.index()] = ROOT_MIXED;
                        mixed_any = true;
                    }
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                let v = f.first_result(i);
                let rv = root[v.index()];
                if rv < ROOT_MIXED {
                    let (x, y) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                    if root[x.index()] == rv && offset_bad(y, rv) {
                        root[v.index()] = ROOT_MIXED;
                        mixed_any = true;
                    }
                }
            }
            _ => {}
        }
    }
    debug_assert!(
        addsub.iter().copied().eq(rpo
            .iter()
            .flat_map(|&b| f.block_insts(b).iter().copied())
            .filter(|&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }))),
        "forge-opt: sums of the alias walk differ in {}",
        f.name
    );
    if !mixed_any {
        return false;
    }
    let mut prop_converged = false;
    for _ in 0..8 {
        let mut changed = false;
        for &b in rpo {
            for &i in f.block_insts(b) {
                let Some(r) = RootWalk::of::<RESOLVED>(f, root, f.inst(i)) else { continue };
                let v = f.first_result(i);
                if r == ROOT_MIXED && root[v.index()] != ROOT_MIXED {
                    root[v.index()] = ROOT_MIXED;
                    changed = true;
                }
            }
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| {
                    for (k, &a) in f.list(bc.args).iter().enumerate() {
                        let pv = f.block_params(bc.block)[k];
                        if root[res::<RESOLVED>(f, a).index()] == ROOT_MIXED && root[pv.index()] != ROOT_MIXED {
                            root[pv.index()] = ROOT_MIXED;
                            changed = true;
                        }
                    }
                });
            }
        }
        if !changed {
            prop_converged = true;
            break;
        }
    }
    if !prop_converged {
        root.clear();
    }
    true
}

/// Flow-sensitive capture analysis for captured local stack slots (up to 32).
///
/// A local stack slot is allocated fresh on function entry; before any
/// capture of the slot on a path reaching an access or call, no pointer
/// outside values derived from its `stack_addr` can point into it.
/// Also computes `slot_leaked`: the mask of captured slots whose tainted
/// values reach control-flow or comparison instructions (`icmp` other than
/// an in-bounds pointer null check, `fcmp`, `brif`, `select` condition, or
/// `switch`), so a dynamic offset could be reconstructed bit-by-bit without
/// direct dataflow taint.
#[allow(clippy::too_many_arguments)]
fn compute_slot_flow<const RESOLVED: bool>(
    f: &Function,
    rpo: &[Block],
    cx: Option<&crate::PassCtx>,
    captured: &BitSet,
    root: &[u32],
    mut slot_taint: Vec<u32>,
    mut entry_cap: Vec<u32>,
    seen: &mut Vec<bool>,
) -> SlotFlowResult {
    let mut slot_cap_bit: Vec<(StackSlot, u32)> = Vec::new();
    for s in captured.iter().take(32) {
        let k = slot_cap_bit.len();
        slot_cap_bit.push((StackSlot::new(s), 1u32 << k));
    }
    if slot_cap_bit.is_empty() || rpo.is_empty() {
        slot_taint.clear();
        return (Vec::new(), slot_taint, 0, Vec::new(), Vec::new(), Vec::new(), entry_cap);
    }
    let bit_of = |s: StackSlot| -> u32 {
        slot_cap_bit.binary_search_by_key(&s, |x| x.0).ok().map_or(0, |k| slot_cap_bit[k].1)
    };
    let root_slot_bit = |v: Value| -> u32 {
        let rv = root.get(res::<RESOLVED>(f, v).index()).copied().unwrap_or(ROOT_NONE);
        if (ROOT_SLOT_BASE..ROOT_MIXED).contains(&rv) {
            bit_of(StackSlot::new((rv & !ROOT_SLOT_BASE) as usize))
        } else {
            0
        }
    };
    slot_taint.clear();
    slot_taint.resize(f.values.len(), 0u32);
    entry_cap.clear();
    entry_cap.resize(f.blocks.len(), 0u32);
    seen.clear();
    seen.resize(f.blocks.len(), false);

    let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
    let is_unmodified_slot_taint = |v: Value, tv: u32| -> bool {
        if tv == 0 || !tv.is_power_of_two() {
            return false;
        }
        let mut cur = res::<RESOLVED>(f, v);
        let mut steps = 0;
        while steps < 8 {
            match f.values[cur.index()].def {
                ValueDef::Result(i, _) => match f.insts[i.index()] {
                    InstData::StackAddr { slot, offset } => return offset == 0 && bit_of(slot) == tv,
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                        cur = res::<RESOLVED>(f, arg);
                        steps += 1;
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    };
    let is_inbounds_slot_addr = |v: Value, tv: u32| -> bool {
        if let (Base::Slot(s), off) = decompose(f, v, 0) {
            let size = i64::from(f.slots[s.index()].size);
            off >= 0 && off <= size && tv == bit_of(s)
        } else {
            false
        }
    };
    let is_slot_null_check = |cc: IntCC, xr: Value, yr: Value, tx: u32, ty: u32| -> bool {
        matches!(cc, IntCC::Eq | IntCC::Ne)
            && ((ty == 0 && is_zero(yr) && is_inbounds_slot_addr(xr, tx))
                || (tx == 0 && is_zero(xr) && is_inbounds_slot_addr(yr, ty)))
    };

    // Unreachable blocks default to all-captured so queries never under-approximate.
    let mut slot_block_cap = vec![(u32::MAX, u32::MAX); f.blocks.len()];
    let mut slot_mid_cap = Vec::new();
    let mut slot_call_cap = Vec::new();
    let mut slot_leaked = 0u32;
    let mut block_mids: SmallVec<[(Inst, u32); 16]> = SmallVec::new();
    let mut converged = false;
    for _ in 0..16 {
        let mut again = false;
        seen.fill(false);
        // Each round records the masks before each access and call, the
        // leaks, and the captures on entry to and exit from each block. The
        // last round met each block with its final entry captures and each
        // value with its final taint (a change after its use would have asked
        // for one more round), so what it records is the fixed point's: no
        // walk again to collect it.
        slot_mid_cap.clear();
        slot_call_cap.clear();
        slot_leaked = 0;
        for &b in rpo {
            seen[b.index()] = true;
            let ent = entry_cap[b.index()];
            let mut cur = ent;
            block_mids.clear();
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                let t = |taint: &[u32], v: Value| taint[res::<RESOLVED>(f, v).index()];
                match *d {
                    InstData::StackAddr { slot, .. } => {
                        let bit = bit_of(slot);
                        if bit != 0 {
                            slot_taint[f.first_result(i).index()] |= bit;
                        }
                    }
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::VariadicStart
                    | InstData::Fence { .. }
                    | InstData::Trap { .. }
                    | InstData::Return { .. } => {}
                    InstData::Icmp { cc, args: [x, y] } => {
                        let (xr, yr) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                        let (tx, ty) = (slot_taint[xr.index()], slot_taint[yr.index()]);
                        let tab = tx | ty;
                        if tab != 0 && !is_slot_null_check(cc, xr, yr, tx, ty) {
                            cur |= tab;
                            slot_leaked |= tab;
                            slot_taint[f.first_result(i).index()] |= tab;
                        }
                    }
                    InstData::Fcmp { args: [x, y], .. } => {
                        let tab = t(&slot_taint, x) | t(&slot_taint, y);
                        if tab != 0 {
                            cur |= tab;
                            slot_leaked |= tab;
                            slot_taint[f.first_result(i).index()] |= tab;
                        }
                    }
                    InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                        block_mids.push((i, cur));
                        let ta = cur | (t(&slot_taint, addr) & !root_slot_bit(addr));
                        if ta != 0 {
                            slot_taint[f.first_result(i).index()] |= ta;
                        }
                    }
                    InstData::LandingPad => {
                        if cur != 0 {
                            slot_taint[f.first_result(i).index()] |= cur;
                        }
                    }
                    InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
                        block_mids.push((i, cur));
                        cur |= t(&slot_taint, value) | (t(&slot_taint, addr) & !root_slot_bit(addr));
                    }
                    InstData::AtomicRmw { value, addr, .. } => {
                        block_mids.push((i, cur));
                        cur |= t(&slot_taint, value) | (t(&slot_taint, addr) & !root_slot_bit(addr));
                        if cur != 0 {
                            slot_taint[f.first_result(i).index()] |= cur;
                        }
                    }
                    InstData::AtomicCas { addr, expected, replacement, .. } => {
                        block_mids.push((i, cur));
                        cur |= t(&slot_taint, expected)
                            | t(&slot_taint, replacement)
                            | (t(&slot_taint, addr) & !root_slot_bit(addr));
                        if cur != 0 {
                            slot_taint[f.first_result(i).index()] |= cur;
                        }
                    }
                    InstData::MemOp { kind, args: [dst, src, len] } => {
                        block_mids.push((i, cur));
                        cur |= t(&slot_taint, len) | (t(&slot_taint, dst) & !root_slot_bit(dst));
                        if kind == MemOpKind::Set {
                            cur |= t(&slot_taint, src);
                        } else {
                            cur |= t(&slot_taint, src) & !root_slot_bit(src);
                        }
                    }
                    InstData::Call { callee, args } => {
                        slot_call_cap.push((i, cur));
                        let noreturn = cx.is_some_and(|c| crate::fnattr::ignores_noreturn_call(c.decls, callee));
                        if !noreturn {
                            let s = cx.and_then(|c| crate::fnattr::summary_of(c, callee));
                            for (j, &a) in f.list(args).iter().enumerate() {
                                let ta = t(&slot_taint, a);
                                if ta != 0 {
                                    if !s.is_some_and(|s| s.arg_nocapture(j)) {
                                        cur |= ta;
                                    } else if s.is_some_and(|s| s.arg_null_tested(j)) {
                                        if !is_unmodified_slot_taint(a, ta) {
                                            cur |= ta;
                                            slot_leaked |= ta;
                                        }
                                    } else {
                                        cur |= ta & !root_slot_bit(a);
                                    }
                                }
                            }
                            if cur != 0 {
                                for r in f.inst_results(i) {
                                    slot_taint[r.index()] |= cur;
                                }
                            }
                        }
                    }
                    InstData::CallIndirect { sig, callee, args } => {
                        slot_call_cap.push((i, cur));
                        let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                        cur |= t(&slot_taint, callee);
                        for (j, &a) in f.list(args).iter().enumerate() {
                            let ta = t(&slot_taint, a);
                            if ta != 0 {
                                if j >= crate::fnattr::MAX_ARGS || abi >> j & 1 == 0 {
                                    cur |= ta;
                                } else if !is_unmodified_slot_taint(a, ta) {
                                    cur |= ta;
                                    slot_leaked |= ta;
                                }
                            }
                        }
                        if cur != 0 {
                            for r in f.inst_results(i) {
                                slot_taint[r.index()] |= cur;
                            }
                        }
                    }
                    InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                        match *d {
                            InstData::Brif { cond, .. } => {
                                let tc = t(&slot_taint, cond);
                                cur |= tc;
                                slot_leaked |= tc;
                            }
                            InstData::Switch { arg, .. } => {
                                let ta = t(&slot_taint, arg);
                                cur |= ta;
                                slot_leaked |= ta;
                            }
                            _ => {}
                        }
                        f.for_each_dest(i, |bc| {
                            let bi = bc.block.index();
                            if cur & !entry_cap[bi] != 0 {
                                entry_cap[bi] |= cur;
                                again |= seen[bi];
                            }
                            let ps = f.block_params(bc.block);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                let ta = slot_taint[res::<RESOLVED>(f, a).index()];
                                let Some(&pv) = ps.get(k) else { continue };
                                if ta & !slot_taint[pv.index()] != 0 {
                                    slot_taint[pv.index()] |= ta;
                                    again |= seen[bi];
                                }
                            }
                        });
                    }
                    InstData::Unary { arg, .. } => {
                        let ta = t(&slot_taint, arg);
                        if ta != 0 {
                            slot_taint[f.first_result(i).index()] |= ta;
                        }
                    }
                    InstData::Binary { op, args: [a, b] } => {
                        let (ta, tb) = (t(&slot_taint, a), t(&slot_taint, b));
                        if matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && (ta & tb) != 0 {
                            cur |= ta & tb;
                        }
                        let tab = ta | tb;
                        if tab != 0 {
                            slot_taint[f.first_result(i).index()] |= tab;
                        }
                    }
                    InstData::Select { cond, args: [a, b] } => {
                        let tc = t(&slot_taint, cond);
                        if tc != 0 {
                            cur |= tc;
                            slot_leaked |= tc;
                        }
                        let ta = tc | t(&slot_taint, a) | t(&slot_taint, b);
                        if ta != 0 {
                            slot_taint[f.first_result(i).index()] |= ta;
                        }
                    }
                    _ => {
                        if f.num_results(i) == 0 {
                            f.for_each_arg(i, |v| cur |= t(&slot_taint, v));
                        } else {
                            let mut ta = 0;
                            f.for_each_arg(i, |v| ta |= t(&slot_taint, v));
                            if ta != 0 {
                                for r in f.inst_results(i) {
                                    slot_taint[r.index()] |= ta;
                                }
                            }
                        }
                    }
                }
            }
            slot_block_cap[b.index()] = (ent, cur);
            if ent != cur {
                slot_mid_cap.extend_from_slice(&block_mids);
            }
        }
        if !again {
            converged = true;
            break;
        }
    }
    if !converged {
        slot_taint.clear();
        return (Vec::new(), slot_taint, u32::MAX, Vec::new(), Vec::new(), Vec::new(), entry_cap);
    }
    slot_mid_cap.sort_unstable_by_key(|x| x.0);
    slot_call_cap.sort_unstable_by_key(|x| x.0);
    debug_assert!(
        {
            let (leaked, block_cap, mid_cap, call_cap) = slot_flow_caps::<RESOLVED>(
                f, rpo, cx, &slot_taint, &entry_cap, &root_slot_bit, &is_unmodified_slot_taint, &is_slot_null_check,
            );
            leaked == slot_leaked && block_cap == slot_block_cap && mid_cap == slot_mid_cap && call_cap == slot_call_cap
        },
        "forge-opt: slot captures of the last round differ in {}",
        f.name
    );
    (slot_cap_bit, slot_taint, slot_leaked, slot_block_cap, slot_mid_cap, slot_call_cap, entry_cap)
}

/// The masks of [`compute_slot_flow`] by one more walk over its fixed point:
/// what its last round collects (checked in debug builds).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn slot_flow_caps<const RESOLVED: bool>(
    f: &Function,
    rpo: &[Block],
    cx: Option<&crate::PassCtx>,
    slot_taint: &[u32],
    entry_cap: &[u32],
    root_slot_bit: &dyn Fn(Value) -> u32,
    is_unmodified_slot_taint: &dyn Fn(Value, u32) -> bool,
    is_slot_null_check: &dyn Fn(IntCC, Value, Value, u32, u32) -> bool,
) -> (u32, Vec<(u32, u32)>, Vec<(Inst, u32)>, Vec<(Inst, u32)>) {
    // Unreachable blocks default to all-captured so queries never under-approximate.
    let mut slot_block_cap = vec![(u32::MAX, u32::MAX); f.blocks.len()];
    let mut slot_mid_cap = Vec::new();
    let mut slot_call_cap = Vec::new();
    let mut slot_leaked = 0u32;
    let mut block_mids: SmallVec<[(Inst, u32); 16]> = SmallVec::new();
    let t = |v: Value| slot_taint[res::<RESOLVED>(f, v).index()];
    for &b in rpo {
        let ent = entry_cap[b.index()];
        let mut cur = ent;
        block_mids.clear();
        for &i in f.block_insts(b) {
            let d = f.inst(i);
            match *d {
                InstData::Load { .. } | InstData::AtomicLoad { .. } => {
                    block_mids.push((i, cur));
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    let (xr, yr) = (res::<RESOLVED>(f, x), res::<RESOLVED>(f, y));
                    let (tx, ty) = (slot_taint[xr.index()], slot_taint[yr.index()]);
                    let tab = tx | ty;
                    if tab != 0 && !is_slot_null_check(cc, xr, yr, tx, ty) {
                        cur |= tab;
                        slot_leaked |= tab;
                    }
                }
                InstData::Fcmp { args: [x, y], .. } => {
                    let tab = t(x) | t(y);
                    cur |= tab;
                    slot_leaked |= tab;
                }
                InstData::Select { cond, .. } => {
                    let tc = t(cond);
                    cur |= tc;
                    slot_leaked |= tc;
                }
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] } => {
                    cur |= t(a) & t(b);
                }
                InstData::Store { value, addr, .. }
                | InstData::AtomicStore { value, addr, .. }
                | InstData::AtomicRmw { value, addr, .. } => {
                    block_mids.push((i, cur));
                    cur |= t(value) | (t(addr) & !root_slot_bit(addr));
                }
                InstData::AtomicCas { addr, expected, replacement, .. } => {
                    block_mids.push((i, cur));
                    cur |= t(expected) | t(replacement) | (t(addr) & !root_slot_bit(addr));
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    block_mids.push((i, cur));
                    cur |= t(len) | (t(dst) & !root_slot_bit(dst));
                    if kind == MemOpKind::Set {
                        cur |= t(src);
                    } else {
                        cur |= t(src) & !root_slot_bit(src);
                    }
                }
                InstData::Call { callee, args } => {
                    slot_call_cap.push((i, cur));
                    let noreturn = cx.is_some_and(|c| crate::fnattr::ignores_noreturn_call(c.decls, callee));
                    if !noreturn {
                        let s = cx.and_then(|c| crate::fnattr::summary_of(c, callee));
                        for (j, &a) in f.list(args).iter().enumerate() {
                            let ta = t(a);
                            if ta != 0 {
                                if !s.is_some_and(|s| s.arg_nocapture(j)) {
                                    cur |= ta;
                                } else if s.is_some_and(|s| s.arg_null_tested(j)) {
                                    if !is_unmodified_slot_taint(a, ta) {
                                        cur |= ta;
                                        slot_leaked |= ta;
                                    }
                                } else {
                                    cur |= ta & !root_slot_bit(a);
                                }
                            }
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } => {
                    slot_call_cap.push((i, cur));
                    let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                    cur |= t(callee);
                    for (j, &a) in f.list(args).iter().enumerate() {
                        let ta = t(a);
                        if ta != 0 {
                            if j >= crate::fnattr::MAX_ARGS || abi >> j & 1 == 0 {
                                cur |= ta;
                            } else if !is_unmodified_slot_taint(a, ta) {
                                cur |= ta;
                                slot_leaked |= ta;
                            }
                        }
                    }
                }
                InstData::Brif { cond, .. } => {
                    let tc = t(cond);
                    cur |= tc;
                    slot_leaked |= tc;
                }
                InstData::Switch { arg, .. } => {
                    let ta = t(arg);
                    cur |= ta;
                    slot_leaked |= ta;
                }
                ref d if !matches!(
                    *d,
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
                        | InstData::Jump { .. }
                        | InstData::Invoke { .. }
                        | InstData::Return { .. }
                ) && f.num_results(i) == 0 =>
                {
                    f.for_each_arg(i, |v| cur |= t(v));
                }
                _ => {}
            }
        }
        slot_block_cap[b.index()] = (ent, cur);
        if ent != cur {
            slot_mid_cap.extend_from_slice(&block_mids);
        }
    }
    slot_mid_cap.sort_unstable_by_key(|x| x.0);
    slot_call_cap.sort_unstable_by_key(|x| x.0);
    (slot_leaked, slot_block_cap, slot_mid_cap, slot_call_cap)
}

struct SlotFacts {
    escaped: BitSet,
    captured: BitSet,
    slot_of: Vec<StackSlot>,
    /// See [`slot_objects`]; empty when `slot_of` says it all.
    object: Vec<StackSlot>,
    fresh: Vec<(Value, u32, Block)>,
    /// Definition numbers when `fresh` is not empty (see `AliasInfo::seq`).
    seq: Vec<(u32, Block)>,
}

/// The slot each value points into, also through dynamic offsets, `select`s
/// and block params, and the slots whose address may be kept: some value
/// that points into them goes where this cannot follow it.
///
/// The slots of the values are a guess (found in a few rounds) that a last
/// walk checks one instruction at a time: an instruction whose operands
/// and result do not fit captures every slot they are said to point into.
/// So a value that points into a slot that is not captured is always known
/// to, and one that is said to point into such a slot does.
///
/// Arithmetic stays inside an object: an address plus an integer that was
/// not made from an address of the same object points into that object or
/// is not dereferenced. Where such an integer could come from (a difference
/// of addresses of two objects, a truncation, ...) counts as a capture.
/// Comparing addresses of two objects does as well: what follows may use
/// one for the other.
fn slot_objects(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>) -> (Vec<StackSlot>, BitSet) {
    const NONE: StackSlot = StackSlot::INVALID;
    let mut obj = vec![NONE; f.values.len()];
    let entry = rpo.first().copied();
    // The slot of the result of an instruction that carries an address.
    #[inline(always)]
    fn carried(f: &Function, obj: &[StackSlot], d: &InstData) -> Option<StackSlot> {
        const NONE: StackSlot = StackSlot::INVALID;
        let of = |v: Value| obj[f.resolve(v).index()];
        Some(match *d {
            InstData::StackAddr { slot, .. } => slot,
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => of(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (of(x), of(y)) {
                (s, NONE) | (NONE, s) => s,
                _ => NONE,
            },
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match (of(x), of(y)) {
                (s, NONE) => s,
                _ => NONE,
            },
            InstData::Select { args: [x, y], .. } if of(x) == of(y) => of(x),
            InstData::Select { .. } => NONE,
            _ => return None,
        })
    }
    for _ in 0..4 {
        let mut again = false;
        for &b in rpo {
            for &i in f.block_insts(b) {
                if let Some(s) = carried(f, &obj, f.inst(i))
                    && s.is_valid()
                {
                    obj[f.first_result(i).index()] = s;
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            f.for_each_dest(t, |bc| {
                if Some(bc.block) == entry {
                    return;
                }
                for (&p, &a) in f.block_params(bc.block).iter().zip(f.list(bc.args)) {
                    let s = obj[f.resolve(a).index()];
                    if s.is_valid() && !obj[p.index()].is_valid() {
                        obj[p.index()] = s;
                        again = true;
                    }
                }
            });
        }
        if !again {
            break;
        }
    }
    let mut captured = BitSet::new(f.slots.len());
    for &b in rpo {
        for &i in f.block_insts(b) {
            let of = |v: Value| obj[f.resolve(v).index()];
            let mut cap = |s: StackSlot| {
                if s.is_valid() {
                    captured.insert(s.index());
                }
            };
            match *f.inst(i) {
                InstData::StackAddr { slot, .. } => {
                    if of(f.first_result(i)) != slot {
                        cap(slot);
                        cap(of(f.first_result(i)));
                    }
                }
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Select { .. } => {
                    // (The result may have been replaced by another value.)
                    let r = obj[f.first_result(i).index()];
                    let expected = carried(f, &obj, f.inst(i)).unwrap_or(NONE);
                    let difference = matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if of(x) == of(y));
                    if r != expected || (!expected.is_valid() && !difference) {
                        cap(r);
                        f.for_each_arg(i, |v| cap(of(v)));
                    }
                    if let InstData::Select { cond, .. } = *f.inst(i) {
                        cap(of(cond));
                    }
                }
                // Two addresses of one object compare by their offsets.
                InstData::Icmp { args: [x, y], .. } if of(x) == of(y) => {}
                InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::LandingPad
            | InstData::Fence { .. }
            | InstData::Trap { .. }
            | InstData::Load { .. }
            | InstData::AtomicLoad { .. } => {}
                InstData::Store { value, .. } | InstData::AtomicStore { value, .. } | InstData::AtomicRmw { value, .. } => cap(of(value)),
                InstData::AtomicCas { expected, replacement, .. } => {
                    cap(of(expected));
                    cap(of(replacement));
                }
                InstData::MemOp { kind, args } => {
                    cap(of(args[2]));
                    if kind == MemOpKind::Set {
                        cap(of(args[1]));
                    }
                }
                InstData::Call { callee, args } if let Some(cx) = cx => {
                    let noreturn = crate::fnattr::ignores_noreturn_call(cx.decls, callee);
                    let s = crate::fnattr::summary_of(cx, callee);
                    for (j, &a) in f.list(args).iter().enumerate() {
                        let sl = of(a);
                        if sl.is_valid() {
                            let safe = noreturn
                                || s.is_some_and(|s| {
                                    s.arg_nocapture(j)
                                        && (!s.arg_null_tested(j) || is_unmodified_slot_addr::<false>(f, a, sl))
                                });
                            if !safe {
                                cap(sl);
                            }
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } if cx.is_some() => {
                    let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                    cap(of(callee));
                    for (j, &a) in f.list(args).iter().enumerate() {
                        let sl = of(a);
                        if sl.is_valid()
                            && (j >= crate::fnattr::MAX_ARGS
                                || abi >> j & 1 == 0
                                || !is_unmodified_slot_addr::<false>(f, a, sl))
                        {
                            cap(sl);
                        }
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                    if let InstData::Brif { cond: v, .. } | InstData::Switch { arg: v, .. } = *f.inst(i) {
                        cap(of(v));
                    }
                    f.for_each_dest(i, |bc| {
                        let ps = f.block_params(bc.block);
                        for (k, &a) in f.list(bc.args).iter().enumerate() {
                            let (s, r) = (of(a), ps.get(k).map_or(NONE, |p| obj[p.index()]));
                            if s != r {
                                cap(s);
                                cap(r);
                            }
                        }
                    });
                }
                _ => f.for_each_arg(i, |v| cap(of(v))),
            }
        }
    }
    (obj, captured)
}

/// The first walk of [`AliasInfo::compute_with_order_cx`]: the slots whose
/// address escapes, those of them that may be kept, the slot each value
/// points into, and the results of allocation calls (with their definition
/// number and block, unsorted). The escaped slots and the slot of a value
/// are the same with and without function attributes (`cx`). Which slots
/// are captured is only worked out with `captures`.
fn slot_facts(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>, captures: bool) -> SlotFacts {
    let mut w = SlotWalk::new(f, cx, Vec::new());
    if w.walks() {
        for &b in rpo {
            w.block_start(f, b);
            for &i in f.block_insts(b) {
                w.inst::<false>(f, rpo, b, i, f.inst(i));
            }
        }
    }
    w.finish(f, rpo, captures)
}

/// The walk of [`slot_facts`], one block and instruction at a time, so that
/// [`AliasInfo::compute_with_order_cx`] can make it along with the others.
struct SlotWalk<'a> {
    cx: Option<&'a crate::PassCtx<'a>>,
    escaped: BitSet,
    captured: BitSet,
    /// Slots that only the arithmetic on their address captured so far, and
    /// those that something else did.
    soft: BitSet,
    slot_of: Vec<StackSlot>,
    fresh: Vec<(Value, u32, Block)>,
    /// The definition numbers (`AliasInfo::seq`), from the first
    /// allocation call on: empty until then.
    seq: Vec<(u32, Block)>,
    has_slots: bool,
    /// Definition number of the instruction at hand: one per block, then
    /// one per instruction (the same count as for `seq`).
    n: u32,
    /// The blocks of the walk started so far.
    walked: usize,
}

impl<'a> SlotWalk<'a> {
    fn new(f: &Function, cx: Option<&'a crate::PassCtx<'a>>, mut slot_of: Vec<StackSlot>) -> SlotWalk<'a> {
        let has_slots = !f.slots.is_empty();
        slot_of.clear();
        if has_slots {
            slot_of.resize(f.values.len(), StackSlot::INVALID);
        }
        SlotWalk {
            cx,
            escaped: BitSet::new(f.slots.len()),
            captured: BitSet::new(f.slots.len()),
            soft: BitSet::new(f.slots.len()),
            slot_of,
            fresh: Vec::new(),
            seq: Vec::new(),
            has_slots,
            n: 0,
            walked: 0,
        }
    }

    /// Whether there is anything to walk for: some slot, or (with function
    /// attributes) allocation calls, whose results still need their
    /// definition numbers for `fresh_apart`.
    #[inline]
    fn walks(&self) -> bool {
        self.has_slots || self.cx.is_some()
    }

    #[inline(always)]
    fn block_start(&mut self, f: &Function, b: Block) {
        self.n += 1;
        self.walked += 1;
        if !self.seq.is_empty() {
            for &p in f.block_params(b) {
                self.seq[p.index()] = (self.n, b);
            }
        }
    }

    /// Fills `seq` for the walk so far, up to instruction `upto` (the one
    /// at hand), when the first allocation call turns up: later
    /// definitions are numbered as they come.
    #[cold]
    fn backfill(f: &Function, rpo: &[Block], walked: usize, upto: Inst, seq: &mut Vec<(u32, Block)>) {
        *seq = vec![(0, Block::INVALID); f.values.len()];
        let mut n = 0u32;
        for &b in &rpo[..walked] {
            n += 1;
            for &p in f.block_params(b) {
                seq[p.index()] = (n, b);
            }
            for &i in f.block_insts(b) {
                n += 1;
                for r in f.inst_results(i) {
                    seq[r.index()] = (n, b);
                }
                if i == upto {
                    return;
                }
            }
        }
    }

    #[inline(always)]
    fn inst<const RESOLVED: bool>(&mut self, f: &Function, rpo: &[Block], b: Block, i: Inst, d: &InstData) {
        self.n += 1;
        let n = self.n;
        if !self.seq.is_empty() {
            for r in f.inst_results(i) {
                self.seq[r.index()] = (n, b);
            }
        }
        if !self.has_slots {
            // No operand can derive from a stack slot.
            if let Some(cx) = self.cx
                && let InstData::Call { callee, .. } = *d
                && f.num_results(i) == 1
                && crate::fnattr::summary_of(cx, callee).is_some_and(|s| s.ret_fresh)
            {
                if self.seq.is_empty() {
                    Self::backfill(f, rpo, self.walked, i, &mut self.seq);
                }
                self.fresh.push((f.first_result(i), n, b));
            }
            return;
        }
        let SlotWalk { cx, escaped, captured, soft, slot_of, fresh, seq, walked, .. } = self;
        let cx = *cx;
        let derived = |slot_of: &[StackSlot], v: Value| -> Option<StackSlot> {
            let s = slot_of[res::<RESOLVED>(f, v).index()];
            s.is_valid().then_some(s)
        };
        let mut esc = |slot_of: &[StackSlot], v: Value| {
            if let Some(s) = derived(slot_of, v) {
                escaped.insert(s.index());
                captured.insert(s.index());
            }
        };
        match *d {
            InstData::Call { callee, args } if cx.is_some() => {
                let cx = cx.unwrap();
                // Nothing of this function runs after a call that
                // does not return: it keeps no pointer that matters.
                // (Unless it unwinds: the cleanup code then runs.)
                let noreturn = crate::fnattr::ignores_noreturn_call(cx.decls, callee);
                let s = crate::fnattr::summary_of(cx, callee);
                if s.is_some_and(|s| s.ret_fresh) && f.num_results(i) == 1 {
                    if seq.is_empty() {
                        Self::backfill(f, rpo, *walked, i, seq);
                    }
                    fresh.push((f.first_result(i), n, b));
                }
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(sl) = derived(slot_of, a) {
                        escaped.insert(sl.index());
                        let safe = noreturn
                            || s.is_some_and(|s| {
                                s.arg_nocapture(j)
                                    && (!s.arg_null_tested(j) || is_unmodified_slot_addr::<RESOLVED>(f, a, sl))
                            });
                        if !safe {
                            captured.insert(sl.index());
                        }
                    }
                }
            }
            InstData::StackAddr { slot, .. } => slot_of[f.first_result(i).index()] = slot,
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } => {
                match (derived(slot_of, x), derived(slot_of, y)) {
                    (Some(s), None) if is_iconst(f, y) => slot_of[f.first_result(i).index()] = s,
                    (None, Some(s)) if matches!(d, InstData::Binary { op: BinaryOp::Iadd, .. }) && is_iconst(f, x) => {
                        slot_of[f.first_result(i).index()] = s
                    }
                    (sx, sy) => {
                        for s in sx.into_iter().chain(sy) {
                            escaped.insert(s.index());
                            soft.insert(s.index());
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } if cx.is_some() => {
                // The ABI alone says what the return slot and
                // by-reference values are used for.
                let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                esc(slot_of, callee);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(sl) = derived(slot_of, a) {
                        escaped.insert(sl.index());
                        if j >= crate::fnattr::MAX_ARGS
                            || abi >> j & 1 == 0
                            || !is_unmodified_slot_addr::<RESOLVED>(f, a, sl)
                        {
                            captured.insert(sl.index());
                        }
                    }
                }
            }
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::LandingPad
            | InstData::Fence { .. }
            | InstData::Trap { .. }
            | InstData::Load { .. }
            | InstData::AtomicLoad { .. } => {}
            InstData::Store { value, .. } | InstData::AtomicStore { value, .. } => esc(slot_of, value),
            InstData::AtomicRmw { value, .. } => esc(slot_of, value),
            InstData::AtomicCas { expected, replacement, .. } => {
                esc(slot_of, expected);
                esc(slot_of, replacement);
            }
            InstData::MemOp { args, .. } => esc(slot_of, args[2]),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                if let Some(s) = derived(slot_of, arg) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
            }
            InstData::Unary { arg, .. } => esc(slot_of, arg),
            InstData::Icmp { args: [a, b2], .. } => {
                if let Some(s) = derived(slot_of, a) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
                if let Some(s) = derived(slot_of, b2) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
            }
            InstData::Binary { args: [a, b2], .. } | InstData::Overflow { args: [a, b2], .. } => {
                esc(slot_of, a);
                esc(slot_of, b2);
            }
            InstData::Select { cond, args: [a, b2] } => {
                for v in [cond, a, b2] {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
            }
            InstData::Jump { dest } => {
                for &v in f.list(dest.args) {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if let Some(s) = derived(slot_of, cond) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
                for &v in f.list(then_dest.args) {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
                for &v in f.list(else_dest.args) {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
            }
            InstData::Return { args } => {
                for &v in f.list(args) {
                    esc(slot_of, v);
                }
            }
            InstData::Switch { .. } | InstData::Invoke { .. } => f.for_each_arg(i, |v| {
                if let Some(s) = derived(slot_of, v) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
            }),
            _ => f.for_each_arg(i, |v| esc(slot_of, v)),
        }
    }

    fn finish(self, f: &Function, rpo: &[Block], captures: bool) -> SlotFacts {
        let SlotWalk { cx, escaped, mut captured, soft, slot_of, fresh, seq, .. } = self;
        // Where the arithmetic is all there is, follow its results.
        let mut object = Vec::new();
        if captures && !f.slots.is_empty() && soft.iter().any(|s| !captured.contains(s)) {
            (object, captured) = slot_objects(f, rpo, cx);
        }
        SlotFacts { escaped, captured, slot_of, object, fresh, seq }
    }
}


/// Per-function alias facts.
#[derive(PartialEq)]
pub struct AliasInfo {
    pub(crate) ptr_32: bool,
    /// Slots whose address escapes: it is used as something else than the
    /// address of a load/store/memop of this function.
    pub escaped: BitSet,
    /// The escaped slots whose address may be kept somewhere. An escaped
    /// slot that is not captured only had its address passed to `nocapture`
    /// parameters ([`crate::fnattr`]): besides this function's own
    /// loads/stores, only those calls access it, while they run.
    captured: BitSet,
    /// For each value: the slot it points into (if derived from `stack_addr`
    /// through constant offsets).
    pub slot_of: Vec<StackSlot>,
    /// Like `slot_of`, through dynamic offsets and joins as well; empty if
    /// that adds nothing (see [`slot_objects`]).
    object: Vec<StackSlot>,
    /// Bounded dynamic addresses (see [`SpanWalk`]).
    spans: Spans,
    /// `noalias` param root of each value (see [`RootWalk`]).
    root: Vec<u32>,
    /// Per value, the `noalias` params it may be computed from (directly or
    /// after a capture), and the params captured anywhere in the function
    /// (see [`TaintWalk`]); the bit of a param is its position in `noalias_args`.
    taint: Vec<u32>,
    kept: u32,
    leaked: u32,
    /// When `kept != 0`: sorted `(call_inst, pre_call_capture_mask)` for every
    /// reachable call instruction.
    call_cap: Vec<(Inst, u32)>,
    /// Bit of each `noalias` param in `taint`, by param index.
    root_bit: Vec<(u32, u32)>,
    /// Flow-sensitive capture tracking for captured stack slots (up to 32):
    /// sorted `(slot, bit)`, per-value taint, per-block `(entry_cap, exit_cap)`,
    /// sorted pre-inst masks in first-capture blocks, and sorted per-call
    /// pre-capture masks.
    slot_cap_bit: Vec<(StackSlot, u32)>,
    slot_taint: Vec<u32>,
    slot_block_cap: Vec<(u32, u32)>,
    slot_mid_cap: Vec<(Inst, u32)>,
    slot_call_cap: Vec<(Inst, u32)>,
    /// Results of allocation calls ([`crate::fnattr::Summary::ret_fresh`]),
    /// sorted, with their definition number and block.
    fresh: Vec<(Value, u32, Block)>,
    /// Per value, when the function allocates: a number that grows along
    /// the walk (0: not seen) and the defining block.
    seq: Vec<(u32, Block)>,
    entry: Block,
    /// Lower-bound address facts (see [`lower_bounds`]): empty unless
    /// asked for by [`Self::compute_with_lower_bounds`] on a function with
    /// a loop pointer, or by `FORGE_ALIAS_LB_EAGER=1`.
    lb: LowerBounds,
}

/// Recycle the buffers once the last internal user lets go of the facts.
#[derive(Clone)]
pub(crate) struct SharedAlias(std::rc::Rc<AliasInfo>);

impl std::ops::Deref for SharedAlias {
    type Target = AliasInfo;

    fn deref(&self) -> &AliasInfo {
        &self.0
    }
}

impl Drop for SharedAlias {
    fn drop(&mut self) {
        if let Some(facts) = std::rc::Rc::get_mut(&mut self.0) {
            facts.recycle();
        }
    }
}

impl AliasInfo {
    fn recycle(&mut self) {
        let _ = ALIAS_SCRATCH.try_with(|s| {
            if let Ok(mut sc) = s.try_borrow_mut() {
                if self.slot_of.capacity() > sc.slot_of.capacity() && self.slot_of.capacity() <= 65536 {
                    sc.slot_of = std::mem::take(&mut self.slot_of);
                }
                if self.root.capacity() > sc.root.capacity() && self.root.capacity() <= 65536 {
                    sc.root = std::mem::take(&mut self.root);
                }
                if self.taint.capacity() > sc.taint.capacity() && self.taint.capacity() <= 65536 {
                    sc.taint = std::mem::take(&mut self.taint);
                }
                if self.slot_taint.capacity() > sc.slot_taint.capacity() && self.slot_taint.capacity() <= 65536 {
                    sc.slot_taint = std::mem::take(&mut self.slot_taint);
                }
                if self.spans.capacity() > sc.spans.capacity() && self.spans.capacity() <= 4096 {
                    sc.spans = std::mem::take(&mut self.spans);
                }
            }
        });
    }
}

thread_local! {
    /// The facts (with function attributes) of the function the pipeline
    /// is running on this thread, while they hold: `None` unless one of
    /// the [`SHARING`] passes is running as a step of [`crate::run_passes`]
    /// (or has just run and reported no change), `Some(None)` when none
    /// of them has computed the facts since the function last changed.
    static SHARED: std::cell::RefCell<Option<Option<SharedAlias>>> = const { std::cell::RefCell::new(None) };
}

/// The passes that leave the function as it was when they report no change
/// (as far as the facts can tell: `cse` says when it does not, see
/// [`forget_shared`]), so that the facts one of them computed still hold
/// for the next one ([`AliasInfo::shared`]). They run in a row in the
/// pipelines.
pub(crate) const SHARING: &[&str] = &["cse", "memcpyopt", "dse"];

/// [`crate::run_passes`] says what its next step is, and when a step has
/// changed the function (`false`): the facts are kept from one [`SHARING`]
/// step to the next one only. A pass that another pass runs on its own
/// (`run_pass`) is no such step, and shares nothing.
pub(crate) fn share(on: bool) {
    SHARED.with(|c| {
        let mut c = c.borrow_mut();
        if !on {
            *c = None;
        } else if c.is_none() {
            *c = Some(None);
        }
    });
}

/// Forgets the shared facts: for a [`SHARING`] pass that changes the
/// function in a way it does not report, and that the facts depend on.
pub(crate) fn forget_shared() {
    SHARED.with(|c| {
        if let Some(slot) = &mut *c.borrow_mut() {
            *slot = None;
        }
    });
}

impl AliasInfo {
    /// [`Self::compute_with_order_cx`] with the attributes of `cx`, for one
    /// of the [`SHARING`] passes: the facts the pass before it computed, if
    /// the function has not changed since. `untouched` says that the
    /// calling pass has not changed the function yet either.
    /// (`FORGE_VERIFY_EACH_PASS=1` checks that what is handed out is what a
    /// fresh computation returns.)
    pub fn shared(f: &Function, rpo: &[Block], cx: &crate::PassCtx, untouched: bool) -> std::rc::Rc<AliasInfo> {
        Self::shared_recycled(f, rpo, cx, untouched).0.clone()
    }

    pub(crate) fn shared_recycled(f: &Function, rpo: &[Block], cx: &crate::PassCtx, untouched: bool) -> SharedAlias {
        SHARED.with(|c| {
            let mut c = c.borrow_mut();
            if !untouched {
                if let Some(slot) = &mut *c {
                    *slot = None;
                }
                return SharedAlias(std::rc::Rc::new(Self::compute_with_order_cx(f, rpo, Some(cx))));
            }
            if let Some(Some(a)) = &*c {
                if crate::options().verify_each {
                    assert!(**a == Self::compute_lb::<false>(f, rpo, Some(cx), false), "forge-opt: stale shared alias facts of {}", f.name);
                }
                return a.clone();
            }
            let a = SharedAlias(std::rc::Rc::new(Self::compute_with_order_cx(f, rpo, Some(cx))));
            if let Some(slot) = &mut *c {
                *slot = Some(a.clone());
            }
            a
        })
    }

    pub fn compute(f: &Function) -> AliasInfo {
        let ana = crate::util::analyses_rpo(f);
        Self::compute_with_order(f, ana.rpo())
    }

    /// The slots whose address escapes and the slot each value points
    /// into (`escaped` and `slot_of` of [`Self::compute`], with or without
    /// function attributes), for a pass that asks nothing else.
    pub fn slots(f: &Function) -> (BitSet, Vec<StackSlot>) {
        let ana = crate::util::analyses_rpo(f);
        let SlotFacts { escaped, slot_of, .. } = slot_facts(f, ana.rpo(), None, false);
        (escaped, slot_of)
    }

    /// [`Self::slots`] and what [`Self::is_private`] and
    /// [`Self::private_slot_of`] say in [`Self::compute_cx`]: the same facts
    /// from the slot walk alone, for a pass that asks nothing else when no
    /// shared facts are at hand. All the others are missing.
    pub(crate) fn slots_captured(f: &Function, cx: &crate::PassCtx) -> SharedAlias {
        let ana = crate::util::analyses_rpo(f);
        let SlotFacts { escaped, captured, slot_of, object, .. } =
            slot_facts(f, ana.rpo(), Some(cx).filter(|c| c.attrs.is_some()), true);
        if crate::options().verify_each {
            let full = Self::compute_with_order_cx(f, ana.rpo(), Some(cx));
            assert!(
                full.escaped == escaped && full.captured == captured && full.slot_of == slot_of && full.object == object,
                "forge-opt: slot walk facts differ from the alias facts of {}",
                f.name
            );
        }
        SharedAlias(std::rc::Rc::new(AliasInfo {
            ptr_32: f.ptr_32,
            escaped,
            captured,
            slot_of,
            object,
            spans: Spans::default(),
            root: Vec::new(),
            taint: Vec::new(),
            kept: u32::MAX,
            leaked: u32::MAX,
            call_cap: Vec::new(),
            root_bit: Vec::new(),
            slot_cap_bit: Vec::new(),
            slot_taint: Vec::new(),
            slot_block_cap: Vec::new(),
            slot_mid_cap: Vec::new(),
            slot_call_cap: Vec::new(),
            fresh: Vec::new(),
            seq: Vec::new(),
            entry: ana.rpo().first().copied().unwrap_or(Block::INVALID),
            lb: LowerBounds::default(),
        }))
    }

    /// Reuse the slot subset of a preceding pass's alias facts until the
    /// first mutation. Unlike capture and freshness, these facts do not
    /// depend on callee summaries.
    pub(crate) fn shared_slots(f: &Function, untouched: bool) -> (BitSet, Vec<StackSlot>) {
        if untouched && let Some(facts) = SHARED.with_borrow(|s| s.as_ref().and_then(Clone::clone)) {
            let slots = (facts.escaped.clone(), facts.slot_of.clone());
            if crate::options().verify_each { assert!(slots == Self::slots(f)); }
            return slots;
        }
        Self::slots(f)
    }

    /// Borrow a cached `AliasInfo` if available and `untouched`, without cloning.
    pub(crate) fn try_shared(f: &Function, untouched: bool) -> Option<SharedAlias> {
        if !untouched {
            return None;
        }
        let facts = SHARED.with_borrow(|s| s.as_ref().and_then(Clone::clone))?;
        if crate::options().verify_each {
            assert!((&facts.escaped, &facts.slot_of) == {
                let s = Self::slots(f);
                assert!(facts.escaped == s.0 && facts.slot_of == s.1);
                (&facts.escaped, &facts.slot_of)
            });
        }
        Some(facts)
    }

    /// [`Self::compute`] with the function attributes of `cx`.
    pub fn compute_cx(f: &Function, cx: &crate::PassCtx) -> AliasInfo {
        let ana = crate::util::analyses_rpo(f);
        Self::compute_with_order_cx(f, ana.rpo(), Some(cx))
    }

    /// `order` must list every reachable block with dominators first (RPO).
    pub fn compute_with_order(f: &Function, rpo: &[Block]) -> AliasInfo {
        Self::compute_with_order_cx(f, rpo, None)
    }

    pub fn compute_with_order_cx(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>) -> AliasInfo {
        Self::compute_dispatch(f, rpo, cx, false)
    }

    /// [`Self::compute_cx`] with the lower bounds of loop pointers (see
    /// [`lower_bounds`]), for LICM: they keep a load of `v[0]` apart from
    /// the stores of a loop over `v[1..]`. Other passes go without them:
    /// they never changed what those passes do, and cost a third of the
    /// analysis (`FORGE_ALIAS_LB_EAGER=1` computes them for every pass).
    pub fn compute_with_lower_bounds(f: &Function, cx: &crate::PassCtx) -> AliasInfo {
        let ana = crate::util::analyses_rpo(f);
        Self::compute_with_lower_bounds_rpo(f, ana.rpo(), cx)
    }

    pub fn compute_with_lower_bounds_rpo(f: &Function, rpo: &[Block], cx: &crate::PassCtx) -> AliasInfo {
        let lb = crate::options().alias_lb_eager || has_loop_pointer(f, rpo);
        Self::compute_dispatch(f, rpo, Some(cx), lb)
    }

    fn compute_dispatch(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>, lb: bool) -> AliasInfo {
        if crate::util::pipe_operands_resolved(f) || !f.has_aliases() {
            let res = Self::compute_lb::<true>(f, rpo, cx, lb);
            if crate::options().verify_each {
                assert!(res == Self::compute_lb::<false>(f, rpo, cx, lb), "forge-opt: resolved alias fast path diverged in {}", f.name);
            }
            res
        } else {
            Self::compute_lb::<false>(f, rpo, cx, lb)
        }
    }

    fn compute_lb<const RESOLVED: bool>(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>, lb: bool) -> AliasInfo {
        let cx = cx.filter(|c| c.attrs.is_some());
        let mut scratch = ALIAS_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
        // The first walks of `slot_facts`, `RootWalk`, and `SpanWalk` are made
        // as one: each instruction is read once. `TaintWalk` runs after
        // `RootWalk` finishes so it can distinguish clean pointer addresses and
        // same-root equalities from bit-extraction / table-lookup leaks.
        let mut slots = SlotWalk::new(f, cx, std::mem::take(&mut scratch.slot_of));
        let slot_walk = slots.walks();
        let has_slots = slots.has_slots;
        let mut roots = RootWalk::new(f, std::mem::take(&mut scratch.root));
        let mut span = SpanWalk::new(
            f,
            rpo,
            std::mem::take(&mut scratch.spans),
            std::mem::take(&mut scratch.span_edges),
            std::mem::take(&mut scratch.joined_state),
            std::mem::take(&mut scratch.joined_val),
            std::mem::take(&mut scratch.joined_dirty),
            std::mem::take(&mut scratch.guard_ub),
            std::mem::take(&mut scratch.guard_preds),
        );
        let has_span_edges = !span.edges.is_empty();
        let has_span_block_start = has_span_edges || !span.guard_ub.is_empty();
        let mut addsub = std::mem::take(&mut scratch.addsub);
        addsub.clear();
        if !has_slots && roots.is_err() {
            for &b in rpo {
                if slot_walk {
                    slots.block_start(f, b);
                }
                if has_span_block_start {
                    span.block_start(f, b);
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    if slot_walk {
                        if !slots.seq.is_empty() || matches!(*d, InstData::Call { .. }) {
                            slots.inst::<RESOLVED>(f, rpo, b, i, d);
                        } else {
                            slots.n += 1;
                        }
                    }
                    if matches!(*d, InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Select { .. }) {
                        if !matches!(*d, InstData::Select { .. }) {
                            addsub.push(i);
                        }
                        span.inst(f, i, d);
                    }
                }
                if has_span_edges
                    && let Some(t) = f.terminator(b)
                {
                    match *f.inst(t) {
                        InstData::Jump { dest } => span.edge_dest(f, dest),
                        InstData::Brif { then_dest, else_dest, .. } => {
                            span.edge_dest(f, then_dest);
                            span.edge_dest(f, else_dest);
                        }
                        InstData::Invoke { normal, unwind, .. } => {
                            span.edge_dest(f, normal);
                            span.edge_dest(f, unwind);
                        }
                        InstData::Switch { table, .. } => {
                            let sw = &f.switches[table.index()];
                            for &(_, bc) in &sw.cases {
                                span.edge_dest(f, bc);
                            }
                            span.edge_dest(f, sw.default);
                        }
                        _ => {}
                    }
                }
            }
        } else {
            for &b in rpo {
                if slot_walk {
                    slots.block_start(f, b);
                }
                if has_span_block_start {
                    span.block_start(f, b);
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    // Fast skip for instructions ignored by all three walks (except
                    // slot numbering when `seq` is active).
                    if matches!(
                        *d,
                        InstData::Iconst { .. }
                            | InstData::Fconst { .. }
                            | InstData::Vconst { .. }
                            | InstData::SymbolAddr { .. }
                            | InstData::TlsAddr { .. }
                            | InstData::VariadicStart
                            | InstData::Fence { .. }
                            | InstData::Trap { .. }
                            | InstData::Fcmp { .. }
                            | InstData::Load { .. }
                            | InstData::AtomicLoad { .. }
                            | InstData::LandingPad
                    ) {
                        if slot_walk {
                            slots.n += 1;
                            if !slots.seq.is_empty() {
                                let n = slots.n;
                                for r in f.inst_results(i) {
                                    slots.seq[r.index()] = (n, b);
                                }
                            }
                        }
                        continue;
                    }
                    if slot_walk {
                        if has_slots || !slots.seq.is_empty() || matches!(*d, InstData::Call { .. }) {
                            slots.inst::<RESOLVED>(f, rpo, b, i, d);
                        } else {
                            slots.n += 1;
                        }
                    }
                    if let Ok(r) = &mut roots
                        && matches!(
                            *d,
                            InstData::StackAddr { .. }
                                | InstData::Unary { op: UnaryOp::NonNull, .. }
                                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                                | InstData::Select { .. }
                        )
                    {
                        r.inst::<RESOLVED>(f, i, d);
                    }
                    if matches!(*d, InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Select { .. }) {
                        if !matches!(*d, InstData::Select { .. }) {
                            addsub.push(i);
                        }
                        span.inst(f, i, d);
                    }
                }
                if (roots.is_ok() || has_span_edges)
                    && let Some(t) = f.terminator(b)
                {
                    macro_rules! do_edge {
                        ($bc:expr) => {{
                            if let Ok(r) = &mut roots {
                                r.edge_dest::<RESOLVED>(f, $bc);
                            }
                            if has_span_edges {
                                span.edge_dest(f, $bc);
                            }
                        }};
                    }
                    match *f.inst(t) {
                        InstData::Jump { dest } => do_edge!(dest),
                        InstData::Brif { then_dest, else_dest, .. } => {
                            do_edge!(then_dest);
                            do_edge!(else_dest);
                        }
                        InstData::Invoke { normal, unwind, .. } => {
                            do_edge!(normal);
                            do_edge!(unwind);
                        }
                        InstData::Switch { table, .. } => {
                            let sw = &f.switches[table.index()];
                            for &(_, bc) in &sw.cases {
                                do_edge!(bc);
                            }
                            do_edge!(sw.default);
                        }
                        _ => {}
                    }
                }
            }
        }
        let SlotFacts { escaped, captured, slot_of, object, mut fresh, seq } = slots.finish(f, rpo, true);
        // (Definition numbers, only if they will be asked for: `seq` is
        // empty otherwise.)
        fresh.sort_unstable_by_key(|x| x.0);
        let mut root = match roots {
            Ok(w) => w.finish::<RESOLVED>(f, rpo),
            Err(root) => root,
        };
        let root_bit: Vec<(u32, u32)> =
            if f.noalias_args.is_empty() { Vec::new() } else { f.noalias_args.iter().take(32).enumerate().map(|(k, &i)| (i, 1u32 << k)).collect() };
        let (mut taint, mut kept, mut leaked, mut call_cap, mut taint_seen, mut taint_entry_cap) = if root_bit.is_empty() {
            scratch.taint.clear();
            (
                std::mem::take(&mut scratch.taint),
                u32::MAX,
                u32::MAX,
                Vec::new(),
                std::mem::take(&mut scratch.taint_seen),
                std::mem::take(&mut scratch.taint_entry_cap),
            )
        } else {
            TaintWalk::compute::<RESOLVED>(
                f,
                rpo,
                cx,
                &root,
                &root_bit,
                std::mem::take(&mut scratch.taint),
                std::mem::take(&mut scratch.taint_seen),
                std::mem::take(&mut scratch.taint_entry_cap),
            )
        };
        let root_bit = if taint.is_empty() { Vec::new() } else { root_bit };
        let (slot_cap_bit, slot_taint, slot_leaked, slot_block_cap, slot_mid_cap, slot_call_cap, slot_entry_cap) = if !captured.is_empty() {
            compute_slot_flow::<RESOLVED>(
                f,
                rpo,
                cx,
                &captured,
                &root,
                std::mem::take(&mut scratch.slot_taint),
                std::mem::take(&mut scratch.slot_entry_cap),
                &mut taint_seen,
            )
        } else {
            let mut st = std::mem::take(&mut scratch.slot_taint);
            st.clear();
            (Vec::new(), st, 0, Vec::new(), Vec::new(), Vec::new(), std::mem::take(&mut scratch.slot_entry_cap))
        };
        let mut root_changed = sanitize_roots_with_taint::<RESOLVED>(
            f,
            rpo,
            &addsub,
            &mut root,
            &taint,
            &root_bit,
            leaked,
            &captured,
            &slot_taint,
            &slot_cap_bit,
            slot_leaked,
        );
        // If sanitizing disqualified any `noalias` root (e.g. `p + (p & mask)`),
        // recompute `TaintWalk` so comparisons/accesses using that value are no
        // longer treated as clean `noalias` roots.
        let mut refine = 0;
        while root_changed && !root_bit.is_empty() && !taint.is_empty() {
            refine += 1;
            if refine > 4 {
                taint.clear();
                kept = u32::MAX;
                leaked = u32::MAX;
                call_cap.clear();
                break;
            }
            (taint, kept, leaked, call_cap, taint_seen, taint_entry_cap) =
                TaintWalk::compute::<RESOLVED>(f, rpo, cx, &root, &root_bit, taint, taint_seen, taint_entry_cap);
            root_changed = sanitize_roots_with_taint::<RESOLVED>(
                f,
                rpo,
                &addsub,
                &mut root,
                &taint,
                &root_bit,
                leaked,
                &captured,
                &slot_taint,
                &slot_cap_bit,
                slot_leaked,
            );
        }
        let lb = if lb || crate::options().alias_lb_eager { lower_bounds(f, rpo) } else { LowerBounds::default() };
        let SpanWalk { spans, edges: span_edges, joined_state, joined_val, joined_dirty, guard_ub, guard_preds, .. } = span;
        scratch.taint_seen = taint_seen;
        scratch.taint_entry_cap = taint_entry_cap;
        scratch.slot_entry_cap = slot_entry_cap;
        scratch.span_edges = span_edges;
        scratch.joined_state = joined_state;
        scratch.joined_val = joined_val;
        scratch.joined_dirty = joined_dirty;
        scratch.guard_ub = guard_ub;
        scratch.guard_preds = guard_preds;
        scratch.addsub = addsub;
        if scratch.taint_seen.capacity() <= 1 << 16
            && scratch.addsub.capacity() <= 1 << 16
            && scratch.taint_entry_cap.capacity() <= 1 << 16
            && scratch.slot_entry_cap.capacity() <= 1 << 16
            && scratch.span_edges.capacity() <= 1 << 16
            && scratch.joined_state.capacity() <= 1 << 16
            && scratch.joined_dirty.capacity() <= 1 << 16
            && scratch.joined_val.capacity() <= 1 << 14
            && scratch.guard_ub.capacity() <= 1 << 14
            && scratch.guard_preds.capacity() <= 1 << 16
        {
            let _ = ALIAS_SCRATCH.try_with(|s| *s.borrow_mut() = scratch);
        }
        AliasInfo {
            ptr_32: f.ptr_32,
            escaped,
            captured,
            slot_of,
            object,
            spans,
            root,
            taint,
            kept,
            leaked,
            call_cap,
            root_bit,
            slot_cap_bit,
            slot_taint,
            slot_block_cap,
            slot_mid_cap,
            slot_call_cap,
            fresh,
            seq,
            entry: rpo.first().copied().unwrap_or(Block::INVALID),
            lb,
        }
    }

    /// A base that only this function can access (non-escaping slot).
    #[inline]
    pub fn is_local(&self, base: Base) -> bool {
        matches!(base, Base::Slot(s) if !self.escaped.contains(s.index()))
    }

    /// Whether the address of `s` may be kept somewhere (stored, returned or
    /// passed to a call that is not `nocapture`).
    #[inline]
    pub(crate) fn is_captured(&self, s: StackSlot) -> bool {
        self.captured.contains(s.index())
    }

    /// The slot `v` points into, if it is not captured: every value that
    /// points into it is known to. `Err` if `v` was made after the analysis
    /// and could point into such a slot.
    #[inline]
    fn private_object(&self, v: Value) -> Result<Option<StackSlot>, ()> {
        if self.object.is_empty() {
            return Ok(None);
        }
        match self.object.get(v.index()) {
            Some(&s) => Ok(Some(s).filter(|s| s.is_valid() && !self.captured.contains(s.index()))),
            None => Err(()),
        }
    }

    /// The slots the address `v` may point into, among those that are not
    /// captured: none, one, or (`Err`) any.
    pub(crate) fn private_slot_of(&self, f: &Function, v: Value) -> Result<Option<StackSlot>, ()> {
        let v = f.resolve(v);
        match self.slot_of.get(v.index()) {
            Some(&s) if s.is_valid() => Ok(Some(s)),
            _ => self.private_object(v),
        }
    }

    /// `a` and `b` are apart by the bounds of their offsets from one base.
    fn span_apart(&self, a: &Loc, b: &Loc) -> bool {
        if self.spans.is_empty() || a.size == u64::MAX || b.size == u64::MAX {
            return false;
        }
        let span = |l: &Loc| match l.base {
            Base::Val(v) => self.spans.get(&v).copied().unwrap_or((l.base, 0, 0)),
            _ => (l.base, 0, 0),
        };
        let ((ba, alo, ahi), (bb, blo, bhi)) = (span(a), span(b));
        if ba != bb || ba == Base::Unknown {
            return false;
        }
        // Far from the width of an address, so that nothing wraps.
        let max = max_span(self.ptr_32) as u64;
        let small = |l: &Loc| l.off.unsigned_abs() <= max && l.size <= max;
        small(a)
            && small(b)
            && (ahi + a.off + a.size as i64 <= blo + b.off || bhi + b.off + b.size as i64 <= alo + a.off)
    }

    /// The access `a` of slot `s` is before whatever is accessed as `b`
    /// based on `v`, by the lower bounds of [`lower_bounds`].
    fn slot_lb_apart(&self, s: StackSlot, a: &Loc, v: Value, b: &Loc) -> bool {
        if a.size == u64::MAX || b.size == u64::MAX || !self.lb_window(a, b) {
            return false;
        }
        let Some(&w) = self.lb.walk.get(v.index()) else { return false };
        let (r, o) = if w.0.is_valid() { (w.0, w.1) } else { (v, 0) };
        let (r, o) = match self.lb.iv.get(&r) {
            Some(&(root, lo)) => match lo.checked_add(o) {
                Some(sum) => (root, sum),
                None => return false,
            },
            None => (r, o),
        };
        let max = max_span(self.ptr_32) as u64;
        self.lb.slots.get(&r).is_some_and(|&(rs, ro)| {
            rs == s
                && ro.unsigned_abs() <= max
                && i128::from(ro) + i128::from(o) + i128::from(b.off) >= i128::from(a.off) + i128::from(a.size)
        })
    }

    pub fn may_alias(&self, a: &Loc, b: &Loc) -> bool {
        use Base::*;
        if a.base != b.base {
            // Two stack slots, two symbols or two thread-locals, or a slot
            // and a symbol or thread-local: apart, whatever else is known
            // (the answer of the arms below, without the lookups first).
            if matches!(
                (a.base, b.base),
                (Slot(_), Slot(_) | Sym(_) | Tls(_)) | (Sym(_) | Tls(_), Slot(_)) | (Sym(_), Sym(_)) | (Tls(_), Tls(_))
            ) {
                return false;
            }
            if self.span_apart(a, b) {
                return false;
            }
            if !self.object.is_empty()
                && let Some(answer) = self.objects_alias(a, b)
            {
                return answer;
            }
        }
        match (a.base, b.base) {
            (Unknown, _) | (_, Unknown) => true,
            (Slot(x), Slot(y)) => x == y && a.overlaps(b, self.ptr_32),
            (Slot(s), Val(v)) if self.slot_lb_apart(s, a, v, b) => false,
            (Val(v), Slot(s)) if self.slot_lb_apart(s, b, v, a) => false,
            (Slot(s), Val(v)) | (Val(v), Slot(s)) => {
                let rv = self.root_of(v);
                !(rv < ROOT_MIXED && rv != (ROOT_SLOT_BASE | s.index() as u32))
                    && self.captured.contains(s.index())
                    && self.fresh_of(v).is_none()
                    && self.private_root(v) == 0
            }
            (Slot(_), _) | (_, Slot(_)) => false,
            (Sym(x), Sym(y)) => x == y && a.overlaps(b, self.ptr_32),
            (Tls(x), Tls(y)) => x == y && a.overlaps(b, self.ptr_32),
            (Val(x), Val(y)) => {
                if x != y {
                    // Derived from two different noalias params: disjoint.
                    let (rx, ry) = (self.root_of(x), self.root_of(y));
                    !(rx < ROOT_MIXED && ry < ROOT_MIXED && rx != ry)
                        && !self.fresh_apart(x, y)
                        && !self.fresh_apart(y, x)
                        && !self.root_apart(x, y)
                        && !self.root_apart(y, x)
                        && !self.lb_apart(x, a, y, b)
                } else {
                    a.overlaps(b, self.ptr_32)
                }
            }
            // A new allocation is no global or thread-local, and neither is
            // what a cleanly derived `noalias` param or local stack slot points to.
            (Val(v), _) | (_, Val(v)) => {
                self.fresh_of(v).is_none() && self.private_root(v) == 0 && self.slot_root_of(v).is_none()
            }
            _ => true,
        }
    }

    /// What the objects of two accesses with different bases say: `None` if
    /// neither is known to be in a slot that is not captured.
    fn objects_alias(&self, a: &Loc, b: &Loc) -> Option<bool> {
        use Base::*;
        let object = |l: &Loc| match l.base {
            Val(v) => self.private_object(v),
            Slot(s) if !self.captured.contains(s.index()) => Ok(Some(s)),
            _ => Ok(None),
        };
        if a.base == Unknown || b.base == Unknown {
            return None;
        }
        match (object(a), object(b)) {
            (Ok(None), Ok(None)) => None,
            (Ok(Some(x)), Ok(Some(y))) if x == y => Some(match (a.base, b.base) {
                (Slot(s), Val(v)) => !self.slot_lb_apart(s, a, v, b),
                (Val(v), Slot(s)) => !self.slot_lb_apart(s, b, v, a),
                (Val(x), Val(y)) => !self.lb_apart(x, a, y, b),
                _ => true,
            }),
            (Ok(_), Ok(_)) => Some(false),
            // Made after the analysis: it could point into any of them.
            (Err(()), Ok(None)) | (Ok(None), Err(())) => None,
            _ => Some(true),
        }
    }

    /// `a` (based on `x`) and `b` (based on `y`) are apart by the lower
    /// bounds of [`lower_bounds`]: over a common root, one access is exact
    /// and the other one starts at or past its end.
    /// Both accesses are within the non-wrapping window for the address width.
    fn lb_window(&self, a: &Loc, b: &Loc) -> bool {
        let max = max_span(self.ptr_32) as u64;
        let small = |l: &Loc| l.off.unsigned_abs() <= max && l.size <= max;
        small(a) && small(b)
    }

    fn lb_apart(&self, x: Value, a: &Loc, y: Value, b: &Loc) -> bool {
        if self.lb.walk.is_empty() || a.size == u64::MAX || b.size == u64::MAX || !self.lb_window(a, b) {
            return false;
        }
        let cands = |v: Value| -> SmallVec<[(Value, i64, bool); 3]> {
            let mut c: SmallVec<[(Value, i64, bool); 3]> = SmallVec::new();
            c.push((v, 0, true));
            // (Values made after the analysis have no facts.)
            let w = self.lb.walk.get(v.index()).copied().unwrap_or((Value::INVALID, 0, true));
            let (r, o) = if w.0.is_valid() { (w.0, w.1) } else { (v, 0) };
            if r != v {
                c.push(w);
            }
            if let Some(&(root, lo)) = self.lb.iv.get(&r)
                && let Some(sum) = lo.checked_add(o)
            {
                c.push((root, sum, false));
            }
            c
        };
        let (cx, cy) = (cands(x), cands(y));
        for &(rx, ox, ex) in &cx {
            for &(ry, oy, ey) in &cy {
                if rx != ry {
                    continue;
                }
                let a0 = ox as i128 + a.off as i128;
                let b0 = oy as i128 + b.off as i128;
                if (ex && b0 >= a0 + a.size as i128) || (ey && a0 >= b0 + b.size as i128) {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn fresh_of(&self, v: Value) -> Option<(u32, Block)> {
        if self.fresh.is_empty() {
            return None;
        }
        self.fresh.binary_search_by_key(&v, |x| x.0).ok().map(|k| (self.fresh[k].1, self.fresh[k].2))
    }

    /// `x` is the result of an allocation call and `y` cannot point into
    /// that object: `y` is the result of another allocation call, or it was
    /// computed before `x` on every path (in the entry block or earlier in
    /// the same block), when the object did not exist yet. A pointer into
    /// an object the same call made earlier (in a loop) is a pointer into
    /// another object.
    fn fresh_apart(&self, x: Value, y: Value) -> bool {
        let Some((nx, bx)) = self.fresh_of(x) else { return false };
        if self.fresh_of(y).is_some() {
            return true;
        }
        match self.seq.get(y.index()) {
            Some(&(ny, by)) => ny != 0 && ny < nx && (by == self.entry || by == bx),
            None => false,
        }
    }

    /// The bit of the `noalias` param `v` is cleanly derived from by pointer
    /// arithmetic (with no offset tainted by that param). 0 otherwise.
    #[inline]
    fn private_root(&self, v: Value) -> u32 {
        if self.taint.is_empty() {
            return 0;
        }
        let r = self.root_of(v);
        if r >= ROOT_SLOT_BASE {
            return 0;
        }
        match self.root_bit.iter().find(|x| x.0 == r) {
            Some(&(_, bit)) => bit,
            None => 0,
        }
    }

    /// The local stack slot `v` is cleanly derived from by pointer arithmetic
    /// (with no offset tainted by that slot).
    #[inline]
    fn slot_root_of(&self, v: Value) -> Option<StackSlot> {
        let r = self.root_of(v);
        (ROOT_SLOT_BASE..ROOT_MIXED).contains(&r).then(|| StackSlot::new((r & !ROOT_SLOT_BASE) as usize))
    }

    /// `x` is cleanly based on a `noalias` param, and `y` is neither computed
    /// from that param nor loaded/returned after a capture of it (nor could its
    /// bits have been reconstructed after a control-flow leak).
    #[inline]
    fn root_apart(&self, x: Value, y: Value) -> bool {
        let bit = self.private_root(x);
        bit != 0 && self.leaked & bit == 0 && self.taint.get(y.index()).is_some_and(|&t| t & bit == 0)
    }

    /// Like [`Self::may_alias`], also using flow-sensitive pre-capture facts
    /// for captured local stack slots at instruction `at` in block `b`.
    #[inline]
    pub fn may_alias_at(&self, b: Block, at: Inst, a: &Loc, c: &Loc) -> bool {
        if !self.may_alias(a, c) {
            return false;
        }
        if !self.slot_cap_bit.is_empty() {
            let pre_cap_apart = |s: StackSlot, v: Value| {
                let bit = self.slot_cap_bit_of(s);
                bit != 0
                    && !self.slot_captured_before(b, at, bit)
                    && self.slot_taint.get(v.index()).is_some_and(|&t| t & bit == 0)
            };
            match (a.base, c.base) {
                (Base::Slot(s), Base::Val(v)) | (Base::Val(v), Base::Slot(s)) => {
                    if pre_cap_apart(s, v) {
                        return false;
                    }
                }
                (Base::Val(x), Base::Val(y))
                    if self.slot_root_of(x).is_some_and(|s| pre_cap_apart(s, y))
                        || self.slot_root_of(y).is_some_and(|s| pre_cap_apart(s, x)) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    /// Whether captured stack slot `bit` may have been captured on some path
    /// reaching instruction `at` in block `b`.
    #[inline]
    fn slot_captured_before(&self, b: Block, at: Inst, bit: u32) -> bool {
        let Some(&(ent, ex)) = self.slot_block_cap.get(b.index()) else { return true };
        if ent & bit != 0 {
            return true;
        }
        if ex & bit == 0 {
            return false;
        }
        self.slot_mid_cap.binary_search_by_key(&at, |x| x.0).ok().is_none_or(|k| self.slot_mid_cap[k].1 & bit != 0)
    }

    /// Bit of a captured stack slot in `slot_taint`, or 0 if not tracked.
    #[inline]
    fn slot_cap_bit_of(&self, s: StackSlot) -> u32 {
        if self.slot_cap_bit.is_empty() {
            return 0;
        }
        self.slot_cap_bit.binary_search_by_key(&s, |x| x.0).ok().map_or(0, |k| self.slot_cap_bit[k].1)
    }

    /// `noalias` params that may have been captured before `call`.
    #[inline]
    fn call_post_cap(&self, call: Inst) -> u32 {
        if self.kept == 0 {
            return 0;
        }
        self.call_cap.binary_search_by_key(&call, |x| x.0).ok().map_or(u32::MAX, |k| self.call_cap[k].1)
    }

    /// Captured stack slots that may have been captured before `call`.
    #[inline]
    fn slot_call_post_cap(&self, call: Inst) -> u32 {
        self.slot_call_cap.binary_search_by_key(&call, |x| x.0).ok().map_or(u32::MAX, |k| self.slot_call_cap[k].1)
    }

    #[inline]
    fn root_of(&self, v: Value) -> u32 {
        self.root.get(v.index()).copied().unwrap_or(ROOT_NONE)
    }

    /// Can a call (or other opaque memory effect) touch `l`?
    #[inline]
    pub fn call_may_touch(&self, l: &Loc) -> bool {
        !self.is_local(l.base)
    }

    /// A slot that nothing outside this function holds a pointer to: only
    /// its own accesses and the calls it passes the address to reach it.
    #[inline]
    pub fn is_private(&self, base: Base) -> bool {
        matches!(base, Base::Slot(s) if !self.captured.contains(s.index()))
    }

    /// Whether nothing but this function's own values can point into slot
    /// `s` in any of `blocks`: the slot is never captured, or the paths
    /// that reach them never capture it. Only the accesses of those blocks
    /// and the calls they pass its address to can then read or write it
    /// there, another thread no more than a callee.
    pub(crate) fn slot_unseen_in(&self, s: StackSlot, blocks: &[Block]) -> bool {
        if !self.captured.contains(s.index()) {
            return true;
        }
        let bit = self.slot_cap_bit_of(s);
        bit != 0 && blocks.iter().all(|b| self.slot_block_cap.get(b.index()).is_some_and(|&(ent, ex)| (ent | ex) & bit == 0))
    }

    /// An escaped slot that is not captured.
    #[inline]
    pub fn is_exposed(&self, base: Base) -> bool {
        matches!(base, Base::Slot(s) if self.escaped.contains(s.index()) && !self.captured.contains(s.index()))
    }

    /// Whether some slot escapes without being captured.
    pub fn has_exposed(&self) -> bool {
        self.escaped.iter().any(|s| !self.captured.contains(s))
    }

    /// Does `call` receive a pointer into slot `s`? With `written`, only
    /// through a parameter the callee may write through.
    fn passes_slot(&self, f: &Function, cx: &crate::PassCtx, call: Inst, s: StackSlot, written: bool) -> bool {
        let into = |a: Value| self.private_slot_of(f, a).map_or(true, |x| x == Some(s));
        match *f.inst(call) {
            InstData::Call { callee, args } => {
                let sum = crate::fnattr::summary_of(cx, callee);
                f.list(args).iter().enumerate().any(|(j, &a)| {
                    into(a) && !(written && sum.is_some_and(|x| x.arg_readonly(j)))
                })
            }
            InstData::CallIndirect { args, .. } => f.list(args).iter().any(|&a| into(a)),
            _ => true,
        }
    }

    /// `v` is cleanly based on a `noalias` param that has not been captured on
    /// any path reaching `call`, and `call` is given nothing computed from
    /// that param: the callee has no pointer based on it, so (by `noalias`) it
    /// does not touch the memory this function reaches through `v`.
    fn call_blind_to(&self, f: &Function, call: Inst, v: Value) -> bool {
        let bit = self.private_root(v);
        if bit == 0 || self.call_post_cap(call) & bit != 0 {
            return false;
        }
        let mut blind = true;
        f.for_each_arg(call, |a| blind &= self.taint.get(f.resolve(a).index()).is_some_and(|&t| t & bit == 0));
        blind
    }

    /// Captured slot `s` has not been captured on any path reaching `call`,
    /// and `call` receives no value tainted by `s` (or only at `readonly`
    /// parameters when checking writes).
    fn call_blind_to_slot(&self, f: &Function, cx: &crate::PassCtx, call: Inst, s: StackSlot, written: bool) -> bool {
        let bit = self.slot_cap_bit_of(s);
        if bit == 0 || self.slot_call_post_cap(call) & bit != 0 {
            return false;
        }
        let tainted = |a: Value| self.slot_taint.get(f.resolve(a).index()).is_none_or(|&t| t & bit != 0);
        match *f.inst(call) {
            InstData::Call { callee, args } => {
                let sum = crate::fnattr::summary_of(cx, callee);
                !f.list(args).iter().enumerate().any(|(j, &a)| {
                    tainted(a) && !(written && sum.is_some_and(|x| x.arg_readonly(j)))
                })
            }
            InstData::CallIndirect { callee, args, .. } => {
                !tainted(callee) && !f.list(args).iter().any(|&a| tainted(a))
            }
            _ => false,
        }
    }

    /// Whether the current module defines a libc `errno` accessor itself
    /// (e.g. a Rust libc crate implementing `__errno_location` over a local
    /// TLS symbol), in which case module-local data/TLS symbols may back
    /// `errno`.
    fn module_defines_errno(decls: &ModuleDecls) -> bool {
        decls.errno_accessors_defined() != 0
    }

    /// Whether `l` is proven not to alias libc's thread-local `errno` (`errnomem`):
    /// a local stack slot (or pointer cleanly derived from one), a fresh
    /// allocation, a pointer cleanly derived from a `noalias` parameter, an
    /// access whose span lies strictly inside a `deref_args`/`ro_args`
    /// `noalias` parameter or local stack slot, or a non-imported module
    /// data/code symbol (when the module does not define `errno` itself).
    fn cannot_be_errno(&self, f: &Function, cx: &crate::PassCtx, l: &Loc) -> bool {
        match l.base {
            Base::Slot(_) | Base::Sym(Symbol::Func(_)) => true,
            Base::Sym(Symbol::Data(id)) | Base::Tls(id) => {
                if Self::module_defines_errno(cx.decls) {
                    return false;
                }
                let d = cx.decls.data(id);
                matches!(d.linkage, Linkage::Local | Linkage::Hidden)
                    || (d.linkage == Linkage::Export && d.name != "errno")
            }
            Base::Val(v) => {
                if self.fresh_of(v).is_some()
                    || self.private_root(v) != 0
                    || self.slot_root_of(v).is_some()
                    || matches!(self.private_object(v), Ok(Some(_)))
                {
                    return true;
                }
                if l.size != u64::MAX
                    && let Some(&(base, lo, hi)) = self.spans.get(&v)
                    && let (Some(start), Some(end)) = (
                        i128::from(lo).checked_add(i128::from(l.off)),
                        i128::from(hi).checked_add(i128::from(l.off)).and_then(|x| x.checked_add(i128::from(l.size))),
                    )
                    && start >= 0
                {
                    match base {
                        Base::Slot(s) => return end <= i128::from(f.slots[s.index()].size),
                        Base::Val(p) => {
                            if let Some(entry) = f.entry_block()
                                && let Some(idx) = f.block_params(entry).iter().position(|&param| param == p)
                                && f.noalias_args.contains(&(idx as u32))
                                && f.deref_args
                                    .iter()
                                    .chain(&f.ro_args)
                                    .any(|&(k, n)| k == idx as u32 && end <= i128::from(n))
                            {
                                return true;
                            }
                        }
                        _ => {}
                    }
                }
                false
            }
            Base::Unknown => false,
        }
    }

    /// Can the call instruction `call` write `l`, if it returns?
    pub fn call_may_write(&self, f: &Function, cx: &crate::PassCtx, call: Inst, l: &Loc) -> bool {
        if let InstData::Call { callee, .. } = *f.inst(call) {
            if crate::util::is_pure_math_libcall(cx.decls, callee) && self.cannot_be_errno(f, cx, l) {
                return false;
            }
            if crate::util::is_pure_backend_intrinsic(cx.decls.func(callee)) {
                return false;
            }
        }
        let no_write = || matches!(*f.inst(call), InstData::Call { callee, .. } if crate::fnattr::summary_of(cx, callee).is_some_and(|s| s.no_write));
        match l.base {
            Base::Slot(s) if !self.escaped.contains(s.index()) => false,
            Base::Slot(s) if !self.captured.contains(s.index()) => self.passes_slot(f, cx, call, s, true),
            Base::Slot(s) if self.call_blind_to_slot(f, cx, call, s, true) => false,
            Base::Val(v) if let Ok(Some(s)) = self.private_object(v) => self.passes_slot(f, cx, call, s, true),
            Base::Val(v) if self.slot_root_of(v).is_some_and(|s| self.call_blind_to_slot(f, cx, call, s, true)) => false,
            Base::Val(v) if self.call_blind_to(f, call, v) => false,
            _ => !no_write(),
        }
    }

    /// Can the call instruction `call` read `l`?
    pub fn call_may_read(&self, f: &Function, cx: &crate::PassCtx, call: Inst, l: &Loc) -> bool {
        if let InstData::Call { callee, .. } = *f.inst(call)
            && (crate::util::is_pure_math_libcall(cx.decls, callee)
                || crate::util::is_pure_backend_intrinsic(cx.decls.func(callee)))
        {
            return false;
        }
        match l.base {
            Base::Slot(s) if !self.escaped.contains(s.index()) => false,
            Base::Slot(s) if !self.captured.contains(s.index()) => self.passes_slot(f, cx, call, s, false),
            Base::Slot(s) if self.call_blind_to_slot(f, cx, call, s, false) => false,
            Base::Val(v) if let Ok(Some(s)) = self.private_object(v) => self.passes_slot(f, cx, call, s, false),
            Base::Val(v) if self.slot_root_of(v).is_some_and(|s| self.call_blind_to_slot(f, cx, call, s, false)) => false,
            Base::Val(v) => !self.call_blind_to(f, call, v),
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the first two memory accesses of `@f` may alias.
    fn first_two_alias(src: &str) -> bool {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let l: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        assert_eq!(a.may_alias(&l[0], &l[1]), a.may_alias(&l[1], &l[0]), "{src}");
        a.may_alias(&l[0], &l[1])
    }

    #[test]
    fn ptr32_aliases_wrapping_offsets() {
        let ir = r#"
ptr32
func @f(i32) -> i32 export {
block0(p: i32):
  minus_one = iconst.i32 0xffffffff
  one = iconst.i32 1
  a = iadd p, minus_one
  b = isub p, one
  x = load.i32 a
  y = load.i32 b
  r = iadd x, y
  return r
}
"#;
        assert!(first_two_alias(ir));

        // A four-byte access crosses the signed offset boundary.
        let ir = ir.replace("0xffffffff", "0x7fffffff").replace("isub p, one", "iadd a, one");
        assert!(first_two_alias(&ir));
    }

    #[test]
    fn ptr32_spans_stay_far_from_the_wrap() {
        // `p + (x & 7)` (4 bytes) ends before `p + 16`.
        let ir = r#"
ptr32
func @f(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  seven = iconst.i32 7
  m = band x, seven
  a = iadd p, m
  y = load.i32 a
  z = load.i32 p+16
  r = iadd y, z
  return r
}
"#;
        assert!(!first_two_alias(ir));
        // A bound past 2^24 is not followed: `p + (x & 0x7fffffff)` may
        // reach `p + 16`, and is not taken to stay above `p - 16` either.
        assert!(first_two_alias(&ir.replace("iconst.i32 7", "iconst.i32 0x7fffffff")));
        assert!(!first_two_alias(&ir.replace("p+16", "p-16").replace("iconst.i32 7", "iconst.i32 0xffffff")));
        assert!(first_two_alias(&ir.replace("p+16", "p-16").replace("iconst.i32 7", "iconst.i32 0x1ffffff")));
        // Above `p` and below it again by a select of two spans.
        let sel = ir.replace("a = iadd p, m", "b = isub p, m\n  c = iadd p, m\n  a = select x, b, c");
        assert!(!first_two_alias(&sel));
        assert!(first_two_alias(&sel.replace("p+16", "p-8")));
    }

    #[test]
    fn ptr32_lower_bounds_need_no_count_of_turns() {
        // `q = v4 + (h << 2)` (h a zero-extended i16) is at least 8 bytes
        // past `v0`, so the store through it misses the load of `v0`; the
        // induction pointer `v5` that starts there could wrap around 32
        // bits and gives no such fact.
        let src = r#"
ptr32
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = load.i32 notrap v0
  v3 = iconst.i32 8
  v4 = iadd v0, v3
  jump block1(v4)
block1(v5: i32):
  h = load.i16 notrap v5
  w = uext.i32 h
  k = iconst.i32 2
  s = ishl w, k
  q = iadd v4, s
  store v2, q
  store v2, v5-4
  four = iconst.i32 4
  n = iadd v5, four
  c = icmp ult n, v1
  brif c, block1(n), block2
block2:
  return v2
}
"#;
        let x = lb_facts(src);
        assert!(x.gate);
        assert!(x.eager.iv.is_empty());
        assert!(!x.licm.may_alias(&x.locs[0], &x.locs[2]));
        assert!(x.licm.may_alias(&x.locs[0], &x.locs[3]));
        // A 32-bit index is not small: `w << 2` can wrap to below `v0`.
        let wide = lb_facts(&src.replace("h = load.i16 notrap v5\n  w = uext.i32 h", "w = load.i32 notrap v5"));
        assert!(wide.licm.may_alias(&wide.locs[0], &wide.locs[2]));
        // Nor is a loop counter: it could reach anything.
        let counter = src
            .replace("jump block1(v4)", "z = iconst.i32 0\n  jump block1(v4, z)")
            .replace("block1(v5: i32):", "block1(v5: i32, i: i32):")
            .replace("s = ishl w, k", "s = ishl i, k\n  one = iconst.i32 1\n  j = iadd i, one")
            .replace("brif c, block1(n), block2", "brif c, block1(n, j), block2");
        let counter = lb_facts(&counter);
        assert!(counter.licm.may_alias(&counter.locs[0], &counter.locs[2]));
    }

    #[test]
    fn indexing_a_slot_keeps_it_private_until_its_address_goes_elsewhere() {
        for (extra, alias) in [
            ("", false),
            // Derived values stay followed.
            ("n = nonnull.i64 at\n  store v, n", false),
            ("s = select v, at, p\n  store v, s", false),
            ("d = isub at, p\n  store v, p+8\n  store d, q", false),
            ("c = icmp ult at, p\n  store c, q", false),
            // What cannot be followed captures.
            ("store at, q", true),
            ("call @g(at)", true),
            ("s = select v, at, q\n  store v, s", true),
            ("m = band at, v\n  store v, m", true),
            ("d = isub q, at\n  store v, d", true),
            ("t = trunc.i32 at\n  store t, q", true),
            ("c = icmp eq at, q\n  store c, q", true),
            ("z = iadd at, p\n  store v, z", true),
            ("store v, p+8\n  jump block1(at)\nblock1(x: i64):\n  store v, x", false),
            ("brif v, block1(at), block1(q)\nblock1(x: i64):\n  store v, x", true),
            ("brif v, block1(at), block1(p)\nblock1(x: i64):\n  store v, x", false),
        ] {
            let src = format!(
                r#"
decl @g(i64) import
func @f(i64, i64) -> i64 export {{
  ss0 = slot 64 align 8
block0(q: i64, v: i64):
  p = stack_addr ss0
  three = iconst.i64 3
  o = ishl v, three
  at = iadd p, o
  a = load.i64 p+8
  b = load.i64 q
  store v, at
  {extra}
  return a
}}
"#
            );
            assert_eq!(first_two_alias(&src), alias, "{src}");
        }
    }

    #[test]
    fn a_dynamic_slot_address_reaches_its_own_slot_only() {
        for (first, second, alias) in [
            // Its slot, any constant offset; another slot; a global; an argument.
            ("at", "p+8", true),
            ("at", "r", false),
            ("at", "g", false),
            ("at", "q", false),
            ("at", "rat", false),
            // Around a loop, the pointer is still in its slot.
            ("cur", "p", true),
            ("cur", "r", false),
            ("cur", "q", false),
        ] {
            let src = format!(
                r#"
data @d local data align 8 zero 64
func @f(i64, i64) export {{
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0(q: i64, v: i64):
  p = stack_addr ss0
  r = stack_addr ss1
  g = symbol_addr @d
  three = iconst.i64 3
  o = ishl v, three
  at = iadd p, o
  rat = iadd r, o
  jump block1(p)
block1(cur: i64):
  store v, {first}
  store v, {second}
  next = iadd cur, o
  brif v, block1(next), block2
block2:
  return
}}
"#
            );
            assert_eq!(first_two_alias(&src), alias, "{first} {second}");
        }
    }

    #[test]
    fn a_pointer_that_enters_a_loop_from_elsewhere_captures() {
        for (start, alias) in [("p", false), ("q", true)] {
            let src = format!(
                r#"
func @f(i64, i64) export {{
  ss0 = slot 64 align 8
block0(q: i64, v: i64):
  p = stack_addr ss0
  jump block1({start})
block1(cur: i64):
  store v, p
  store v, q
  store v, cur
  brif v, block1(p), block2
block2:
  return
}}
"#
            );
            assert_eq!(first_two_alias(&src), alias, "{start}");
        }
    }

    #[test]
    fn bounded_offsets_keep_accesses_apart_only_inside_their_bounds() {
        for (make, first, second, alias) in [
            // (v & 24) + p is at most p + 24.
            ("o = band v, k24\n  at = iadd q, o", "at", "q+32", false),
            ("o = band v, k24\n  at = iadd q, o", "at", "q+31", true),
            ("o = band v, k24\n  at = iadd q, o", "at", "q-8", false),
            ("o = band v, k24\n  at = iadd q, o", "at+8", "q", false),
            ("o = band v, k24\n  at = isub q, o", "at", "q+8", false),
            ("o = band v, k24\n  at = isub q, o", "at", "q-24", true),
            ("o = band v, k24\n  at = isub q, o", "at", "q-32", false),
            // Scaled, from a narrow integer.
            ("n = trunc.i8 v\n  w = uext.i64 n\n  o = imul w, k24\n  at = iadd q, o", "at+16", "q+8", false),
            ("n = trunc.i8 v\n  w = uext.i64 n\n  o = imul w, k24\n  at = iadd q, o", "at", "q+6136", false),
            ("n = trunc.i8 v\n  w = uext.i64 n\n  o = imul w, k24\n  at = iadd q, o", "at", "q+6120", true),
            // An unbounded offset may wrap.
            ("o = imul v, k24\n  at = iadd q, o", "at+16", "q", true),
            ("n = trunc.i8 v\n  w = sext.i64 n\n  at = iadd q, w", "at+16", "q", true),
            // Selects and joins over one base, and over two.
            ("a1 = iadd q, k24\n  at = select v, q, a1", "at", "q+32", false),
            ("a1 = iadd q, k24\n  at = select v, q, a1", "at", "q+24", true),
            ("a1 = iadd q, k24\n  at = select v, q, v", "at", "q+32", true),
            ("a1 = iadd q, k24\n  brif v, block1(q), block1(a1)\nblock1(at: i64):", "at", "q+32", false),
            // (What lies between the arms counts as theirs.)
            ("a1 = iadd q, k24\n  brif v, block1(q), block1(a1)\nblock1(at: i64):", "at", "q+8", true),
            ("a1 = iadd q, k24\n  brif v, block1(q), block1(v)\nblock1(at: i64):", "at", "q+32", true),
            // Around a loop nothing bounds the steps.
            ("jump block1(q)\nblock1(at: i64):\n  a1 = isub at, k24\n  brif v, block1(a1), block2\nblock2:", "at", "q+32", true),
        ] {
            let src = format!(
                r#"
func @f(i64, i64) export {{
block0(q: i64, v: i64):
  k24 = iconst.i64 24
  {make}
  store v, {first}
  store v, {second}
  return
}}
"#
            );
            assert_eq!(first_two_alias(&src), alias, "{src}");
        }
    }

    #[test]
    fn bounded_offsets_in_a_slot_stay_behind_its_header() {
        for (second, alias) in [("p+8", false), ("p+16", true), ("p+48", false), ("p+40", true)] {
            let src = format!(
                r#"
func @f(i64) export {{
  ss0 = slot 64 align 8
block0(v: i64):
  p = stack_addr ss0
  body = stack_addr ss0+16
  k24 = iconst.i64 24
  o = band v, k24
  at = iadd body, o
  store v, at
  store v, {second}
  return
}}
"#
            );
            assert_eq!(first_two_alias(&src), alias, "{second}");
        }
    }

    #[test]
    fn a_dead_store_is_kept_for_a_read_through_a_dynamic_address() {
        // The slot is private, and read before the return through an index.
        for (read, stores) in [("at", 1), ("other", 0)] {
            let src = format!(
                r#"
func @f(i64) -> i64 export {{
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0(v: i64):
  p = stack_addr ss0
  other = stack_addr ss1
  k24 = iconst.i64 24
  o = band v, k24
  at = iadd p, o
  store v, p+8
  r = load.i64 {read}
  return r
}}
"#
            );
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let before = m.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &before.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::dse::run(f, &cx);
            let n = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Store { .. })).count();
            assert_eq!(n, stores, "{read}");
        }
    }

    /// A walk down a list (`p = p->next`, no loop pointer) that stores
    /// at `v0 + 8 + 8 * (k + 3)` for a 32-bit `k` (too deep for `spans`),
    /// and std's cyclic Lomuto partition (see `tests_ir`): the pivot
    /// `v0[0]`, a counter `v10` indexing `v0[1..]` and a pointer `v9` from
    /// `v0 + 16` up by 16 that stores to `v9 - 8`.
    const LIST_WALK: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  a = load.i64 v0
  k8 = iconst.i64 8
  base = iadd v0, k8
  jump block1(v1)
block1(p: i64):
  c = icmp eq p, v0
  brif c, block3, block2
block2:
  k = load.i32 p
  w = uext.i64 k
  k1 = iconst.i64 1
  w1 = iadd w, k1
  w2 = iadd w1, k1
  w3 = iadd w2, k1
  k3 = iconst.i64 3
  o = ishl w3, k3
  at = iadd base, o
  store p, at
  n = load.i64 p+8
  jump block1(n)
block3:
  return a
}
"#;
    const LOMUTO: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 notrap v0
  v3 = iconst.i64 3
  v4 = iconst.i64 16
  v5 = iadd v0, v4
  v6 = iconst.i64 0
  v7 = iconst.i64 8
  v8 = iadd v0, v7
  jump block1(v5, v6)
block1(v9: i64, v10: i64):
  v11 = icmp ult v9, v1
  brif v11, block2, block3
block2:
  v12 = load.i64 notrap v0
  v13 = load.i64 notrap v9
  v14 = icmp ult v13, v12
  v15 = ishl v10, v3
  v16 = iadd v8, v15
  v17 = load.i64 v16
  store v17, v9-8
  store v13, v16
  v18 = uext.i64 v14
  v19 = iadd v10, v18
  v20 = iconst.i64 16
  v21 = iadd v9, v20
  jump block1(v21, v19)
block3:
  return v10
}
"#;

    struct LbFacts {
        /// [`has_loop_pointer`].
        gate: bool,
        /// The facts of [`AliasInfo::compute`] (every pass but LICM) and
        /// of [`AliasInfo::compute_with_lower_bounds`] (LICM).
        plain: AliasInfo,
        licm: AliasInfo,
        /// The lower bounds, computed whatever the gate says.
        eager: LowerBounds,
        /// The memory accesses, in layout order.
        locs: Vec<Loc>,
    }

    fn lb_facts(src: &str) -> LbFacts {
        let m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let ana = crate::util::analyses_rpo(f);
        let (gate, eager) = (has_loop_pointer(f, ana.rpo()), lower_bounds(f, ana.rpo()));
        let locs = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        LbFacts { gate, plain: AliasInfo::compute(f), licm: AliasInfo::compute_with_lower_bounds(f, &cx), eager, locs }
    }

    #[test]
    fn lower_bounds_are_skipped_without_a_loop_pointer() {
        if crate::options().alias_lb_eager {
            return;
        }
        let x = lb_facts(LIST_WALK);
        assert!(!x.gate);
        assert!(x.licm.lb == LowerBounds::default() && x.plain.lb == LowerBounds::default());
        // Eagerly, `base + 8k` is past the load of `v0`.
        assert!(x.eager != LowerBounds::default());
        let (l0, l2) = (&x.locs[0], &x.locs[2]);
        assert!(x.licm.may_alias(l0, l2));
        // Other passes never ask for them, loop pointer or not.
        assert!(lb_facts(LOMUTO).plain.lb == LowerBounds::default());
    }

    #[test]
    fn a_loop_pointer_keeps_its_lower_bounds() {
        let x = lb_facts(LOMUTO);
        assert!(x.gate);
        assert!(x.licm.lb == x.eager);
        // `v9` is at least `v0 + 16`.
        assert!(x.eager.iv.values().any(|&(_, lo)| lo == 16), "{:?}", x.eager.iv);
        // The pivot load in the loop: apart from the store to `v9 - 8`
        // (by the bound of `v9`) and from the one to `v8 + 8 * v10`.
        let l = &x.locs;
        assert_eq!(l.len(), 6);
        for k in [4, 5] {
            assert!(!x.licm.may_alias(&l[1], &l[k]), "{k}");
            assert!(!x.licm.may_alias(&l[k], &l[1]), "{k}");
        }
        // Not the store to `v16` and its own load.
        assert!(x.licm.may_alias(&l[3], &l[5]));
    }

    #[test]
    fn eager_lower_bounds_by_env() {
        // The options are read once per process: again in a child with it set.
        const NAME: &str = "FORGE_ALIAS_LB_EAGER";
        if std::env::var_os("FORGE_ALIAS_LB_EXPECT").is_none() {
            for (val, eager) in [("1", true), ("0", false), ("", false)] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "alias::tests::eager_lower_bounds_by_env"])
                    .env(NAME, val)
                    .env("FORGE_ALIAS_LB_EXPECT", if eager { "1" } else { "0" })
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{val:?}: {out:?}");
            }
            return;
        }
        let expect = std::env::var("FORGE_ALIAS_LB_EXPECT").as_deref() == Ok("1");
        assert_eq!(crate::options().alias_lb_eager, expect);
        for src in [LIST_WALK, LOMUTO] {
            let x = lb_facts(src);
            assert_eq!(x.plain.lb == x.eager, expect);
            assert_eq!(x.licm.lb == x.eager, expect || x.gate);
        }
        let x = lb_facts(LIST_WALK);
        assert_eq!(x.licm.may_alias(&x.locs[0], &x.locs[2]), !expect);
        assert_eq!(x.plain.may_alias(&x.locs[0], &x.locs[2]), !expect);
    }

    #[test]
    fn flow_sensitive_noalias_disambiguates_only_pre_capture_loads() {
        // Positive: `self` is `noalias`, `ptr` is loaded from `self` before a
        // later capturing call (or cold slow path). Writing through `ptr` does
        // not alias `self`'s header fields.
        let later_call = r#"
decl @assign(i64) import
func @f(i64, i64) -> i64 export {
  noalias_args 0
block0(self_p: i64, idx: i64):
  ptr = load.i64 self_p+8
  len = load.i64 self_p+16
  k3 = iconst.i64 3
  off = ishl idx, k3
  elem = iadd ptr, off
  z = iconst.i32 0
  store z, elem+36
  call @assign(self_p)
  return len
}
"#;
        let m = forge_ir::parse::parse_module(later_call).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        // load self_p+8 vs store elem+36, and load self_p+16 vs store elem+36
        assert!(!a.may_alias(&locs[0], &locs[2]));
        assert!(!a.may_alias(&locs[1], &locs[2]));

        // Negative 1: without `noalias`, `ptr` loaded from `self_p` may alias `self_p`.
        let no_noalias = later_call.replace("  noalias_args 0\n", "");
        let m = forge_ir::parse::parse_module(&no_noalias).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        assert!(a.may_alias(&locs[0], &locs[2]));
        assert!(a.may_alias(&locs[1], &locs[2]));

        // Negative 2: capturing call BEFORE the load of `ptr` -> MayAlias.
        let before_call = r#"
decl @assign(i64) import
func @f(i64, i64) -> i64 export {
  noalias_args 0
block0(self_p: i64, idx: i64):
  call @assign(self_p)
  ptr = load.i64 self_p+8
  len = load.i64 self_p+16
  z = iconst.i32 0
  store z, ptr+36
  return len
}
"#;
        let m = forge_ir::parse::parse_module(before_call).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        assert!(a.may_alias(&locs[0], &locs[2]));
        assert!(a.may_alias(&locs[1], &locs[2]));

        // Negative 3: storing `self_p` to memory BEFORE loading `ptr` -> MayAlias.
        for store_target in ["g", "self_p+8"] {
            let stored_before = format!(
                r#"
func @f(i64, i64) -> i64 export {{
  noalias_args 0
block0(self_p: i64, g: i64):
  store self_p, {store_target}
  ptr = load.i64 {store_target}
  z = iconst.i64 0
  store z, ptr
  r = load.i64 self_p+16
  return r
}}
"#
            );
            let m = forge_ir::parse::parse_module(&stored_before).unwrap();
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            let a = AliasInfo::compute(f);
            let locs: Vec<Loc> = f
                .layout_insts()
                .filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                    InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                    _ => None,
                })
                .collect();
            // store z, ptr (locs[2]) vs load self_p+16 (locs[3])
            assert!(a.may_alias(&locs[2], &locs[3]), "{store_target}");
        }

        // Negative 4: capturing call INSIDE a loop taints loads earlier in the
        // same loop body via the back-edge.
        let in_loop = r#"
decl @assign(i64) import
func @f(i64, i64) -> i64 export {
  noalias_args 0
block0(self_p: i64, n: i64):
  jump block1(n)
block1(i: i64):
  ptr = load.i64 self_p+8
  z = iconst.i64 0
  store z, ptr
  len = load.i64 self_p+16
  call @assign(self_p)
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(next), block2
block2:
  return len
}
"#;
        let m = forge_ir::parse::parse_module(in_loop).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        // store z, ptr (locs[1]) vs load self_p+16 (locs[2])
        assert!(a.may_alias(&locs[1], &locs[2]));

        // Negative 5: pointer laundering `p + (other - p_copy)` after capture
        // disqualifies the derived pointer from `noalias` root disambiguation.
        let launder = r#"
func @f(i64, i64, i64) -> i64 export {
  noalias_args 0
block0(p: i64, g: i64, other: i64):
  store p, g
  p2 = load.i64 g
  diff = isub other, p2
  v = iadd p, diff
  k = iconst.i64 99
  store k, v
  r = load.i64 other
  return r
}
"#;
        let m = forge_ir::parse::parse_module(launder).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        // store k, v (locs[2]) vs load other (locs[3])
        assert!(a.may_alias(&locs[2], &locs[3]));

        // Negative 6: `p` only reaches the capturing store through a loop
        // back-edge block param (`x`), so `q = load g` in the loop body must
        // still be tainted and MayAlias `p`.
        let phi_loop_capture = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  noalias_args 0
block0(p: i64, other: i64, g: i64, n: i64):
  jump block1(other, n)
block1(x: i64, i: i64):
  q = load.i64 g
  k1 = iconst.i64 1
  store k1, q
  v = load.i64 p
  store x, g
  next = isub i, k1
  brif next, block1(p, next), block2
block2:
  return v
}
"#;
        let m = forge_ir::parse::parse_module(phi_loop_capture).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        // store k1, q (locs[1]) vs load p (locs[2])
        assert!(a.may_alias(&locs[1], &locs[2]));
    }

    #[test]
    fn flow_sensitive_noalias_call_blindness_respects_capture_order() {
        let src = r#"
decl @capture(i64) import
decl @unrelated() import
func @f(i64) -> i64 export {
  noalias_args 0
block0(p: i64):
  x = load.i64 p
  call @unrelated()
  call @capture(p)
  call @unrelated()
  return x
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_cx(f, &cx);
        let calls: Vec<Inst> = f.layout_insts().filter_map(|(_, i)| matches!(f.inst(i), InstData::Call { .. }).then_some(i)).collect();
        let p_loc = loc(f, f.block_params(f.entry_block().unwrap())[0], 0, 8);
        // Before @capture(p): @unrelated() cannot touch `p`.
        assert!(!a.call_may_write(f, &cx, calls[0], &p_loc));
        assert!(!a.call_may_read(f, &cx, calls[0], &p_loc));
        // @capture(p) itself receives `p`.
        assert!(a.call_may_write(f, &cx, calls[1], &p_loc));
        // After @capture(p): @unrelated() may read/write `p` via saved state.
        assert!(a.call_may_write(f, &cx, calls[2], &p_loc));
        assert!(a.call_may_read(f, &cx, calls[2], &p_loc));
    }

    #[test]
    fn flow_sensitive_slot_capture_disambiguates_pre_escape_loop() {
        // Positive: `ss0` is passed to `@escape` only AFTER the loop.
        let after_loop = r#"
decl @escape(i64) import
decl @other() import
func @f(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
block0(q: i64, n: i64):
  p = stack_addr ss0
  store n, p
  jump block1(n)
block1(i: i64):
  x = load.i64 p
  store x, q
  call @other()
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(next), block2
block2:
  call @escape(p)
  return x
}
"#;
        let m = forge_ir::parse::parse_module(after_loop).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_cx(f, &cx);
        let b1 = f.layout[1];
        let mut load_loc = None;
        let mut store_info = None;
        let mut call_inst = None;
        for &i in f.block_insts(b1) {
            match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => load_loc = Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => {
                    store_info = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Call { .. } => call_inst = Some(i),
                _ => {}
            }
        }
        let load_loc = load_loc.unwrap();
        let (store_i, store_loc) = store_info.unwrap();
        assert!(!a.may_alias_at(b1, store_i, &load_loc, &store_loc));
        assert!(!a.call_may_write(f, &cx, call_inst.unwrap(), &load_loc));

        // Negative: `@escape(p)` INSIDE the loop -> MayAlias on next iteration.
        let inside_loop = after_loop.replace("  call @escape(p)\n", "").replace("  call @other()\n", "  call @other()\n  call @escape(p)\n");
        let m = forge_ir::parse::parse_module(&inside_loop).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_cx(f, &cx);
        let b1 = f.layout[1];
        let mut load_loc = None;
        let mut store_info = None;
        let mut other_call = None;
        for &i in f.block_insts(b1) {
            match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => load_loc = Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => {
                    store_info = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Call { .. } if other_call.is_none() => other_call = Some(i),
                _ => {}
            }
        }
        let load_loc = load_loc.unwrap();
        let (store_i, store_loc) = store_info.unwrap();
        assert!(a.may_alias_at(b1, store_i, &load_loc, &store_loc));
        assert!(a.call_may_write(f, &cx, other_call.unwrap(), &load_loc));
    }

    #[test]
    fn distinct_stack_slots_never_alias_even_when_captured_unless_laundered() {
        // Positive 1: LTO-inlined `&mut World` (`ss0`) captured before & after
        // the loop, inner local array `weights` (`ss1`) dynamically indexed AND
        // captured after the loop. Accesses to `ss0+152` and `ss1 + (j << 1)`
        // are cleanly rooted at distinct stack slots -> NoAlias.
        let disjoint_captured = r#"
decl @init(i64) import
decl @finish(i64) import
decl @pick(i64) import
func @f(i64) -> i64 export {
  ss0 = slot 256 align 8
  ss1 = slot 16 align 2
block0(n: i64):
  world = stack_addr ss0
  weights = stack_addr ss1
  call @init(world)
  z = iconst.i64 0
  jump block1(z)
block1(j: i64):
  c = icmp ult j, n
  brif c, block2, block3
block2:
  ptr = load.i64 notrap stack world+152
  k1 = iconst.i64 1
  off = ishl j, k1
  waddr = iadd weights, off
  wval = iconst.i16 7
  store wval, waddr
  jn = iadd j, k1
  jump block1(jn)
block3:
  call @pick(weights)
  call @finish(world)
  r = load.i64 world+152
  return r
}
"#;
        let m = forge_ir::parse::parse_module(disjoint_captured).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_cx(f, &cx);
        let b2 = f.layout[2];
        let mut load_world = None;
        let mut store_weight = None;
        for &i in f.block_insts(b2) {
            match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => load_world = Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => {
                    store_weight = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                _ => {}
            }
        }
        let load_world = load_world.unwrap();
        let (store_i, store_weight) = store_weight.unwrap();
        assert!(!a.may_alias(&load_world, &store_weight));
        assert!(!a.may_alias(&store_weight, &load_world));
        assert!(!a.may_alias_at(b2, store_i, &store_weight, &load_world));

        // Positive 2: Both stack slots dynamically indexed AND both captured -> NoAlias.
        let both_dynamic = r#"
decl @escape(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0(i: i64, j: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  call @escape(a)
  call @escape(b)
  pa = iadd a, i
  pb = iadd b, j
  v = load.i64 pa
  store v, pb
  return v
}
"#;
        assert!(!first_two_alias(both_dynamic));

        // Negative 1: Pointer laundering between two slots via bitwise XOR + sub/add -> MayAlias.
        let launder_xor = r#"
func @f() -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0:
  pa = stack_addr ss0
  pb = stack_addr ss1
  z = iconst.i64 0
  ia = bxor pa, z
  ib = bxor pb, z
  diff = isub ib, ia
  laundered = iadd pa, diff
  k = iconst.i64 42
  store k, laundered
  r = load.i64 pb
  return r
}
"#;
        assert!(first_two_alias(launder_xor));

        // Negative 2: Laundering through memory capture + reload -> MayAlias.
        let launder_mem = r#"
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(g: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  store pa, g
  a2 = load.i64 g
  diff = isub pb, a2
  laundered = iadd pa, diff
  k = iconst.i64 7
  store k, laundered
  r = load.i64 pb
  return r
}
"#;
        let m = forge_ir::parse::parse_module(launder_mem).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        // store k, laundered (locs[2]) vs load pb (locs[3])
        assert!(a.may_alias(&locs[2], &locs[3]));
    }

    #[test]
    fn flow_sensitive_capture_propagates_to_invoke_unwind_edge() {
        let src = r#"
unwind
decl @capture(i64) import
decl @other() import
func @f(i64) -> i64 export {
  noalias_args 0
  ss0 = slot 16 align 8
block0(p: i64):
  s = stack_addr ss0
  call @capture(p)
  invoke block1, unwind block2
block1:
  call @capture(s)
  invoke block3, unwind block2
block2:
  lp = landingpad
  q = load.i64 lp
  z = iconst.i64 0
  store z, q
  x = load.i64 p
  y = load.i64 s
  call @other()
  r = iadd x, y
  return r
block3:
  k = iconst.i64 1
  return k
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_cx(f, &cx);
        let b2 = f.layout[2];
        let mut store_q = None;
        let mut load_p = None;
        let mut load_s = None;
        let mut other_call = None;
        for &i in f.block_insts(b2) {
            match *f.inst(i) {
                InstData::Store { value, addr, offset, .. } => {
                    store_q = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                    if matches!(l.base, Base::Slot(_)) {
                        load_s = Some(l);
                    } else if load_p.is_none() && f.resolve(addr) == f.block_params(f.entry_block().unwrap())[0] {
                        load_p = Some(l);
                    }
                }
                InstData::Call { .. } => other_call = Some(i),
                _ => {}
            }
        }
        let (store_i, store_loc) = store_q.unwrap();
        let load_p = load_p.unwrap();
        let load_s = load_s.unwrap();
        let other_call = other_call.unwrap();
        // Both `p` and `ss0` may have been captured before reaching unwind pad `block2`.
        assert!(a.may_alias(&store_loc, &load_p));
        assert!(a.may_alias_at(b2, store_i, &store_loc, &load_s));
        assert!(a.call_may_write(f, &cx, other_call, &load_p));
        assert!(a.call_may_write(f, &cx, other_call, &load_s));
    }

    #[test]
    fn flow_sensitive_capture_handles_atomic_rmw_and_cas() {
        let rmw_src = r#"
func @f(i64, i64) -> i64 export {
  noalias_args 0
  ss0 = slot 16 align 8
block0(p: i64, g: i64):
  s = stack_addr ss0
  old1 = atomic_rmw.i64 xchg seqcst g, p
  old2 = atomic_rmw.i64 xchg seqcst g, s
  q = load.i64 g
  z = iconst.i64 0
  store z, q
  x = load.i64 p
  y = load.i64 s
  r = iadd x, y
  return r
}
"#;
        let m = forge_ir::parse::parse_module(rmw_src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let b0 = f.layout[0];
        let mut store_q = None;
        let mut load_p = None;
        let mut load_s = None;
        for &i in f.block_insts(b0) {
            match *f.inst(i) {
                InstData::Store { value, addr, offset, .. } => {
                    store_q = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                    if matches!(l.base, Base::Slot(_)) {
                        load_s = Some(l);
                    } else if f.resolve(addr) == f.block_params(b0)[0] {
                        load_p = Some(l);
                    }
                }
                _ => {}
            }
        }
        let (store_i, store_loc) = store_q.unwrap();
        assert!(a.may_alias(&store_loc, &load_p.unwrap()));
        assert!(a.may_alias_at(b0, store_i, &store_loc, &load_s.unwrap()));

        let cas_src = r#"
func @f(i64, i64) -> i64 export {
  noalias_args 0
  ss0 = slot 16 align 8
block0(p: i64, g: i64):
  s = stack_addr ss0
  z = iconst.i64 0
  c1 = atomic_cas.i64 seqcst g, z, p
  c2 = atomic_cas.i64 seqcst g, z, s
  q = load.i64 g
  store z, q
  x = load.i64 p
  y = load.i64 s
  r = iadd x, y
  return r
}
"#;
        let m = forge_ir::parse::parse_module(cas_src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let b0 = f.layout[0];
        let mut store_q = None;
        let mut load_p = None;
        let mut load_s = None;
        for &i in f.block_insts(b0) {
            match *f.inst(i) {
                InstData::Store { value, addr, offset, .. } => {
                    store_q = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                    if matches!(l.base, Base::Slot(_)) {
                        load_s = Some(l);
                    } else if f.resolve(addr) == f.block_params(b0)[0] {
                        load_p = Some(l);
                    }
                }
                _ => {}
            }
        }
        let (store_i, store_loc) = store_q.unwrap();
        assert!(a.may_alias(&store_loc, &load_p.unwrap()));
        assert!(a.may_alias_at(b0, store_i, &store_loc, &load_s.unwrap()));
    }

    #[test]
    fn flow_sensitive_capture_propagates_through_switch_arm_in_loop() {
        let src = r#"
func @f(i64, i64, i64) -> i64 export {
  noalias_args 0
  ss0 = slot 16 align 8
block0(p: i64, g: i64, n: i64):
  s = stack_addr ss0
  jump block1(n)
block1(i: i64):
  q = load.i64 g
  z = iconst.i64 0
  store z, q
  x = load.i64 p
  y = load.i64 s
  switch i, block4 [1: block2, 2: block3]
block2:
  store p, g
  store s, g
  one = iconst.i64 1
  ni = isub i, one
  jump block1(ni)
block3:
  two = iconst.i64 2
  nj = isub i, two
  jump block1(nj)
block4:
  r = iadd x, y
  return r
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let b1 = f.layout[1];
        let mut store_q = None;
        let mut load_p = None;
        let mut load_s = None;
        for &i in f.block_insts(b1) {
            match *f.inst(i) {
                InstData::Store { value, addr, offset, .. } => {
                    store_q = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                    if matches!(l.base, Base::Slot(_)) {
                        load_s = Some(l);
                    } else if f.resolve(addr) == f.block_params(f.entry_block().unwrap())[0] {
                        load_p = Some(l);
                    }
                }
                _ => {}
            }
        }
        let (store_i, store_loc) = store_q.unwrap();
        assert!(a.may_alias(&store_loc, &load_p.unwrap()));
        assert!(a.may_alias_at(b1, store_i, &store_loc, &load_s.unwrap()));
    }

    #[test]
    fn flow_sensitive_slot_in_slot_in_loop_captures_inner_slot() {
        let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(n: i64):
  s0 = stack_addr ss0
  s1 = stack_addr ss1
  z = iconst.i64 0
  store z, s0
  store s0, s1
  jump block1(n)
block1(i: i64):
  q = load.i64 s1
  k = iconst.i64 9
  store k, q
  v = load.i64 s0
  one = iconst.i64 1
  ni = isub i, one
  brif ni, block1(ni), block2
block2:
  return v
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let b1 = f.layout[1];
        let mut store_q = None;
        let mut load_s0 = None;
        for &i in f.block_insts(b1) {
            match *f.inst(i) {
                InstData::Store { value, addr, offset, .. } => {
                    store_q = Some((i, loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))));
                }
                InstData::Load { ty, addr, offset, .. } => {
                    let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                    if matches!(l.base, Base::Slot(s) if s == StackSlot::new(0)) {
                        load_s0 = Some(l);
                    }
                }
                _ => {}
            }
        }
        let (store_i, store_loc) = store_q.unwrap();
        assert!(a.may_alias_at(b1, store_i, &store_loc, &load_s0.unwrap()));
    }

    #[test]
    fn branch_rebuilt_slot_difference_aliases_target_slot() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Reproduces branch-rebuilt pointer difference laundering:
        // `@escape(&A)`, `@escape(&B)`, `d = &B - &A`, rebuild `d` bit-by-bit
        // via `brif (d & (1 << i))`, `store 1 -> B`, `store 2 -> &A + rebuilt_d`,
        // `load B` -> MUST alias and return 2 at `cse`, O2, and O3.
        let src_opaque = r#"
decl @escape(i64) import
func @f() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  pa = stack_addr ss0
  pb = stack_addr ss1
  call @escape(pa)
  call @escape(pb)
  d = isub pb, pa
  z = iconst.i64 0
  k64 = iconst.i64 64
  k1 = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, k64
  brif done, block5, block2
block2:
  mask = ishl k1, i
  bit = band d, mask
  brif bit, block3, block4(acc)
block3:
  nacc = bor acc, mask
  jump block4(nacc)
block4(acc2: i64):
  ni = iadd i, k1
  jump block1(ni, acc2)
block5:
  p = iadd pa, acc
  k2 = iconst.i64 2
  store k1, pb
  store k2, p
  r = load.i64 pb
  return r
}
"#;
        let m = forge_ir::parse::parse_module(src_opaque).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_cx(f, &cx);
        let b5 = f.layout[5];
        let mut store_p = None;
        let mut load_b = None;
        for &i in f.block_insts(b5) {
            match *f.inst(i) {
                InstData::Store { value, addr, offset, .. } => {
                    let l = loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()));
                    if matches!(l.base, Base::Val(_)) {
                        store_p = Some((i, l));
                    }
                }
                InstData::Load { ty, addr, offset, .. } => {
                    load_b = Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes())));
                }
                _ => {}
            }
        }
        let (store_p_i, store_p_loc) = store_p.unwrap();
        let load_b_loc = load_b.unwrap();
        assert!(a.may_alias(&store_p_loc, &load_b_loc));
        assert!(a.may_alias(&load_b_loc, &store_p_loc));
        assert!(a.may_alias_at(b5, store_p_i, &store_p_loc, &load_b_loc));

        // End-to-end executable version (using `icmp ne (d & mask), 0` as well as
        // direct `brif (d & mask)`): must return 2 after `cse`, O2, and O3.
        for use_icmp_zero in [false, true] {
            let cond_ir = if use_icmp_zero {
                "  bit = band d, mask\n  nz = icmp ne bit, z\n  brif nz, block3, block4(acc)"
            } else {
                "  bit = band d, mask\n  brif bit, block3, block4(acc)"
            };
            let runnable = format!(r#"
func @escape(i64, i64) local {{
block0(p: i64, sink: i64):
  store p, sink
  return
}}
func @f(i64) -> i64 local {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(sink: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  call @escape(pa, sink)
  call @escape(pb, sink)
  d = isub pb, pa
  z = iconst.i64 0
  k64 = iconst.i64 64
  k1 = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, k64
  brif done, block5, block2
block2:
  mask = ishl k1, i
{cond_ir}
block3:
  nacc = bor acc, mask
  jump block4(nacc)
block4(acc2: i64):
  ni = iadd i, k1
  jump block1(ni, acc2)
block5:
  p = iadd pa, acc
  k2 = iconst.i64 2
  store k1, pb
  store k2, p
  r = load.i64 pb
  return r
}}
func @main() -> i64 export {{
  ss0 = slot 8 align 8
block0:
  sink = stack_addr ss0
  r = call @f(sink)
  return r
}}
"#);
            let orig = forge_ir::parse::parse_module(&runnable).unwrap();
            forge_ir::verify::verify_module(&orig).unwrap();
            let main_id = orig.decls.func_by_name("main").unwrap();
            let f_id = orig.decls.func_by_name("f").unwrap();
            let base = run_outcome(&orig, main_id, &[], 5000);
            assert_eq!(base.result, Ok(vec![Val::i64(2)]), "use_icmp_zero={use_icmp_zero}");

            // `cse` alone
            let mut m_cse = orig.clone();
            let cx = crate::PassCtx { decls: &m_cse.decls, level: crate::OptLevel::O3, attrs: None };
            crate::cse::cse(m_cse.bodies[f_id.index()].as_mut().unwrap(), &cx);
            forge_ir::verify::verify_module(&m_cse).unwrap();
            let got_cse = run_outcome(&m_cse, main_id, &[], 5000);
            check_refines(&base, &got_cse).unwrap_or_else(|e| panic!("cse use_icmp_zero={use_icmp_zero}: {e}\n{m_cse}"));
            assert_eq!(got_cse.result, Ok(vec![Val::i64(2)]));

            // Full O2 and O3 pipelines
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m_opt = orig.clone();
                crate::optimize_module(&mut m_opt, level);
                forge_ir::verify::verify_module(&m_opt).unwrap();
                let got = run_outcome(&m_opt, main_id, &[], 5000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("{level:?} use_icmp_zero={use_icmp_zero}: {e}\n{m_opt}"));
                assert_eq!(got.result, Ok(vec![Val::i64(2)]));
            }
        }

        // Direct in-bounds null check `icmp eq/ne stack_addr, 0` must NOT leak
        // a captured stack slot, preserving disjoint-slot NoAlias.
        let null_check_safe = r#"
decl @escape(i64) import
func @f(i64) -> i64 export {
  ss0 = slot 64 align 8
  ss1 = slot 64 align 8
block0(j: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  call @escape(pa)
  call @escape(pb)
  z = iconst.i64 0
  nz = icmp ne pa, z
  brif nz, block1, block2
block1:
  wa = iadd pa, j
  k1 = iconst.i64 1
  store k1, wa
  r = load.i64 pb
  return r
block2:
  return z
}
"#;
        assert!(!first_two_alias(null_check_safe));
    }

    #[test]
    fn isub_table_lookup_laundered_slot_difference_aliases_target_slot() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Reproduces self-tainted `isub` (and `iadd`) table-lookup laundering:
        // `d = &B - &A`; rebuild `d` bit-by-bit via a 2-entry table in `A`
        // (e.g. `load (isub pa8, ((1 - ((d >> i) & 1)) << 3))`), with no branch on `d`.
        // `store 1 -> B`, `store 2 -> &A + rebuilt_d`, `load B` must alias and return 2
        // at `cse`, `licm,cse`, O2, and O3.
        let variants: &[(&str, &str, &str, bool)] = &[
            (
                "isub_pa8_load",
                "  store z, pa\n  store k1, pa8\n",
                "  sh = ushr d, i\n  bit = band sh, k1\n  nb = isub k1, bit\n  o = ishl nb, k3\n  ta = isub pa8, o\n  v = load.i64 ta\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                false,
            ),
            (
                "isub_pa8_store",
                "",
                "  store z, pa\n  store z, pa8\n  sh = ushr d, i\n  bit = band sh, k1\n  nb = isub k1, bit\n  o = ishl nb, k3\n  ta = isub pa8, o\n  store k1, ta\n  v = load.i64 pa8\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                false,
            ),
            (
                "isub_pa8_load_post_escape",
                "  store z, pa\n  store k1, pa8\n",
                "  sh = ushr d, i\n  bit = band sh, k1\n  nb = isub k1, bit\n  o = ishl nb, k3\n  ta = isub pa8, o\n  v = load.i64 ta\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                true,
            ),
            (
                "isub_neg_off_load",
                "  store z, pa\n  store k1, pa8\n",
                "  sh = ushr d, i\n  bit = band sh, k1\n  off = ishl bit, k3\n  noff = isub z, off\n  ta = isub pa, noff\n  v = load.i64 ta\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                false,
            ),
            (
                "isub_neg_off_store",
                "",
                "  store z, pa\n  store z, pa8\n  sh = ushr d, i\n  bit = band sh, k1\n  off = ishl bit, k3\n  noff = isub z, off\n  ta = isub pa, noff\n  store k1, ta\n  v = load.i64 pa8\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                false,
            ),
            (
                "isub_neg_off_load_post_escape",
                "  store z, pa\n  store k1, pa8\n",
                "  sh = ushr d, i\n  bit = band sh, k1\n  off = ishl bit, k3\n  noff = isub z, off\n  ta = isub pa, noff\n  v = load.i64 ta\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                true,
            ),
            (
                "iadd_load",
                "  store z, pa\n  store k1, pa8\n",
                "  sh = ushr d, i\n  bit = band sh, k1\n  off = ishl bit, k3\n  ta = iadd pa, off\n  v = load.i64 ta\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                false,
            ),
            (
                "iadd_store",
                "",
                "  store z, pa\n  store z, pa8\n  sh = ushr d, i\n  bit = band sh, k1\n  off = ishl bit, k3\n  ta = iadd pa, off\n  store k1, ta\n  v = load.i64 pa8\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                false,
            ),
            (
                "iadd_load_post_escape",
                "  store z, pa\n  store k1, pa8\n",
                "  sh = ushr d, i\n  bit = band sh, k1\n  off = ishl bit, k3\n  ta = iadd pa, off\n  v = load.i64 ta\n  vs = ishl v, i\n  nacc = bor acc, vs\n",
                true,
            ),
        ];

        for &(label, pre, loop_body, escape_after_loop) in variants {
            let esc = if escape_after_loop {
                "  call @escape(pa, sink)\n  call @escape(pb, sink)\n"
            } else {
                ""
            };
            let src = format!(r#"
func @escape(i64, i64) local {{
block0(p: i64, sink: i64):
  store p, sink
  return
}}
func @f(i64) -> i64 local {{
  ss0 = slot 16 align 8
  ss1 = slot 8 align 8
block0(sink: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  z = iconst.i64 0
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  k8 = iconst.i64 8
  k64 = iconst.i64 64
  pa8 = iadd pa, k8
{pre}  d = isub pb, pa
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, k64
  brif done, block3, block2
block2:
{loop_body}  ni = iadd i, k1
  jump block1(ni, nacc)
block3:
{esc}  p = iadd pa, acc
  k2 = iconst.i64 2
  store k1, pb
  store k2, p
  r = load.i64 pb
  return r
}}
func @main() -> i64 export {{
  ss0 = slot 8 align 8
block0:
  sink = stack_addr ss0
  r = call @f(sink)
  return r
}}
"#);
            let orig = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{label}: {e:?}\n{src}"));
            forge_ir::verify::verify_module(&orig).unwrap();
            let main_id = orig.decls.func_by_name("main").unwrap();
            let f_id = orig.decls.func_by_name("f").unwrap();

            // Static alias query on @f: `store k2, p` vs `load.i64 pb`.
            {
                let f = orig.body(f_id).unwrap();
                let cx = crate::PassCtx { decls: &orig.decls, level: crate::OptLevel::O3, attrs: None };
                let a = AliasInfo::compute_cx(f, &cx);
                let b3 = *f.layout.last().unwrap();
                let mut store_p = None;
                let mut load_b = None;
                for &i in f.block_insts(b3) {
                    match *f.inst(i) {
                        InstData::Store { value, addr, offset, .. } => {
                            let l = loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()));
                            if matches!(l.base, Base::Val(_)) {
                                store_p = Some((i, l));
                            }
                        }
                        InstData::Load { ty, addr, offset, .. } => {
                            load_b = Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes())));
                        }
                        _ => {}
                    }
                }
                let (si, sl) = store_p.unwrap();
                let ll = load_b.unwrap();
                assert!(a.may_alias(&sl, &ll), "{label}: expected may_alias(store p, load pb)");
                assert!(a.may_alias(&ll, &sl), "{label}: expected may_alias(load pb, store p)");
                assert!(a.may_alias_at(b3, si, &sl, &ll), "{label}: expected may_alias_at(store p, load pb)");
            }

            let base = run_outcome(&orig, main_id, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(2)]), "{label}: base");

            for (name, passes) in [("cse", &["cse"][..]), ("licm,cse", &["licm", "cse"][..])] {
                let mut m = orig.clone();
                let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
                crate::run_passes(passes, m.bodies[f_id.index()].as_mut().unwrap(), &cx);
                forge_ir::verify::verify_module(&m).unwrap();
                let got = run_outcome(&m, main_id, &[], 50_000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("{label} {name}: {e}\n{m}"));
                assert_eq!(got.result, Ok(vec![Val::i64(2)]), "{label} {name}");
            }

            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                forge_ir::verify::verify_module(&m).unwrap();
                let got = run_outcome(&m, main_id, &[], 50_000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("{label} {level:?}: {e}\n{m}"));
                assert_eq!(got.result, Ok(vec![Val::i64(2)]), "{label} {level:?}");
            }
        }
    }

    #[test]
    fn wrapping_induction_pointer_and_large_offsets_do_not_prove_disjoint() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Case 1: induction pointer starts at `base + 8` and steps by
        // `0x7fff_ffff_ffff_fffc` so on iteration 2 `p == base (mod 2^64)`.
        // `*p = 99` aliases `*base` and the sum must be 1 + 1 + 99 + 99 = 200.
        let wrap_iv = r#"
func @bug_alias_lb(i64) -> i64 local {
  deref_args 0 16
  noalias_args 0
block0(base: i64):
  k8 = iconst.i64 8
  p0 = iadd base, k8
  z = iconst.i64 0
  i0 = iconst.i32 0
  jump block1(i0, z, p0)
block1(i: i32, sum: i64, p: i64):
  k4 = iconst.i32 4
  cond = icmp ult i, k4
  brif cond, block4, block5
block4:
  k1 = iconst.i32 1
  ni = iadd i, k1
  k2 = iconst.i32 2
  is2 = icmp eq i, k2
  brif is2, block2, block3
block2:
  k99 = iconst.i64 99
  store notrap k99, p
  jump block3
block3:
  v = load.i64 notrap base
  nsum = iadd sum, v
  step = iconst.i64 9223372036854775804
  np = iadd p, step
  jump block1(ni, nsum, np)
block5:
  return sum
}
func @main() -> i64 export {
  ss0 = slot 16 align 8
block0:
  a = stack_addr ss0
  k1 = iconst.i64 1
  k2 = iconst.i64 2
  store k1, a
  store k2, a+8
  r = call @bug_alias_lb(a)
  return r
}
"#;
        let orig = forge_ir::parse::parse_module(wrap_iv).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let f_id = orig.decls.func_by_name("bug_alias_lb").unwrap();
        let main_id = orig.decls.func_by_name("main").unwrap();
        let f = orig.body(f_id).unwrap();
        let cx = crate::PassCtx { decls: &orig.decls, level: crate::OptLevel::O3, attrs: None };
        let a = AliasInfo::compute_with_lower_bounds(f, &cx);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        assert_eq!(locs.len(), 2);
        assert!(a.may_alias(&locs[0], &locs[1]), "wrapping induction step must alias base");

        let base = run_outcome(&orig, main_id, &[], 50_000);
        assert_eq!(base.result, Ok(vec![Val::i64(200)]));
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut m = orig.clone();
            crate::optimize_module(&mut m, level);
            forge_ir::verify::verify_module(&m).unwrap();
            let got = run_outcome(&m, main_id, &[], 50_000);
            check_refines(&base, &got).unwrap_or_else(|e| panic!("{level:?}: {e}\n{m}"));
            assert_eq!(got.result, Ok(vec![Val::i64(200)]), "{level:?}");
        }

        // Case 2: large positive constant steps (`1 << 32`, `1 << 40`) and
        // dynamic non-negative steps (`uext(u32) << 7`) must not form `iv`.
        for step_ir in [
            "step = iconst.i64 4294967296\n  np = iadd p, step",
            "step = iconst.i64 1099511627776\n  np = iadd p, step",
            "u = uext.i64 i\n  k7 = iconst.i64 7\n  step = ishl u, k7\n  np = iadd p, step",
        ] {
            let src = wrap_iv.replace("step = iconst.i64 9223372036854775804\n  np = iadd p, step", step_ir);
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.body(m.decls.func_by_name("bug_alias_lb").unwrap()).unwrap();
            let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let a = AliasInfo::compute_with_lower_bounds(f, &cx);
            let locs: Vec<Loc> = f
                .layout_insts()
                .filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                    InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                    _ => None,
                })
                .collect();
            assert!(a.may_alias(&locs[0], &locs[1]), "step must alias:\n{step_ir}");
        }

        // Case 3: non-loop 64-bit wrapping offset chain
        // `base + (2^63 - 8) + uext(16u32) + (2^63 - 8) == base (mod 2^64)`.
        let wrap_nonloop = r#"
func @f(i64, i32) -> i64 export {
block0(base: i64, idx: i32):
  big = iconst.i64 9223372036854775800
  q1 = iadd base, big
  u = uext.i64 idx
  q2 = iadd q1, u
  b = iadd q2, big
  x = load.i64 base
  store x, b
  return x
}
"#;
        let m = forge_ir::parse::parse_module(wrap_nonloop).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let ana = crate::util::analyses_rpo(f);
        let a = AliasInfo::compute_lb::<false>(f, ana.rpo(), None, true);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        assert!(a.may_alias(&locs[0], &locs[1]), "non-loop 64-bit wrapping chain must alias");

        // Case 4 (positive): a small constant step (e.g. 8 or 64) starting at
        // `base + 8` still proves disjoint from `*base`.
        for step in [8i64, 64] {
            let src = wrap_iv.replace("9223372036854775804", &step.to_string());
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let f = m.body(m.decls.func_by_name("bug_alias_lb").unwrap()).unwrap();
            let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let a = AliasInfo::compute_with_lower_bounds(f, &cx);
            let locs: Vec<Loc> = f
                .layout_insts()
                .filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                    InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                    _ => None,
                })
                .collect();
            assert!(!a.may_alias(&locs[0], &locs[1]), "small constant step {step} should stay disjoint");
        }
    }

    #[test]
    fn noalias_control_flow_and_table_leaks_alias_reconstructed_pointer() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Reconstruct a `noalias` parameter bit-by-bit via `band` + `brif`
        // (and `icmp ne 0` + `brif`), write 99 through the reconstructed
        // pointer, and reload `*p`. Must alias and return 99 at O2/O3.
        for use_icmp in [false, true] {
            let branch = if use_icmp {
                "  bit = band p, mask\n  nz = icmp ne bit, z\n  brif nz, block3, block4(acc)"
            } else {
                "  bit = band p, mask\n  brif bit, block3, block4(acc)"
            };
            let src = format!(r#"
func @f(i64) -> i64 local {{
  noalias_args 0
block0(p: i64):
  k10 = iconst.i64 10
  store k10, p
  z = iconst.i64 0
  k64 = iconst.i64 64
  k1 = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, k64
  brif done, block5, block2
block2:
  mask = ishl k1, i
{branch}
block3:
  nacc = bor acc, mask
  jump block4(nacc)
block4(acc2: i64):
  ni = iadd i, k1
  jump block1(ni, acc2)
block5:
  k99 = iconst.i64 99
  store k99, acc
  r = load.i64 p
  return r
}}
func @main() -> i64 export {{
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  r = call @f(p)
  return r
}}
"#);
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            forge_ir::verify::verify_module(&orig).unwrap();
            let main_id = orig.decls.func_by_name("main").unwrap();
            let base = run_outcome(&orig, main_id, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(99)]));
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                forge_ir::verify::verify_module(&m).unwrap();
                let got = run_outcome(&m, main_id, &[], 50_000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("use_icmp={use_icmp} {level:?}: {e}\n{m}"));
                assert_eq!(got.result, Ok(vec![Val::i64(99)]));
            }
        }

        // Table-lookup laundering of a `noalias` parameter: `load TABLE[(p & 1) << 3]`.
        let table_src = r#"
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00"
func @f(i64) -> i64 export {
  noalias_args 0
block0(p: i64):
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  b = band p, k1
  off = ishl b, k3
  tbl = symbol_addr @tbl
  addr = iadd tbl, off
  q = load.i64 addr
  v = load.i64 p
  store v, q
  return v
}
"#;
        let m = forge_ir::parse::parse_module(table_src).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        // locs[1] is `load p`, locs[2] is `store v, q`.
        assert!(a.may_alias(&locs[1], &locs[2]), "table-laundered noalias address must alias");

        // Positive: a direct null check and a same-root equality compare on a
        // `noalias` parameter keep it disjoint from an unrelated pointer.
        let safe_src = r#"
func @f(i64, i64, i64) -> i64 export {
  noalias_args 0
block0(p: i64, n: i64, other: i64):
  z = iconst.i64 0
  nn = icmp ne p, z
  brif nn, block1, block3
block1:
  end = iadd p, n
  ne = icmp ne p, end
  brif ne, block2, block3
block2:
  v = load.i64 p
  store v, other
  return v
block3:
  return z
}
"#;
        let m = forge_ir::parse::parse_module(safe_src).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let a = AliasInfo::compute(f);
        let locs: Vec<Loc> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                _ => None,
            })
            .collect();
        assert!(!a.may_alias(&locs[0], &locs[1]), "null check and same-root eq compare must keep noalias disjoint");
    }

    #[test]
    fn null_tested_callee_captures_shifted_but_not_direct_args() {
        use forge_interp::{Val, check_refines, run_outcome};

        let src = r#"
func @is_null(i64) -> i8 local noinline {
block0(p: i64):
  z = iconst.i64 0
  c = icmp eq p, z
  return c
}
func @read_only(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 p
  return v
}
func @direct_slot_scan() -> i64 export {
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
  shifted = iadd x, neg
  hit = call @is_null(shifted)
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
func @direct_noalias_scan(i64, i64) -> i64 local noinline {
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
  shifted = iadd p, neg
  hit = call @is_null(shifted)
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
func @run_direct_noalias_scan() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  x = stack_addr ss0
  y = stack_addr ss1
  v = call @direct_noalias_scan(x, y)
  return v
}
func @const_offset_slot_null_test(i64) -> i64 local {
  ss0 = slot 8 align 8
block0(other: i64):
  x = stack_addr ss0
  k16 = iconst.i64 16
  shifted = iadd x, k16
  _c = call @is_null(shifted)
  v = load.i64 x
  store v, other
  return v
}
func @safe_direct_noalias_null_test(i64, i64) -> i64 local {
  noalias_args 0
block0(p: i64, other: i64):
  _c = call @is_null(p)
  v = load.i64 p
  store v, other
  return v
}
func @safe_direct_slot_null_test(i64) -> i64 local {
  ss0 = slot 8 align 8
block0(other: i64):
  x = stack_addr ss0
  _c = call @is_null(x)
  v = load.i64 x
  store v, other
  return v
}
func @safe_shifted_read_only_noalias(i64, i64, i64) -> i64 local {
  noalias_args 0
block0(p: i64, k: i64, other: i64):
  q = iadd p, k
  _r = call @read_only(q)
  v = load.i64 p
  store v, other
  return v
}
func @safe_shifted_read_only_slot(i64, i64) -> i64 local {
  ss0 = slot 16 align 8
block0(k: i64, other: i64):
  x = stack_addr ss0
  q = iadd x, k
  _r = call @read_only(q)
  v = load.i64 x
  store v, other
  return v
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let table = crate::fnattr::solve_module(&orig.bodies, &orig.decls).unwrap();
        let cx = crate::PassCtx {
            decls: &orig.decls,
            level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }),
        };

        let check_pair = |name: &str, expect_alias: bool| {
            let f = orig.body(orig.decls.func_by_name(name).unwrap()).unwrap();
            let a = AliasInfo::compute_cx(f, &cx);
            let locs: Vec<Loc> = f
                .layout_insts()
                .filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                    InstData::Store { value, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                    _ => None,
                })
                .collect();
            assert_eq!(a.may_alias(&locs[0], &locs[1]), expect_alias, "{name}");
        };

        // Constant-offset `stack_addr + 16` passed to `null_tested` callee must capture.
        check_pair("const_offset_slot_null_test", true);
        // Direct unmodified `p` / `stack_addr` to `is_null` stays disjoint.
        check_pair("safe_direct_noalias_null_test", false);
        check_pair("safe_direct_slot_null_test", false);
        // Shifted arg to non-`null_tested` `nocapture` callee stays disjoint.
        check_pair("safe_shifted_read_only_noalias", false);
        check_pair("safe_shifted_read_only_slot", false);

        // End-to-end O2/O3 execution of both stack-slot and `noalias` direct `is_null(p + k)` scans.
        for entry in ["direct_slot_scan", "run_direct_noalias_scan"] {
            let id = orig.decls.func_by_name(entry).unwrap();
            let base = run_outcome(&orig, id, &[], 50_000);
            assert_eq!(base.result, Ok(vec![Val::i64(99)]), "{entry} baseline");
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                forge_ir::verify::verify_module(&m).unwrap();
                let got = run_outcome(&m, id, &[], 50_000);
                check_refines(&base, &got).unwrap_or_else(|e| panic!("{entry} {level:?}: {e}\n{m}"));
                assert_eq!(got.result, Ok(vec![Val::i64(99)]), "{entry} {level:?}");
            }
        }
    }

    #[test]
    fn call_captures_of_the_last_taint_round_are_those_of_the_fixed_point() {
        // The store at the end of the loop body captures `p`: the first round
        // walks the calls at the loop head and after the loop before it, the
        // second sees them with `p` captured. The call before the loop never
        // sees it.
        let src = r#"
decl @opaque_use(i64) import
func @f(i64, i64, i64) -> i64 export {
  noalias_args 0
block0(p: i64, n: i64, out: i64):
  call @opaque_use(n)
  jump block1(n)
block1(i: i64):
  call @opaque_use(i)
  brif i, block2, block3
block2:
  store p, out
  one = iconst.i64 1
  i2 = isub i, one
  jump block1(i2)
block3:
  call @opaque_use(n)
  v = load.i64 p
  return v
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cfg = forge_ir::analysis::Cfg::compute(f);
        let rpo = forge_ir::analysis::reverse_postorder(f, &cfg);
        let p = f.block_params(rpo[0])[0];
        let mut root = vec![ROOT_NONE; f.values.len()];
        root[p.index()] = 0;
        let root_bit = [(0u32, 1u32)];
        let (taint, captured, _, call_cap, _, _) =
            TaintWalk::compute::<false>(f, &rpo, None, &root, &root_bit, Vec::new(), Vec::new(), Vec::new());
        assert!(!taint.is_empty(), "the walk settles");
        assert_eq!(captured, 1);
        let calls: Vec<Inst> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).map(|(_, i)| i).collect();
        assert_eq!(call_cap, vec![(calls[0], 0), (calls[1], 1), (calls[2], 1)]);
        // Without the capture, no call sees one and none is listed.
        let no_store = src.replace("  store p, out\n", "");
        let m = forge_ir::parse::parse_module(&no_store).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let cfg = forge_ir::analysis::Cfg::compute(f);
        let rpo = forge_ir::analysis::reverse_postorder(f, &cfg);
        let mut root = vec![ROOT_NONE; f.values.len()];
        root[f.block_params(rpo[0])[0].index()] = 0;
        let (taint, captured, _, call_cap, _, _) =
            TaintWalk::compute::<false>(f, &rpo, None, &root, &root_bit, Vec::new(), Vec::new(), Vec::new());
        assert!(!taint.is_empty() && captured == 0 && call_cap.is_empty(), "{captured} {call_cap:?}");
    }

    #[test]
    fn pure_math_libcall_respects_errnomem_aliasing() {
        let src = r#"
data @local_g local data align 4 zero 4
data @ext_errno import data align 4 zero 4
decl @capture(i64) import
decl @opaque() import
decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__errno_location() -> i64 import nounwind
decl @tanf(f32) -> f32 import nounwind
decl @logf(f32) -> f32 import nounwind
func @f(i64, i64, i64, f32) -> f32 export {
  deref_args 0 648
  noalias_args 0
  ss0 = slot 8 align 4
block0(s: i64, raw: i64, vi: i64, x: f32):
  sp = stack_addr ss0
  call @capture(sp)
  call @capture(s)
  k8 = iconst.i64 8
  hp = call @__rust_alloc(k8, k8)
  call @capture(hp)
  ep = call @__errno_location()
  lg = symbol_addr @local_g
  eg = symbol_addr @ext_errno
  k16 = iconst.i64 16
  in_bounds = icmp ult vi, k16
  brif in_bounds, block1, block2
block1:
  k40 = iconst.i64 40
  off = imul vi, k40
  v = iadd s, off
  stage = load.i8 v+37
  brif stage, block3, block2
block3:
  a = call @tanf(x)
  b = call @logf(a)
  call @opaque()
  s_direct = load.f32 s+32
  s_idx = load.f32 v+32
  slot_v = load.f32 sp
  heap_v = load.f32 hp
  local_v = load.f32 lg
  raw_v = load.f32 raw
  err_v = load.f32 ep
  ext_v = load.f32 eg
  sum0 = fadd b, s_direct
  sum1 = fadd sum0, s_idx
  sum2 = fadd sum1, slot_v
  sum3 = fadd sum2, heap_v
  sum4 = fadd sum3, local_v
  sum5 = fadd sum4, raw_v
  sum6 = fadd sum5, err_v
  sum7 = fadd sum6, ext_v
  return sum7
block2:
  return x
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        let sums = crate::fnattr::Summaries::new(&m.decls);
        let cx = crate::PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &sums, hidden: None }),
        };
        let a = AliasInfo::compute_cx(f, &cx);
        let b3 = f.layout.iter().copied().find(|&b| {
            f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == "tanf"))
        }).unwrap();
        let calls: Vec<Inst> = f.block_insts(b3).iter().copied().filter(|&i| matches!(f.inst(i), InstData::Call { .. })).collect();
        let loads: Vec<Loc> = f
            .block_insts(b3)
            .iter()
            .filter_map(|&i| match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(ty.bytes()))),
                _ => None,
            })
            .collect();
        let (tanf_call, logf_call, opaque_call) = (calls[0], calls[1], calls[2]);
        assert_eq!(loads.len(), 8);
        // Identified non-errno objects: direct noalias, bounded dynamic noalias,
        // captured stack slot, captured fresh alloc, module-local static.
        for (idx, name) in [(0, "s+32"), (1, "v+32"), (2, "slot"), (3, "heap"), (4, "local_g")] {
            assert!(!a.call_may_write(f, &cx, tanf_call, &loads[idx]), "tanf must not write {name}");
            assert!(!a.call_may_read(f, &cx, tanf_call, &loads[idx]), "tanf must not read {name}");
            assert!(!a.call_may_write(f, &cx, logf_call, &loads[idx]), "logf must not write {name}");
            assert!(!a.call_may_read(f, &cx, logf_call, &loads[idx]), "logf must not read {name}");
            // Opaque call after capture MUST still clobber every escaped object.
            assert!(a.call_may_write(f, &cx, opaque_call, &loads[idx]), "opaque must clobber {name}");
            assert!(a.call_may_read(f, &cx, opaque_call, &loads[idx]), "opaque must read {name}");
        }
        // Raw pointer, __errno_location() pointer, and imported data MAY alias errno.
        for (idx, name) in [(5, "raw"), (6, "errno"), (7, "ext_errno")] {
            assert!(a.call_may_write(f, &cx, tanf_call, &loads[idx]), "tanf may write {name}");
            assert!(a.call_may_write(f, &cx, logf_call, &loads[idx]), "logf may write {name}");
            // Pure math libcalls never read addressable memory.
            assert!(!a.call_may_read(f, &cx, tanf_call, &loads[idx]), "tanf must not read {name}");
            assert!(!a.call_may_read(f, &cx, logf_call, &loads[idx]), "logf must not read {name}");
        }

        // Negative: out-of-bounds dynamic index (`vi < 17` => `16 * 40 + 32 + 4 = 676 > 648`)
        // on a leaked `noalias` param must stay conservative across `tanf`.
        let oob = src.replace("k16 = iconst.i64 16", "k16 = iconst.i64 17");
        let m2 = forge_ir::parse::parse_module(&oob).unwrap();
        let f2 = m2.body(m2.decls.func_by_name("f").unwrap()).unwrap();
        let sums2 = crate::fnattr::Summaries::new(&m2.decls);
        let cx2 = crate::PassCtx {
            decls: &m2.decls,
            level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &sums2, hidden: None }),
        };
        let a2 = AliasInfo::compute_cx(f2, &cx2);
        let b3_2 = f2.layout.iter().copied().find(|&b| {
            f2.block_insts(b).iter().any(|&i| matches!(*f2.inst(i), InstData::Call { callee, .. } if m2.decls.func(callee).name == "tanf"))
        }).unwrap();
        let tanf2 = f2.block_insts(b3_2).iter().copied().find(|&i| matches!(*f2.inst(i), InstData::Call { callee, .. } if m2.decls.func(callee).name == "tanf")).unwrap();
        let loads2: Vec<Loc> = f2
            .block_insts(b3_2)
            .iter()
            .filter_map(|&i| match *f2.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f2, addr, i64::from(offset), u64::from(ty.bytes()))),
                _ => None,
            })
            .collect();
        assert!(a2.call_may_write(f2, &cx2, tanf2, &loads2[1]), "out-of-bounds dynamic offset may alias errno");

        // Negative: when the module itself defines `__errno_location`, a local
        // TLS/data symbol in the same module may back `errno`, so pure math
        // libcalls must conservatively treat it as clobbered.
        let libc_src = r#"
data @ERRNO local tls align 4 zero 4
decl @logf(f32) -> f32 import nounwind
func @__errno_location() -> i64 export {
block0:
  g = tls_addr @ERRNO
  return g
}
func @f(f32) -> i32 export {
block0(x: f32):
  ep = tls_addr @ERRNO
  z = iconst.i32 0
  store.i32 z, ep
  _ = call @logf(x)
  r = load.i32 ep
  return r
}
"#;
        let m3 = forge_ir::parse::parse_module(libc_src).unwrap();
        let f3 = m3.body(m3.decls.func_by_name("f").unwrap()).unwrap();
        let sums3 = crate::fnattr::Summaries::new(&m3.decls);
        let cx3 = crate::PassCtx {
            decls: &m3.decls,
            level: crate::OptLevel::O3,
            attrs: Some(crate::fnattr::AttrView { table: &sums3, hidden: None }),
        };
        let a3 = AliasInfo::compute_cx(f3, &cx3);
        let b0_3 = f3.entry_block().unwrap();
        let logf3 = f3
            .block_insts(b0_3)
            .iter()
            .copied()
            .find(|&i| matches!(*f3.inst(i), InstData::Call { callee, .. } if m3.decls.func(callee).name == "logf"))
            .unwrap();
        let load3 = f3
            .block_insts(b0_3)
            .iter()
            .find_map(|&i| match *f3.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f3, addr, i64::from(offset), u64::from(ty.bytes()))),
                _ => None,
            })
            .unwrap();
        assert!(a3.call_may_write(f3, &cx3, logf3, &load3), "module-defined errno TLS symbol must stay clobbered across logf");

        // Negative: non-nounwind import is not a pure math libcall.
        let unw = format!("unwind\n{}", src.replace("decl @tanf(f32) -> f32 import nounwind", "decl @tanf(f32) -> f32 import"));
        let m3 = forge_ir::parse::parse_module(&unw).unwrap();
        let f3 = m3.body(m3.decls.func_by_name("f").unwrap()).unwrap();
        let cx3 = crate::PassCtx { decls: &m3.decls, level: crate::OptLevel::O3, attrs: None };
        let a3 = AliasInfo::compute_cx(f3, &cx3);
        let b3_3 = f3.layout.iter().copied().find(|&b| {
            f3.block_insts(b).iter().any(|&i| matches!(*f3.inst(i), InstData::Call { callee, .. } if m3.decls.func(callee).name == "tanf"))
        }).unwrap();
        let tanf3 = f3.block_insts(b3_3).iter().copied().find(|&i| matches!(*f3.inst(i), InstData::Call { callee, .. } if m3.decls.func(callee).name == "tanf")).unwrap();
        let loads3: Vec<Loc> = f3
            .block_insts(b3_3)
            .iter()
            .filter_map(|&i| match *f3.inst(i) {
                InstData::Load { ty, addr, offset, .. } => Some(loc(f3, addr, i64::from(offset), u64::from(ty.bytes()))),
                _ => None,
            })
            .collect();
        assert!(a3.call_may_write(f3, &cx3, tanf3, &loads3[0]));
        assert!(a3.call_may_read(f3, &cx3, tanf3, &loads3[0]));
    }

    #[test]
    fn span_walk_uses_single_pred_brif_upper_bound_only_when_guarded() {
        let guarded = r#"
func @f(i64, i64) -> i64 export {
block0(s: i64, vi: i64):
  k16 = iconst.i64 16
  ok = icmp ult vi, k16
  brif ok, block1, block2
block1:
  k40 = iconst.i64 40
  off = imul vi, k40
  v = iadd s, off
  a = load.i32 v+32
  b = load.i64 s+640
  ae = uext.i64 a
  r = iadd ae, b
  return r
block2:
  z = iconst.i64 0
  return z
}
"#;
        assert!(!first_two_alias(guarded), "vi < 16 keeps v+32 inside [s+32, s+636), disjoint from s+640");

        // Negative: a second unguarded predecessor reaching block1 invalidates the guard.
        let unguarded = r#"
func @f(i64, i64, i8) -> i64 export {
block0(s: i64, vi: i64, bypass: i8):
  brif bypass, block1, block3
block3:
  k16 = iconst.i64 16
  ok = icmp ult vi, k16
  brif ok, block1, block2
block1:
  k40 = iconst.i64 40
  off = imul vi, k40
  v = iadd s, off
  a = load.i32 v+32
  b = load.i64 s+640
  ae = uext.i64 a
  r = iadd ae, b
  return r
block2:
  z = iconst.i64 0
  return z
}
"#;
        assert!(first_two_alias(unguarded), "unguarded predecessor must prevent bounded span");
    }
}
