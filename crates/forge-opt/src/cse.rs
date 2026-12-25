//! Dominator-scoped common subexpression elimination ("EarlyCSE").
//!
//! One pre-order walk of the dominator tree with scoped tables:
//! * pure instructions are hashed (commutative operands and `icmp` operand
//!   order normalized); a dominated duplicate is replaced;
//! * conditions of dominating `brif`s are recorded on the edges that are the
//!   only way into a block; dominated `icmp`s implied by them fold to
//!   constants and dominated `brif`/`select` on known conditions fold. This
//!   removes repeated bounds checks such as `i < len` inside `if i < len`,
//!   and those of every index of a window a guard proved (`i + 3 < len`
//!   inside `if i <= len && len - i >= 4`);
//! * loads are forwarded from dominating stores/loads of the same location
//!   when no may-alias write intervenes (see [`crate::alias`]). Memory facts
//!   flow into a block from its immediate dominator if the block's only
//!   predecessor is that dominator, or if no block on any path between them
//!   writes memory (bounded search); facts from `readonly` loads always flow.

use forge_ir::analysis::DomTree;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::collections::hash_map::Entry;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

thread_local! {
    static LAST_NORMALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last [`run`] call on this thread normalized any instruction's
/// operands in place (without necessarily reporting a change).
pub(crate) fn last_normalized() -> bool {
    LAST_NORMALIZED.with(|c| c.get())
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    cse(f, cx)
}

#[derive(Copy, Clone, Debug)]
struct MemFact {
    loc: Loc,
    val: Value,
    readonly: bool,
}

const MAX_MEM_FACTS: usize = 48;

fn order_mask(cc: IntCC) -> u8 {
    use IntCC::*;
    // Bits for less, equal and greater, in the comparison's order.
    match cc {
        Ult | Slt => 0b001,
        Eq => 0b010,
        Ugt | Sgt => 0b100,
        Ne => 0b101,
        Ule | Sle => 0b011,
        Uge | Sge => 0b110,
    }
}

fn strict_order(cc: IntCC) -> bool {
    matches!(cc, IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt)
}

fn orders_in_domain(cc: IntCC, signed: bool) -> u8 {
    if cc.is_signed() == signed || matches!(cc, IntCC::Eq | IntCC::Ne) {
        order_mask(cc)
    } else if strict_order(cc) {
        // Both orders agree on equality.
        order_mask(IntCC::Ne)
    } else {
        0b111
    }
}

fn decide_order(possible: u8, query: IntCC) -> Option<bool> {
    let want = order_mask(query);
    if possible & want == 0 {
        Some(false)
    } else if possible & !want == 0 {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn compare_under_relation(known: IntCC, query: IntCC) -> Option<bool> {
    decide_order(orders_in_domain(known, query.is_signed()), query)
}

fn less_cc(signed: bool, strict: bool) -> IntCC {
    match (signed, strict) {
        (false, false) => IntCC::Ule,
        (false, true) => IntCC::Ult,
        (true, false) => IntCC::Sle,
        (true, true) => IntCC::Slt,
    }
}

fn unsigned_source(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v) else { break };
        v = f.resolve(arg);
    }
    v
}

fn comparison_sources(f: &Function, cc: IntCC, a: Value, b: Value) -> (Value, Value) {
    // In unsigned order, widening does not change either operand's
    // magnitude. The two sources can have different widths.
    if cc.is_signed() { (a, b) } else { (unsigned_source(f, a), unsigned_source(f, b)) }
}

type RelationFacts = SmallVec<[(IntCC, Block); 2]>;
type UpperBounds = SmallVec<[(IntCC, Value, Block); 2]>;
type ConstantFacts = SmallVec<[(IntCC, u128, Block); 2]>;
const MAX_UPPER_BOUNDS: usize = 6;
/// Operations deep [`State::derived_range`] looks through.
const DERIVED_DEPTH: u32 = 4;
/// Index windows [`State`] keeps at once.
const MAX_WINDOWS: usize = 6;

/// Valid indices `[lo, lo + width)` below `hi`: wherever `at` dominates,
/// `lo + width <= hi` holds for the exact (unbounded) sum, so every `lo + j`
/// with `j < width` is below `hi` and does not wrap in `lo`'s type.
#[derive(Copy, Clone, Debug)]
struct Window {
    lo: Value,
    hi: Value,
    width: u128,
    at: Block,
}

/// The bit patterns satisfying `x cc k` form one inclusive, possibly
/// wrapping range. Signed order starts at the sign bit, and `ne` starts
/// immediately after the excluded value and ends immediately before it.
fn comparison_range(cc: IntCC, k: u128, max: u128) -> Option<(u128, u128)> {
    use IntCC::*;
    let sign = if cc.is_signed() { (max >> 1) + 1 } else { 0 };
    let k = k ^ sign;
    let (lo, hi) = match cc {
        Eq => (k, k),
        Ne => (k.wrapping_add(1) & max, k.wrapping_sub(1) & max),
        Slt | Ult => (0, k.checked_sub(1)?),
        Sle | Ule => (0, k),
        Sgt | Ugt => (k.checked_add(1).filter(|&n| n <= max)?, max),
        Sge | Uge => (k, max),
    };
    Some((lo ^ sign, hi ^ sign))
}

fn ranges_overlap((a, b): (u128, u128), (c, d): (u128, u128), max: u128) -> bool {
    // Two circular ranges overlap if either contains the other's start.
    (c.wrapping_sub(a) & max) <= (b.wrapping_sub(a) & max)
        || (a.wrapping_sub(c) & max) <= (d.wrapping_sub(c) & max)
}

pub(crate) fn compare_under_constant(
    ty: Type,
    known: (IntCC, u128),
    query: (IntCC, u128),
) -> Option<bool> {
    let max = mask(ty, u128::MAX);
    let range = comparison_range(known.0, known.1, max)?;
    for (cc, result) in [(query.0, false), (query.0.inverse(), true)] {
        if !comparison_range(cc, query.1, max).is_some_and(|r| ranges_overlap(range, r, max)) {
            return Some(result);
        }
    }
    None
}

/// Packs common pure [`InstData`] variants bijectively into `(u64, u64)` (16 bytes)
/// so `State::pure` uses 24-byte hash entries and 2-word equality instead of
/// whole `InstData` entries. `i128` constants are packed too, by the low 64
/// bits the IR keeps sign-extended; the SIMD variants fall back to
/// `State::pure_large`.
#[inline(always)]
fn pack_pure_key(d: &InstData) -> Option<(u64, u64)> {
    match *d {
        InstData::Iconst { ty, imm } => Some((1u64 | ((ty as u64) << 8), imm as u64)),
        InstData::Fconst { ty, bits } => Some((2u64 | ((ty as u64) << 8), bits)),
        InstData::Binary { op, args: [a, b] } => {
            Some((3u64 | ((op as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Unary { op, ty, arg } => {
            Some((4u64 | ((op as u64) << 8) | ((ty as u64) << 16), arg.0 as u64))
        }
        InstData::Icmp { cc, args: [a, b] } => {
            Some((5u64 | ((cc as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Fcmp { cc, args: [a, b] } => {
            Some((6u64 | ((cc as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Overflow { op, args: [a, b] } => {
            Some((7u64 | ((op as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Select { cond, args: [a, b] } => {
            Some((8u64 | ((cond.0 as u64) << 32), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::StackAddr { slot, offset } => {
            Some((9u64 | ((slot.0 as u64) << 32), offset as u32 as u64))
        }
        InstData::SymbolAddr { sym, offset } => {
            let s = match sym {
                Symbol::Func(id) => (id.0 as u64) << 1,
                Symbol::Data(id) => (id.0 as u64) << 1 | 1,
            };
            Some((10u64 | (s << 8), offset as u32 as u64))
        }
        InstData::VariadicStart => Some((11u64, 0)),
        _ => None,
    }
}

/// Computes sound per-value unsigned upper bounds in a single RPO pass over
/// SSA instructions and acyclic join block parameters (handling arbitrary-depth
/// conditional-increment chains, select chains, and diamond joins in O(N)).
/// Returns `true` if any value has a bound strictly tighter than its type's max.
pub(crate) fn compute_acyclic_umax(
    f: &Function,
    cfg: Option<&forge_ir::analysis::Cfg>,
    rpo: &[Block],
    out: &mut Vec<u128>,
) -> bool {
    out.clear();
    out.resize(f.values.len(), u128::MAX);
    let mut visited = BitSet::new(f.blocks.len());
    let mut any_tight = false;
    let entry = rpo.first().copied();
    let get = |out: &[u128], v: Value| -> u128 {
        let v = f.resolve(v);
        let full = mask(f.value_type(v), u128::MAX);
        out.get(v.index()).copied().unwrap_or(full).min(full)
    };
    for &b in rpo {
        if let Some(cfg) = cfg
            && Some(b) != entry
            && !f.block_params(b).is_empty()
        {
            let preds = cfg.preds(b);
            if !preds.is_empty() && preds.iter().all(|&p| visited.contains(p.index())) {
                let params = f.block_params(b);
                let mut acc: SmallVec<[u128; 8]> = SmallVec::from_elem(0, params.len());
                let mut valid: SmallVec<[bool; 8]> = params.iter().map(|&p| f.value_type(p).is_int()).collect();
                let mut edges_seen = false;
                for &p in preds {
                    let Some(t) = f.terminator(p) else {
                        valid.fill(false);
                        break;
                    };
                    // Collect edge-specific upper-bound guards along the unique-predecessor
                    // chain dominating `p -> b` (bounded depth <= 4; Lean Wave 30 T9–T11).
                    let mut edge_cmps: SmallVec<[(IntCC, Value, Value); 4]> = SmallVec::new();
                    let mut edge_zeros: SmallVec<[Value; 4]> = SmallVec::new();
                    let mut walk_src = p;
                    let mut walk_dst = b;
                    let mut seen_walk: SmallVec<[Block; 5]> = SmallVec::new();
                    seen_walk.push(b);
                    for _ in 0..4 {
                        if seen_walk.contains(&walk_src) {
                            break;
                        }
                        seen_walk.push(walk_src);
                        let Some(wt) = f.terminator(walk_src) else { break };
                        match *f.inst(wt) {
                            InstData::Brif { cond, then_dest, else_dest } => {
                                if then_dest.block != else_dest.block
                                    && ((then_dest.block == walk_dst) ^ (else_dest.block == walk_dst))
                                {
                                    let on_then = then_dest.block == walk_dst;
                                    let cond = f.resolve(cond);
                                    if let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) {
                                        let eff_cc = if on_then { cc } else { cc.inverse() };
                                        edge_cmps.push((eff_cc, f.resolve(x), f.resolve(y)));
                                    } else if !on_then {
                                        edge_zeros.push(cond);
                                    }
                                }
                            }
                            InstData::Jump { .. } => {}
                            _ => break,
                        }
                        if Some(walk_src) == entry {
                            break;
                        }
                        let wpreds = cfg.preds(walk_src);
                        if wpreds.len() != 1 {
                            break;
                        }
                        let up = wpreds[0];
                        if !visited.contains(up.index()) {
                            break;
                        }
                        walk_dst = walk_src;
                        walk_src = up;
                    }
                    f.for_each_dest(t, |bc| {
                        if bc.block != b {
                            return;
                        }
                        edges_seen = true;
                        let args = f.list(bc.args);
                        for (k, &arg) in args.iter().enumerate() {
                            if !valid[k] {
                                continue;
                            }
                            let a = f.resolve(arg);
                            let ty = f.value_type(params[k]);
                            let full = mask(ty, u128::MAX);
                            let mut bound = get(out, a);
                            if edge_zeros.contains(&a) {
                                bound = 0;
                            }
                            for &(cc, x, y) in &edge_cmps {
                                let clamp = |lhs: Value, c: IntCC, rhs: Value, bnd: u128| -> u128 {
                                    if lhs != a {
                                        return bnd;
                                    }
                                    let Some((_, kval)) = iconst_of(f, rhs) else { return bnd };
                                    match c {
                                        IntCC::Ult if kval > 0 => bnd.min(kval - 1),
                                        IntCC::Ule | IntCC::Eq => bnd.min(kval),
                                        IntCC::Slt if bnd <= crate::fold::signed_max_bits(ty) && sext(ty, kval) > 0 => {
                                            bnd.min((sext(ty, kval) - 1) as u128)
                                        }
                                        IntCC::Sle if bnd <= crate::fold::signed_max_bits(ty) && sext(ty, kval) >= 0 => {
                                            bnd.min(sext(ty, kval) as u128)
                                        }
                                        _ => bnd,
                                    }
                                };
                                bound = clamp(x, cc, y, bound);
                                bound = clamp(y, cc.swap(), x, bound);
                            }
                            acc[k] = acc[k].max(bound);
                            if acc[k] >= full {
                                valid[k] = false;
                            }
                        }
                    });
                }
                if edges_seen {
                    for (k, &pv) in params.iter().enumerate() {
                        if valid[k] {
                            let full = mask(f.value_type(pv), u128::MAX);
                            if acc[k] < full {
                                out[pv.index()] = acc[k];
                                any_tight = true;
                            }
                        }
                    }
                }
            }
        }
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            // Only these can bound their result below its type's maximum
            // (every other instruction is `full` below): the rest are
            // skipped before their result is looked up.
            if !matches!(
                d,
                InstData::Overflow { .. }
                    | InstData::Iconst { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. }
                    | InstData::VBitmask { .. }
                    | InstData::Load { .. }
                    | InstData::Unary {
                        op: UnaryOp::Uext | UnaryOp::Trunc | UnaryOp::Sext | UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt,
                        ..
                    }
                    | InstData::Binary {
                        op: BinaryOp::Band
                            | BinaryOp::Umin
                            | BinaryOp::Urem
                            | BinaryOp::Ushr
                            | BinaryOp::Ishl
                            | BinaryOp::Udiv
                            | BinaryOp::Bor
                            | BinaryOp::Bxor
                            | BinaryOp::Iadd
                            | BinaryOp::Isub
                            | BinaryOp::Smax,
                        ..
                    }
                    | InstData::Select { .. }
            ) {
                continue;
            }
            let nres = f.num_results(i);
            if nres == 0 {
                continue;
            }
            if let InstData::Overflow { op, args: [a, b_arg] } = d {
                let r0 = f.result(i, 0);
                let r1 = f.result(i, 1);
                out[r1.index()] = 1;
                any_tight = true;
                if op == OverflowOp::Uadd {
                    let ty = f.value_type(r0);
                    if ty.is_int() {
                        let full = mask(ty, u128::MAX);
                        let ma = get(out, a);
                        let mb = get(out, b_arg);
                        if let Some(s) = ma.checked_add(mb)
                            && s < full
                        {
                            out[r0.index()] = s;
                        }
                    }
                }
                continue;
            }
            let r = f.first_result(i);
            let ty = f.value_type(r);
            if !ty.is_int() {
                continue;
            }
            let full = mask(ty, u128::MAX);
            let m = match d {
                InstData::Iconst { ty, imm } => mask(ty, imm as i128 as u128),
                InstData::Icmp { .. } | InstData::Fcmp { .. } => 1,
                InstData::VBitmask { shape, .. } => (1u128 << shape.lanes()) - 1,
                InstData::Load { flags, .. } if flags.contains(MemFlags::BOOL) => 1,
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => get(out, arg).min(full),
                InstData::Unary { op: UnaryOp::Sext, arg, .. } => {
                    let ma = get(out, arg);
                    if ma <= crate::fold::signed_max_bits(f.value_type(arg)) { ma } else { full }
                }
                InstData::Unary { op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, ty, .. } => ty.bits() as u128,
                InstData::Binary { op, args: [a, b_arg] } => match op {
                    BinaryOp::Band | BinaryOp::Umin => get(out, a).min(get(out, b_arg)),
                    BinaryOp::Urem => match iconst_of(f, b_arg) {
                        Some((_, c)) if c != 0 => (c - 1).min(get(out, a)),
                        _ => get(out, a),
                    },
                    BinaryOp::Ushr => match iconst_of(f, b_arg) {
                        Some((_, c)) => get(out, a) >> (c % ty.bits() as u128),
                        None => get(out, a),
                    },
                    BinaryOp::Ishl => match iconst_of(f, b_arg) {
                        Some((_, c)) if c < ty.bits() as u128 => {
                            let ma = get(out, a);
                            if ma.leading_zeros() as u128 >= c + (128 - ty.bits() as u128) { ma << c } else { full }
                        }
                        _ => full,
                    },
                    BinaryOp::Udiv => match iconst_of(f, b_arg) {
                        Some((_, c)) if c != 0 => get(out, a) / c,
                        _ => get(out, a),
                    },
                    BinaryOp::Bor | BinaryOp::Bxor => {
                        let ma = get(out, a);
                        if ma >= full {
                            full
                        } else {
                            let mv = ma.max(get(out, b_arg));
                            if mv == 0 {
                                0
                            } else if mv >= full {
                                full
                            } else {
                                full >> (mv.leading_zeros() - (128 - ty.bits()))
                            }
                        }
                    }
                    BinaryOp::Iadd => {
                        let ma = get(out, a);
                        if ma >= full {
                            full
                        } else {
                            ma.checked_add(get(out, b_arg)).filter(|&s| s <= full).unwrap_or(full)
                        }
                    }
                    // Wave 30.2 (Lean T8): `a = c ∧ umax(b) <= c ==> 0 <= c - b <= c` (no wrap).
                    BinaryOp::Isub => match iconst_of(f, a) {
                        Some((_, c)) if get(out, b_arg) <= c => c,
                        _ => full,
                    },
                    BinaryOp::Smax => {
                        let smax = crate::fold::signed_max_bits(ty);
                        let ma = get(out, a);
                        let mb = get(out, b_arg);
                        if ma <= smax && mb <= smax {
                            ma.max(mb)
                        } else if ma <= smax || mb <= smax {
                            smax
                        } else {
                            full
                        }
                    }
                    _ => full,
                },
                InstData::Select { args: [a, b_arg], .. } => get(out, a).max(get(out, b_arg)),
                _ => full,
            };
            if m < full {
                out[r.index()] = m;
                any_tight = true;
            }
        }
        visited.insert(b.index());
    }
    any_tight
}

/// Scoped tables without undo logs: every entry remembers the block that
/// established it and is only valid where that block dominates (O(1) check).
/// Visiting blocks in dominator-tree pre-order and overwriting only invalid
/// entries keeps every valid entry reachable.
struct State<'a> {
    dt: Option<&'a DomTree>,
    pure: FxHashMap<(u64, u64), (Inst, Block)>,
    pure_large: FxHashMap<InstData, (Inst, Block)>,
    /// A select must precede its uses in dominator order. If its condition
    /// has never had a fact, scanning operands for that select cannot help.
    /// Collisions in these bit sets only enable the ordinary scan earlier.
    select_conditions: u64,
    select_vals_bloom: u64,
    /// Whether `pure` has ever held an overflow check (else no sum looks
    /// one up).
    overflow_keys: bool,
    fact_conditions: u64,
    rel_bloom: u64,
    const_rel_bloom: u64,
    singleton_bloom: u64,
    upper_bloom: u64,
    /// Known truth of condition values.
    facts: FxHashMap<Value, (bool, Block)>,
    /// Known relations `a cc b`.
    rel: FxHashMap<(Value, Value), RelationFacts>,
    /// Comparisons against constants, indexed by the non-constant operand.
    const_rel: FxHashMap<Value, ConstantFacts>,
    /// Upper bounds by value: `x cc y` with cc in {eq, ult, ule, slt, sle}.
    upper: FxHashMap<Value, UpperBounds>,
    /// Windows of valid indices (see [`State::record_window`]).
    windows: SmallVec<[Window; MAX_WINDOWS]>,
    /// Global SSA unsigned upper bounds from [`compute_acyclic_umax`].
    umax: Vec<u128>,
    has_umax: bool,
}

fn condition_bit(v: Value) -> u64 {
    1 << (v.index() % 64)
}

impl State<'_> {
    #[inline(always)]
    fn dominates(&self, a: Block, b: Block) -> bool {
        a == b || self.dt.is_none_or(|dt| dt.dominates(a, b))
    }
    #[inline]
    fn has_facts(&self) -> bool {
        self.fact_conditions != 0 || !self.rel.is_empty() || !self.const_rel.is_empty() || self.has_umax
    }
    #[inline]
    fn tight_umax(&self, f: &Function, v: Value) -> Option<u128> {
        if !self.has_umax {
            return None;
        }
        let v = f.resolve(v);
        let ty = f.value_type(v);
        if !ty.is_int() {
            return None;
        }
        let full = mask(ty, u128::MAX);
        self.umax.get(v.index()).copied().filter(|&m| m < full)
    }
    #[inline]
    fn is_nonnegative(&self, f: &Function, v: Value, cur: Block) -> bool {
        let v = f.resolve(v);
        let ty = f.value_type(v);
        if !ty.is_int() {
            return false;
        }
        let smax = crate::fold::signed_max_bits(ty);
        if let Some((_, k)) = iconst_of(f, v) {
            return sext(ty, k) >= 0;
        }
        self.tight_umax(f, v).is_some_and(|m| m <= smax)
            || (self.has_facts()
                && (self.query_constant(f, IntCC::Sge, v, 0, cur) == Some(true)
                    || self.query_constant(f, IntCC::Ule, v, smax, cur) == Some(true)))
    }
    #[inline]
    fn fits_signed_max(&self, f: &Function, v: Value, bound_ty: Type, cur: Block) -> bool {
        let v = f.resolve(v);
        if f.value_type(v) == bound_ty {
            return self.is_nonnegative(f, v, cur);
        }
        let lim = crate::fold::signed_max_bits(bound_ty);
        if let Some((_, k)) = iconst_of(f, v) {
            return k <= lim;
        }
        self.tight_umax(f, v).is_some_and(|m| m <= lim)
            || (self.has_facts() && self.query_constant(f, IntCC::Ule, v, lim, cur) == Some(true))
    }
    fn fact(&self, v: Value, cur: Block) -> Option<bool> {
        self.facts.get(&v).filter(|(_, b)| self.dominates(*b, cur)).map(|x| x.0)
    }
    fn set_fact(&mut self, v: Value, t: bool, at: Block) {
        self.fact_conditions |= condition_bit(v);
        let dt = self.dt;
        match self.facts.entry(v) {
            Entry::Occupied(mut e) => {
                let pb = e.get().1;
                if pb != at && dt.is_some_and(|d| !d.dominates(pb, at)) {
                    e.insert((t, at));
                }
            }
            Entry::Vacant(e) => {
                e.insert((t, at));
            }
        }
    }
    fn add_rel(&mut self, cc: IntCC, a: Value, b: Value, at: Block) {
        if a == b {
            return;
        }
        self.rel_bloom |= condition_bit(a) | condition_bit(b);
        let dt = self.dt;
        let dom = |blk: Block| blk == at || dt.is_none_or(|d| d.dominates(blk, at));
        let (key, cc_for_key) = if a < b { ((a, b), cc) } else { ((b, a), cc.swap()) };
        let e = self.rel.entry(key).or_default();
        e.retain(|(_, blk)| dom(*blk));
        if e.iter().any(|&(known, _)| known == cc_for_key) {
            return;
        }
        e.push((cc_for_key, at));
        let mut ub = |x: Value, cc: IntCC, y: Value| {
            self.upper_bloom |= condition_bit(x);
            let e = self.upper.entry(x).or_default();
            e.retain(|(_, _, blk)| dom(*blk));
            if e.len() < MAX_UPPER_BOUNDS {
                e.push((cc, y, at));
            }
        };
        match cc {
            IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => ub(a, cc, b),
            IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => ub(b, cc.swap(), a),
            IntCC::Eq => {
                ub(a, IntCC::Eq, b);
                ub(b, IntCC::Eq, a);
            }
            IntCC::Ne => {}
        }
    }
    fn add_const_rel(&mut self, cc: IntCC, v: Value, k: u128, at: Block) {
        let bit = condition_bit(v);
        self.const_rel_bloom |= bit;
        if cc == IntCC::Eq {
            self.singleton_bloom |= bit;
        }
        let dt = self.dt;
        let facts = self.const_rel.entry(v).or_default();
        facts.retain(|(_, _, blk)| *blk == at || dt.is_none_or(|d| d.dominates(*blk, at)));
        if facts.len() < 4 && !facts.iter().any(|&(old_cc, old_k, _)| (old_cc, old_k) == (cc, k)) {
            facts.push((cc, k, at));
        }
        // Unsigned `< 1` and `<= 0` are exact singleton `== 0`.
        if (cc == IntCC::Ult && k == 1) || (cc == IntCC::Ule && k == 0) {
            self.singleton_bloom |= bit;
            let facts = self.const_rel.entry(v).or_default();
            if facts.len() < 4 && !facts.iter().any(|&(old_cc, old_k, _)| (old_cc, old_k) == (IntCC::Eq, 0)) {
                facts.push((IntCC::Eq, 0, at));
            }
        }
    }
    /// Returns a dominating exact constant `k` known for `v` at `cur` (Lean Wave 30 T18).
    #[inline]
    fn singleton_const(&self, v: Value, cur: Block) -> Option<u128> {
        let bit = condition_bit(v);
        if self.singleton_bloom & bit == 0 {
            return None;
        }
        self.const_rel.get(&v)?.iter().find_map(|&(cc, k, blk)| {
            (cc == IntCC::Eq && self.dominates(blk, cur)).then_some(k)
        })
    }
    /// Tightest known unsigned upper bound for `v` valid at `cur`, combining
    /// global SSA `umax` with dominating `const_rel` facts (`Eq`/`Ule`/`Ult`).
    fn umax_at(&self, f: &Function, v: Value, cur: Block) -> Option<u128> {
        let v = f.resolve(v);
        let ty = f.value_type(v);
        if !ty.is_int() {
            return None;
        }
        let max = mask(ty, u128::MAX);
        let mut best = self.tight_umax(f, v);
        let bit = condition_bit(v);
        if self.const_rel_bloom & bit != 0
            && let Some(facts) = self.const_rel.get(&v)
        {
            for &(cc, k, blk) in facts {
                if !self.dominates(blk, cur) {
                    continue;
                }
                let hi = match cc {
                    IntCC::Eq | IntCC::Ule => Some(k),
                    IntCC::Ult => k.checked_sub(1),
                    _ => None,
                };
                if let Some(hi) = hi
                    && hi < max
                {
                    best = Some(best.map_or(hi, |cur_hi| cur_hi.min(hi)));
                }
            }
        }
        best
    }
    /// Wave 30.2 (Lean T13–T16): Narrow non-underflowing `(c - x) cc k` when `umax(x) <= c`.
    fn record_sub_const_cmp(&mut self, f: &Function, cc: IntCC, sub_val: Value, k: u128, at: Block) {
        if cc.is_signed() {
            return;
        }
        let sub_val = f.resolve(sub_val);
        let Some(&InstData::Binary { op: BinaryOp::Isub, args: [ca, xv] }) = f.value_inst_data(sub_val) else {
            return;
        };
        let Some((ty, c)) = iconst_of(f, ca) else { return };
        if !ty.is_int() || k > c {
            return;
        }
        let xv = f.resolve(xv);
        if !self.umax_at(f, xv, at).is_some_and(|m| m <= c) {
            return;
        }
        let t = c - k;
        let mapped_cc = match cc {
            IntCC::Eq => IntCC::Eq,
            IntCC::Ne => IntCC::Ne,
            IntCC::Ult => IntCC::Ugt,
            IntCC::Ule => IntCC::Uge,
            IntCC::Ugt => IntCC::Ult,
            IntCC::Uge => IntCC::Ule,
            _ => return,
        };
        self.add_const_rel(mapped_cc, xv, t, at);
    }
    fn query_constant(&self, f: &Function, cc: IntCC, x: Value, k: u128, cur: Block) -> Option<bool> {
        let max = mask(f.value_type(x), u128::MAX);
        // An unsigned query can use a zero extension's narrower source.
        if k > max {
            debug_assert!(!cc.is_signed());
            return Some(matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ne));
        }
        let bit = condition_bit(x);
        let facts = if self.const_rel_bloom & bit != 0 { self.const_rel.get(&x) } else { None };
        let truth = if self.fact_conditions & bit != 0 { self.fact(x, cur) } else { None };
        let tight = self.tight_umax(f, x);
        // `y + c` or `c + y`, with facts on `y`.
        let turned = match f.value_inst_data(x) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => {
                iconst_of(f, b).map(|(_, c)| (a, c)).or_else(|| iconst_of(f, a).map(|(_, c)| (b, c))).and_then(|(y, c)| {
                    let y = f.resolve(y);
                    let facts = if self.const_rel_bloom & condition_bit(y) != 0 { self.const_rel.get(&y) } else { None };
                    Some((facts?, c))
                })
            }
            _ => None,
        };
        if facts.is_none() && truth.is_none() && tight.is_none() && turned.is_none() {
            return self.query_derived(f, cc, x, k, cur);
        }
        let yes = comparison_range(cc, k, max);
        let no = comparison_range(cc.inverse(), k, max);
        let decide = |range| {
            if !yes.is_some_and(|yes| ranges_overlap(range, yes, max)) {
                Some(false)
            } else if !no.is_some_and(|no| ranges_overlap(range, no, max)) {
                Some(true)
            } else {
                None
            }
        };
        if let Some(hi) = tight
            && let Some(result) = decide((0, hi))
        {
            return Some(result);
        }
        if let Some(truth) = truth
            && let Some(result) = decide(if truth { (1, max) } else { (0, 0) })
        {
            return Some(result);
        }
        for &(known, bound, blk) in facts.into_iter().flatten() {
            if self.dominates(blk, cur)
                && let Some(range) = comparison_range(known, bound, max)
                && let Some(result) = decide(range)
            {
                return Some(result);
            }
        }
        // The bit patterns a fact leaves to `y` are one circular range, and
        // adding `c` turns the circle by `c`: `y + c` is in the range that
        // starts and ends `c` further, whether or not the sum wraps. Below
        // `len >= 256`, `len - 16` is in `[240, MAX - 16]`, so the bounds
        // check `len - 16 < 16` of a second `&data[16..]` is false.
        if let Some((facts, c)) = turned {
            for &(known, bound, blk) in facts {
                if self.dominates(blk, cur)
                    && let Some((lo, hi)) = comparison_range(known, bound, max)
                    && let Some(result) = decide((lo.wrapping_add(c) & max, hi.wrapping_add(c) & max))
                {
                    return Some(result);
                }
            }
        }
        self.query_derived(f, cc, x, k, cur)
    }
    /// `x cc k` from the bounds [`Self::derived_range`] gives `x`, when `x`
    /// is computed from values with facts.
    fn query_derived(&self, f: &Function, cc: IntCC, x: Value, k: u128, cur: Block) -> Option<bool> {
        let x = f.resolve(x);
        if self.const_rel.is_empty() || !matches!(f.value_inst_data(x), Some(InstData::Binary { .. } | InstData::Unary { op: UnaryOp::Uext, .. })) {
            return None;
        }
        let max = mask(f.value_type(x), u128::MAX);
        let range = self.derived_range(f, x, cur, DERIVED_DEPTH);
        if range == (0, max) {
            return None;
        }
        for (cc, result) in [(cc, false), (cc.inverse(), true)] {
            if !comparison_range(cc, k, max).is_some_and(|r| ranges_overlap(range, r, max)) {
                return Some(result);
            }
        }
        None
    }
    /// Unsigned bounds `[lo, hi]`, `lo <= hi`, of `x` wherever `cur` runs:
    /// those of the dominating facts on `x`, narrowed by those of the
    /// operands `x` is computed from where the operation provably does not
    /// wrap. Under `j < 8` and `i < 5`, `8 * i + j` is in `[0, 39]`, so the
    /// bounds check `8 * i + j < 40` of a flattened `[[u64; 8]; 5]` holds;
    /// and `2 * j + 1 < 16` holds too. Without facts or bounds, `[0, MAX]`.
    fn derived_range(&self, f: &Function, x: Value, cur: Block, depth: u32) -> (u128, u128) {
        let x = f.resolve(x);
        let ty = f.value_type(x);
        let max = mask(ty, u128::MAX);
        if !ty.is_int() {
            return (0, max);
        }
        if let Some((_, k)) = iconst_of(f, x) {
            return (k, k);
        }
        let (mut lo, mut hi) = (0, self.tight_umax(f, x).unwrap_or(max));
        if self.const_rel_bloom & condition_bit(x) != 0
            && let Some(facts) = self.const_rel.get(&x)
        {
            for &(known, bound, blk) in facts {
                // A range that wraps bounds nothing here.
                if self.dominates(blk, cur)
                    && let Some((a, b)) = comparison_range(known, bound, max)
                    && a <= b
                {
                    (lo, hi) = (lo.max(a), hi.min(b));
                }
            }
        }
        // Facts that contradict each other: code that never runs.
        if lo > hi {
            return (0, max);
        }
        if depth == 0 {
            return (lo, hi);
        }
        let sub = |v: Value| self.derived_range(f, v, cur, depth - 1);
        let constant = |v: Value| iconst_of(f, v).map(|(_, c)| c);
        let derived = match f.value_inst_data(x) {
            Some(&InstData::Binary { op, args: [a, b] }) => match op {
                BinaryOp::Iadd => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    ah.checked_add(bh).filter(|&h| h <= max).map(|h| (al + bl, h))
                }
                BinaryOp::Isub => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    (al >= bh).then(|| (al - bh, ah - bl))
                }
                BinaryOp::Imul => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    ah.checked_mul(bh).filter(|&h| h <= max).map(|h| (al * bl, h))
                }
                BinaryOp::Ishl => constant(b).filter(|&c| c < ty.bits() as u128).and_then(|c| {
                    let (al, ah) = sub(a);
                    ah.checked_mul(1 << c).filter(|&h| h <= max).map(|h| (al << c, h))
                }),
                BinaryOp::Ushr => constant(b).filter(|&c| c < ty.bits() as u128).map(|c| {
                    let (al, ah) = sub(a);
                    (al >> c, ah >> c)
                }),
                BinaryOp::Udiv => constant(b).filter(|&c| c != 0).map(|c| {
                    let (al, ah) = sub(a);
                    (al / c, ah / c)
                }),
                BinaryOp::Urem => constant(b).filter(|&c| c != 0).map(|c| {
                    let (al, ah) = sub(a);
                    if ah < c { (al, ah) } else { (0, c - 1) }
                }),
                BinaryOp::Band => Some((0, sub(a).1.min(sub(b).1))),
                BinaryOp::Umin => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    Some((al.min(bl), ah.min(bh)))
                }
                BinaryOp::Umax => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    Some((al.max(bl), ah.max(bh)))
                }
                _ => None,
            },
            // A narrower value, zero-extended: the same bounds.
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => Some(sub(arg)),
            _ => None,
        };
        match derived {
            Some((a, b)) if lo.max(a) <= hi.min(b) => (lo.max(a), hi.min(b)),
            _ => (lo, hi),
        }
    }
    /// True if `x + k` (k > 0) provably does not overflow, in the unsigned
    /// range (`signed == false`) or the signed range.
    fn add_no_overflow(&self, f: &Function, x: Value, k: u128, signed: bool, cur: Block) -> bool {
        let ty = f.value_type(x);
        let umax = mask(ty, u128::MAX);
        let smax = crate::fold::signed_max_bits(ty);
        let max = if signed { smax } else { umax };
        let source = if signed { x } else { unsigned_source(f, x) };
        if let Some(hi) = self.tight_umax(f, source)
            && hi <= max
            && hi.checked_add(k).is_some_and(|s| s <= max)
        {
            return true;
        }
        if self.upper_bloom & condition_bit(source) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&source) else { return false };
        for &(cc, y, blk) in bounds {
            if !self.dominates(blk, cur) {
                continue;
            }
            let strict = matches!(cc, IntCC::Ult | IntCC::Slt);
            let fact_signed = matches!(cc, IntCC::Slt | IntCC::Sle);
            // Upper bound of x valid in the queried range, if any.
            let bound: Option<u128> = match (iconst_of(f, y), fact_signed, signed) {
                // x <=u c (unsigned fact, constant).
                (Some((_, c)), _, true) if cc == IntCC::Eq => Some(sext(ty, c).max(0) as u128),
                (Some((_, c)), false, _) => {
                    let b = if strict { c.checked_sub(1) } else { Some(c) };
                    // For a signed query x is in [0, b] only if b <= smax.
                    b.filter(|&b| !signed || b <= smax)
                }
                // x <=s c (signed fact, constant): no unsigned bound (x may be negative).
                (Some((_, c)), true, true) => {
                    let cs = sext(ty, c);
                    let b = if strict { cs.saturating_sub(1) } else { cs };
                    Some(if b < 0 { 0 } else { b as u128 })
                }
                (Some(_), true, false) => None,
                // x < y for some y within x's width: x <= max - 1.
                (None, fs, s) if strict && fs == s && f.value_type(y).bits() <= ty.bits() => Some(max - 1),
                (None, ..) => None,
            };
            if bound.is_some_and(|b| b.checked_add(k).is_some_and(|s| s <= max)) {
                return true;
            }
        }
        false
    }
    fn query_relation(&self, cc: IntCC, a: Value, b: Value, cur: Block) -> Option<bool> {
        if a == b {
            return Some(order_mask(cc) & 0b010 != 0);
        }
        if self.rel_bloom & condition_bit(a) == 0 || self.rel_bloom & condition_bit(b) == 0 {
            return None;
        }
        let (key, cc) = if a < b { ((a, b), cc) } else { ((b, a), cc.swap()) };
        let mut possible = 0b111;
        for &(known, blk) in self.rel.get(&key)? {
            if !self.dominates(blk, cur) {
                continue;
            }
            possible &= orders_in_domain(known, cc.is_signed());
        }
        decide_order(possible, cc)
    }

    fn query_base(&self, f: &Function, cc: IntCC, x: Value, y: Value, cur: Block) -> Option<bool> {
        if let Some(t) = self.query_relation(cc, x, y, cur) {
            return Some(t);
        }
        match (iconst_of(f, x), iconst_of(f, y)) {
            (None, Some((_, k))) => self.query_constant(f, cc, x, k, cur),
            (Some((_, k)), None) => self.query_constant(f, cc.swap(), y, k, cur),
            (Some((ty, a)), Some((_, b))) => {
                Some(crate::fold::icmp(cc, if cc.is_signed() { ty } else { Type::I128 }, a, b))
            }
            _ => None,
        }
    }

    fn record_cmp(&mut self, f: &Function, cc: IntCC, x: Value, y: Value, at: Block) {
        let (a, b) = comparison_sources(f, cc, x, y);
        self.add_rel(cc, a, b, at);
        self.record_min_max(f, cc, a, b, at, 2);
        if matches!(cc, IntCC::Eq | IntCC::Ne) && (a, b) != (x, y) {
            // Equality facts also apply to signed tests on the wide values.
            self.add_rel(cc, x, y, at);
        }
        let (ka, kb) = (iconst_of(f, a), iconst_of(f, b));
        let mut record_constant = |cc, original, source, k| {
            self.add_const_rel(cc, original, k, at);
            if source != original && k <= mask(f.value_type(source), u128::MAX) {
                self.add_const_rel(cc, source, k, at);
            }
        };
        match (ka, kb) {
            (None, Some((_, k))) => {
                record_constant(cc, x, a, k);
                self.record_sub_const_cmp(f, cc, x, k, at);
                if a != x && !cc.is_signed() && k <= mask(f.value_type(a), u128::MAX) {
                    self.record_sub_const_cmp(f, cc, a, k, at);
                }
            }
            (Some((_, k)), None) => {
                let sw = cc.swap();
                record_constant(sw, y, b, k);
                self.record_sub_const_cmp(f, sw, y, k, at);
                if b != y && !sw.is_signed() && k <= mask(f.value_type(b), u128::MAX) {
                    self.record_sub_const_cmp(f, sw, b, k, at);
                }
            }
            _ => {}
        }
        // The upper endpoint of a strict unsigned comparison is nonzero.
        let positive = match cc {
            IntCC::Ult => Some((y, b)),
            IntCC::Ugt => Some((x, a)),
            IntCC::Ule if ka.is_some_and(|(_, k)| k != 0) => Some((y, b)),
            IntCC::Uge if kb.is_some_and(|(_, k)| k != 0) => Some((x, a)),
            _ => None,
        };
        if let Some((v, source)) = positive {
            self.set_fact(v, true, at);
            if v != source {
                self.set_fact(source, true, at);
            }
        }
        // Signed/unsigned order bridge when one endpoint is known non-negative:
        // `x <u y` with `y >=s 0` implies `x >=s 0` and `x <s y`;
        // `x <s y` with `x >=s 0` implies `y >=s 0` and `x <u y`.
        if f.value_type(x) == f.value_type(y) && f.value_type(x).is_int() {
            match cc {
                IntCC::Ult | IntCC::Ule if self.is_nonnegative(f, y, at) => {
                    self.add_const_rel(IntCC::Sge, x, 0, at);
                    self.add_rel(if cc == IntCC::Ult { IntCC::Slt } else { IntCC::Sle }, x, y, at);
                }
                IntCC::Ugt | IntCC::Uge if self.is_nonnegative(f, x, at) => {
                    self.add_const_rel(IntCC::Sge, y, 0, at);
                    self.add_rel(if cc == IntCC::Ugt { IntCC::Sgt } else { IntCC::Sge }, x, y, at);
                }
                IntCC::Slt | IntCC::Sle if self.is_nonnegative(f, x, at) => {
                    self.add_const_rel(IntCC::Sge, y, 0, at);
                    self.add_rel(if cc == IntCC::Slt { IntCC::Ult } else { IntCC::Ule }, x, y, at);
                }
                IntCC::Sgt | IntCC::Sge if self.is_nonnegative(f, y, at) => {
                    self.add_const_rel(IntCC::Sge, x, 0, at);
                    self.add_rel(if cc == IntCC::Sgt { IntCC::Ugt } else { IntCC::Uge }, x, y, at);
                }
                _ => {}
            }
            // If `x >=s 0` was just recorded and a dominating signed upper bound `x <s/<=s bound`
            // already exists, bridge it to unsigned `x <u/<=u bound` and `bound >=s 0`.
            let nonneg_val = match (cc, ka, kb) {
                (IntCC::Sge, None, Some((_, 0))) => Some(x),
                (IntCC::Sgt, None, Some((ty, k))) if k == mask(ty, u128::MAX) => Some(x),
                (IntCC::Sle, Some((_, 0)), None) => Some(y),
                (IntCC::Slt, Some((ty, k)), None) if k == mask(ty, u128::MAX) => Some(y),
                _ => None,
            };
            if let Some(v) = nonneg_val
                && self.upper_bloom & condition_bit(v) != 0
            {
                let bridged: SmallVec<[(IntCC, Value); 4]> = self
                    .upper
                    .get(&v)
                    .map(|bounds| {
                        bounds
                            .iter()
                            .filter(|&&(ucc, _, blk)| matches!(ucc, IntCC::Slt | IntCC::Sle) && self.dominates(blk, at))
                            .map(|&(ucc, bound, _)| (if ucc == IntCC::Slt { IntCC::Ult } else { IntCC::Ule }, bound))
                            .collect()
                    })
                    .unwrap_or_default();
                for (ucc, bound) in bridged {
                    if f.value_type(bound) == f.value_type(v) {
                        self.add_const_rel(IntCC::Sge, bound, 0, at);
                        self.add_rel(ucc, v, bound, at);
                    }
                }
            }
        }
        self.record_window(f, cc, a, b, at);
    }

    /// The window of valid indices a comparison `a cc b` gives with the
    /// facts that dominate `at`, if any:
    /// * `hi - lo` compared with a constant, where `lo <= hi`, so the
    ///   difference is exact: `[lo, lo + k)` for the lower bound `k > 0` its
    ///   facts give (`len - i >= 4`, signed or not);
    /// * `lo <= hi` (or `<`) where `hi - lo` is computed and has a lower
    ///   bound `k > 0` already, in the other order: `[lo, lo + k)`;
    /// * `lo + w <= hi` (`<` adds one) where the sum provably does not wrap
    ///   ([`State::sum_cannot_wrap`]): `[lo, lo + w)`.
    ///
    /// The wrapping sum alone proves nothing: with `lo = MAX - 1`, `lo + 4`
    /// is 2, at most any `hi >= 2`, yet `lo` is not below it.
    fn record_window(&mut self, f: &Function, cc: IntCC, a: Value, b: Value, at: Block) {
        let (a, b) = (f.resolve(a), f.resolve(b));
        if !f.value_type(a).is_int() {
            return;
        }
        // A comparison of `hi - lo` against a constant: the lower bound of
        // the difference all the facts on it give (signed ones included).
        let diff = match (iconst_of(f, a), iconst_of(f, b)) {
            (Some(_), Some(_)) => return,
            (Some(_), None) => Some(b),
            (None, Some(_)) => Some(a),
            (None, None) => None,
        };
        if let Some(d) = diff {
            if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [hi, lo] }) = f.value_inst_data(d) {
                let (hi, lo) = (f.resolve(hi), f.resolve(lo));
                let (low, _) = self.derived_range(f, d, at, 0);
                if low > 0 && self.proves_order(f, false, false, lo, hi, at) {
                    self.add_window(f, lo, hi, low, at);
                }
            }
            return;
        }
        let (x, strict, y) = match cc {
            IntCC::Ult => (a, true, b),
            IntCC::Ule => (a, false, b),
            IntCC::Ugt => (b, true, a),
            IntCC::Uge => (b, false, a),
            _ => return,
        };
        let mut key = InstData::Binary { op: BinaryOp::Isub, args: [y, x] };
        normalize(&mut key);
        if let Some(pk) = pack_pure_key(&key)
            && let Some(&(inst, blk)) = self.pure.get(&pk)
            && self.dominates(blk, at)
        {
            let (low, _) = self.derived_range(f, f.first_result(inst), at, 0);
            if low > 0 {
                self.add_window(f, x, y, low, at);
            }
        }
        let sum = match (f.value_def(x), f.value_inst_data(x)) {
            (ValueDef::Result(inst, 0), Some(&InstData::Overflow { op: OverflowOp::Uadd, args: [p, q] })) => {
                let (p, q) = (f.resolve(p), f.resolve(q));
                let flag = f.resolve(f.result(inst, 1));
                let clear = iconst_of(f, flag).is_some_and(|(_, c)| c == 0) || self.fact(flag, at) == Some(false);
                match (iconst_of(f, p), iconst_of(f, q)) {
                    (None, Some((_, w))) if clear => Some((p, w)),
                    (Some((_, w)), None) if clear => Some((q, w)),
                    _ => None,
                }
            }
            _ => unsigned_offset(f, x).filter(|&(lo, w)| self.sum_cannot_wrap(f, x, lo, w, at)),
        };
        // `w` is a whole constant: `i128` -1 leaves no room for the strict one.
        if let Some((lo, w)) = sum
            && let Some(width) = w.checked_add(u128::from(strict))
        {
            self.add_window(f, lo, y, width, at);
        }
    }

    /// Whether `sum`, the wrapping `lo + w`, is the exact sum where `at`
    /// runs: when the sum is at least `w` (a wrapped one is below it), or
    /// `lo` is at most `MAX - w`, directly or through an upper bound.
    fn sum_cannot_wrap(&self, f: &Function, sum: Value, lo: Value, w: u128, at: Block) -> bool {
        let ty = f.value_type(lo);
        let max = mask(ty, u128::MAX);
        if f.value_type(sum) != ty || w > max >> 1 {
            return false;
        }
        let limit = max - w;
        let fits = |v: Value| {
            iconst_of(f, v).is_some_and(|(_, c)| c <= limit)
                || self.tight_umax(f, v).is_some_and(|m| m <= limit)
                || self.query_constant(f, IntCC::Ule, v, limit, at) == Some(true)
        };
        // A wrapped sum is below both `w` and `lo` (`a.get(i..i + 4)` tests
        // `i <= i + 4` first).
        if self.query_constant(f, IntCC::Uge, sum, w, at) == Some(true)
            || self.query_base(f, IntCC::Ule, lo, sum, at) == Some(true)
            || fits(lo)
            || self.add_no_overflow(f, lo, w, false, at)
        {
            return true;
        }
        // `lo <= y <= MAX - w` for an upper bound `y` (a length that a
        // guard before the loop bounded, the loop keeping `lo <= len`).
        self.upper_bloom & condition_bit(lo) != 0
            && self.upper.get(&lo).is_some_and(|bounds| {
                bounds.iter().any(|&(cc, y, blk)| {
                    matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Eq)
                        && self.dominates(blk, at)
                        && f.value_type(y) == ty
                        && iconst_of(f, y).is_none()
                        && fits(y)
                })
            })
    }

    fn add_window(&mut self, f: &Function, lo: Value, hi: Value, width: u128, at: Block) {
        let ty = f.value_type(lo);
        if lo == hi || width == 0 || !ty.is_int() || f.value_type(hi) != ty || width > mask(ty, u128::MAX) >> 1 {
            return;
        }
        // Entries whose block does not dominate `at` belong to subtrees the
        // walk has finished (dominator pre-order): they never hold again.
        let dt = self.dt;
        self.windows.retain(|w| w.at == at || dt.is_none_or(|d| d.dominates(w.at, at)));
        if self.windows.iter().any(|w| w.lo == lo && w.hi == hi && w.width >= width) {
            return;
        }
        if self.windows.len() == MAX_WINDOWS {
            self.windows.remove(0);
        }
        self.windows.push(Window { lo, hi, width, at });
    }

    /// `x < y` (`<= y` unless `strict`) from a window `[lo, lo + w)` below
    /// `hi <= y` when `x` is `lo + j` with `j < w` (`j <= w`): the sum is
    /// at most `lo + w <= hi`, exact, and so is `x`.
    fn in_window(&self, f: &Function, x: Value, strict: bool, y: Value, cur: Block) -> bool {
        if self.windows.is_empty() {
            return false;
        }
        let offset = unsigned_offset(f, x);
        self.windows.iter().any(|w| {
            let j = if w.lo == x {
                0
            } else {
                match offset {
                    Some((base, k)) if base == w.lo => k,
                    _ => return false,
                }
            };
            // An `i128` offset of -1 is `u128::MAX`: the strict sum must not wrap.
            j.checked_add(u128::from(strict)).is_some_and(|e| e <= w.width)
                && self.dominates(w.at, cur)
                && (w.hi == y || self.query_base(f, IntCC::Ule, w.hi, y, cur) == Some(true))
        })
    }

    fn record_condition(&mut self, f: &Function, v: Value, truth: bool, at: Block, depth: u8) {
        let v = f.resolve(v);
        self.set_fact(v, truth, at);
        match f.value_inst_data(v).copied() {
            Some(InstData::Icmp { cc, args: [x, y] }) => {
                let cc = if truth { cc } else { cc.inverse() };
                let (x, y) = (f.resolve(x), f.resolve(y));
                self.record_cmp(f, cc, x, y, at);
                if !cc.is_signed() && !matches!(cc, IntCC::Eq | IntCC::Ne) {
                    for v in [x, y] {
                        self.record_offset_order(f, v, at);
                    }
                }
            }
            // A true AND has two nonzero operands, a false OR two zero operands.
            Some(InstData::Binary { op, args })
                if depth > 0 && op == if truth { BinaryOp::Band } else { BinaryOp::Bor } =>
            {
                for arg in args {
                    self.record_condition(f, arg, truth, at, depth - 1);
                }
            }
            Some(InstData::Overflow { op: op @ (OverflowOp::Uadd | OverflowOp::Usub), args })
                if !truth && let ValueDef::Result(inst, 1) = f.value_def(v) =>
            {
                let result = f.resolve(f.first_result(inst));
                let a = f.resolve(args[0]);
                if op == OverflowOp::Uadd {
                    self.record_cmp(f, IntCC::Ule, a, result, at);
                    self.record_cmp(f, IntCC::Ule, f.resolve(args[1]), result, at);
                } else {
                    self.record_cmp(f, IntCC::Ule, result, a, at);
                }
            }
            // Wave 30.2 (Lean T16): direct `brif (c - x)` under non-underflow `umax(x) <= c`:
            // true (`c - x != 0`) => `x <u c` (and `x == 0` when `c == 1`); false => `x == c`.
            Some(InstData::Binary { op: BinaryOp::Isub, args: [ca, xv] }) => {
                if let Some((ty, c)) = iconst_of(f, ca)
                    && ty.is_int()
                {
                    let xv = f.resolve(xv);
                    if self.umax_at(f, xv, at).is_some_and(|m| m <= c) {
                        if truth {
                            self.add_const_rel(IntCC::Ult, xv, c, at);
                        } else {
                            self.add_const_rel(IntCC::Eq, xv, c, at);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// `x < min(p, q)` gives `x < p` and `x < q`; `max(p, q) < y` gives
    /// `p < y` and `q < y` (in the order of the comparison, a loop over
    /// `0..a.len().min(b.len())` indexing both slices).
    fn record_min_max(&mut self, f: &Function, cc: IntCC, a: Value, b: Value, at: Block, depth: u8) {
        let (lo, cc, hi) = match cc {
            IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => (a, cc, b),
            IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => (b, cc.swap(), a),
            _ => return,
        };
        let signed = cc.is_signed();
        let (min, max) = if signed { (BinaryOp::Smin, BinaryOp::Smax) } else { (BinaryOp::Umin, BinaryOp::Umax) };
        let parts = |v: Value, want: BinaryOp| match f.value_inst_data(v) {
            Some(&InstData::Binary { op, args: [p, q] }) if op == want => Some([f.resolve(p), f.resolve(q)]),
            _ => None,
        };
        let ty = f.value_type(lo);
        // Enumerate.masked_upper: an unsigned AND is at most either
        // operand. In particular i < (len & mask) proves i < len.
        let upper = parts(hi, min).or_else(|| if signed { None } else { parts(hi, BinaryOp::Band) });
        if let Some(args) = upper {
            for p in args {
                if f.value_type(p) == ty || !signed {
                    let (l, r) = comparison_sources(f, cc, lo, p);
                    self.add_rel(cc, l, r, at);
                    if depth > 1 {
                        self.record_min_max(f, cc, l, r, at, depth - 1);
                    }
                }
            }
        }
        if let Some(args) = parts(lo, max) {
            for p in args {
                if f.value_type(p) == f.value_type(hi) || !signed {
                    let (l, r) = comparison_sources(f, cc, p, hi);
                    self.add_rel(cc, l, r, at);
                    if depth > 1 {
                        self.record_min_max(f, cc, l, r, at, depth - 1);
                    }
                }
            }
        }
    }

    fn record_entry_nonnull(&mut self, f: &Function, entry: Block) {
        let params = f.block_params(entry);
        for &(idx, n) in f.deref_args.iter().chain(&f.ro_args) {
            if n > 0
                && let Some(&p) = params.get(idx as usize)
                && f.value_type(p).is_int()
            {
                self.set_fact(p, true, entry);
                self.add_const_rel(IntCC::Ne, p, 0, entry);
            }
        }
    }

    /// Facts at a loop header `h` that hold on every iteration, by
    /// induction over its incoming edges (the facts of the blocks above
    /// `h` are known; those inside the loop are found from the branches
    /// that dominate each back edge):
    /// * `p <=u B` for a parameter `p` and a bound `B` defined above `h`,
    ///   when each entry value is at most `B` and each back edge passes
    ///   `p` itself, a value it tested `<= B` / `< B`, `p + 1` after
    ///   `p < B` or `p != B` (with `p <= B` assumed, `p != B` is `p < B`),
    ///   `p + w` after `B - p >= k` for `k >= w` (with `p <= B` assumed the
    ///   difference is exact, so `p + w <= B`: `while len - i >= 4 { ..;
    ///   i += 4 }`), or `p - k` (non-wrapping) after a guard `p >= k`.
    /// * `p >=u c` when every entry value is a constant of at least `c`
    ///   and each back edge passes `p` or `p + 1` after a test `p < X`
    ///   (for some `X`) or `p != B` with `p <= B`: the `+ 1` cannot wrap.
    /// * `p != 0` when every entry value is known nonzero and every back edge
    ///   passes `p` itself or a provably nonzero value (e.g. `nonnull(ptr + stride)`).
    fn record_inductive(&mut self, f: &Function, decls: &ModuleDecls, cfg: &forge_ir::analysis::Cfg, dt: &DomTree, joins: &mut JoinCx, h: Block) {
        const MAX_EDGES: usize = 8;
        let preds = cfg.preds(h);
        if preds.len() > MAX_EDGES || !preds.iter().any(|&p| dt.dominates(h, p)) {
            return;
        }
        // Incoming edges: (from, is back edge, its conditions as `(lhs, kind, rhs)`).
        let mut edges: SmallVec<[(Block, bool, EdgeConds); 4]> = SmallVec::new();
        for (n, &pr) in preds.iter().enumerate() {
            if preds[..n].contains(&pr) {
                continue;
            }
            let back = dt.dominates(h, pr);
            let mut conds = SmallVec::new();
            if back {
                let Some(t) = f.terminator(pr) else { return };
                if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) {
                    if then_dest.block == else_dest.block {
                        // Both edges reach `h`: no condition, and each
                        // edge has its own arguments.
                        return;
                    }
                    edge_conditions(f, cond, then_dest.block == h, &mut conds, 2);
                }
                let mut d = pr;
                let mut steps = 0;
                while d != h && steps < 32 {
                    let Some(s) = dt.idom(d) else { return };
                    if cfg.preds(d) == [s]
                        && let Some(t) = f.terminator(s)
                        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                        && then_dest.block != else_dest.block
                    {
                        edge_conditions(f, cond, then_dest.block == d, &mut conds, 2);
                    }
                    d = s;
                    steps += 1;
                }
                if d != h {
                    return;
                }
            }
            edges.push((pr, back, conds));
        }
        let arg = |pr: Block, k: usize| -> Option<Value> {
            let t = f.terminator(pr)?;
            let mut found: Option<Option<Value>> = None;
            f.for_each_dest(t, |bc| {
                if bc.block == h {
                    let a = f.list(bc.args).get(k).map(|&a| f.resolve(a));
                    // Two edges with different values: give up.
                    found = Some(match found {
                        None => a,
                        Some(prev) if prev == a => a,
                        Some(_) => None,
                    });
                }
            });
            found.flatten()
        };
        let invariant = |joins: &mut JoinCx, v: Value| {
            iconst_of(f, v).is_some() || joins.def_block(f, v).is_some_and(|b| b != h && dt.dominates(b, h))
        };
        for (k, &p) in f.block_params(h).iter().enumerate() {
            let ty = f.value_type(p);
            if f.resolve(p) != p || !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            let mut args: SmallVec<[Value; 4]> = SmallVec::new();
            for e in &edges {
                match arg(e.0, k) {
                    Some(a) if f.value_type(a) == ty => args.push(a),
                    _ => break,
                }
            }
            if args.len() != edges.len() {
                continue;
            }
            let has = |conds: &[(Value, Kind, Value)], l: Value, kind: Kind, r: Value| conds.contains(&(l, kind, r));
            let plus_one = |a: Value| unsigned_offset(f, a) == Some((p, 1));
            // `a` is `p - k` modulo the type's width, with `k >= 1`.
            let minus_k = |a: Value| -> Option<u128> {
                let (base, add) = unsigned_offset(f, a)?;
                if base != p {
                    return None;
                }
                let max = mask(ty, u128::MAX);
                // `p + add` is `p - (2^w - add)`.
                Some(max - (add & max) + 1)
            };
            // `r` is `B - p`: that `B`.
            let difference_of = |r: Value| match f.value_inst_data(r) {
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [top, q] }) if f.resolve(q) == p => Some(f.resolve(top)),
                _ => None,
            };
            // `a` is `p + w` for a small `w`, and `conds` hold `B - p >= k`
            // for `k >= w`: with `p <= B` assumed, `p + w <= B`, exactly.
            let stepped_in_room = |conds: &[(Value, Kind, Value)], a: Value, b: Value| {
                let Some((base, w)) = unsigned_offset(f, a) else { return false };
                base == p
                    && w <= mask(ty, u128::MAX) >> 1
                    && conds.iter().any(|&(l, kind, r)| {
                        difference_of(r) == Some(b)
                            && iconst_of(f, l).is_some_and(|(_, k)| match kind {
                                Kind::Le => k >= w,
                                Kind::Lt => k + 1 >= w,
                                _ => false,
                            })
                    })
            };
            // Candidate bounds: entry invariants first (a countdown from an
            // invariant entry value stays at most it), then bounds tested on
            // the first back edge.
            let mut bounds: SmallVec<[Value; 4]> = SmallVec::new();
            for (i, e) in edges.iter().enumerate() {
                if !e.1 {
                    let a = args[i];
                    if a != p && f.value_type(a) == ty && !bounds.contains(&a) && invariant(joins, a) {
                        bounds.push(a);
                    }
                }
            }
            if let Some((i, e)) = edges.iter().enumerate().find(|(_, e)| e.1) {
                let a = args[i];
                for &(l, kind, r) in &e.2 {
                    let ok = (l == a && matches!(kind, Kind::Lt | Kind::Le)) || (l == p && plus_one(a) && matches!(kind, Kind::Lt | Kind::Ne));
                    if ok && r != p && f.value_type(r) == ty && !bounds.contains(&r) && invariant(joins, r) {
                        bounds.push(r);
                    }
                    if let Some(top) = difference_of(r)
                        && top != p
                        && stepped_in_room(&e.2, a, top)
                        && !bounds.contains(&top)
                        && invariant(joins, top)
                    {
                        bounds.push(top);
                    }
                }
            }
            let mut upper: Option<Value> = None;
            for &b in &bounds {
                let holds = edges.iter().zip(&args).all(|(e, &a)| {
                    if !e.1 {
                        a == b
                            || iconst_of(f, a).is_some_and(|(_, c)| c == 0)
                            || self.proves_order(f, false, false, a, b, h)
                    } else {
                        a == p
                            || has(&e.2, a, Kind::Le, b)
                            || has(&e.2, a, Kind::Lt, b)
                            || (plus_one(a) && (has(&e.2, p, Kind::Lt, b) || has(&e.2, p, Kind::Ne, b)))
                            || minus_k(a).is_some_and(|k| guards_ge(f, &e.2, p, k))
                            || stepped_in_room(&e.2, a, b)
                    }
                });
                if holds {
                    self.add_rel(IntCC::Ule, p, b, h);
                    self.fact_conditions |= condition_bit(p);
                    upper = Some(b);
                    break;
                }
            }
            // A lower bound above zero.
            let mut low = u128::MAX;
            let lower = edges.iter().zip(&args).all(|(e, &a)| {
                if !e.1 {
                    iconst_of(f, a).is_some_and(|(_, c)| {
                        low = low.min(c);
                        true
                    })
                } else {
                    a == p
                        || (plus_one(a)
                            && e.2.iter().any(|&(l, kind, r)| {
                                l == p && (kind == Kind::Lt || (kind == Kind::Ne && Some(r) == upper))
                            }))
                }
            });
            if lower && low != 0 && low != u128::MAX {
                self.add_const_rel(IntCC::Uge, p, low, h);
                self.fact_conditions |= condition_bit(p);
            }
            // Nonzero loop-carried pointers (`NonNull`, `deref_args`, slice
            // iterators, and `select`s whose arms are `p` or provably nonzero).
            let entry_nonzero = |v: Value| known_nonzero(f, decls, v) || self.query_constant(f, IntCC::Ne, v, 0, h) == Some(true);
            let arm_nonzero = |v: Value| v == p || entry_nonzero(v);
            let nonzero = edges.iter().zip(&args).all(|(e, &a)| {
                if !e.1 {
                    entry_nonzero(a)
                } else {
                    arm_nonzero(a)
                        || matches!(
                            f.value_inst_data(a),
                            Some(&InstData::Select { args: [x, y], .. })
                                if arm_nonzero(f.resolve(x)) && arm_nonzero(f.resolve(y))
                        )
                }
            });
            if nonzero {
                self.set_fact(p, true, h);
                self.add_const_rel(IntCC::Ne, p, 0, h);
            }
        }
    }

    fn record_offset_order(&mut self, f: &Function, v: Value, at: Block) {
        let Some((base, k)) = unsigned_offset(f, v) else { return };
        let limit = mask(f.value_type(v), u128::MAX) - k;
        let source = unsigned_source(f, base);
        match self.query_constant(f, IntCC::Ule, base, limit, at) {
            Some(false) => self.add_rel(IntCC::Ult, v, source, at),
            Some(true) => self.add_rel(IntCC::Ult, source, v, at),
            None if self.query_constant(f, IntCC::Ult, v, k, at) == Some(true) => {
                self.add_rel(IntCC::Ult, v, source, at);
            }
            None if self.add_no_overflow(f, base, k, false, at)
                || self.query_constant(f, IntCC::Uge, v, k, at) == Some(true)
                || crate::instcombine::umax_upto(f, base, 0, 2) <= limit =>
            {
                self.add_rel(IntCC::Ult, source, v, at);
            }
            None => {}
        }
    }

    fn proves_order(&self, f: &Function, signed: bool, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        let cc = less_cc(signed, strict);
        let (x, y) = comparison_sources(f, cc, x, y);
        self.query_base(f, cc, x, y, cur)
            .unwrap_or_else(|| self.proves_transitive_order(f, signed, strict, x, y, cur))
    }

    /// A two-edge chain is enough for a loop index or subslice with
    /// `i < mid <= len`. Equality can bridge either order.
    fn proves_transitive_order(&self, f: &Function, signed: bool, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        if self.upper_bloom & condition_bit(x) == 0 {
            return false;
        }
        self.upper.get(&x).is_some_and(|bounds| bounds.iter().any(|&(known, mid, at)| {
            if !self.dominates(at, cur)
                || (known != IntCC::Eq && known.is_signed() != signed)
                || (signed && f.value_type(x) != f.value_type(mid))
            {
                return false;
            }
            let strict = strict && !strict_order(known);
            self.query_base(f, less_cc(signed, strict), mid, y, cur) == Some(true)
        }))
    }

    fn query_cmp(&self, f: &Function, cc: IntCC, x: Value, y: Value, cur: Block) -> Option<bool> {
        if !self.has_facts() {
            return None;
        }
        let (a, b) = comparison_sources(f, cc, x, y);
        if let Some(t) = self.query_base(f, cc, a, b, cur).or_else(|| {
            if (a, b) != (x, y) { self.query_base(f, cc, x, y, cur) } else { None }
        }) {
            return Some(t);
        }
        for (want, result) in [(cc, true), (cc.inverse(), false)] {
            let signed = want.is_signed();
            let strict = strict_order(want);
            let (lhs, rhs) = match want {
                IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => (a, b),
                IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => (b, a),
                _ => continue,
            };
            if self.proves_transitive_order(f, signed, strict, lhs, rhs, cur)
                || (!signed && self.proves_unsigned_order(f, strict, lhs, rhs, cur))
            {
                return Some(result);
            }
        }
        None
    }

    /// `base + k < y` (`<= y` unless `strict`), from `base < top - c`
    /// (or `<=`) with `top >= c` and `top <= y`: then `base + k <= top - c
    /// + k - 1`, below `top` for every `k <= c` (and no sum wraps). The
    /// bound of a loop over `0..len - 3` that reads `a[i + 3]`.
    fn below_offset_bound(&self, f: &Function, base: Value, k: u128, strict: bool, y: Value, cur: Block) -> bool {
        let ty = f.value_type(base);
        let max = mask(ty, u128::MAX);
        if k > max >> 1 || self.upper_bloom & condition_bit(base) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&base) else { return false };
        bounds.iter().any(|&(cc, mid, at)| {
            if !matches!(cc, IntCC::Ult | IntCC::Ule) || !self.dominates(at, cur) || f.value_type(mid) != ty {
                return false;
            }
            // mid = top + m with m = 2^w - c: top - c.
            let Some((top, m)) = unsigned_offset(f, mid) else { return false };
            let c = max - m + 1;
            if c > max >> 1 || f.value_type(top) != ty {
                return false;
            }
            let slack = c + u128::from(cc == IntCC::Ult);
            k + u128::from(strict) <= slack
                && self.query_constant(f, IntCC::Uge, top, c, cur) == Some(true)
                && (top == y || self.query_base(f, IntCC::Ule, top, y, cur) == Some(true))
        })
    }

    /// `(p << s) + k < y` with `k < 2^s` (also `|` for `+`), from
    /// `p < (top >> s)` and `top <= y`: `p << s <= top - 2^s` then (and
    /// nothing wraps). A loop over `0..len / 2` that reads `a[2 * i + 1]`.
    fn below_scaled_bound(&self, f: &Function, x: Value, y: Value, cur: Block) -> bool {
        let shifted = |v: Value| match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [p, s] }) => {
                iconst_of(f, f.resolve(s)).map(|(_, s)| (f.resolve(p), s))
            }
            _ => None,
        };
        let ty = f.value_type(x);
        let (p, s, k) = if let Some((p, s)) = shifted(x) {
            (p, s, 0)
        } else {
            let Some(&InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Bor, args: [a, b] }) = f.value_inst_data(x) else { return false };
            let (a, b) = (f.resolve(a), f.resolve(b));
            let (sh, k) = match (iconst_of(f, a), iconst_of(f, b)) {
                (None, Some((_, k))) => (a, k),
                (Some((_, k)), None) => (b, k),
                _ => return false,
            };
            let Some((p, s)) = shifted(sh) else { return false };
            (p, s, k)
        };
        if s == 0 || s >= u128::from(ty.bits()) || k >> s != 0 || f.value_type(p) != ty || self.upper_bloom & condition_bit(p) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&p) else { return false };
        bounds.iter().any(|&(cc, mid, at)| {
            cc == IntCC::Ult
                && self.dominates(at, cur)
                && matches!(f.value_inst_data(mid), Some(&InstData::Binary { op: BinaryOp::Ushr, args: [top, sh] })
                    if iconst_of(f, f.resolve(sh)).is_some_and(|(_, t)| t == s)
                        && f.value_type(top) == ty
                        && (f.resolve(top) == y || self.query_base(f, IntCC::Ule, f.resolve(top), y, cur) == Some(true)))
        })
    }

    fn proves_unsigned_order(&self, f: &Function, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        // A narrow or masked index fits when a lower bound on the length
        // covers the entire range of the index.
        if self.const_rel.contains_key(&y) {
            let max = crate::instcombine::umax_upto(f, x, 0, 2);
            if self.query_constant(f, less_cc(false, strict).swap(), y, max, cur) == Some(true) {
                return true;
            }
        }
        if self.in_window(f, x, strict, y, cur) {
            return true;
        }
        if let Some(&InstData::Binary { op: BinaryOp::Urem, args: [_, divisor] }) = f.value_inst_data(x)
            && unsigned_source(f, f.resolve(divisor)) == y
            && self.query_constant(f, IntCC::Ne, y, 0, cur) == Some(true)
        {
            return true;
        }
        if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [base, delta] }) = f.value_inst_data(x)
            && self.proves_order(f, false, false, f.resolve(delta), f.resolve(base), cur)
            && self.proves_order(f, false, strict, f.resolve(base), y, cur)
        {
            // A guarded subtraction is no greater than its left operand.
            return true;
        }
        if self.below_scaled_bound(f, x, y, cur) {
            return true;
        }
        if let Some((base, k)) = unsigned_offset(f, x) {
            // base < y implies base + 1 <= y, without overflow.
            if k == 1 && !strict && self.proves_order(f, false, true, base, y, cur) {
                return true;
            }
            if self.below_offset_bound(f, base, k, strict, y, cur) {
                return true;
            }
            // Adding k lowers the value exactly when it wraps. For
            // base - C this is the case base >= C.
            let limit = mask(f.value_type(x), u128::MAX) - k;
            if self.query_constant(f, IntCC::Ugt, base, limit, cur) == Some(true)
                && self.proves_order(f, false, false, base, y, cur)
            {
                return true;
            }
        }
        if let Some((base, k)) = unsigned_offset(f, y)
            && self.query_base(f, IntCC::Ule, x, unsigned_source(f, base), cur) == Some(true)
        {
            // If base + k does not wrap (equivalently base <= MAX - k or y >= k),
            // then base < base + k = y.
            let limit = mask(f.value_type(y), u128::MAX) - k;
            return self.query_constant(f, IntCC::Ule, base, limit, cur) == Some(true)
                || self.query_constant(f, IntCC::Uge, y, k, cur) == Some(true)
                || self.add_no_overflow(f, base, k, false, cur)
                || crate::instcombine::umax_upto(f, base, 0, 2) <= limit;
        }
        false
    }
}

/// An unsigned order between two values, as a branch establishes it.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    Lt,
    Le,
    Ne,
    /// The value is nonzero (branched on directly); the right operand is
    /// unused.
    NonZero,
}

/// Comparisons known on an edge, as [`edge_conditions`] lists them.
type EdgeConds = SmallVec<[(Value, Kind, Value); 8]>;

/// The unsigned comparisons and nonzero facts that hold when `cond` is
/// `truth`, as `(lhs, kind, rhs)`: `a > b` is `(b, Lt, a)`, `a == b` both
/// `a <= b` and `b <= a`, a direct branch on `v` gives `NonZero(v)`; a
/// true AND (a false OR) holds both of its operands.
fn edge_conditions(f: &Function, cond: Value, truth: bool, out: &mut EdgeConds, depth: u8) {
    let cond = f.resolve(cond);
    match f.value_inst_data(cond).copied() {
        Some(InstData::Icmp { cc, args: [x, y] }) => {
            let cc = if truth { cc } else { cc.inverse() };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let mut push = |e| {
                if out.len() < out.inline_size() * 2 {
                    out.push(e);
                }
            };
            match cc {
                IntCC::Ult => push((x, Kind::Lt, y)),
                IntCC::Ugt => push((y, Kind::Lt, x)),
                IntCC::Ule => push((x, Kind::Le, y)),
                IntCC::Uge => push((y, Kind::Le, x)),
                IntCC::Ne => {
                    push((x, Kind::Ne, y));
                    push((y, Kind::Ne, x));
                }
                IntCC::Eq => {
                    push((x, Kind::Le, y));
                    push((y, Kind::Le, x));
                }
                // A signed comparison against a non-negative constant also
                // proves the non-constant side nonzero (`p > 0`, `p >= 1`):
                // the value lies above zero in the signed range, so its bit
                // pattern is nonzero in the unsigned domain too.
                IntCC::Sgt | IntCC::Sge if iconst_of(f, y).is_some_and(|(ty, k)| {
                    let c = sext(ty, k);
                    c >= if cc == IntCC::Sgt { 0 } else { 1 }
                }) =>
                {
                    push((x, Kind::NonZero, x));
                }
                IntCC::Slt | IntCC::Sle if iconst_of(f, x).is_some_and(|(ty, k)| {
                    let c = sext(ty, k);
                    c >= if cc == IntCC::Slt { 0 } else { 1 }
                }) =>
                {
                    push((y, Kind::NonZero, y));
                }
                _ => {}
            }
        }
        Some(InstData::Binary { op, args }) if depth > 0 && op == if truth { BinaryOp::Band } else { BinaryOp::Bor } => {
            for a in args {
                edge_conditions(f, a, truth, out, depth - 1);
            }
        }
        _ if truth && f.value_type(cond).is_int() && out.len() < out.inline_size() * 2 => {
            out.push((cond, Kind::NonZero, cond));
        }
        _ => {}
    }
}

/// Whether `conds` (unsigned facts holding on an edge) prove `p >= k` for
/// a constant `k` of `p`'s type.
fn guards_ge(f: &Function, conds: &EdgeConds, p: Value, k: u128) -> bool {
    if k == 0 {
        return true;
    }
    conds.iter().any(|&(l, kind, r)| match kind {
        Kind::NonZero => l == p && k <= 1,
        Kind::Ne => {
            k <= 1
                && ((l == p && iconst_of(f, r).is_some_and(|(_, c)| c == 0))
                    || (r == p && iconst_of(f, l).is_some_and(|(_, c)| c == 0)))
        }
        Kind::Le => r == p && iconst_of(f, l).is_some_and(|(_, c)| c >= k),
        Kind::Lt => r == p && iconst_of(f, l).is_some_and(|(_, c)| c + 1 >= k),
    })
}

/// A nonzero constant offset, represented modulo the result's width.
fn unsigned_offset(f: &Function, v: Value) -> Option<(Value, u128)> {
    let InstData::Binary { op, args: [a, b] } = *f.value_inst_data(v)? else { return None };
    let (base, k) = match op {
        BinaryOp::Iadd => iconst_of(f, b).map(|(_, k)| (a, k)).or_else(|| iconst_of(f, a).map(|(_, k)| (b, k)))?,
        BinaryOp::Isub => {
            let (ty, k) = iconst_of(f, b)?;
            (a, mask(ty, k.wrapping_neg()))
        }
        _ => return None,
    };
    (k != 0).then(|| (f.resolve(base), k))
}

/// Normalizes a pure instruction for hashing (in place); returns whether it changed.
#[inline(always)]
fn normalize(d: &mut InstData) -> bool {
    match d {
        // Float operands are never swapped: NaN payload propagation depends on order.
        InstData::Binary { op, args } if op.is_commutative() && !op.is_float() && args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::Overflow { op, args }
            if matches!(op, OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Umul | OverflowOp::Smul)
                && args[0] > args[1] =>
        {
            args.swap(0, 1);
            true
        }
        InstData::Icmp { cc, args } if args[0] > args[1] => {
            args.swap(0, 1);
            *cc = cc.swap();
            true
        }
        InstData::Fcmp { cc: FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno, args } if args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::VBinary { op, shape, args } if op.is_commutative() && !shape.is_float() && args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::VIcmp { cc, args, .. } if args[0] > args[1] => {
            args.swap(0, 1);
            *cc = cc.swap();
            true
        }
        InstData::VFcmp { cc: FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno, args, .. } if args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        _ => false,
    }
}

pub fn cse(f: &mut Function, cx: &PassCtx) -> bool {
    LAST_NORMALIZED.with(|c| c.set(false));
    let removed = remove_unreachable_blocks(f);
    if f.layout.is_empty() {
        return removed;
    }
    if f.layout.len() == 1 {
        let entry = f.layout[0];
        let insts = f.block_insts(entry);
        let live = insts.len();
        let mut loads = 0usize;
        let mut has_store = false;
        let mut math_calls = 0usize;
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { .. } => loads += 1,
                InstData::Store { .. } => has_store = true,
                InstData::Call { callee, .. } if is_pure_math_libcall(cx.decls, callee) => {
                    math_calls += 1;
                }
                _ => {}
            }
        }
        let has_loads = loads >= 2 || (loads == 1 && has_store);
        let has_math_calls = math_calls >= 2
            && !insts.iter().any(|&i| {
                matches!(*f.inst(i), InstData::Call { callee, .. } if is_fp_env_or_errno_call(cx.decls, callee))
            });
        let alias = if has_loads { Some(AliasInfo::shared_recycled(f, &[entry], cx, !removed)) } else { None };
        let mut tables = TABLES.try_with(|t| std::mem::take(&mut *t.borrow_mut())).unwrap_or_default();
        tables.pure.reserve((live / 2).min(2048));
        let has_umax = compute_acyclic_umax(f, None, &[entry], &mut tables.umax);
        let mut st = State {
            dt: None,
            pure: tables.pure,
            pure_large: tables.pure_large,
            select_conditions: 0,
            select_vals_bloom: 0,
            overflow_keys: false,
            fact_conditions: 0,
            rel_bloom: 0,
            const_rel_bloom: 0,
            singleton_bloom: 0,
            upper_bloom: 0,
            facts: tables.facts,
            rel: tables.rel,
            const_rel: tables.const_rel,
            upper: tables.upper,
            windows: SmallVec::new(),
            umax: tables.umax,
            has_umax,
        };
        st.record_entry_nonnull(f, entry);
        let mut mem: Vec<MemFact> = tables.spare.pop().unwrap_or_default();
        let mut math: Vec<MathCallFact> = Vec::new();
        let mut out = tables.out;
        let mut alias_bloom = 0u64;
        let mut has_const_alias = false;
        let c = process_block(
            f,
            cx,
            entry,
            &mut st,
            alias.as_deref(),
            &mut mem,
            has_math_calls,
            &mut math,
            &mut out,
            &mut alias_bloom,
            &mut has_const_alias,
            true,
        );
        if mem.capacity() != 0 {
            mem.clear();
            tables.spare.push(mem);
        }
        Tables::give_back(Tables {
            pure: st.pure,
            pure_large: st.pure_large,
            facts: st.facts,
            rel: st.rel,
            const_rel: st.const_rel,
            upper: st.upper,
            umax: st.umax,
            spare: tables.spare,
            out,
            npreds: tables.npreds,
            clobbers: tables.clobbers,
            clobbers_local: tables.clobbers_local,
            clean: tables.clean,
            clean_local: tables.clean_local,
            slot_writes: tables.slot_writes,
            joins_inst_block: tables.joins_inst_block,
            block_has_load: tables.block_has_load,
            subtree_has_load: tables.subtree_has_load,
        });
        return removed || c;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let Some(&entry) = dt.rpo.first() else { return removed };
    let nblocks = f.blocks.len();
    // The tables of the previous function on this thread, empty, so that
    // they are not allocated (and grown) again for every function.
    let mut tables = TABLES.try_with(|t| std::mem::take(&mut *t.borrow_mut())).unwrap_or_default();
    let mut block_has_load = tables.block_has_load;
    block_has_load.clear();
    block_has_load.resize(nblocks, false);
    let mut loads = 0usize;
    let mut load_block = Block::INVALID;
    let mut has_store = false;
    let mut math_calls = 0usize;
    let mut live = 0usize;
    for &b in &dt.rpo {
        let insts = f.block_insts(b);
        live += insts.len();
        let mut b_load = false;
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { .. } => {
                    loads += 1;
                    load_block = b;
                    b_load = true;
                }
                InstData::Store { .. } => {
                    has_store = true;
                }
                InstData::Call { callee, .. } if is_pure_math_libcall(cx.decls, callee) => {
                    math_calls += 1;
                }
                _ => {}
            }
        }
        if b_load {
            block_has_load[b.index()] = true;
        }
    }
    let has_loads = loads >= 2 || (loads == 1 && (has_store || cfg.preds(load_block).contains(&load_block)));
    let has_math_calls = math_calls >= 2
        && !dt.rpo.iter().any(|&b| {
            f.block_insts(b).iter().any(|&i| {
                matches!(*f.inst(i), InstData::Call { callee, .. } if is_fp_env_or_errno_call(cx.decls, callee))
            })
        });
    let mut subtree_has_load = tables.subtree_has_load;
    subtree_has_load.clear();
    if has_loads {
        subtree_has_load.extend_from_slice(&block_has_load);
        for &b in dt.rpo.iter().rev() {
            if subtree_has_load[b.index()]
                && let Some(p) = dt.idom(b)
            {
                subtree_has_load[p.index()] = true;
            }
        }
    }
    let alias = if has_loads { Some(AliasInfo::shared_recycled(f, &dt.rpo, cx, !removed)) } else { None };
    // Incoming edge counts.
    let mut npreds = tables.npreds;
    npreds.clear();
    npreds.resize(nblocks, 0);
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            match *f.inst(t) {
                InstData::Jump { dest } => npreds[dest.block.index()] += 1,
                InstData::Brif { then_dest, else_dest, .. } => {
                    npreds[then_dest.block.index()] += 1;
                    npreds[else_dest.block.index()] += 1;
                }
                InstData::Invoke { normal, unwind, .. } => {
                    npreds[normal.block.index()] += 1;
                    npreds[unwind.block.index()] += 1;
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    for &(_, bc) in &sw.cases {
                        npreds[bc.block.index()] += 1;
                    }
                    npreds[sw.default.block.index()] += 1;
                }
                _ => {}
            }
        }
    }
    // A unique edge from the immediate dominator inherits its memory facts
    // directly. Only the other blocks ask which paths clobber memory.
    let needs_regions = has_loads && dt.rpo.iter().skip(1).any(|&b| {
        npreds[b.index()] != 1 || dt.idom(b).is_none_or(|p| cfg.preds(b) != [p])
    });
    // Which blocks may write memory, found when first asked (what the pass
    // changes in a block never changes that).
    let mut clobbers_flags = tables.clobbers;
    clobbers_flags.clear();
    if needs_regions {
        clobbers_flags.resize(nblocks, CLOBBERS_UNKNOWN);
    }
    let mut clobbers = Clobbers { flags: clobbers_flags };
    // Blocks that may write a non-escaping stack slot (calls cannot),
    // computed lazily on demand.
    let track_local = alias.as_ref().is_some_and(|a| needs_regions && a.escaped.count() < f.slots.len());
    let mut clobbers_local_flags = tables.clobbers_local;
    clobbers_local_flags.clear();
    if track_local {
        clobbers_local_flags.resize(nblocks, CLOBBERS_UNKNOWN);
    }
    // Per block, the slots it may write (see [`slot_region_clean`]); only
    // needed when some slot escapes to `nocapture` parameters only, and
    // computed lazily per block when first queried.
    let has_exposed = alias.as_ref().is_some_and(|a| a.has_exposed());
    let mut slot_writes = tables.slot_writes;
    slot_writes.clear();

    // Sized for half the instructions at once, instead of growing
    // (and rehashing) through every power of two up to there.
    tables.pure.reserve((live / 2).min(2048));
    let has_umax = compute_acyclic_umax(f, Some(cfg), &dt.rpo, &mut tables.umax);
    let mut st = State {
        dt: Some(dt),
        pure: tables.pure,
        pure_large: tables.pure_large,
        select_conditions: 0,
        select_vals_bloom: 0,
        overflow_keys: false,
        fact_conditions: 0,
        rel_bloom: 0,
        const_rel_bloom: 0,
        singleton_bloom: 0,
        upper_bloom: 0,
        facts: tables.facts,
        rel: tables.rel,
        const_rel: tables.const_rel,
        upper: tables.upper,
        windows: SmallVec::new(),
        umax: tables.umax,
        has_umax,
    };
    st.record_entry_nonnull(f, entry);
    let mut changed = removed;

    struct Frame {
        block: Block,
        child: usize,
        mem_out: Vec<MemFact>,
        math_out: Vec<MathCallFact>,
        prev_bloom: u64,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(dt.rpo.len().min(16));
    // Fact lists of the blocks that are done, to be filled again.
    let mut spare: Vec<Vec<MemFact>> = tables.spare;
    let mut out: Vec<Inst> = tables.out;
    let mut clean = tables.clean;
    clean.clear();
    clean.resize(clobbers.flags.len(), CLEAN_UNKNOWN);
    let mut clean_local = tables.clean_local;
    clean_local.clear();
    clean_local.resize(clobbers_local_flags.len(), CLEAN_UNKNOWN);
    let mut math_clobbers_flags: Vec<u8> = if has_math_calls { vec![CLOBBERS_UNKNOWN; nblocks] } else { Vec::new() };
    let mut clean_math: Vec<u8> = if has_math_calls { vec![CLEAN_UNKNOWN; nblocks] } else { Vec::new() };
    let mut alias_bloom = 0u64;
    let mut has_const_alias = false;
    let mut joins_inst_block = tables.joins_inst_block;
    joins_inst_block.clear();
    let mut joins = JoinCx { budget: 1024 + 4 * live, inst_block: joins_inst_block };
    let mut region_budget = 1024 + 2 * live;

    let mut pending: Option<(Block, Option<usize>)> = Some((entry, None));
    loop {
        if let Some((b, parent)) = pending.take() {
            let mut mem: Vec<MemFact> = Vec::new();
            let mut math: Vec<MathCallFact> = Vec::new();
            let mut got_mem = false;
            let track_mem = has_loads && subtree_has_load[b.index()];
            let is_leaf = dt.children[b.index()].is_empty();
            if let Some(pi) = parent {
                let p = stack[pi].block;
                // Facts from the dominating branch.
                if npreds[b.index()] == 1
                    && let Some(t) = f.terminator(p)
                    && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                    && then_dest.block != else_dest.block
                {
                    st.record_condition(f, cond, then_dest.block == b, b, 3);
                }
                if !f.block_params(b).is_empty() && cfg.preds(b).len() >= 2 {
                    st.record_inductive(f, cx.decls, cfg, dt, &mut joins, b);
                }
                if has_math_calls && !stack[pi].math_out.is_empty() {
                    let single = npreds[b.index()] == 1 && cfg.preds(b) == [p];
                    let inherit_math = single
                        || region_clean(cfg, dt, b, &mut |q| math_clobbers_at(f, cx, &mut math_clobbers_flags, q), &mut clean_math, 0);
                    if inherit_math {
                        if stack[pi].child == dt.children[p.index()].len() {
                            math = std::mem::take(&mut stack[pi].math_out);
                        } else {
                            math.extend_from_slice(&stack[pi].math_out);
                        }
                    }
                }
                if track_mem {
                    if !stack[pi].mem_out.is_empty() {
                        let single = npreds[b.index()] == 1 && cfg.preds(b) == [p];
                        let inherit = single || region_clean(cfg, dt, b, &mut |q| clobbers.get(f, cx, q), &mut clean, 0);
                        if inherit {
                            if stack[pi].child == dt.children[p.index()].len() {
                                // Last dominator child of `p`: take `mem_out` in O(1) without copying.
                                mem = std::mem::take(&mut stack[pi].mem_out);
                                got_mem = true;
                            } else {
                                mem = spare.pop().unwrap_or_default();
                                got_mem = true;
                                let pmem = &stack[pi].mem_out;
                                // Room for the block's own facts.
                                mem.reserve(pmem.len() + 4);
                                mem.extend_from_slice(pmem);
                            }
                        } else {
                            mem = spare.pop().unwrap_or_default();
                            got_mem = true;
                            let pmem = &stack[pi].mem_out;
                            if let Some(alias) = &alias
                                && has_exposed
                                && pmem.iter().any(|m| alias.is_exposed(m.loc.base))
                            {
                                if slot_writes.is_empty() {
                                    slot_writes.resize_with(nblocks, || None);
                                }
                                // Slots that only `nocapture` parameters were
                                // given: each keeps its contents if nothing in
                                // between writes it or passes it on to be
                                // written (checked for the first few).
                                let local_ok = pmem.iter().any(|m| alias.is_local(m.loc.base))
                                    && region_clean(cfg, dt, b, &mut |q| clobbers_local_at(f, alias, &mut clobbers_local_flags, q), &mut clean_local, 0);
                                let mut known: SmallVec<[(StackSlot, bool); 4]> = SmallVec::new();
                                for m in pmem {
                                    let keep = m.readonly
                                        || (local_ok && alias.is_local(m.loc.base))
                                        || match m.loc.base {
                                            Base::Slot(s) if alias.is_exposed(m.loc.base) => match known.iter().find(|k| k.0 == s) {
                                                Some(k) => k.1,
                                                None if known.len() < 4 => {
                                                    let ok = slot_region_clean(f, cx, alias, cfg, dt, b, s, &mut slot_writes);
                                                    known.push((s, ok));
                                                    ok
                                                }
                                                None => false,
                                            },
                                            _ => false,
                                        };
                                    if keep {
                                        mem.push(*m);
                                    }
                                }
                            } else if let Some(alias) = &alias
                                && pmem.iter().any(|m| alias.is_local(m.loc.base))
                                && region_clean(cfg, dt, b, &mut |q| clobbers_local_at(f, alias, &mut clobbers_local_flags, q), &mut clean_local, 0)
                            {
                                // Only calls and stores elsewhere in between:
                                // non-escaping slots keep their contents.
                                mem.extend(pmem.iter().filter(|m| m.readonly || alias.is_local(m.loc.base)));
                            } else {
                                mem.extend(pmem.iter().filter(|m| m.readonly));
                            }
                            if let Some(alias) = &alias {
                                if cx.level == crate::OptLevel::O3 && f.opt_size.level() == 0 {
                                    preserve_region_load_facts(f, cx, alias, cfg, dt, b, pmem, &mut mem, &mut region_budget);
                                }
                                changed |= merge_loads(f, cx, alias, cfg, dt, b, p, pmem, &mut mem, &mut clobbers, &mut clean);
                            }
                        }
                    }
                    if npreds[b.index()] >= 2 && let Some(alias) = &alias {
                        if !got_mem {
                            mem = spare.pop().unwrap_or_default();
                            got_mem = true;
                        }
                        if block_has_load[b.index()] || cfg.preds(b).len() == 2 {
                            changed |= header_loads(f, cx, alias, cfg, dt, b, &mut mem);
                        }
                        if block_has_load[b.index()] {
                            changed |= join_loads(f, cx, alias, cfg, dt, &npreds, b, &mut mem, &mut joins);
                        }
                    }
                }
            }
            if !got_mem && track_mem {
                mem = spare.pop().unwrap_or_default();
            }
            let prev_bloom = alias_bloom;
            let c = process_block(
                f,
                cx,
                b,
                &mut st,
                if track_mem { alias.as_deref() } else { None },
                &mut mem,
                has_math_calls,
                &mut math,
                &mut out,
                &mut alias_bloom,
                &mut has_const_alias,
                is_leaf,
            );
            changed |= c;
            if is_leaf {
                alias_bloom = prev_bloom;
                if mem.capacity() != 0 {
                    mem.clear();
                    spare.push(mem);
                }
            } else {
                stack.push(Frame { block: b, child: 0, mem_out: mem, math_out: math, prev_bloom });
            }
        }
        let Some(top) = stack.last_mut() else { break };
        let b = top.block;
        if top.child < dt.children[b.index()].len() {
            let c = dt.children[b.index()][top.child];
            top.child += 1;
            pending = Some((c, Some(stack.len() - 1)));
            continue;
        }
        if let Some(fr) = stack.pop() {
            alias_bloom = fr.prev_bloom;
            let mut done = fr.mem_out;
            if done.capacity() != 0 {
                done.clear();
                spare.push(done);
            }
        }
    }
    // Fact lists still on the stack go back to the spares too.
    spare.extend(stack.into_iter().map(|fr| fr.mem_out).filter(|v| v.capacity() != 0));
    Tables::give_back(Tables {
        pure: st.pure,
        pure_large: st.pure_large,
        facts: st.facts,
        rel: st.rel,
        const_rel: st.const_rel,
        upper: st.upper,
        umax: st.umax,
        spare,
        out,
        npreds,
        clobbers: clobbers.flags,
        clobbers_local: clobbers_local_flags,
        clean,
        clean_local,
        slot_writes,
        joins_inst_block: joins.inst_block,
        block_has_load,
        subtree_has_load,
    });
    // Every use was visited after its definition (dominator pre-order) and
    // resolved, so no aliased operands remain.
    changed
}

/// The tables of [`cse`], kept on each thread from one function to the next.
#[derive(Default)]
struct Tables {
    pure: FxHashMap<(u64, u64), (Inst, Block)>,
    pure_large: FxHashMap<InstData, (Inst, Block)>,
    facts: FxHashMap<Value, (bool, Block)>,
    rel: FxHashMap<(Value, Value), RelationFacts>,
    const_rel: FxHashMap<Value, ConstantFacts>,
    upper: FxHashMap<Value, UpperBounds>,
    umax: Vec<u128>,
    spare: Vec<Vec<MemFact>>,
    out: Vec<Inst>,
    npreds: Vec<u32>,
    clobbers: Vec<u8>,
    clobbers_local: Vec<u8>,
    clean: Vec<u8>,
    clean_local: Vec<u8>,
    slot_writes: Vec<Option<SlotWrites>>,
    joins_inst_block: Vec<Block>,
    block_has_load: Vec<bool>,
    subtree_has_load: Vec<bool>,
}

thread_local! {
    static TABLES: std::cell::RefCell<Tables> = std::cell::RefCell::new(Tables::default());
}

impl Tables {
    /// Empties the tables and keeps them for the next function, unless one
    /// grew so large that clearing it would cost more than a new one.
    fn give_back(mut t: Tables) {
        fn reset<K, V>(m: &mut FxHashMap<K, V>, max: usize) {
            if m.capacity() > max {
                *m = FxHashMap::default();
            } else {
                m.clear();
            }
        }
        reset(&mut t.pure, 4096);
        reset(&mut t.pure_large, 512);
        reset(&mut t.facts, 1024);
        reset(&mut t.rel, 1024);
        reset(&mut t.const_rel, 1024);
        reset(&mut t.upper, 1024);
        t.umax.clear();
        if t.umax.capacity() > 1 << 16 {
            t.umax = Vec::new();
        }
        t.spare.retain(|v| v.capacity() <= 1024);
        t.spare.truncate(64);
        if t.spare.capacity() > 128 {
            t.spare.shrink_to(64);
        }
        for v in &mut t.spare {
            v.clear();
        }
        if t.out.capacity() > 1 << 16 {
            t.out = Vec::new();
        }
        t.slot_writes.clear();
        if t.slot_writes.capacity() > 1024 {
            t.slot_writes = Vec::new();
        }
        if [t.npreds.capacity(), t.clobbers.capacity(), t.clobbers_local.capacity(), t.clean.capacity(),
            t.clean_local.capacity(), t.joins_inst_block.capacity(), t.block_has_load.capacity(), t.subtree_has_load.capacity()].into_iter().all(|cap| cap <= 1 << 16)
        {
            let _ = TABLES.try_with(|c| *c.borrow_mut() = t);
        }
    }
}

/// What a predecessor of a merge does to memory, taken alone: the facts
/// its own instructions establish (as [`process_block`] would from no
/// fact), and what may undo a fact that held on entry.
struct PredMem {
    block: Block,
    /// Every fact of the merge's dominator holds at the end.
    clean: bool,
    /// The only way in is from the merge's dominator.
    below_dom: bool,
    /// An instruction that may write anything (or too many to look at).
    opaque: bool,
    facts: SmallVec<[MemFact; 8]>,
    writes: SmallVec<[(Loc, Inst); 8]>,
    calls: SmallVec<[Inst; 2]>,
}

#[inline]
fn is_deferred_wide_slot(f: &Function, base: Base) -> bool {
    crate::util::defer_wide_slots()
        && matches!(base, Base::Slot(s) if f.slots[s.index()].size >= 32)
}

impl PredMem {
    fn scan(f: &Function, cx: &PassCtx, alias: &AliasInfo, block: Block, below_dom: bool) -> PredMem {
        let mut pm = PredMem { block, clean: false, below_dom, opaque: false, facts: SmallVec::new(), writes: SmallVec::new(), calls: SmallVec::new() };
        let insts = f.block_insts(block);
        if insts.len() > 64 {
            pm.opaque = true;
            return pm;
        }
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if base != Base::Unknown && !is_deferred_wide_slot(f, base) && !flags.contains(MemFlags::VOLATILE) && !pm.facts.iter().any(|m| m.loc == l) && pm.facts.len() < 8 {
                        pm.facts.push(MemFact { loc: l, val: f.first_result(i), readonly: false });
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: f.value_type(value).bytes() as u64 };
                    pm.facts.retain(|m| !may_alias_at(alias, block, i, &m.loc, &l));
                    if pm.writes.len() == 8 {
                        pm.opaque = true;
                    } else {
                        pm.writes.push((l, i));
                    }
                    if !flags.contains(MemFlags::VOLATILE) && base != Base::Unknown && !is_deferred_wide_slot(f, base) && pm.facts.len() < 8 {
                        pm.facts.push(MemFact { loc: l, val: f.resolve(value), readonly: false });
                    }
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    let size = iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64);
                    let (base, off) = decompose(f, dst, 0);
                    let l = Loc { base, off, size };
                    pm.facts.retain(|m| !may_alias_at(alias, block, i, &m.loc, &l));
                    if pm.writes.len() == 8 {
                        pm.opaque = true;
                    } else {
                        pm.writes.push((l, i));
                    }
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if pm.calls.len() < 2 => {
                    pm.facts.retain(|m| !alias.call_may_write(f, cx, i, &m.loc));
                    pm.calls.push(i);
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {}
                ref d if d.is_pure() => {}
                _ => {
                    pm.facts.clear();
                    pm.opaque = true;
                }
            }
        }
        pm
    }

    /// The value of `m.loc` at the end of the block, given that `m` holds
    /// at the end of the merge's dominator.
    fn value(&self, f: &Function, cx: &PassCtx, alias: &AliasInfo, m: &MemFact) -> Option<Value> {
        if self.clean {
            return Some(m.val);
        }
        let kept = self.below_dom
            && !self.opaque
            && !self.writes.iter().any(|&(w, wi)| may_alias_at(alias, self.block, wi, &w, &m.loc))
            && !self.calls.iter().any(|&c| alias.call_may_write(f, cx, c, &m.loc));
        if kept {
            return Some(m.val);
        }
        let fa = self.facts.iter().find(|fa| fa.loc == m.loc)?;
        (f.value_type(fa.val) == f.value_type(m.val)).then_some(fa.val)
    }
}

/// Memory facts at a merge. `b` has several predecessors and something
/// between its immediate dominator `d` and `b` may write memory, so the
/// facts `pmem` of the end of `d` do not all hold in `b`. Each of them is
/// looked at on its own: the location has a known value at the end of a
/// predecessor if the fact still holds there (nothing on the way from `d`
/// writes memory, or the predecessor is a block below `d` that does not
/// write this location), or if the predecessor itself loads or stores it
/// last. Then:
/// * the same value everywhere: the fact holds in `b`;
/// * a block param of `b` that is fed exactly those values: the param is
///   the location's value (`len` kept in a variable around a cold
///   `reserve`, or around a loop);
/// * otherwise, if `b` starts by loading the location, a new block param
///   gets the values, and a predecessor without one that only jumps to `b`
///   reloads the location at its end (partial redundancy elimination). The
///   typical one is the cold call of a conditional `reserve`: the `len` of
///   a `Vec` then stays in a register from one `push` to the next instead
///   of going through memory each time.
#[allow(clippy::too_many_arguments)]
fn merge_loads(
    f: &mut Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    d: Block,
    pmem: &[MemFact],
    mem: &mut Vec<MemFact>,
    clobbers: &mut Clobbers,
    clean: &mut [u8],
) -> bool {
    const MAX_NEW: usize = 4;
    let preds = cfg.preds(b);
    if preds.len() < 2 || preds.len() > 6 || !pmem.iter().any(|m| !m.readonly) {
        return false;
    }
    let mut pms: SmallVec<[PredMem; 4]> = SmallVec::new();
    for &p in preds {
        if pms.iter().any(|x| x.block == p) {
            continue;
        }
        if !dt.is_reachable(p) {
            return false;
        }
        let Some(t) = f.terminator(p) else { return false };
        if !(0..num_edges(f, t)).any(|e| edge(f, t, e).block == b) {
            continue;
        }
        let mut q = p;
        let mut ok = true;
        let mut steps = 0;
        while q != d {
            steps += 1;
            if steps > 64 || clobbers.get(f, cx, q) || !region_clean(cfg, dt, q, &mut |x| clobbers.get(f, cx, x), clean, 0) {
                ok = false;
                break;
            }
            match dt.idom(q) {
                Some(i) => q = i,
                None => return false,
            }
        }
        if ok {
            pms.push(PredMem { block: p, clean: true, below_dom: false, opaque: false, facts: SmallVec::new(), writes: SmallVec::new(), calls: SmallVec::new() });
        } else {
            pms.push(PredMem::scan(f, cx, alias, p, cfg.preds(p) == [d]));
        }
    }
    if pms.len() < 2 {
        return false;
    }
    // Edges into `b`: (index in `pms`, terminator, edge).
    let mut edges: SmallVec<[(usize, Inst, usize); 6]> = SmallVec::new();
    // New params need edges that can take an argument, and no back edge
    // (the value would be carried around the loop for a load per turn).
    let mut can_add = true;
    for (k, pm) in pms.iter().enumerate() {
        let t = f.terminator(pm.block).unwrap();
        can_add &= matches!(*f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. });
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                edges.push((k, t, e));
            }
        }
    }
    // What the start of `b` loads before anything that may write it or may
    // not return (found when first asked).
    let mut wanted: Option<SmallVec<[(Loc, MemFlags); 4]>> = None;
    let find_wanted = |f: &Function| {
        let mut w: SmallVec<[(Loc, MemFlags); 4]> = SmallVec::new();
        let mut stores: SmallVec<[(Loc, Inst); 4]> = SmallVec::new();
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if !flags.contains(MemFlags::VOLATILE)
                        && matches!(base, Base::Val(_) | Base::Slot(_))
                        && !is_deferred_wide_slot(f, base)
                        && i32::try_from(off).is_ok()
                        && !stores.iter().any(|&(s, si)| may_alias_at(alias, b, si, &s, &l))
                        && !w.iter().any(|x| x.0 == l)
                    {
                        if w.len() == 4 {
                            break;
                        }
                        w.push((l, flags));
                    }
                }
                InstData::Store { value, addr, offset, .. } => {
                    if stores.len() == 4 {
                        break;
                    }
                    stores.push((loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), i));
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    if stores.len() == 4 {
                        break;
                    }
                    stores.push((loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64)), i));
                }
                ref d if d.is_pure() => {}
                _ => break,
            }
        }
        w
    };
    let mut changed = false;
    let mut added = 0;
    let mut vals: SmallVec<[Option<Value>; 4]> = SmallVec::new();
    for m in pmem {
        if m.readonly || mem.iter().any(|k| k.loc == m.loc) {
            continue;
        }
        vals.clear();
        vals.extend(pms.iter().map(|pm| pm.value(f, cx, alias, m).map(|v| f.resolve(v))));
        let known = vals.iter().filter(|v| v.is_some()).count();
        if known == 0 {
            continue;
        }
        if known == vals.len() {
            let v0 = vals[0].unwrap();
            if vals.iter().all(|v| *v == Some(v0)) {
                push_fact(mem, MemFact { loc: m.loc, val: v0, readonly: false });
                continue;
            }
            let ty = f.value_type(m.val);
            let param = f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
                (f.value_type(pv) == ty
                    && edges.iter().all(|&(pi, t, e)| f.list(edge(f, t, e).args).get(k).is_some_and(|&a| Some(f.resolve(a)) == vals[pi])))
                .then_some(pv)
            });
            if let Some(pv) = param {
                push_fact(mem, MemFact { loc: m.loc, val: pv, readonly: false });
                continue;
            }
        }
        if !can_add || added == MAX_NEW {
            continue;
        }
        // A predecessor without a value gets a reload.
        if pms.iter().zip(&vals).any(|(pm, v)| v.is_none() && (dt.dominates(b, pm.block) || !matches!(f.inst(f.terminator(pm.block).unwrap()), InstData::Jump { .. }))) {
            continue;
        }
        let w = wanted.get_or_insert_with(|| find_wanted(f));
        let Some(&(_, flags)) = w.iter().find(|x| x.0 == m.loc) else { continue };
        let ty = f.value_type(m.val);
        if ty.bytes() as u64 != m.loc.size {
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (k, pm) in pms.iter().enumerate() {
            if vals[k].is_some() {
                continue;
            }
            let p = pm.block;
            let addr = match m.loc.base {
                Base::Val(v) => v,
                Base::Slot(slot) => {
                    let ptr_ty = f.ptr_ty();
                    let (i, v) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                    let insts = &mut f.blocks[p.index()].insts;
                    insts.insert(insts.len() - 1, i);
                    v
                }
                _ => unreachable!(),
            };
            let (li, lv) = make1(f, InstData::Load { ty, flags, addr, offset: m.loc.off as i32 }, ty);
            let insts = &mut f.blocks[p.index()].insts;
            insts.insert(insts.len() - 1, li);
            vals[k] = Some(lv);
        }
        for &(pi, t, e) in &edges {
            append_edge_args(f, t, e, &[vals[pi].unwrap()]);
        }
        push_fact(mem, MemFact { loc: m.loc, val: pv, readonly: false });
        added += 1;
        changed = true;
    }
    changed
}

/// Look through the latch's final store for a local counter increment. The
/// store initializes the next iteration even if a slow path calls out.
fn latch_counter(f: &Function, latch: Block) -> Option<(Loc, MemFlags, Type)> {
    let store = f.block_insts(latch).iter().rev().find(|&&i| !f.inst(i).is_terminator() && !f.inst(i).is_pure())?;
    let InstData::Store { flags, value, addr, offset } = *f.inst(*store) else { return None };
    let ty = f.value_type(value);
    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
    if flags.contains(MemFlags::VOLATILE) || !matches!(l.base, Base::Slot(_)) { return None }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(value)? else { return None };
    let old = if f.iconst_value(y) == Some(1) { x } else if f.iconst_value(x) == Some(1) { y } else { return None };
    let &InstData::Load { ty: t, addr, offset, flags } = f.value_inst_data(old)? else { return None };
    (t == ty && !flags.contains(MemFlags::VOLATILE) && loc(f, addr, offset as i64, ty.bytes() as u64) == l).then_some((l, flags, ty))
}

/// Loads at the start of a loop header `b` of a location that every latch
/// leaves with a value it knows (it stores or loads it last), while nothing
/// is known of it on the way in: `while r.index < len { .. r.index += 1 }`
/// with `r` behind a pointer. A new block param carries the value around
/// the loop, and the predecessors outside the loop, which only jump to
/// `b`, load the location at their end: one load on entry instead of one
/// per turn right behind the store (and a header that is only a compare,
/// which rotation then copies).
fn header_loads(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, cfg: &forge_ir::analysis::Cfg, dt: &DomTree, b: Block, mem: &mut Vec<MemFact>) -> bool {
    let preds = cfg.preds(b);
    if preds.len() < 2 || preds.len() > 4 || preds.iter().any(|&p| !dt.is_reachable(p)) || !preds.iter().any(|&p| dt.dominates(b, p)) {
        return false;
    }
    // What the start of `b` loads before anything that may write memory
    // or may not return, through an address made outside of `b`.
    let mut wanted: SmallVec<[(Loc, MemFlags, Type); 2]> = SmallVec::new();
    for &i in f.block_insts(b) {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                let (base, off) = decompose(f, addr, offset as i64);
                let Base::Val(v) = base else { continue };
                let outside = match f.value_def(v) {
                    ValueDef::Param(pb, _) => pb != b,
                    ValueDef::Result(di, _) => !f.block_insts(b).contains(&di),
                    _ => false,
                };
                let l = Loc { base, off, size: ty.bytes() as u64 };
                if !outside
                    || flags.contains(MemFlags::VOLATILE)
                    || i32::try_from(off).is_err()
                    || mem.iter().any(|k| k.loc == l)
                    || wanted.iter().any(|w| w.0 == l)
                {
                    continue;
                }
                if wanted.len() == 2 {
                    break;
                }
                wanted.push((l, flags, ty));
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    // A guarded push loads its length in the loop body and stores len + 1
    // in the latch. When both incoming edges initialize that field, carry
    // the two values to the header without speculating a load on entry.
    let counter = if let [p, q] = *preds
        && let Some(latch) = [p, q].into_iter().find(|&x| dt.dominates(b, x))
        && [p, q].iter().all(|&x| f.terminator(x).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })))
    {
        latch_counter(f, latch)
    } else { None };
    if let Some((l, flags, ty)) = counter
        && !mem.iter().any(|m| m.loc == l)
    {
        wanted.push((l, flags, ty));
    }
    if wanted.is_empty() {
        return false;
    }
    // (facts at the end of the predecessor, it is a latch, it only jumps).
    let mut pms: SmallVec<[(PredMem, bool, bool); 4]> = SmallVec::new();
    let mut edges: SmallVec<[(usize, Inst, usize); 6]> = SmallVec::new();
    for &p in preds {
        if pms.iter().any(|x| x.0.block == p) {
            continue;
        }
        let Some(t) = f.terminator(p) else { return false };
        if !matches!(*f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return false;
        }
        let before = edges.len();
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                edges.push((pms.len(), t, e));
            }
        }
        if edges.len() == before {
            continue;
        }
        pms.push((PredMem::scan(f, cx, alias, p, false), dt.dominates(b, p), matches!(*f.inst(t), InstData::Jump { .. })));
    }
    if pms.len() < 2 || !pms.iter().any(|&(_, latch, _)| latch) {
        return false;
    }
    let mut changed = false;
    let mut vals: SmallVec<[Option<Value>; 4]> = SmallVec::new();
    for &(l, flags, ty) in &wanted {
        vals.clear();
        vals.extend(pms.iter().map(|(pm, ..)| pm.facts.iter().find(|fa| fa.loc == l && f.value_type(fa.val) == ty).map(|fa| f.resolve(fa.val))));
        // Every latch knows the value; the way in knows it too, or can
        // load it for `b` alone.
        if pms.iter().zip(&vals).any(|(&(_, latch, jumps), v)| v.is_none() && (latch || !jumps)) {
            continue;
        }
        if matches!(l.base, Base::Slot(_)) && vals.iter().any(Option::is_none) { continue }
        // Reuse an already carried field on later CSE rounds.
        if matches!(l.base, Base::Slot(_)) && let Some((_, &v)) = f.block_params(b).iter().enumerate().find(|(k, v)| f.value_type(**v) == ty
            && edges.iter().all(|&(pi, t, e)| f.list(edge(f, t, e).args).get(*k).is_some_and(|&a| Some(f.resolve(a)) == vals[pi]))) {
            push_fact(mem, MemFact { loc: l, val: v, readonly: false });
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (k, (pm, ..)) in pms.iter().enumerate() {
            if vals[k].is_some() {
                continue;
            }
            let Base::Val(addr) = l.base else { unreachable!() };
            let (li, lv) = make1(f, InstData::Load { ty, flags, addr, offset: l.off as i32 }, ty);
            let insts = &mut f.blocks[pm.block.index()].insts;
            insts.insert(insts.len() - 1, li);
            vals[k] = Some(lv);
        }
        for &(pi, t, e) in &edges {
            append_edge_args(f, t, e, &[vals[pi].unwrap()]);
        }
        push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
        changed = true;
    }
    changed
}

/// What the [`join_loads`] of one function share.
struct JoinCx {
    /// Instructions the searches may still look at.
    budget: usize,
    /// Block of every instruction, computed when first asked.
    inst_block: Vec<Block>,
}

impl JoinCx {
    /// The block `v` is defined in (unknown for what the pass made since).
    fn def_block(&mut self, f: &Function, v: Value) -> Option<Block> {
        match f.value_def(v) {
            ValueDef::Param(b, _) => Some(b),
            ValueDef::Result(i, _) => {
                if self.inst_block.is_empty() {
                    self.inst_block = inst_blocks(f);
                }
                self.inst_block.get(i.index()).copied().filter(|b| b.is_valid())
            }
            ValueDef::Alias(_) => None,
        }
    }
}

/// What a location holds where a [`Reaching`] search arrives.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Reach {
    Val(Value),
    /// Whatever the join the search started from holds.
    Start,
    /// Whatever a join the search is inside of holds: a cycle that does
    /// not write the location.
    Cycle,
}

/// `Reach`, given that the joins from this one on (an index into
/// [`Reaching::joins`]) hold what they were found to hold. `CLOSED`: no
/// assumption.
type Reached = (Reach, usize);
const CLOSED: usize = usize::MAX;

const MAX_REACH_BLOCKS: usize = 24;
const MAX_REACH_DEPTH: u32 = 12;

/// A search, backwards from the edges into `start`, for the last store or
/// load of exactly one location on every path.
struct Reaching<'a> {
    f: &'a Function,
    cx: &'a PassCtx<'a>,
    alias: &'a AliasInfo,
    cfg: &'a forge_ir::analysis::Cfg,
    dt: &'a DomTree,
    npreds: &'a [u32],
    start: Block,
    want: Loc,
    ty: Type,
    /// Joins gone through (`None`: being looked at).
    joins: SmallVec<[(Block, Loc, Option<Reached>); 8]>,
    /// What the end of a block was found to hold, when that assumed nothing
    /// of a join still being looked at: the arms of a diamond reach the
    /// blocks above its branch once each, and so do the two edges of a
    /// `brif c, J(a), J(b)` (an `if`/`else` that only picks a value).
    /// Without it, each diamond on the way doubled the blocks walked.
    ends: SmallVec<[(Block, Loc, Reached); 8]>,
    /// Blocks scanned (a block found in `ends` again is not).
    blocks: usize,
    shared: &'a mut JoinCx,
}

impl Reaching<'_> {
    /// The content of `l` when edge `e` of `t`, the terminator of `p`, is
    /// taken. `None`: not known on some path (the whole search fails).
    fn edge_value(&mut self, p: Block, t: Inst, e: usize, l: Loc, depth: u32) -> Option<Reached> {
        // What a call that unwinds did to memory is not known, and what
        // follows it has not run.
        if !self.dt.is_reachable(p) || (e != 0 && matches!(self.f.inst(t), InstData::Invoke { .. })) {
            return None;
        }
        // An address that is a parameter of the target is the argument.
        let mut l = l;
        let bc = edge(self.f, t, e);
        if let Base::Val(v) = l.base
            && let ValueDef::Param(b, k) = self.f.value_def(v)
            && b == bc.block
        {
            l = loc(self.f, *self.f.list(bc.args).get(k as usize)?, l.off, l.size);
            if l.base == Base::Unknown {
                return None;
            }
        }
        self.block_end(p, l, depth)
    }

    fn block_end(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        if let Some(&(.., r)) = self.ends.iter().find(|e| e.0 == b && e.1 == l) {
            return Some(r);
        }
        let r = self.block_end_scan(b, l, depth)?;
        if r.1 == CLOSED {
            self.ends.push((b, l, r));
        }
        Some(r)
    }

    fn block_end_scan(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        self.blocks += 1;
        if self.blocks > MAX_REACH_BLOCKS || depth > MAX_REACH_DEPTH {
            return None;
        }
        let f = self.f;
        let base_inst = match l.base {
            Base::Val(v) => f.value_inst(v),
            _ => None,
        };
        for &i in f.block_insts(b).iter().rev() {
            self.shared.budget = self.shared.budget.checked_sub(1)?;
            // Above its definition, the address is the one of an earlier
            // round of a loop.
            if Some(i) == base_inst {
                return None;
            }
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    if ty == self.ty && !flags.contains(MemFlags::VOLATILE) && loc(f, addr, i64::from(offset), l.size) == l {
                        return Some((Reach::Val(f.resolve(f.first_result(i))), CLOSED));
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let w = loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()));
                    if w == l && f.value_type(value) == self.ty && !flags.contains(MemFlags::VOLATILE) {
                        return Some((Reach::Val(f.resolve(value)), CLOSED));
                    }
                    if may_alias_at(self.alias, b, i, &w, &l) {
                        return None;
                    }
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    let w = loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64));
                    if may_alias_at(self.alias, b, i, &w, &l) {
                        return None;
                    }
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    if self.alias.call_may_write(f, self.cx, i, &l) {
                        return None;
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {}
                ref d if d.is_pure() => {}
                _ => return None,
            }
        }
        let r = self.block_start(b, l, depth)?;
        // Above its definition, so is a value.
        match r.0 {
            Reach::Val(v) if f.value_inst(v).is_some_and(|i| f.block_insts(b).contains(&i)) => None,
            _ => Some(r),
        }
    }

    fn block_start(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        if b == self.start {
            return (l == self.want).then_some((Reach::Start, CLOSED));
        }
        let f = self.f;
        let preds = self.cfg.preds(b);
        let ne = self.npreds[b.index()];
        if ne == 0 || ne > 8 || preds.is_empty() || preds.len() > 6 || Some(b) == f.entry_block() {
            return None;
        }
        // Common linear predecessor chain: single incoming edge, no join
        // tracking or edge-list allocation needed.
        if ne == 1 {
            let p = preds[0];
            let t = f.terminator(p)?;
            let e = match *f.inst(t) {
                InstData::Jump { dest } if dest.block == b => 0,
                InstData::Brif { then_dest, else_dest, .. } => {
                    if then_dest.block == b {
                        0
                    } else if else_dest.block == b {
                        1
                    } else {
                        return None;
                    }
                }
                InstData::Invoke { normal, unwind, .. } => {
                    if normal.block == b {
                        0
                    } else if unwind.block == b {
                        1
                    } else {
                        return None;
                    }
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    if let Some(idx) = sw.cases.iter().position(|&(_, bc)| bc.block == b) {
                        idx
                    } else if sw.default.block == b {
                        sw.cases.len()
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            let r = self.edge_value(p, t, e, l, depth + 1)?;
            if matches!(r.0, Reach::Val(v) if matches!(f.value_def(v), ValueDef::Param(pb, _) if pb == b)) {
                return None;
            }
            return Some(r);
        }
        if let Some(j) = self.joins.iter().position(|j| j.0 == b) {
            // (With another address: one is enough.)
            return (self.joins[j].1 == l).then(|| self.joins[j].2.unwrap_or((Reach::Cycle, j)));
        }
        let edges = incoming_edges(f, preds, b)?;
        let j = self.joins.len();
        if edges.len() > 1 {
            self.joins.push((b, l, None));
        }
        let mut vals: SmallVec<[Reached; 6]> = SmallVec::new();
        for &(p, t, e) in &edges {
            vals.push(self.edge_value(p, t, e, l, depth + 1)?);
        }
        let open = vals.iter().map(|r| r.1).min()?;
        let mut known = vals.iter().map(|r| r.0).filter(|&r| r != Reach::Cycle);
        let r = match known.next() {
            None => Reach::Cycle,
            Some(first) if known.all(|r| r == first) => {
                // A parameter of `b` before `b`: of an earlier round.
                if matches!(first, Reach::Val(v) if matches!(f.value_def(v), ValueDef::Param(pb, _) if pb == b)) {
                    return None;
                }
                first
            }
            // A parameter that is fed those very values, when none of them
            // was found assuming what a join around holds.
            Some(_) if open == CLOSED => Reach::Val(f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
                (f.value_type(pv) == self.ty
                    && edges.iter().zip(&vals).all(|(&(_, t, e), r)| {
                        f.list(edge(f, t, e).args).get(k).is_some_and(|&a| r.0 == Reach::Val(f.resolve(a)))
                    }))
                .then_some(pv)
            })?),
            Some(_) => return None,
        };
        // What was assumed of this join is what was found.
        let r = (r, if open >= j { CLOSED } else { open });
        if edges.len() > 1 {
            if r == (Reach::Cycle, CLOSED) {
                return None;
            }
            self.joins[j].2 = Some(r);
            // The joins inside of this one were looked at while it was open
            // (`Cycle`: "what this one holds"). Used again now, that would
            // no longer say so, and a way in would be forgotten.
            self.joins.truncate(j + 1);
        }
        Some(r)
    }
}

type JoinEdges = SmallVec<[(Block, Inst, usize); 6]>;

/// The edges into `b` from its predecessors, if there are at most 8.
fn incoming_edges(f: &Function, preds: &[Block], b: Block) -> Option<JoinEdges> {
    let mut edges = JoinEdges::new();
    for (n, &p) in preds.iter().enumerate() {
        if preds[..n].contains(&p) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                if edges.len() == 8 {
                    return None;
                }
                edges.push((p, t, e));
            }
        }
    }
    Some(edges)
}

/// Loads at the start of a join whose location every way in has stored or
/// loaded, while nothing of it was known at the immediate dominator:
///
/// ```text
/// brif c, A, B
/// A: store x, v+16; jump J     B: store y, v+16; jump J
/// J: n = load v+16          => J(n)
/// ```
/// [`merge_loads`] starts from the facts of the dominator; this starts from
/// the load, and goes back along every path to a definition: past writes
/// that cannot reach the location, through inner joins and around loops
/// that leave it alone. An address that is a parameter of the join is the
/// argument of each edge. The load goes away only when every path has a
/// value: none gets a load (or a trap) it did not have.
#[allow(clippy::too_many_arguments)]
fn join_loads(
    f: &mut Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    npreds: &[u32],
    b: Block,
    mem: &mut Vec<MemFact>,
    shared: &mut JoinCx,
) -> bool {
    /// New parameters (and so live ranges) of one join.
    const MAX_NEW: usize = 3;
    const MAX_WANTED: usize = 4;
    const MAX_PREFIX: usize = 48;
    let ne = npreds[b.index()];
    if !(2..=8).contains(&ne) || shared.budget == 0 || Some(b) == f.entry_block() {
        return false;
    }
    let preds = cfg.preds(b);
    if preds.len() > 6 {
        return false;
    }
    // What `b` loads before anything that may write it: a fact at the
    // start of `b` reaches those loads.
    let mut wanted: SmallVec<[(Loc, Type); MAX_WANTED]> = SmallVec::new();
    let mut stores: SmallVec<[(Loc, Inst); 4]> = SmallVec::new();
    let block_insts = f.block_insts(b);
    for (idx, &i) in block_insts.iter().take(MAX_PREFIX).enumerate() {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::READONLY) {
                    continue;
                }
                let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                // The address exists on entry (any definition inside `b` must precede `i`).
                let on_entry = match l.base {
                    Base::Val(v) => !f.value_inst(v).is_some_and(|d| block_insts[..idx].contains(&d)),
                    Base::Slot(s) => !(crate::util::defer_wide_slots() && f.slots[s.index()].size >= 32),
                    _ => false,
                };
                if on_entry
                    && !stores.iter().any(|&(s, si)| may_alias_at(alias, b, si, &s, &l))
                    && !mem.iter().any(|m| m.loc == l)
                    && !wanted.iter().any(|w| w.0 == l)
                {
                    wanted.push((l, ty));
                    if wanted.len() == MAX_WANTED {
                        break;
                    }
                }
            }
            InstData::Store { value, addr, offset, .. } if stores.len() < 4 => {
                stores.push((loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes())), i));
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    if wanted.is_empty() {
        return false;
    }
    let Some(edges) = incoming_edges(f, preds, b) else { return false };
    if edges.len() < 2 {
        return false;
    }
    let can_add = edges.iter().all(|&(_, t, _)| matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }));
    let mut added = 0;
    for (l, ty) in wanted {
        let mut search = Reaching { f, cx, alias, cfg, dt, npreds, start: b, want: l, ty, joins: SmallVec::new(), ends: SmallVec::new(), blocks: 0, shared };
        let mut vals: SmallVec<[Reach; 6]> = SmallVec::with_capacity(edges.len());
        let mut all_ok = true;
        for &(p, t, e) in &edges {
            if let Some(r) = search.edge_value(p, t, e, l, 0) {
                vals.push(r.0);
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            continue;
        }
        let value = |r: &Reach| if let Reach::Val(v) = *r { Some(v) } else { None };
        if vals.contains(&Reach::Cycle) {
            continue;
        }
        let Some(v0) = vals.iter().find_map(value) else { continue };
        if vals.iter().all(|r| value(r).is_none_or(|v| v == v0)) {
            // One value on every way in, from outside of `b`.
            if shared.def_block(f, v0).is_some_and(|d| d != b && dt.dominates(d, b)) {
                push_fact(mem, MemFact { loc: l, val: v0, readonly: false });
            }
            continue;
        }
        // A parameter that carries those values.
        let param = f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
            (f.value_type(pv) == ty
                && edges.iter().zip(&vals).all(|(&(_, t, e), r)| {
                    f.list(edge(f, t, e).args).get(k).is_some_and(|&a| f.resolve(a) == value(r).unwrap_or(pv))
                }))
            .then_some(pv)
        });
        if let Some(pv) = param {
            push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
            continue;
        }
        let available = edges.iter().zip(&vals).all(|(&(p, ..), r)| {
            value(r).is_none_or(|v| shared.def_block(f, v).is_some_and(|d| dt.dominates(d, p)))
        });
        if !can_add || added == MAX_NEW || !available {
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (&(_, t, e), r) in edges.iter().zip(&vals) {
            append_edge_args(f, t, e, &[value(r).unwrap_or(pv)]);
        }
        push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
        added += 1;
    }
    added != 0
}

/// What a block may write of the stack slots.
#[derive(Default)]
struct SlotWrites {
    /// A write through an address that could not be analyzed.
    unknown: bool,
    slots: SmallVec<[StackSlot; 4]>,
}

fn slot_writes_of(f: &Function, cx: &PassCtx, alias: &AliasInfo, b: Block) -> SlotWrites {
    let mut w = SlotWrites::default();
    let derived = |w: &mut SlotWrites, v: Value| {
        let s = alias.private_slot_of(f, v);
        w.unknown |= s.is_err();
        s.ok().flatten()
    };
    for &i in f.block_insts(b) {
        match *f.inst(i) {
            InstData::Store { addr, .. }
            | InstData::MemOp { args: [addr, ..], .. }
            | InstData::AtomicStore { addr, .. }
            | InstData::AtomicRmw { addr, .. }
            | InstData::AtomicCas { addr, .. } => match decompose(f, addr, 0).0 {
                Base::Slot(s) => w.slots.push(s),
                Base::Unknown => w.unknown = true,
                Base::Val(v) => {
                    let s = derived(&mut w, v);
                    w.slots.extend(s);
                }
                _ => {}
            },
            InstData::Call { callee, args } => {
                let sum = crate::fnattr::summary_of(cx, callee);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(s) = derived(&mut w, a)
                        && !sum.is_some_and(|x| x.arg_readonly(j))
                    {
                        w.slots.push(s);
                    }
                }
            }
            InstData::CallIndirect { .. } => f.for_each_arg(i, |a| {
                let s = derived(&mut w, a);
                w.slots.extend(s);
            }),
            _ => {}
        }
    }
    w
}

fn clobbers_local_at(f: &Function, alias: &AliasInfo, flags: &mut [u8], q: Block) -> bool {
    match flags[q.index()] {
        CLOBBERS_NO => false,
        CLOBBERS_YES => true,
        _ => {
            let w = f.blocks[q.index()].insts.iter().any(|&i| match *f.inst(i) {
                InstData::Store { addr, .. } | InstData::MemOp { args: [addr, ..], .. } => {
                    let (base, _) = decompose(f, addr, 0);
                    base == Base::Unknown || alias.is_local(base)
                }
                InstData::AtomicStore { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => true,
                _ => false,
            });
            flags[q.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
            w
        }
    }
}

/// True if no block on a path from the immediate dominator of `b`
/// (exclusive) to `b` may write slot `s`, a slot that only this function's
/// accesses and the calls it is passed to can reach. Small regions only.
#[allow(clippy::too_many_arguments)]
fn slot_region_clean(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    s: StackSlot,
    writes: &mut [Option<SlotWrites>],
) -> bool {
    let Some(d) = dt.idom(b) else { return false };
    let mut seen: SmallVec<[Block; 24]> = SmallVec::new();
    let mut stack: SmallVec<[Block; 8]> = cfg.preds(b).iter().copied().collect();
    while let Some(q) = stack.pop() {
        if q == d || !dt.is_reachable(q) || seen.contains(&q) {
            continue;
        }
        if seen.len() == 24 {
            return false;
        }
        seen.push(q);
        let w = writes[q.index()].get_or_insert_with(|| slot_writes_of(f, cx, alias, q));
        if w.unknown || w.slots.contains(&s) {
            return false;
        }
        stack.extend(cfg.preds(q).iter().copied());
    }
    true
}

/// Preserve dominating heap-field facts across a small join region whose
/// writes are all proved disjoint. Unlike merge_loads this also covers a
/// join with no load itself, where a dominated child reads the field.
/// No speculative load, phi, or new memory access is introduced.
#[allow(clippy::too_many_arguments)]
fn preserve_region_load_facts(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    pmem: &[MemFact],
    mem: &mut Vec<MemFact>,
    budget: &mut usize,
) {
    if *budget == 0 || !pmem.iter().any(|m| !m.readonly && matches!(m.loc.base, Base::Val(_))) {
        return;
    }
    let Some(d) = dt.idom(b) else { return };
    let mut seen: SmallVec<[Block; 24]> = SmallVec::new();
    let mut pending: SmallVec<[(Block, Block); 8]> = cfg.preds(b).iter().map(|&p| (p, b)).collect();
    let mut effects: SmallVec<[(Block, Inst, Option<Loc>); 16]> = SmallVec::new();
    while let Some((q, succ)) = pending.pop() {
        if q == d || !dt.is_reachable(q) { continue; }
        // Do not carry a fact from a previous dynamic iteration through a cycle.
        if dt.rpo_index[q.index()] >= dt.rpo_index[succ.index()] { return; }
        if seen.contains(&q) { continue; }
        if seen.len() == 24 || !dt.dominates(d, q) { return; }
        seen.push(q);
        for &i in f.block_insts(q) {
            let Some(left) = budget.checked_sub(1) else { return };
            *budget = left;
            let w = match *f.inst(i) {
                InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE) => return,
                InstData::Store { addr, value, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                InstData::MemOp { args: [dst, _, len], .. } => Some(loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64))),
                InstData::Call { .. } | InstData::CallIndirect { .. } => None,
                InstData::Invoke { .. } | InstData::AtomicLoad { .. } | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } | InstData::Fence { .. }
                | InstData::Lifetime { .. } => return,
                ref i if !crate::fnattr::inst_clobbers(cx, i) => continue,
                _ => return,
            };
            if effects.len() == 16 { return; }
            effects.push((q, i, w));
        }
        pending.extend(cfg.preds(q).iter().map(|&p| (p, q)));
    }
    let mut added = 0;
    for m in pmem.iter().rev() {
        if added == 8 || mem.len() == MAX_MEM_FACTS { break; }
        if m.readonly || !matches!(m.loc.base, Base::Val(_)) || mem.iter().any(|k| k.loc == m.loc) { continue; }
        if effects.iter().all(|&(q, i, w)| match w {
            Some(w) => !may_alias_at(alias, q, i, &w, &m.loc),
            None => !alias.call_may_write(f, cx, i, &m.loc),
        }) {
            push_fact(mem, *m);
            added += 1;
        }
    }
}

const CLOBBERS_UNKNOWN: u8 = 0;
const CLOBBERS_NO: u8 = 1;
const CLOBBERS_YES: u8 = 2;

/// Per block, whether it may write memory (or synchronize), computed when
/// first asked: the pass only adds loads and pure instructions, removes
/// loads and pure instructions, and turns branches into jumps, none of
/// which changes the answer.
struct Clobbers {
    flags: Vec<u8>,
}

impl Clobbers {
    #[inline]
    fn get(&mut self, f: &Function, cx: &PassCtx, b: Block) -> bool {
        match self.flags[b.index()] {
            CLOBBERS_NO => false,
            CLOBBERS_YES => true,
            _ => {
                let w = f.blocks[b.index()].insts.iter().any(|&i| {
                    let d = f.inst(i);
                    crate::fnattr::inst_clobbers(cx, d) || matches!(d, InstData::AtomicLoad { .. })
                });
                self.flags[b.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
                w
            }
        }
    }
}

const CLEAN_UNKNOWN: u8 = 0;
const CLEAN_YES: u8 = 1;
const CLEAN_NO: u8 = 2;
const CLEAN_BUSY: u8 = 3;

/// True if no block on a path from the immediate dominator of `b`
/// (exclusive) to `b` (inclusive of loops through `b`) writes memory.
///
/// Every such path enters `b` from a predecessor `p`, and goes through the
/// dominators of `p` below `idom(b)`: the region is those dominators plus,
/// for each of them, its own region. The answers are kept in `memo`, so a
/// long chain of merges (one inlined call after another, none writing) costs
/// one walk up the dominator tree per merge instead of a search of
/// everything between.
fn region_clean(cfg: &forge_ir::analysis::Cfg, dt: &DomTree, b: Block, clobbers: &mut impl FnMut(Block) -> bool, memo: &mut [u8], depth: u32) -> bool {
    match memo[b.index()] {
        CLEAN_YES => return true,
        CLEAN_NO => return false,
        // A cycle that is not a loop through `b` (irreducible): give up.
        CLEAN_BUSY => return false,
        _ => {}
    }
    let Some(d) = dt.idom(b) else { return false };
    if depth > 48 {
        return false;
    }
    memo[b.index()] = CLEAN_BUSY;
    let mut ok = true;
    let mut steps = 0;
    'preds: for &p in cfg.preds(b) {
        if !dt.is_reachable(p) {
            continue;
        }
        let mut q = p;
        while q != d {
            steps += 1;
            // `q == b`: a loop through `b`; its region is the one being checked.
            if steps > 256 || clobbers(q) || (q != b && !region_clean(cfg, dt, q, clobbers, memo, depth + 1)) {
                ok = false;
                break 'preds;
            }
            match dt.idom(q) {
                Some(i) => q = i,
                None => {
                    ok = false;
                    break 'preds;
                }
            }
        }
    }
    memo[b.index()] = if ok { CLEAN_YES } else { CLEAN_NO };
    ok
}

#[derive(Copy, Clone)]
struct MathCallFact {
    callee: FuncId,
    args: [Value; 3],
    nargs: u8,
    val: Value,
}

fn math_clobbers_at(f: &Function, cx: &PassCtx, flags: &mut [u8], q: Block) -> bool {
    match flags[q.index()] {
        CLOBBERS_NO => false,
        CLOBBERS_YES => true,
        _ => {
            let w = f.blocks[q.index()].insts.iter().any(|&i| match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    !is_pure_math_libcall(cx.decls, callee) && !is_pure_backend_intrinsic(cx.decls.func(callee))
                }
                InstData::CallIndirect { .. }
                | InstData::AtomicLoad { .. }
                | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. } => true,
                _ => false,
            });
            flags[q.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
            w
        }
    }
}

/// Returns whether the block changed; updates `alias_bloom` on any replacement.
#[allow(clippy::too_many_arguments)]
fn process_block(
    f: &mut Function,
    cx: &PassCtx,
    b: Block,
    st: &mut State,
    alias: Option<&AliasInfo>,
    mem: &mut Vec<MemFact>,
    has_math_calls: bool,
    math: &mut Vec<MathCallFact>,
    out: &mut Vec<Inst>,
    alias_bloom: &mut u64,
    has_const_alias: &mut bool,
    is_leaf: bool,
) -> bool {
    let mut changed = false;
    let mut insts = std::mem::take(&mut f.blocks[b.index()].insts);
    // Lazily populate `out` only when an instruction is removed or inserted;
    // unchanged blocks avoid pushing every instruction and copying `out` back.
    let mut dirty_out = false;
    macro_rules! ensure_out {
        ($idx:expr) => {
            if !dirty_out {
                dirty_out = true;
                out.clear();
                out.reserve(insts.len());
                out.extend_from_slice(&insts[..$idx]);
            }
        };
    }
    for (idx, &inst) in insts.iter().enumerate() {
        let mut d = *f.inst(inst);
        // Zero-operand packed pure instructions need neither operand resolution,
        // select substitution, constant folding, fact queries, nor normalization.
        let fast_pk = match d {
            InstData::Iconst { ty, imm } => Some((1u64 | ((ty as u64) << 8), imm as u64)),
            InstData::Fconst { ty, bits } => Some((2u64 | ((ty as u64) << 8), bits)),
            InstData::StackAddr { slot, offset } => Some((9u64 | ((slot.0 as u64) << 32), offset as u32 as u64)),
            InstData::SymbolAddr { sym, offset } => {
                let s = match sym {
                    Symbol::Func(id) => (id.0 as u64) << 1,
                    Symbol::Data(id) => (id.0 as u64) << 1 | 1,
                };
                Some((10u64 | (s << 8), offset as u32 as u64))
            }
            _ => None,
        };
        if let Some(pk) = fast_pk {
            let dt = st.dt;
            let insert_pure = !(is_leaf && idx + 2 >= insts.len());
            let hit = if insert_pure {
                match st.pure.entry(pk) {
                    Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                    Entry::Occupied(mut e) => {
                        e.insert((inst, b));
                        None
                    }
                    Entry::Vacant(e) => {
                        e.insert((inst, b));
                        None
                    }
                }
            } else {
                st.pure
                    .get(&pk)
                    .filter(|&&(_, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                    .map(|&(prev, _)| prev)
            };
            if let Some(prev) = hit {
                ensure_out!(idx);
                let (r, pr) = (f.first_result(inst), f.first_result(prev));
                f.replace_uses(r, pr);
                *alias_bloom |= 1u64 << (r.0 & 63);
                changed = true;
                continue;
            }
            if dirty_out {
                out.push(inst);
            }
            continue;
        }
        if *alias_bloom != 0 {
            resolve_args_bloom(f, inst, *alias_bloom);
            d = *f.inst(inst);
        }
        // Operands that are `select`s on a condition known here (from a
        // dominating branch) use the chosen arm directly, e.g. the
        // `select(done, null, p)` of an inlined `Iterator::next()` inside the
        // loop body where `done` is false.
        if st.select_conditions & st.fact_conditions != 0
            && !matches!(
                d,
                InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart
            )
        {
            let mut subst: SmallVec<[(Value, Value); 2]> = SmallVec::new();
            let sb = st.select_vals_bloom;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if sb & (1u64 << (v.0 & 63)) != 0
                    && let Some(&InstData::Select { cond, args }) = f.value_inst_data(v)
                    && let Some(t) = st.fact(f.resolve(cond), b)
                    && !subst.iter().any(|&(o, _)| o == v)
                {
                    subst.push((v, if t { args[0] } else { args[1] }));
                }
            });
            if !subst.is_empty() {
                if *alias_bloom != 0 {
                    resolve_args_bloom(f, inst, *alias_bloom);
                }
                // Branch-local substitution must not mutate a pooled `ValueList`
                // or `SwitchData` shared with a sibling path.
                unshare_inst_lists(f, inst);
                f.map_args(inst, |v| subst.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n));
                if !*has_const_alias && subst.iter().any(|&(_, n)| const_of(f, n).is_some()) {
                    *has_const_alias = true;
                }
                d = *f.inst(inst);
                changed = true;
            }
        }
        // Wave 30.2 (Lean T18): Scoped dominating singleton constant substitution on
        // fixed-operand instructions (NEVER global aliasing, NEVER mutating shared ValueLists,
        // NEVER touching Invoke adjacency).
        if st.singleton_bloom != 0
            && matches!(
                d,
                InstData::Binary { .. }
                    | InstData::Unary { .. }
                    | InstData::Icmp { .. }
                    | InstData::Select { .. }
                    | InstData::Load { .. }
                    | InstData::Store { .. }
            )
        {
            let mut csubst: SmallVec<[(Value, Value); 2]> = SmallVec::new();
            let sb = st.singleton_bloom;
            let mut cands: SmallVec<[(Value, Type, u128); 2]> = SmallVec::new();
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if sb & condition_bit(v) != 0
                    && iconst_of(f, v).is_none()
                    && !cands.iter().any(|&(o, _, _)| o == v)
                    && let Some(k) = st.singleton_const(v, b)
                {
                    let ty = f.value_type(v);
                    if ty.is_int() {
                        cands.push((v, ty, k));
                    }
                }
            });
            for (v, ty, k) in cands {
                if let Some((ci, cv)) = make_const(f, ty, k) {
                    ensure_out!(idx);
                    out.push(ci);
                    csubst.push((v, cv));
                }
            }
            if !csubst.is_empty() {
                if *alias_bloom != 0 {
                    resolve_args_bloom(f, inst, *alias_bloom);
                }
                f.map_args(inst, |v| csubst.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n));
                *has_const_alias = true;
                d = *f.inst(inst);
                changed = true;
            }
        }
        if d.is_pure() {
            // Wave 30.2 (Lean T12): `Band(v, k) -> v` when `umax(v) = m` and `k` covers
            // every bit up to `bitCover(m)`; plus `Isub(v, v) -> 0` exposed immediately after.
            if let InstData::Binary { op: BinaryOp::Band, args: [x, y] } = d
                && f.value_type(x).is_int()
            {
                let mut folded_to: Option<Value> = None;
                for (v, kv) in [(x, y), (y, x)] {
                    if let Some((ty, k)) = iconst_of(f, kv)
                        && let Some(m) = st.umax_at(f, v, b)
                    {
                        let full = mask(ty, u128::MAX);
                        let cover = if m == 0 { 0 } else { (u128::MAX >> m.leading_zeros()) & full };
                        if (k & cover) == cover {
                            folded_to = Some(f.resolve(v));
                            break;
                        }
                    }
                }
                if let Some(rep) = folded_to {
                    ensure_out!(idx);
                    let r = f.first_result(inst);
                    f.replace_uses(r, rep);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    if !*has_const_alias && const_of(f, rep).is_some() {
                        *has_const_alias = true;
                    }
                    changed = true;
                    continue;
                }
            }
            if let InstData::Binary { op: BinaryOp::Isub, args: [x, y] } = d
                && x == y
                && let ty = f.value_type(x)
                && ty.is_int()
                && let Some((ci, cv)) = make_const(f, ty, 0)
            {
                ensure_out!(idx);
                out.push(ci);
                let r = f.first_result(inst);
                f.replace_uses(r, cv);
                *alias_bloom |= 1u64 << (r.0 & 63);
                *has_const_alias = true;
                changed = true;
                continue;
            }
            // An operation on what the facts made constants is its value
            // (`!locked` under the branch that knows `locked`): no later
            // pass of the late pipeline would fold it.
            if *has_const_alias {
                let folded = match d {
                    InstData::Unary { op, ty, arg } if ty.is_int() => const_of(f, arg).and_then(|(at, x)| Some((ty, crate::fold::unary(op, at, ty, x)?))),
                    InstData::Binary { op, args: [x, y] } if f.value_type(x).is_int() => match (const_of(f, x), const_of(f, y)) {
                        (Some((ty, a)), Some((_, c))) => crate::fold::binary(op, ty, a, c).map(|v| (ty, v)),
                        _ => None,
                    },
                    InstData::Icmp { cc, args: [x, y] } => match (const_of(f, x), const_of(f, y)) {
                        (Some((ty, a)), Some((_, c))) if ty.is_int() => Some((Type::I8, crate::fold::icmp(cc, ty, a, c) as u128)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((ty, bits)) = folded
                    && f.value_type(f.first_result(inst)) == ty
                    && let Some((ci, cv)) = make_const(f, ty, bits)
                {
                    ensure_out!(idx);
                    out.push(ci);
                    let r = f.first_result(inst);
                    f.replace_uses(r, cv);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    *has_const_alias = true;
                    changed = true;
                    continue;
                }
            }
            // Signed two-sided range check `(x >=s 0) && (x <s/<=s/<u/<=u n)` (or `||` dual)
            // when dominating facts or `umax` prove `n <= signed_max(bound_ty)`: fold to a
            // single unsigned comparison `x ult n` (or `ule`/`uge`/`ugt`).
            if let InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [a, b_arg] } = d
                && let (Some(&InstData::Icmp { cc: cc1, args: a1 }), Some(&InstData::Icmp { cc: cc2, args: a2 })) =
                    (f.value_inst_data(a), f.value_inst_data(b_arg))
                && let Some(m) =
                    crate::instcombine::match_nonneg_upper_check(f, cc1, a1, cc2, a2, op == BinaryOp::Bor)
                && st.fits_signed_max(f, m.n, m.bound_ty, b)
            {
                if st.has_facts()
                    && let Some(t) = st.query_cmp(f, m.combined, m.x, m.n, b)
                {
                    ensure_out!(idx);
                    let (ci, cv) = make_const(f, Type::I8, t as u128).unwrap();
                    out.push(ci);
                    let r = f.first_result(inst);
                    f.replace_uses(r, cv);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    *has_const_alias = true;
                    changed = true;
                    continue;
                }
                d = InstData::Icmp { cc: m.combined, args: [m.x, m.n] };
                *f.inst_mut(inst) = d;
                changed = true;
            }
            // `nonnull(arg)` yields a nonzero result. Do NOT record facts on `arg`:
            // `nonnull` is pure, so `licm` and `ifconv` may speculatively hoist it
            // above a null check on `arg`.
            if let InstData::Unary { op: UnaryOp::NonNull, .. } = d {
                let r = f.first_result(inst);
                st.set_fact(r, true, b);
                st.add_const_rel(IntCC::Ne, r, 0, b);
            }
            // Conditions implied by dominating branches.
            let known = match d {
                InstData::Icmp { cc, args: [x, y] } if st.has_facts() => st.query_cmp(f, cc, x, y, b),
                InstData::Select { cond, args } => {
                    if st.fact_conditions & condition_bit(cond) != 0
                        && let Some(t) = st.fact(cond, b)
                    {
                        ensure_out!(idx);
                        let r = f.first_result(inst);
                        let chosen = if t { args[0] } else { args[1] };
                        f.replace_uses(r, chosen);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, chosen).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                    let r = f.first_result(inst);
                    if f.value_type(r).is_int() {
                        let nz = |v: Value| {
                            known_nonzero(f, cx.decls, v) || st.query_constant(f, IntCC::Ne, v, 0, b) == Some(true)
                        };
                        if nz(args[0]) && nz(args[1]) {
                            st.set_fact(r, true, b);
                            st.add_const_rel(IntCC::Ne, r, 0, b);
                        }
                    }
                    st.select_conditions |= condition_bit(f.resolve(cond));
                    st.select_vals_bloom |= 1u64 << (r.0 & 63);
                    None
                }
                _ => None,
            };
            if let Some(t) = known {
                ensure_out!(idx);
                let (ci, cv) = make_const(f, Type::I8, t as u128).unwrap();
                out.push(ci);
                let r = f.first_result(inst);
                f.replace_uses(r, cv);
                *alias_bloom |= 1u64 << (r.0 & 63);
                *has_const_alias = true;
                changed = true;
                continue;
            }
            // Overflow flags disproved by dominating bounds (`i + 1` inside `i < n`).
            if (!st.upper.is_empty() || st.has_umax)
                && let InstData::Overflow { op: op @ (OverflowOp::Uadd | OverflowOp::Sadd), args: [x, y] } = d
            {
                let flag = f.result(inst, 1);
                let k = iconst_of(f, y).map(|(t, k)| (k, sext(t, k)));
                if let Some((k, ks)) = k {
                    let signed = op == OverflowOp::Sadd;
                    if (k != 0 && (!signed || ks > 0)) && st.add_no_overflow(f, x, k, signed, b) {
                        // The flag is 0 and the value a plain addition. The
                        // operation does not stay with a flag that reads 0:
                        // that holds here, not where the operation may be
                        // moved to (out of a loop whose body tests the
                        // bound), and an equal operation found there later
                        // would take the 0 with the value.
                        if !matches!(f.values[flag.index()].def, ValueDef::Alias(_)) {
                            ensure_out!(idx);
                            let (ci, cv) = make_const(f, Type::I8, 0).unwrap();
                            out.push(ci);
                            f.replace_uses(flag, cv);
                            *alias_bloom |= 1u64 << (flag.0 & 63);
                            *has_const_alias = true;
                            let sum = f.result(inst, 0);
                            let mut key = InstData::Binary { op: BinaryOp::Iadd, args: [f.resolve(x), f.resolve(y)] };
                            normalize(&mut key);
                            let pk = pack_pure_key(&key).unwrap();
                            match st.pure.get(&pk) {
                                Some(&(prev, pb)) if st.dominates(pb, b) => {
                                    let pr = f.first_result(prev);
                                    f.replace_uses(sum, pr);
                                }
                                _ => {
                                    let (ai, av) = make1(f, key, f.value_type(sum));
                                    f.replace_uses(sum, av);
                                    st.pure.insert(pk, (ai, b));
                                    out.push(ai);
                                }
                            }
                            *alias_bloom |= 1u64 << (sum.0 & 63);
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            // `b - a` is not zero where `a != b` is known (`rest.len()` after
            // `i < len`): a branch on it folds.
            if st.has_facts()
                && let InstData::Binary { op: BinaryOp::Isub | BinaryOp::Bxor, args: [x, y] } = d
                && st.query_cmp(f, IntCC::Ne, x, y, b) == Some(true)
            {
                st.set_fact(f.first_result(inst), true, b);
            }
            // A narrow truncation of a wide value still live in `mem` (e.g.
            // `trunc.i8 (load.i64 p)` after an earlier `v = load.i8 p`, or
            // `trunc (ushr wide, k*8)`) equals any live narrow fact for those
            // exact bytes (little-endian). Reusing the earlier value lets
            // downstream branch/switch pruning see they are the same tag.
            if !mem.is_empty()
                && let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = d
                && ty.is_int()
                && ty.bits() <= 64
            {
                let (wide, byte_off) = match f.value_inst_data(arg) {
                    Some(&InstData::Binary { op: BinaryOp::Ushr, args: [x, sh] })
                        if iconst_of(f, sh).is_some_and(|(_, k)| k % 8 == 0 && k / 8 < 8) =>
                    {
                        (f.resolve(x), (iconst_of(f, sh).unwrap().1 / 8) as i64)
                    }
                    _ => (arg, 0),
                };
                let nsz = ty.bytes() as u64;
                if let Some(mw) = mem.iter().rev().find(|m| {
                    m.val == wide && m.loc.size <= 8 && (byte_off as u64) + nsz <= m.loc.size
                }) {
                    let want_off = mw.loc.off.wrapping_add(byte_off);
                    let want_base = mw.loc.base;
                    if let Some(mn) = mem.iter().rev().find(|m| {
                        m.loc.base == want_base
                            && m.loc.off == want_off
                            && m.loc.size == nsz
                            && f.value_type(m.val) == ty
                    }) {
                        ensure_out!(idx);
                        let r = f.first_result(inst);
                        let v = mn.val;
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, v).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                }
            }
            let mut key = d;
            if normalize(&mut key) {
                f.insts[inst.index()] = key;
                LAST_NORMALIZED.with(|c| c.set(true));
                // Which operand of a sum an address is taken to be based
                // on depends on their order unless exactly one is a
                // constant, and this is no reported change: the facts
                // computed for this pass may not be those of the function
                // it leaves.
                if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = key
                    && iconst_of(f, x).is_some() == iconst_of(f, y).is_some()
                {
                    crate::alias::forget_shared();
                }
            }
            // The sum, difference or product an overflow check above
            // already made (`checked_add` tests `add_with_overflow`, then
            // adds unchecked): that value, so the check and the result are
            // one flag-setting instruction.
            if st.overflow_keys
                && let InstData::Binary { op, args } = key
            {
                let checks: &[OverflowOp] = match op {
                    BinaryOp::Iadd => &[OverflowOp::Uadd, OverflowOp::Sadd],
                    BinaryOp::Isub => &[OverflowOp::Usub, OverflowOp::Ssub],
                    BinaryOp::Imul => &[OverflowOp::Umul, OverflowOp::Smul],
                    _ => &[],
                };
                let prev = checks
                    .iter()
                    .find_map(|&op| {
                        let pk = pack_pure_key(&InstData::Overflow { op, args }).unwrap();
                        st.pure.get(&pk).filter(|e| st.dominates(e.1, b)).map(|e| e.0)
                    });
                if let Some(prev) = prev {
                    ensure_out!(idx);
                    let r = f.first_result(inst);
                    f.replace_uses(r, f.result(prev, 0));
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    changed = true;
                    continue;
                }
            }
            // One hash of the key for the lookup and the insertion.
            // In a leaf block, the last non-terminator instruction cannot be
            // matched by any subsequent instruction, so only look up without inserting.
            let dt = st.dt;
            let insert_pure = !(is_leaf && idx + 2 >= insts.len());
            let hit = if let Some(pk) = pack_pure_key(&key) {
                if insert_pure {
                    match st.pure.entry(pk) {
                        Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                        Entry::Occupied(mut e) => {
                            e.insert((inst, b));
                            None
                        }
                        Entry::Vacant(e) => {
                            e.insert((inst, b));
                            None
                        }
                    }
                } else {
                    st.pure
                        .get(&pk)
                        .filter(|&&( _, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                        .map(|&(prev, _)| prev)
                }
            } else if insert_pure {
                match st.pure_large.entry(key) {
                    Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                    Entry::Occupied(mut e) => {
                        e.insert((inst, b));
                        None
                    }
                    Entry::Vacant(e) => {
                        e.insert((inst, b));
                        None
                    }
                }
            } else {
                st.pure_large
                    .get(&key)
                    .filter(|&&(_, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                    .map(|&(prev, _)| prev)
            };
            if let Some(prev) = hit {
                ensure_out!(idx);
                for k in 0..f.num_results(inst) {
                    let (r, pr) = (f.result(inst, k), f.result(prev, k));
                    f.replace_uses(r, pr);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                }
                changed = true;
                continue;
            }
            st.overflow_keys |= matches!(key, InstData::Overflow { .. });
            if dirty_out {
                out.push(inst);
            }
            continue;
        }
        if has_math_calls {
            match d {
                InstData::Call { callee, args } if is_pure_math_libcall(cx.decls, callee) => {
                    let is_invoke = idx + 2 == insts.len() && matches!(f.inst(insts[idx + 1]), InstData::Invoke { .. });
                    let list = f.list(args);
                    if !is_invoke && f.num_results(inst) == 1 && list.len() <= 3 {
                        let mut a = [Value::INVALID; 3];
                        for (slot, &v) in a.iter_mut().zip(list) {
                            *slot = f.resolve(v);
                        }
                        let nargs = list.len() as u8;
                        if let Some(pos) = math.iter().rposition(|m| m.callee == callee && m.nargs == nargs && m.args == a) {
                            let m = math.remove(pos);
                            math.push(m);
                            ensure_out!(idx);
                            let r = f.first_result(inst);
                            f.replace_uses(r, m.val);
                            *alias_bloom |= 1u64 << (r.0 & 63);
                            changed = true;
                            continue;
                        }
                        if math.len() == 16 {
                            math.remove(0);
                        }
                        math.push(MathCallFact { callee, args: a, nargs, val: f.first_result(inst) });
                    }
                }
                InstData::Call { callee, .. } if !is_pure_backend_intrinsic(cx.decls.func(callee)) => {
                    math.clear();
                }
                InstData::CallIndirect { .. }
                | InstData::AtomicLoad { .. }
                | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. } => {
                    math.clear();
                }
                _ => {}
            }
        }
        let Some(alias) = alias else {
            if let InstData::Brif { cond, then_dest, else_dest } = d
                && st.fact_conditions & condition_bit(cond) != 0
                && let Some(t) = st.fact(cond, b)
            {
                f.insts[inst.index()] = InstData::Jump { dest: if t { then_dest } else { else_dest } };
                crate::util::pipe_fast_mark_cfg_dirty();
                changed = true;
            }
            if dirty_out {
                out.push(inst);
            }
            continue;
        };
        match d {
            InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                let (base, off) = decompose(f, addr, offset as i64);
                let l = Loc { base, off, size: ty.bytes() as u64 };
                if base == Base::Unknown || is_deferred_wide_slot(f, base) {
                    if dirty_out {
                        out.push(inst);
                    }
                    continue;
                }
                let mut found = None;
                let mut has_same_base = false;
                let mut has_v128_same_base = false;
                for (k, m) in mem.iter().enumerate().rev() {
                    if m.loc.base == l.base {
                        if m.loc.off == l.off && m.loc.size == l.size {
                            found = Some(k);
                            break;
                        }
                        has_same_base = true;
                        has_v128_same_base |= m.loc.size == 16;
                    }
                }
                if let Some(k) = found {
                    // Most recently used last: the oldest facts go first when
                    // the list is full, and a fact that keeps hitting (the
                    // same field read by every inlined call) must stay.
                    let m = mem.remove(k);
                    mem.push(m);
                    let v = m.val;
                    let vt = f.value_type(v);
                    let r = f.first_result(inst);
                    if vt == ty {
                        ensure_out!(idx);
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, v).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                    if vt.bits() == ty.bits() && vt.is_float() != ty.is_float() {
                        ensure_out!(idx);
                        let (bi, bv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
                        out.push(bi);
                        f.replace_uses(r, bv);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        changed = true;
                        continue;
                    }
                } else if has_same_base {
                    let mut tmp: SmallVec<[Inst; 8]> = SmallVec::new();
                    let fwd = forward_pieces(f, mem, &l, ty, &mut tmp).or_else(|| {
                        if ty == Type::V128 || has_v128_same_base {
                            forward_vector(f, mem, &l, ty, &mut tmp)
                        } else {
                            None
                        }
                    });
                    if let Some(v) = fwd {
                        ensure_out!(idx);
                        out.extend_from_slice(&tmp);
                        let r = f.first_result(inst);
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        // The assembled value is a memory fact too. Later reads
                        // reuse it instead of rebuilding the same shifts and ORs;
                        // intervening writes invalidate it like an ordinary load.
                        push_fact(mem, MemFact { loc: l, val: v, readonly: flags.contains(MemFlags::READONLY) });
                        changed = true;
                        continue;
                    }
                }
                push_fact(mem, MemFact { loc: l, val: f.first_result(inst), readonly: flags.contains(MemFlags::READONLY) });
            }
            InstData::Store { flags, value, addr, offset } => {
                if !mem.is_empty() || !flags.contains(MemFlags::VOLATILE) {
                    let ty = f.value_type(value);
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if !mem.is_empty() {
                        mem.retain(|m| !may_alias_at(alias, b, inst, &m.loc, &l));
                    }
                    if !flags.contains(MemFlags::VOLATILE) && base != Base::Unknown && !is_deferred_wide_slot(f, base) {
                        push_fact(mem, MemFact { loc: l, val: value, readonly: false });
                    }
                }
            }
            InstData::MemOp { args: [dst, _, len], .. } => {
                if !mem.is_empty() {
                    let size = iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64);
                    let (base, off) = decompose(f, dst, 0);
                    let l = Loc { base, off, size };
                    mem.retain(|m| !may_alias_at(alias, b, inst, &m.loc, &l));
                }
            }
            InstData::AtomicStore { addr, .. } | InstData::AtomicRmw { addr, .. } | InstData::AtomicCas { addr, .. } => {
                if !mem.is_empty() {
                    let (base, off) = decompose(f, addr, 0);
                    let l = Loc { base, off, size: u64::MAX };
                    mem.retain(|m| (m.readonly || !alias.call_may_touch(&m.loc)) && !may_alias_at(alias, b, inst, &m.loc, &l));
                }
            }
            InstData::Call { .. } | InstData::CallIndirect { .. } => {
                if !mem.is_empty() {
                    mem.retain(|m| m.readonly || !alias.call_may_write(f, cx, inst, &m.loc));
                }
            }
            InstData::AtomicLoad { .. } | InstData::Fence { .. } => {
                if !mem.is_empty() {
                    mem.retain(|m| m.readonly || !alias.call_may_touch(&m.loc));
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if st.fact_conditions & condition_bit(cond) != 0
                    && let Some(t) = st.fact(cond, b)
                {
                    f.insts[inst.index()] = InstData::Jump { dest: if t { then_dest } else { else_dest } };
                    crate::util::pipe_fast_mark_cfg_dirty();
                    changed = true;
                }
            }
            _ => {}
        }
        if dirty_out {
            out.push(inst);
        }
    }
    if dirty_out {
        insts.clear();
        insts.extend_from_slice(out);
    }
    f.blocks[b.index()].insts = insts;
    changed
}

/// An integer load whose bytes are all known from wider or neighbouring
/// facts (no fact has exactly its location): the value is assembled from
/// at most [`MAX_PIECES`] of them with shifts (little-endian). Reading a
/// narrow field of a value stored whole (`store.i64 v, p; load.i32 p` is
/// `trunc v`: an enum tag after the enum was moved) and reads that straddle
/// two stores (`load.i64 p+4`) no longer go through memory, so a copy that
/// is only read back this way is dead.
fn forward_pieces(f: &mut Function, mem: &[MemFact], l: &Loc, ty: Type, out: &mut SmallVec<[Inst; 8]>) -> Option<Value> {
    const MAX_PIECES: usize = 3;
    let is_scalar = |t: Type| (t.is_int() && t.bits() <= 64) || matches!(t, Type::F32 | Type::F64);
    let int_ty = |t: Type| if t.is_int() { t } else { Type::int(t.bits()).unwrap() };
    if !is_scalar(ty) || mem.is_empty() {
        return None;
    }
    let load_ity = int_ty(ty);
    // (value, offset of the first wanted byte in it, position in the load)
    let mut pieces: SmallVec<[(Value, i64, i64); MAX_PIECES]> = SmallVec::new();
    let mut at = 0i64;
    while at < l.size as i64 {
        let pos = l.off.wrapping_add(at);
        if pieces.len() == MAX_PIECES {
            return None;
        }
        let m = mem.iter().rev().find(|m| {
            m.loc.base == l.base && m.loc.size <= 8 && (pos.wrapping_sub(m.loc.off) as u64) < m.loc.size && {
                let vt = f.value_type(m.val);
                is_scalar(vt) && vt.bytes() as u64 == m.loc.size
            }
        })?;
        let skip = pos.wrapping_sub(m.loc.off);
        pieces.push((m.val, skip, at));
        at += m.loc.size as i64 - skip;
    }
    let emit = |f: &mut Function, out: &mut SmallVec<[Inst; 8]>, d: InstData, ty: Type| {
        let (i, r) = make1(f, d, ty);
        out.push(i);
        r
    };
    let mut acc: Option<Value> = None;
    for (v, skip, at) in pieces {
        let orig_vt = f.value_type(v);
        let vt = int_ty(orig_vt);
        let mut x = if orig_vt.is_int() {
            v
        } else {
            emit(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty: vt, arg: v }, vt)
        };
        if skip > 0 {
            let (ci, c) = make_const(f, vt, skip as u128 * 8)?;
            out.push(ci);
            x = emit(f, out, InstData::Binary { op: BinaryOp::Ushr, args: [x, c] }, vt);
        }
        if vt.bits() > load_ity.bits() {
            x = emit(f, out, InstData::Unary { op: UnaryOp::Trunc, ty: load_ity, arg: x }, load_ity);
        } else if vt.bits() < load_ity.bits() {
            x = emit(f, out, InstData::Unary { op: UnaryOp::Uext, ty: load_ity, arg: x }, load_ity);
        }
        if at > 0 {
            let (ci, c) = make_const(f, load_ity, at as u128 * 8)?;
            out.push(ci);
            x = emit(f, out, InstData::Binary { op: BinaryOp::Ishl, args: [x, c] }, load_ity);
        }
        acc = Some(match acc {
            None => x,
            Some(a) => emit(f, out, InstData::Binary { op: BinaryOp::Bor, args: [a, x] }, load_ity),
        });
    }
    let res = acc?;
    Some(if ty.is_int() {
        res
    } else {
        emit(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: res }, ty)
    })
}

/// Loads through a stored vector: a scalar load of one lane of a stored
/// `v128` is that lane (`transmute::<_, [i32; 4]>(v)[2]`), and a `v128`
/// load of two stored 8-byte constants is a vector constant.
fn forward_vector(f: &mut Function, mem: &[MemFact], l: &Loc, ty: Type, out: &mut SmallVec<[Inst; 8]>) -> Option<Value> {
    if ty == Type::V128 {
        let half = |off: i64| {
            let m = mem.iter().rev().find(|m| m.loc.base == l.base && m.loc.off == off && m.loc.size == 8)?;
            (f.value_type(m.val).bytes() == 8).then_some(m.val)
        };
        let (lo, hi) = (half(l.off)?, half(l.off.checked_add(8)?)?);
        if let (Some((_, a)), Some((_, b))) = (const_of(f, lo), const_of(f, hi)) {
            let (i, v) = make_vconst(f, a | b << 64);
            out.push(i);
            return Some(v);
        }
        // A local filled in machine words and then read as SIMD can pass
        // the two lanes directly, even when their contents are dynamic.
        if !matches!(l.base, Base::Slot(_)) || [lo, hi].iter().any(|&v| f.value_type(v) != Type::I64) {
            return None;
        }
        let shape = VecShape::I64x2;
        let (splat, first) = make1(f, InstData::Splat { shape, arg: lo }, Type::V128);
        out.push(splat);
        if lo == hi {
            return Some(first);
        }
        let (i, v) = make1(f, InstData::InsertLane { shape, lane: 1, args: [first, hi] }, Type::V128);
        out.push(i);
        return Some(v);
    }
    let shape = VecShape::from_lane(ty)?;
    let m = mem.iter().rev().find(|m| {
        m.loc.base == l.base
            && m.loc.size == 16
            && f.value_type(m.val) == Type::V128
            && (l.off.wrapping_sub(m.loc.off) as u64) <= 16 - l.size
            && (l.off.wrapping_sub(m.loc.off) as u64).is_multiple_of(l.size)
    })?;
    let lane = (l.off.wrapping_sub(m.loc.off) as u64 / l.size) as u8;
    let (i, v) = make1(f, InstData::ExtractLane { shape, lane, arg: m.val }, ty);
    out.push(i);
    Some(v)
}

/// [`AliasInfo::may_alias_at`], answered inline for two accesses off the same
/// known base (there it is exactly whether the ranges overlap).
#[inline]
fn may_alias_at(alias: &AliasInfo, b: Block, at: Inst, a: &Loc, c: &Loc) -> bool {
    if a.base == c.base && a.base != Base::Unknown { a.overlaps(c, alias.ptr_32) } else { alias.may_alias_at(b, at, a, c) }
}

fn push_fact(mem: &mut Vec<MemFact>, m: MemFact) {
    if mem.len() >= MAX_MEM_FACTS {
        mem.remove(0);
    }
    mem.push(m);
}

#[test]
fn select_operands_follow_branch_facts_after_condition_cse() {
    let mut m = forge_ir::parse::parse_module(r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp ult v0, v1
  v3 = icmp ult v0, v1
  v4 = select v3, v0, v1
  brif v2, block1, block2
block1:
  return v4
block2:
  return v4
}
"#).unwrap();
    let f = m.bodies[0].as_mut().unwrap();
    let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
    assert!(cse(f, &cx));
    for (&b, &expected) in f.layout[1..].iter().zip(f.block_params(f.layout[0])) {
        let InstData::Return { args } = *f.inst(f.terminator(b).unwrap()) else { panic!("expected return") };
        assert_eq!(f.list(args), &[expected]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};

    #[test]
    fn opaque_call_clobbers_a_stack_slot_passed_through_a_value_alias() {
        let mut m = forge_ir::parse::parse_module(r#"
decl @writer(i64) import
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(q: i64):
  p = stack_addr ss0
  seven = iconst.i64 7
  store seven, p
  call @writer(q)
  loaded = load.i64 p
  return loaded
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let entry = f.layout[0];
        let q = f.block_params(entry)[0];
        let p = f.first_result(f.block_insts(entry)[0]);
        let load = f.block_insts(entry)[4];
        let loaded = f.first_result(load);
        f.replace_uses(q, p);

        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);

        assert!(f.block_insts(entry).contains(&load), "{f}");
        assert_eq!(f.resolve(loaded), loaded, "{f}");
    }

    fn check<const N: usize>(
        src: &str,
        block: usize,
        expected: &[Option<u128>],
        cases: impl IntoIterator<Item = [Val; N]>,
    ) {
        let original = forge_ir::parse::parse_module(src).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        let term = f.terminator(f.layout[block]).unwrap();
        let InstData::Return { args } = *f.inst(term) else { panic!("{f}") };
        let actual: Vec<_> = f.list(args).iter().map(|&v| iconst_of(f, v).map(|(_, k)| k)).collect();
        assert_eq!(actual, expected, "{f}");
        forge_ir::verify::verify_module(&m).unwrap();
        for args in cases {
            let before = run_outcome(&original, id, &args, 200).result.unwrap();
            let after = run_outcome(&m, id, &args, 200).result.unwrap();
            assert_eq!(before, after, "{args:?}\n{src}");
        }
    }

    fn pairs() -> impl Iterator<Item = [Val; 2]> {
        const VALUES: [i8; 10] = [0, 1, 2, 3, 4, 8, 127, -128, -2, -1];
        VALUES.into_iter().flat_map(|a| VALUES.into_iter().map(move |b| [Val::i8(a), Val::i8(b)]))
    }

    #[test]
    fn composes_order_and_equality_in_the_correct_domain() {
        for (first, second, query, expected) in [
            ("ult a, b", "ule b, c", "ult a, c", Some(1)),
            ("ule a, b", "ult b, c", "uge a, c", Some(0)),
            ("ule a, b", "ule b, c", "ult a, c", None),
            ("sle a, b", "slt b, c", "sgt c, a", Some(1)),
            ("slt a, b", "ule b, c", "ult a, c", None),
            ("ult a, b", "ule b, c", "slt a, c", None),
            ("eq a, b", "slt b, c", "slt a, c", Some(1)),
            ("ule a, b", "ne b, a", "ult a, b", Some(1)),
        ] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(a: i8, b: i8, c: i8):
  zero = iconst.i8 0
  p = icmp {first}
  brif p, block1, block3
block1:
  q = icmp {second}
  brif q, block2, block3
block2:
  r = icmp {query}
  return r
block3:
  return zero
}}
"#);
            let cases = pairs().flat_map(|[a, b]| [0, 1, 2, 127, -128, -1].map(move |c| [a, b, Val::i8(c)]));
            check(&src, 2, &[expected], cases);
        }
    }

    /// Runs `cse` on `@f` and checks what the `brif` ending block `block`
    /// tests: the constant it folded to, or `None` (still computed). Then
    /// runs the original and the result on every `(x, y)` with `x` over
    /// all 256 `i8` values (wrap-around included) and `y` over `ys`.
    fn check_brif(src: &str, block: usize, expected: Option<u128>, ys: &[i8]) {
        let original = forge_ir::parse::parse_module(src).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        let term = f.terminator(f.layout[block]).unwrap();
        let InstData::Brif { cond, .. } = *f.inst(term) else { panic!("{f}") };
        assert_eq!(iconst_of(f, f.resolve(cond)).map(|(_, k)| k), expected, "{f}");
        forge_ir::verify::verify_module(&m).unwrap();
        for x in i8::MIN..=i8::MAX {
            for &y in ys {
                let args = [Val::i8(x), Val::i8(y)];
                let before = run_outcome(&original, id, &args, 20_000).result;
                let after = run_outcome(&m, id, &args, 20_000).result;
                assert_eq!(format!("{before:?}"), format!("{after:?}"), "{args:?}\n{src}");
            }
        }
    }

    #[test]
    fn offset_bound_covers_the_reads_of_an_unrolled_window() {
        // for i in 0..len - c { a[i + k] }, after `len >= guard`.
        for (guard, fact, k, expected) in [
            (4, "ult", 3, Some(1)),
            (4, "ult", 1, Some(1)),
            (3, "ult", 3, Some(1)),
            // `len - 3` may wrap: no bound.
            (2, "ult", 3, None),
            (0, "ult", 1, None),
            // One past the slack.
            (4, "ult", 4, None),
            (4, "ule", 3, None),
            (4, "ule", 2, Some(1)),
            // A "negative" k is `i - 1`, which wraps at 0.
            (4, "ult", 255, None),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(len: i8, unused: i8):
  zero = iconst.i8 0
  g = iconst.i8 {guard}
  small = icmp ult len, g
  brif small, block5, block1
block1:
  m3 = iconst.i8 -3
  top = iadd len, m3
  jump block2(zero)
block2(i: i8):
  c = icmp {fact} i, top
  brif c, block3, block5
block3:
  k = iconst.i8 {k}
  j = iadd i, k
  r = icmp ult j, len
  brif r, block4, block6
block4:
  one = iconst.i8 1
  n = iadd i, one
  jump block2(n)
block5:
  return zero
block6:
  bad = iconst.i8 99
  return bad
}}
"#);
            check_brif(&src, 3, expected, &[0]);
        }
    }

    #[test]
    fn scaled_bound_covers_both_halves_of_a_pair() {
        // for i in 0..len >> s { a[(i << s) + k] }
        for (fact, s, ts, op, k, expected) in [
            ("ult", 1, 1, "iadd", 1, Some(1)),
            ("ult", 1, 1, "bor", 1, Some(1)),
            ("ult", 2, 2, "iadd", 3, Some(1)),
            ("ult", 1, 1, "iadd", 0, Some(1)),
            // k reaches the next pair.
            ("ult", 1, 1, "iadd", 2, None),
            // Not strict: `i == len >> 1` reads past an even length.
            ("ule", 1, 1, "iadd", 1, None),
            // Shift amounts that differ.
            ("ult", 1, 2, "iadd", 1, None),
            ("ult", 2, 1, "iadd", 1, None),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(i: i8, len: i8):
  zero = iconst.i8 0
  ts = iconst.i8 {ts}
  half = ushr len, ts
  c = icmp {fact} i, half
  brif c, block1, block2
block1:
  s = iconst.i8 {s}
  k = iconst.i8 {k}
  sh = ishl i, s
  j = {op} sh, k
  r = icmp ult j, len
  brif r, block2, block3
block2:
  return zero
block3:
  bad = iconst.i8 99
  return bad
}}
"#);
            check_brif(&src, 1, expected, &[0, 1, 2, 3, 4, 5, 7, 8, 127, -128, -2, -1]);
        }
    }

    #[test]
    fn min_and_max_bounds_split_into_their_operands() {
        for (fact, query, expected) in [
            ("ult i, m", "ult i, len", Some(1)),
            ("ugt m, i", "ult i, other", Some(1)),
            ("ule i, m", "ule i, len", Some(1)),
            ("ule i, m", "ult i, len", None),
            // A maximum bounds neither operand from above.
            ("ult i, x", "ult i, len", None),
            // ... but is above both.
            ("ult x, i", "ugt i, len", Some(1)),
            ("ult x, i", "ugt i, other", Some(1)),
            // Signed facts on an unsigned minimum say nothing.
            ("slt i, m", "slt i, len", None),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(i: i8, len: i8):
  zero = iconst.i8 0
  five = iconst.i8 5
  other = iadd len, five
  m = umin len, other
  x = umax len, other
  c = icmp {fact}
  brif c, block1, block2
block1:
  r = icmp {query}
  brif r, block2, block3
block2:
  return zero
block3:
  bad = iconst.i8 99
  return bad
}}
"#);
            check_brif(&src, 1, expected, &[0, 1, 2, 3, 4, 5, 7, 8, 127, -128, -2, -1]);
        }
    }

    #[test]
    fn loop_index_from_one_reads_the_previous_element() {
        // for i in start..len { a[i - 1] }: `i - 1` stays below `len`
        // only when the index starts above zero and steps by one.
        for (start, step, header, expected) in [
            (1, 1, "ult i, len", Some(1)),
            (2, 1, "ult i, len", Some(1)),
            (1, 1, "ugt len, i", Some(1)),
            // From zero `i - 1` wraps.
            (0, 1, "ult i, len", None),
            // Step 2 may wrap past `len` back to 0, 1.
            (1, 2, "ult i, len", None),
            // `ne` only bounds the index with `i <= len` from the start.
            (1, 1, "ne i, len", None),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(len: i8, unused: i8):
  zero = iconst.i8 0
  start = iconst.i8 {start}
  jump block1(start)
block1(i: i8):
  c = icmp {header}
  brif c, block2, block4
block2:
  m1 = iconst.i8 -1
  j = iadd i, m1
  r = icmp ult j, len
  brif r, block3, block5
block3:
  step = iconst.i8 {step}
  n = iadd i, step
  jump block1(n)
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}}
"#);
            check_brif(&src, 2, expected, &[0]);
        }
    }

    #[test]
    fn loop_index_tested_with_ne_stays_at_most_its_bound() {
        // for (i = start; i != len; i++) { a[i] }: `i <= len` holds by
        // induction only when it holds on entry.
        for (start, guard, expected) in [
            ("zero", "", Some(1)),
            // Starting at 1, `len = 0` runs `i` around the whole range.
            ("one", "", None),
            // ... unless the entry is known to be within the bound.
            ("one", "ok = icmp uge len, one\n  brif ok, block6, block4\nblock6:", Some(1)),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(len: i8, unused: i8):
  zero = iconst.i8 0
  one = iconst.i8 1
  {guard}
  jump block1({start})
block1(i: i8):
  c = icmp ne i, len
  brif c, block2, block4
block2:
  r = icmp ult i, len
  brif r, block3, block5
block3:
  n = iadd i, one
  jump block1(n)
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}}
"#);
            let block = if guard.is_empty() { 2 } else { 3 };
            check_brif(&src, block, expected, &[0]);
        }
    }

    #[test]
    fn inductive_bounds_need_an_invariant_bound_and_guarded_steps() {
        // The bound moves with the index: no `i <= m` at the exit.
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(len: i8, unused: i8):
  zero = iconst.i8 0
  jump block1(zero, len)
block1(i: i8, m: i8):
  c = icmp ult i, m
  brif c, block2, block3
block2:
  one = iconst.i8 1
  n = iadd i, one
  m1 = iconst.i8 -1
  mm = iadd m, m1
  jump block1(n, mm)
block3:
  r = icmp ule i, m
  brif r, block4, block5
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}
"#;
        check_brif(src, 3, None, &[0]);
        // A step of two past `i < len` may wrap: no `i <= len` at the exit.
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(len: i8, unused: i8):
  zero = iconst.i8 0
  jump block1(zero)
block1(i: i8):
  c = icmp ult i, len
  brif c, block2, block3
block2:
  two = iconst.i8 2
  n = iadd i, two
  ok = icmp ugt n, i
  brif ok, block1(n), block3
block3:
  r = icmp ule i, len
  brif r, block4, block5
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}
"#;
        check_brif(src, 3, None, &[0]);
        // A step of one after `i < len` stays at most `len`.
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(len: i8, unused: i8):
  zero = iconst.i8 0
  jump block1(zero)
block1(i: i8):
  c = icmp ult i, len
  brif c, block2, block3
block2:
  one = iconst.i8 1
  n = iadd i, one
  jump block1(n)
block3:
  r = icmp ule i, len
  brif r, block4, block5
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}
"#;
        check_brif(src, 3, Some(1), &[0]);
    }

    #[test]
    fn countdown_induction_stays_below_its_entry_bound() {
        // `let mut j = start; while j != 0 { if j >= len { panic } j -= 1 }`:
        // `j <= start < len` inside the loop when the entry is guarded, and
        // no relation without a guard or when start may equal len.
        for (entry_guard, expected) in [
            ("ok = icmp ult start, len\n  brif ok, block1, block6", Some(1)),
            ("jump block1", None),
            ("ok = icmp ule start, len\n  brif ok, block1, block6", None),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(start: i8, len: i8):
  zero = iconst.i8 0
  {entry_guard}
block1:
  jump block2(start)
block2(j: i8):
  brif j, block3, block6
block3:
  r = icmp ult j, len
  brif r, block4, block5
block4:
  m1 = iconst.i8 -1
  n = iadd j, m1
  jump block2(n)
block5:
  bad = iconst.i8 99
  return bad
block6:
  return zero
}}
"#);
            check_brif(&src, 3, expected, &[0, 1, 2, 3, 7, 127, -128, -2, -1]);
        }
        // A decrement with no nonzero guard can wrap from 0 to MAX, so the
        // check must remain even when the loop eventually exits through an
        // unrelated condition.
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(start: i8, len: i8):
  zero = iconst.i8 0
  jump block1(start)
block1(j: i8):
  c = icmp ne j, len
  brif c, block2, block4
block2:
  r = icmp ult j, len
  brif r, block3, block5
block3:
  m1 = iconst.i8 -1
  n = iadd j, m1
  jump block1(n)
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}
"#;
        check_brif(src, 2, None, &[0, 1, 2, 3, 7, -128, -2, -1]);

        // A constant entry bound is invariant under a guarded countdown.
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(start: i8, len: i8):
  zero = iconst.i8 0
  five = iconst.i8 5
  jump block1(five)
block1(j: i8):
  brif j, block2, block4
block2:
  r = icmp ule j, five
  brif r, block3, block5
block3:
  m1 = iconst.i8 -1
  n = iadd j, m1
  jump block1(n)
block4:
  return zero
block5:
  bad = iconst.i8 99
  return bad
}
"#;
        check_brif(src, 2, Some(1), &[0, 1, 2, 3, 7, -128, -2, -1]);
    }

    #[test]
    fn non_unit_countdown_steps_need_a_matching_guard() {
        for (guard, step, expected) in [
            ("two = iconst.i8 2\n  go = icmp uge j, two\n  brif go, block3, block6", -2, Some(1)),
            // `j != 0` alone does not prove `j >= 2`: `j = 1` wraps to MAX.
            ("brif j, block3, block6", -2, None),
            // A signed `j >= 0` also allows `j = 0`, which wraps on `- 1`.
            ("z = iconst.i8 0\n  go = icmp sge j, z\n  brif go, block3, block6", -1, None),
            // A signed `j > 0` does prove `j >= 1`.
            ("z = iconst.i8 0\n  go = icmp sgt j, z\n  brif go, block3, block6", -1, Some(1)),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(start: i8, len: i8):
  zero = iconst.i8 0
  ok = icmp ult start, len
  brif ok, block1, block6
block1:
  jump block2(start)
block2(j: i8):
  {guard}
block3:
  r = icmp ult j, len
  brif r, block4, block5
block4:
  m = iconst.i8 {step}
  n = iadd j, m
  jump block2(n)
block5:
  bad = iconst.i8 99
  return bad
block6:
  return zero
}}
"#);
            check_brif(&src, 3, expected, &[0, 1, 2, 3, 7, 127, -128, -2, -1]);
        }
        // `j = 1` stepping down by two wraps to 255 on the second trip: the
        // check must not be folded away even though the loop terminates after
        // a fixed number of trips. The second header parameter is the trip
        // count; the decrement is not guarded by `j >= 2`.
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(a: i8, b: i8):
  zero = iconst.i8 0
  one = iconst.i8 1
  two = iconst.i8 2
  jump block1(one, two)
block1(j: i8, cnt: i8):
  brif cnt, block2, block6
block2:
  r = icmp ule j, one
  brif r, block3, block5
block3:
  m2 = iconst.i8 -2
  n = iadd j, m2
  m1 = iconst.i8 -1
  c = iadd cnt, m1
  jump block1(n, c)
block5:
  bad = iconst.i8 99
  return bad
block6:
  return zero
}
"#;
        check_brif(src, 2, None, &[0, 1, 2, 3, 7, -128, -2, -1]);
    }

    #[test]
    fn countdown_bounds_check_keeps_traps_when_index_can_equal_length() {
        let src = r#"
func @f(i8, i8) -> i8 export {
block0(start: i8, len: i8):
  zero = iconst.i8 0
  ok = icmp ule start, len
  brif ok, block1, block6
block1:
  jump block2(start)
block2(j: i8):
  brif j, block3, block6
block3:
  r = icmp ult j, len
  brif r, block4, block5
block4:
  m1 = iconst.i8 -1
  n = iadd j, m1
  jump block2(n)
block5:
  trap 1
block6:
  return zero
}
"#;
        let original = forge_ir::parse::parse_module(src).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        let term = f.terminator(f.layout[3]).unwrap();
        let InstData::Brif { cond, .. } = *f.inst(term) else { panic!("{f}") };
        assert_eq!(iconst_of(f, f.resolve(cond)), None, "{f}");
        // `start == len` reaches the trap; it must still be reached.
        let args = [Val::i8(5), Val::i8(5)];
        let before = run_outcome(&original, id, &args, 200).result;
        let after = run_outcome(&m, id, &args, 200).result;
        assert!(before.is_err() && after == before, "trap must be preserved: {after:?}");
    }

    #[test]
    fn makes_length_nonzero_only_for_an_unsigned_strict_upper_bound() {
        for (guard, expected) in [("ult", Some(1)), ("ule", None), ("slt", None)] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(i: i8, len: i8):
  zero = iconst.i8 0
  p = icmp {guard} i, len
  brif p, block1, block2
block1:
  r = icmp ult zero, len
  return r
block2:
  return zero
}}
"#);
            check(&src, 1, &[expected], pairs());
        }
    }

    #[test]
    fn order_facts_survive_zero_extension_in_both_directions() {
        for (narrow_cc, expected) in [("ult", Some(1)), ("slt", None)] {
            let src = format!(r#"
func @f(i8, i8, i16) -> i8, i8 export {{
block0(i: i8, limit: i8, len: i16):
  zero = iconst.i8 0
  five = iconst.i16 5
  p = icmp {narrow_cc} i, limit
  brif p, block1, block4
block1:
  wide_limit = uext.i16 limit
  q = icmp ule wide_limit, len
  brif q, block2, block4
block2:
  wide_i = uext.i16 i
  r = icmp ult wide_i, len
  small = icmp ult wide_i, five
  brif small, block3, block4
block3:
  four = iconst.i8 4
  s = icmp ugt i, four
  return r, s
block4:
  return zero, zero
}}
"#);
            let cases = pairs().flat_map(|[a, b]| [0, 5, 128, 255, 256, 65535].map(move |c| [a, b, Val::new(Type::I16, c)]));
            check(&src, 3, &[expected, Some(0)], cases);
        }
    }

    #[test]
    fn masked_upper_bound_retains_unsigned_strictness() {
        for (guard, strict, inclusive) in [
            ("ult", Some(1), Some(1)),
            ("ule", None, Some(1)),
            ("slt", None, None),
        ] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8, i8 export {{
block0(i: i8, a: i8, b: i8):
  zero = iconst.i8 0
  limit = band a, b
  ok = icmp {guard} i, limit
  brif ok, block1, block2
block1:
  r = icmp ult i, a
  s = icmp ule i, b
  return r, s
block2:
  return zero, zero
}}
"#);
            let cases = pairs().flat_map(|[i, a]| [0, 1, 7, 127, -128, -1].map(move |b| [i, a, Val::i8(b)]));
            check(&src, 1, &[strict, inclusive], cases);
        }
    }

    #[test]
    fn path_bounds_cover_the_full_range_of_a_narrow_or_masked_index() {
        let src = r#"
func @f(i8, i16, i16) -> i8, i8 export {
block0(i: i8, j: i16, len: i16):
  threshold = iconst.i16 256
  p = icmp uge len, threshold
  zero = iconst.i8 0
  brif p, block1, block2
block1:
  ix = uext.i16 i
  mask = iconst.i16 253
  jx = band j, mask
  r = icmp ult ix, len
  s = icmp uge jx, len
  return r, s
block2:
  return zero, zero
}
"#;
        let cases = pairs().flat_map(|[a, b]| [0, 253, 255, 256, 257, 65535].map(move |n| {
            [a, Val::new(Type::I16, b.bits * 257), Val::new(Type::I16, n)]
        }));
        check(src, 1, &[Some(1), Some(0)], cases);
    }

    #[test]
    fn modular_offset_comparisons_require_the_wrap_boundary() {
        for (guard, q1, q2, expected) in [
            ("uge i, two", "ult i, len", "ult prev, len", Some(1)),
            ("uge i, one", "ult i, len", "ult prev, len", None),
            ("uge i, zero", "ult next, len", "ult i, len", None),
            ("ult i, max", "ult next, len", "ult i, len", Some(1)),
            ("uge len, two", "ult i, shorter", "ult i, len", Some(1)),
            ("uge len, one", "ult i, shorter", "ult i, len", None),
            ("uge i, zero", "ult i, len", "ule next, len", Some(1)),
            ("uge i, zero", "ule i, len", "ule next, len", None),
            ("uge i, zero", "ult i, len", "ugt next, i", Some(1)),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(i: i8, len: i8):
  zero = iconst.i8 0
  one = iconst.i8 1
  two = iconst.i8 2
  max = iconst.i8 255
  prev = isub i, two
  next = iadd i, one
  shorter = isub len, two
  a = icmp {guard}
  brif a, block1, block3
block1:
  b = icmp {q1}
  brif b, block2, block3
block2:
  r = icmp {q2}
  return r
block3:
  return zero
}}
"#);
            check(&src, 2, &[expected], pairs());
        }
    }

    #[test]
    fn uses_only_the_decisive_outcome_of_a_compound_guard() {
        for (op, cmp, branch, expected) in [
            ("bor", "uge", "block2, block1", Some(1)),
            ("bor", "uge", "block1, block2", None),
            ("band", "ult", "block1, block2", Some(1)),
            ("band", "ult", "block2, block1", None),
        ] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(i: i8, len: i8, other: i8):
  p = icmp {cmp} i, len
  guard = {op} p, other
  brif guard, {branch}
block1:
  r = icmp ugt len, i
  return r
block2:
  zero = iconst.i8 0
  return zero
}}
"#);
            let cases = pairs().flat_map(|[a, b]| [0, 1, 2, -1].map(move |c| [a, b, Val::i8(c)]));
            check(&src, 1, &[expected], cases);
        }
    }

    #[test]
    fn checked_arithmetic_uses_the_unsigned_overflow_flag() {
        for (op, guard, first, query, expected) in [
            ("uadd", "bor overflow, outside", "uge sum, len", "ult i, len", Some(1)),
            ("sadd", "bor overflow, outside", "uge sum, len", "ult i, len", None),
            ("uadd", "bor sum, outside", "uge sum, len", "ult i, len", None),
            ("usub", "bor overflow, outside", "uge i, len", "ult sum, len", Some(1)),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(i: i8, len: i8):
  k = iconst.i8 3
  sum, overflow = {op}_overflow i, k
  outside = icmp {first}
  guard = {guard}
  brif guard, block2, block1
block1:
  r = icmp {query}
  return r
block2:
  zero = iconst.i8 0
  return zero
}}
"#);
            check(&src, 1, &[expected], pairs());
        }
    }

    #[test]
    fn dynamic_remainder_needs_a_nonzero_divisor() {
        for (guard, expected) in [("brif d, block1, block2", Some(1)), ("jump block1", None)] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(x: i8, d: i8):
  {guard}
block1:
  rem = urem x, d
  r = icmp ult rem, d
  return r
block2:
  zero = iconst.i8 0
  return zero
}}
"#);
            check(&src, 1, &[expected], pairs().filter(|args| args[1] != Val::i8(0)));
        }
    }

    #[test]
    fn dynamic_subtraction_requires_an_ordered_delta() {
        for (guard, expected) in [("ule", Some(1)), ("sle", None)] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(i: i8, delta: i8, len: i8):
  p = icmp {guard} delta, i
  brif p, block1, block3
block1:
  q = icmp ult i, len
  brif q, block2, block3
block2:
  index = isub i, delta
  r = icmp ult index, len
  return r
block3:
  zero = iconst.i8 0
  return zero
}}
"#);
            let cases = pairs().flat_map(|[a, b]| [0, 1, 2, 127, -128, -1].map(move |c| [a, b, Val::i8(c)]));
            check(&src, 2, &[expected], cases);
        }
    }

    #[test]
    fn transitive_facts_do_not_cross_a_join_that_bypasses_a_guard() {
        let src = r#"
func @f(i8, i8, i8) -> i8 export {
block0(i: i8, mid: i8, len: i8):
  p = icmp ult i, mid
  brif p, block1, block2
block1:
  q = icmp ule mid, len
  brif q, block2, block3
block2:
  r = icmp ult i, len
  return r
block3:
  zero = iconst.i8 0
  return zero
}
"#;
        let cases = pairs().flat_map(|[a, b]| [0, 1, 2, 127, -128, -1].map(move |c| [a, b, Val::i8(c)]));
        check(src, 2, &[None], cases);
    }

    #[test]
    fn constant_comparisons_fold_only_on_the_proving_path() {
        let mut m = forge_ir::parse::parse_module(r#"
func @f(i8) -> i8, i8, i8 export {
block0(v0: i8):
  v1 = iconst.i8 4
  v2 = iconst.i8 8
  v3 = iconst.i8 2
  v4 = icmp ugt v1, v0
  brif v4, block1, block2
block1:
  v5 = icmp ult v0, v2
  v6 = icmp eq v0, v1
  jump block3(v5, v6)
block2:
  v7 = icmp ult v0, v2
  v8 = icmp uge v0, v3
  jump block3(v7, v8)
block3(v9: i8, v10: i8):
  v11 = icmp ult v0, v2
  return v9, v10, v11
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(f, &cx));
        forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
        let jump_constants = |b: Block| {
            let InstData::Jump { dest } = *f.inst(f.terminator(b).unwrap()) else { panic!("expected jump") };
            f.list(dest.args).iter().map(|&v| iconst_of(f, v).map(|(_, k)| k)).collect::<Vec<_>>()
        };
        assert_eq!(jump_constants(f.layout[1]), [Some(1), Some(0)]);
        assert_eq!(jump_constants(f.layout[2]), [None, Some(1)]);
        assert!(matches!(f.inst(f.block_insts(f.layout[3])[0]), InstData::Icmp { .. }));
    }

    #[test]
    fn comparison_ranges_agree_with_signed_and_unsigned_i8_predicates() {
        let bounds = [0, 1, 63, 127, 128, 129, 254, 255];
        for &known in IntCC::ALL {
            for a in bounds {
                for &query in IntCC::ALL {
                    for b in bounds {
                        let overlap = comparison_range(known, a, 255).zip(comparison_range(query, b, 255))
                            .is_some_and(|(a, b)| ranges_overlap(a, b, 255));
                        let actual = (0..=255).any(|x| crate::fold::icmp(known, Type::I8, x, a)
                            && crate::fold::icmp(query, Type::I8, x, b));
                        assert_eq!(overlap, actual, "{known:?} {a}, {query:?} {b}");
                    }
                }
            }
        }
        for k in [0, 1 << 127, u128::MAX] {
            assert!(!ranges_overlap(comparison_range(IntCC::Eq, k, u128::MAX).unwrap(),
                comparison_range(IntCC::Ne, k, u128::MAX).unwrap(), u128::MAX));
        }
    }

    /// A range turned by a constant is the range of the sum: what
    /// `query_constant` concludes about `y + c` from a fact on `y`.
    /// Runs CSE on `@f` of `src`, checks it against the original on every
    /// pair of `args`, and returns the comparisons left.
    fn compares_after_cse(src: &str, args: &[i64]) -> usize {
        let before = forge_ir::parse::parse_module(src).unwrap();
        let mut after = before.clone();
        let id = after.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &before.decls, level: crate::OptLevel::O3, attrs: None };
        cse(after.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{}", after.body(id).unwrap()));
        for &i in args {
            for &j in args {
                let args = [Val::i64(i), Val::i64(j)];
                assert_eq!(run_outcome(&before, id, &args, 1000).result.unwrap(), run_outcome(&after, id, &args, 1000).result.unwrap(), "{i} {j}\n{}", after.body(id).unwrap());
            }
        }
        let f = after.body(id).unwrap();
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { .. })).count()
    }

    const BOUND_ARGS: [i64; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 39, 40, -1, i64::MIN, 1 << 61];

    #[test]
    fn bounds_of_values_computed_from_bounded_ones_decide_comparisons() {
        // Under `i < 5` and `j < 8`: `8 * i + j < 40`, `2 * j < 16`,
        // `2 * j + 1 < 16`, `8 * i + j <s 40`, `i * j < 29` and
        // `(8 * i + j) / 8 < 5` hold. `8 * i + j < 39`, `i << 62 < 8`
        // (which wraps) and `j - 4 < 8` (which wraps below 4) do not fold.
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(i: i64, j: i64):
  five = iconst.i64 5
  a = icmp ult i, five
  brif a, block1, block3
block1:
  eight = iconst.i64 8
  b = icmp ult j, eight
  brif b, block2, block3
block2:
  one = iconst.i64 1
  three = iconst.i64 3
  r = ishl i, three
  s = iadd j, r
  forty = iconst.i64 40
  c1 = icmp ult s, forty
  t = ishl j, one
  sixteen = iconst.i64 16
  c2 = icmp ugt sixteen, t
  t1 = iadd one, t
  c3 = icmp ugt sixteen, t1
  c4 = icmp slt s, forty
  m = imul i, j
  k29 = iconst.i64 29
  c5 = icmp ult m, k29
  u = udiv s, eight
  c6 = icmp ult u, five
  k39 = iconst.i64 39
  n1 = icmp ult s, k39
  k62 = iconst.i64 62
  w = ishl i, k62
  n2 = icmp ult w, eight
  four = iconst.i64 4
  d = isub j, four
  n3 = icmp ult d, eight
  x1 = uext.i64 c1
  x2 = uext.i64 c2
  x3 = uext.i64 c3
  x4 = uext.i64 c4
  x5 = uext.i64 c5
  x6 = uext.i64 c6
  y1 = uext.i64 n1
  y2 = uext.i64 n2
  y3 = uext.i64 n3
  s1 = ishl x2, one
  s2 = ishl x3, three
  s3 = ishl y1, four
  s4 = ishl y2, five
  s5 = imul y3, k39
  o1 = iadd x1, s1
  o2 = iadd o1, s2
  o3 = iadd o2, s3
  o4 = iadd o3, s4
  o5 = iadd o4, s5
  o6 = iadd o5, x4
  o7 = iadd o6, x5
  o8 = iadd o7, x6
  return o8
block3:
  z = iconst.i64 100
  return z
}
"#;
        assert_eq!(compares_after_cse(src, &BOUND_ARGS), 5);
        // A signed fact bounds nothing unsigned: `i <s 5` holds for `i = -1`.
        // Only the two comparisons of `j` alone fold.
        assert_eq!(compares_after_cse(&src.replace("a = icmp ult i, five", "a = icmp slt i, five"), &BOUND_ARGS), 9);
        // A fact only one path into the comparison has.
        let join = r#"
func @f(i64, i64) -> i64 export {
block0(i: i64, j: i64):
  eight = iconst.i64 8
  b = icmp ult j, eight
  brif b, block1, block2
block1:
  jump block3
block2:
  jump block3
block3:
  one = iconst.i64 1
  t = ishl j, one
  sixteen = iconst.i64 16
  c = icmp ult t, sixteen
  x = uext.i64 c
  return x
}
"#;
        assert_eq!(compares_after_cse(join, &BOUND_ARGS), 2);
    }

    #[test]
    fn a_comparison_range_turned_by_a_constant_is_the_range_of_the_sum() {
        let bounds = [0, 1, 15, 16, 127, 128, 129, 240, 254, 255];
        for &known in IntCC::ALL {
            for a in bounds {
                let Some((lo, hi)) = comparison_range(known, a, 255) else { continue };
                for c in 0..=255u128 {
                    let turned = (lo.wrapping_add(c) & 255, hi.wrapping_add(c) & 255);
                    for &query in IntCC::ALL {
                        for b in bounds {
                            let Some(range) = comparison_range(query, b, 255) else { continue };
                            let actual = (0..=255).any(|y| crate::fold::icmp(known, Type::I8, y, a) && crate::fold::icmp(query, Type::I8, (y + c) & 255, b));
                            assert_eq!(ranges_overlap(turned, range, 255), actual, "{known:?} {a}, + {c}, {query:?} {b}");
                        }
                    }
                }
            }
        }
    }

    /// Runs CSE on `@f` (called by `@main` with slot addresses) and returns
    /// the loads left in it, after comparing what `@main` computes.
    fn loads_after_cse(body: &str, cases: &[[i64; 3]]) -> usize {
        let src = format!(
            r#"
decl @__forge_test_throw(i64) import
{body}
func @main(i64, i64, i64) -> i64, i64, i64 export {{
  ss0 = slot 64 align 8
block0(c: i64, x: i64, y: i64):
  p = stack_addr ss0
  q = iadd p, y
  store x, p
  store c, p+8
  store x, p+16
  store x, p+24
  store x, p+32
  r = call @f(p, q, c, x)
  a = load.i64 p
  b = load.i64 p+8
  return r, a, b
}}
"#
        );
        let before = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&before).unwrap();
        let mut after = before.clone();
        let f = after.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &before.decls, level: crate::OptLevel::O3, attrs: None };
        cse(after.bodies[f.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{}", after.body(f).unwrap()));
        let main = before.decls.func_by_name("main").unwrap();
        for c in cases {
            let args = c.map(Val::i64);
            assert_eq!(run_outcome(&before, main, &args, 2000).result.unwrap(), run_outcome(&after, main, &args, 2000).result.unwrap(), "{c:?}\n{}", after.body(f).unwrap());
        }
        let f = after.body(f).unwrap();
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count()
    }

    const JOIN_CASES: [[i64; 3]; 6] = [[0, 7, 0], [1, 7, 0], [0, 9, 8], [1, 9, 8], [2, -3, 16], [3, 5, 8]];

    #[test]
    fn dominating_load_kept_through_nested_join_to_child_only_if_disjoint() {
        for (left, loads) in [
            ("store x, p+16", 1),
            ("store x, p+8", 2),
            ("store x, q", 2),
            ("store x, p+16\n  fence seqcst", 2),
            ("store x, p+16\n  atomic_store seqcst x, p", 2),
            ("store x, p+16\n  a = atomic_load.i64 acquire p", 2),
            ("store volatile x, p+16", 2),
            ("store x, p+16\n  a = load.i64 volatile p", 3),
            ("call @clobber(p, x)", 2),
        ] {
            let body = format!(r#"
func @clobber(i64, i64) local {{
block0(p: i64, x: i64):
  store x, p+8
  return
}}
func @f(i64, i64, i64, i64) -> i64 local {{
block0(p: i64, q: i64, c: i64, x: i64):
  old = load.i64 p+8
  one = iconst.i64 1
  two = iconst.i64 2
  k = band c, one
  h = band c, two
  brif k, block1, block5
block1:
  brif h, block2, block3
block2:
  {left}
  jump block4
block3:
  store x, p+24
  jump block4
block4:
  jump block6
block5:
  store x, p+16
  jump block6
block6:
  same = icmp eq c, x
  brif same, block7, block8
block7:
  return old
block8:
  new = load.i64 p+8
  r = iadd old, new
  return r
}}
"#);
            assert_eq!(loads_after_cse(&body, &JOIN_CASES), loads, "{left}");
        }
    }

    #[test]
    fn dominating_load_not_reused_across_overwriting_backedge() {
        let body = r#"
func @f(i64, i64, i64, i64) -> i64 local {
block0(p: i64, q: i64, c: i64, x: i64):
  old = load.i64 p+8
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(c)
block1(i: i64):
  done = icmp eq i, zero
  brif done, block3, block2
block2:
  cur = load.i64 p+8
  sum = iadd old, cur
  store sum, p+8
  next = isub i, one
  jump block1(next)
block3:
  return old
}
"#;
        assert_eq!(loads_after_cse(body, &JOIN_CASES), 2);
    }

    #[test]
    fn join_load_takes_the_value_each_arm_leaves() {
        for (left, right, loads) in [
            // Both arms store the field.
            ("store x, p+8", "store c, p+8", 0),
            // One arm loads it (and keeps that load).
            ("l = load.i64 p+8\n  store l, p", "store c, p+8", 1),
            // A write that cannot reach it comes after.
            ("store x, p+8\n  store c, p+16", "store c, p+8", 0),
            // A write that can, an overlapping write, a narrower one.
            ("store x, p+8\n  store c, q", "store c, p+8", 1),
            ("store x, p+8\n  n = trunc.i8 c\n  store n, p+9", "store c, p+8", 1),
            ("n = trunc.i32 x\n  store n, p+8", "store c, p+8", 1),
            // A path without a definition gets no load.
            ("store x, p+16", "store c, p+8", 1),
            ("store volatile x, p+8", "store c, p+8", 1),
            ("store x, p+8\n  fence seqcst", "store c, p+8", 1),
        ] {
            let body = format!(
                r#"
func @f(i64, i64, i64, i64) -> i64 local {{
block0(p: i64, q: i64, c: i64, x: i64):
  one = iconst.i64 1
  k = band c, one
  brif k, block1, block2
block1:
  {left}
  jump block3
block2:
  {right}
  jump block3
block3:
  z = load.i64 p+8
  return z
}}
"#
            );
            assert_eq!(loads_after_cse(&body, &JOIN_CASES), loads, "{left} / {right}");
        }
    }

    #[test]
    fn join_load_goes_through_inner_joins_and_translates_its_address() {
        // An inner diamond that stores the same value on both sides, and
        // one that does not touch the field, with the address a parameter.
        for (inner_l, inner_r, loads) in [
            ("store x, p+8", "store x, p+8", 0),
            ("store x, p+8", "store c, p+8", 1),
            ("store x, p", "store x, p+16", 1),
        ] {
            let body = format!(
                r#"
func @f(i64, i64, i64, i64) -> i64 local {{
block0(p: i64, q: i64, c: i64, x: i64):
  one = iconst.i64 1
  two = iconst.i64 2
  k = band c, one
  h = band c, two
  brif k, block1, block5
block1:
  brif h, block2, block3
block2:
  {inner_l}
  jump block4
block3:
  {inner_r}
  jump block4
block4:
  jump block6(p)
block5:
  r = iadd p, one
  store c, r+15
  jump block6(r)
block6(a: i64):
  jump block7(a)
block7(b: i64):
  z = load.i64 b+8
  return z
}}
"#
            );
            // The store of the other arm is at p+16, the load at p+9 there.
            assert_eq!(loads_after_cse(&body, &JOIN_CASES), 1, "{inner_l}");
            let same = body.replace("store c, r+15", "store c, r+8").replace("jump block6(a)", "").replace("block6(a: i64):\n  jump block7(a)\nblock7(b: i64):", "block6(b: i64):");
            assert_eq!(loads_after_cse(&same, &JOIN_CASES), loads, "{inner_l}");
        }
    }

    #[test]
    fn join_load_is_carried_around_a_loop_only_when_the_loop_keeps_it() {
        for (latch, loads) in [
            // Stored every round: carried in a parameter.
            ("store t, p+8", 0),
            // Written through a pointer that may reach it.
            ("store t, p+8\n  store t, q", 1),
            // The value of the round before, not of this one: the store
            // comes first and the sum changes after it.
            ("store n, p+8\n  store t, p+24", 0),
        ] {
            let body = format!(
                r#"
func @f(i64, i64, i64, i64) -> i64 local {{
block0(p: i64, q: i64, c: i64, x: i64):
  zero = iconst.i64 0
  brif c, block1, block2
block1:
  store x, p+8
  jump block3(zero)
block2:
  store c, p+8
  jump block3(zero)
block3(i: i64):
  n = load.i64 p+8
  four = iconst.i64 4
  m = icmp ult i, four
  brif m, block4, block5
block4:
  one = iconst.i64 1
  j = iadd i, one
  t = iadd n, j
  {latch}
  jump block3(j)
block5:
  return n
}}
"#
            );
            assert_eq!(loads_after_cse(&body, &JOIN_CASES), loads, "{latch}");
        }
    }

    /// A loop over an iterator kept in a stack slot (`zip` before SROA):
    /// the header loads the end, which only the preheader stores. The way
    /// back from the latch crosses a three-way `if`/`else` chain whose arms
    /// all go up through the same blocks, then `selects` branches that only
    /// pick a value (`brif c, J(a), J(b)`, a clamp before if-conversion).
    /// Every path reaches the blocks above them; the end is still known
    /// (the unroller then counts the trips, #1248). A store to the end in
    /// one arm keeps the load.
    #[test]
    fn join_load_reaches_through_diamonds_that_share_their_blocks() {
        for selects in 0..4 {
            for (arm, loads) in [("", 0), ("store j, s+8", 1)] {
                let mut sel = String::new();
                for k in 0..selects {
                    let n = 20 + k;
                    sel += &format!(
                        "  c{k} = icmp ult x, w{k}\n  brif c{k}, block{n}(x), block{n}(w{k})\nblock{n}(w{}: i64):\n",
                        k + 1
                    );
                }
                let body = format!(
                    r#"
func @f(i64, i64, i64, i64) -> i64 local {{
  ss0 = slot 16 align 8
block0(p: i64, q: i64, c: i64, x: i64):
  s = stack_addr ss0
  zero = iconst.i64 0
  three = iconst.i64 3
  store zero, s
  store three, s+8
  jump block1(zero)
block1(acc: i64):
  i = load.i64 s
  e = load.i64 s+8
  m = icmp ult i, e
  brif m, block2, block13
block2:
  one = iconst.i64 1
  j = iadd i, one
  store j, s
  jump block3
block3:
  a3 = iadd acc, j
  jump block4
block4:
  a4 = imul a3, three
  jump block5
block5:
  a5 = bxor a4, x
  jump block6
block6:
  a6 = iadd a5, c
  t6 = icmp ult a6, x
  brif t6, block7, block8
block7:
  {arm}
  jump block11(a6)
block8:
  t8 = icmp ult c, a6
  brif t8, block9, block10
block9:
  jump block11(c)
block10:
  jump block11(zero)
block11(w0: i64):
{sel}  t = iadd acc, w{selects}
  jump block1(t)
block13:
  return acc
}}
"#
                );
                assert_eq!(loads_after_cse(&body, &JOIN_CASES), loads, "{selects} selects, arm `{arm}`");
            }
        }
    }

    /// The loop is left with what `block6` stored or with what was there
    /// before it. What a join inside of the loop was found to hold assumed
    /// what its header holds, which is not to be used after the header is
    /// done: the way around `block6` would be forgotten.
    #[test]
    fn join_load_forgets_what_was_found_inside_a_loop_header() {
        for (l, r) in [("block5", "block2"), ("block2", "block5")] {
            for (j, k) in [("block3", "block6"), ("block6", "block3")] {
                for (m, n) in [("block8", "block5"), ("block5", "block8")] {
                    let body = format!(
                        r#"
func @f(i64, i64, i64, i64) -> i64 local {{
  ss0 = slot 16 align 8
block0(p: i64, q: i64, c: i64, x: i64):
  s = stack_addr ss0
  zero = iconst.i64 0
  one = iconst.i64 1
  five = iconst.i64 5
  seven = iconst.i64 7
  store five, s
  jump block1(c)
block1(i: i64):
  store i, s+8
  odd = band i, one
  brif odd, {l}, {r}
block2:
  t2 = icmp eq x, seven
  brif t2, {j}, {k}
block3:
  t3 = icmp sgt i, seven
  brif t3, {m}, {n}
block5:
  i1 = isub i, one
  t5 = icmp sgt i, zero
  brif t5, block1(i1), block7
block6:
  store seven, s
  jump block7
block7:
  jump block8
block8:
  e = load.i64 s
  return e
}}
"#
                    );
                    let cases = [[-1, 7, 0], [-1, 9, 0], [0, 7, 0], [0, 9, 0], [1, 7, 0], [1, 9, 0], [8, 7, 0], [9, 9, 0]];
                    assert_eq!(loads_after_cse(&body, &cases), 1, "{l} {r} / {j} {k} / {m} {n}");
                }
            }
        }
    }

    /// A block reached inside an open loop header must not be cached for
    /// another join: caching an open result would drop the loop-entry value
    /// (`c`) and forward the side-arm value (`x`) across `block6`.
    #[test]
    fn join_load_cache_does_not_leak_open_loop_header_result() {
        let body = r#"
func @f(i64, i64, i64, i64) -> i64 local {
block0(p: i64, q: i64, c: i64, x: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  store three, p+48
  store c, p+16
  is_zero = icmp eq c, zero
  brif is_zero, block5, block1
block1:
  is_one = icmp eq c, one
  brif is_one, block3, block2
block2:
  f0 = load.i64 p+48
  fuel = isub f0, one
  store fuel, p+48
  more = icmp sgt fuel, zero
  brif more, block1, block4
block3:
  jump block6
block5:
  store x, p+16
  jump block4
block4:
  jump block6
block6:
  e = load.i64 p+16
  return e
}
"#;
        // `c` and `x` reach `block6` on different arms, so `e` stays a load
        // (alongside the loop counter load in `block2`) and interpreter output
        // matches before and after CSE across all `JOIN_CASES`.
        assert_eq!(loads_after_cse(body, &JOIN_CASES), 2);
    }

    #[test]
    fn join_load_after_a_loop_does_not_take_a_value_of_an_earlier_round() {
        // `old` is stored, then the header makes another `i`: at the exit
        // the field holds the one of the round before.
        let body = r#"
func @f(i64, i64, i64, i64) -> i64 local {
block0(p: i64, q: i64, c: i64, x: i64):
  zero = iconst.i64 0
  store zero, p+8
  jump block1(zero)
block1(i: i64):
  one = iconst.i64 1
  three = iconst.i64 3
  j = iadd i, one
  m = icmp ult i, three
  brif m, block2, block3
block2:
  store i, p+8
  jump block1(j)
block3:
  brif c, block4, block5
block4:
  store x, p
  jump block6
block5:
  jump block6
block6:
  z = load.i64 p+8
  return z
}
"#;
        loads_after_cse(body, &JOIN_CASES);
    }

    #[test]
    fn join_load_does_not_cross_an_unwind_edge() {
        // The callee may have written the field before it threw; on the
        // normal edge the store after the call is what counts.
        let body = r#"
func @g(i64, i64) local noinline {
block0(p: i64, c: i64):
  store c, p+8
  brif c, block1, block2
block1:
  call @__forge_test_throw(c)
  trap 1
block2:
  return
}
func @f(i64, i64, i64, i64) -> i64 local {
block0(p: i64, q: i64, c: i64, x: i64):
  store x, p+8
  call @g(p, c)
  invoke block1, catch block2
block1:
  store x, p+8
  jump block3
block2: cold
  e = landingpad
  jump block3
block3:
  z = load.i64 p+8
  return z
}
"#;
        assert_eq!(loads_after_cse(body, &JOIN_CASES), 1);
    }

    #[test]
    fn header_load_skips_stale_predecessor_after_branch_fold() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(p: i64, c: i64):
  zero = iconst.i64 0
  brif c, block1, block4
block4:
  jump block3(zero)
block1:
  brif c, block2, block3(zero)
block2:
  return zero
block3(i: i64):
  v = load.i64 p
  one = iconst.i64 1
  j = iadd i, one
  two = iconst.i64 2
  done = icmp uge j, two
  brif done, block6, block5
block5:
  store j, p
  jump block3(j)
block6:
  return v
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let a = run_outcome(&orig, id, &[Val::i64(0), Val::i64(1)], 200);
        let b = run_outcome(&m, id, &[Val::i64(0), Val::i64(1)], 200);
        forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("{e}\n{m}"));
    }

    #[test]
    fn merge_load_skips_stale_predecessor_after_branch_fold() {
        let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(q: i64, c: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  p = stack_addr ss0
  store c, p
  brif c, block1, block4
block4:
  store one, p
  jump block3
block1:
  store c, q
  brif c, block2, block3
block2:
  return zero
block3:
  v = load.i64 p
  return v
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let b1 = f.layout[2];
        assert!(
            !f.block_insts(b1).iter().any(|&i| matches!(f.inst(i), InstData::Load { .. })),
            "{f}"
        );
        for c in [0, 1] {
            let a = run_outcome(&orig, id, &[Val::i64(0), Val::i64(c)], 200);
            let b = run_outcome(&m, id, &[Val::i64(0), Val::i64(c)], 200);
            forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("c={c}: {e}\n{m}"));
        }
    }

    #[test]
    fn cross_width_upper_bound_does_not_prove_add_no_overflow() {
        let wide_src = r#"
func @f(i32, i64) -> i8, i8 export {
block0(x: i32, y: i64):
  zero = iconst.i8 0
  wx = uext.i64 x
  c = icmp ult wx, y
  brif c, block1, block2
block1:
  one = iconst.i32 1
  sum, ov = uadd_overflow x, one
  lt = icmp ult x, sum
  return ov, lt
block2:
  return zero, zero
}
"#;
        let orig = forge_ir::parse::parse_module(wide_src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        for (x, y) in [(u32::MAX, 1i64 << 32), (u32::MAX - 1, 1i64 << 32), (0, 0)] {
            let args = [Val::new(Type::I32, x as u128), Val::i64(y)];
            let a = run_outcome(&orig, id, &args, 200);
            let b = run_outcome(&m, id, &args, 200);
            forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("x={x}, y={y}: {e}\n{m}"));
        }

        let same_src = r#"
func @f(i32, i32) -> i8, i8 export {
block0(x: i32, y: i32):
  zero = iconst.i8 0
  c = icmp ult x, y
  brif c, block1, block2
block1:
  one = iconst.i32 1
  sum, ov = uadd_overflow x, one
  lt = icmp ult x, sum
  return ov, lt
block2:
  return zero, zero
}
"#;
        let orig = forge_ir::parse::parse_module(same_src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let term = f.terminator(f.layout[1]).unwrap();
        let InstData::Return { args } = *f.inst(term) else { panic!("{f}") };
        let folded: Vec<_> = f.list(args).iter().map(|&v| iconst_of(f, v).map(|(_, k)| k)).collect();
        assert_eq!(folded, vec![Some(0), Some(1)], "{f}");
        for (x, y) in [(0, 1), (u32::MAX - 1, u32::MAX), (u32::MAX, u32::MAX)] {
            let args = [Val::new(Type::I32, x as u128), Val::new(Type::I32, y as u128)];
            let a = run_outcome(&orig, id, &args, 200);
            let b = run_outcome(&m, id, &args, 200);
            forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("x={x}, y={y}: {e}\n{m}"));
        }
    }

    #[test]
    fn cse_eliminates_duplicate_vec_header_loads_and_bounds_check_before_late_capture() {
        // Models `RegAllocator::try_alloc_free`: `self` is `noalias`, `self.pieces`
        // (ptr at +0x398, len at +0x3a0) is indexed and written through its heap
        // buffer, then indexed again before a later/cold capturing call on `self`.
        let src = r#"
decl @panic_bounds() import noreturn
decl @assign(i64) import
func @f(i64, i64) -> i64 export {
  noalias_args 0
block0(self_p: i64, idx: i64):
  ptr1 = load.i64 self_p+920
  len1 = load.i64 self_p+928
  ok1 = icmp ult idx, len1
  brif ok1, block1, block_panic1
block_panic1:
  call @panic_bounds()
  trap 0
block1:
  k6 = iconst.i64 6
  off = ishl idx, k6
  elem1 = iadd ptr1, off
  z = iconst.i32 0
  store z, elem1+36
  ptr2 = load.i64 self_p+920
  len2 = load.i64 self_p+928
  ok2 = icmp ult idx, len2
  brif ok2, block2, block_panic2
block_panic2:
  call @panic_bounds()
  trap 0
block2:
  elem2 = iadd ptr2, off
  val = load.i64 elem2
  call @assign(self_p)
  r = iadd val, len2
  return r
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(f, &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let text = forge_ir::print::function_to_string(f, Some(&m.decls));
        // Duplicate loads of self_p+920 and self_p+928 and the duplicate bounds
        // compare are eliminated (folded to `iconst.i8 1`).
        assert_eq!(text.matches("load.i64 v0+920").count(), 1, "{text}");
        assert_eq!(text.matches("load.i64 v0+928").count(), 1, "{text}");
        assert_eq!(text.matches("icmp ult").count(), 1, "{text}");

        // Without `noalias`, the store through `elem1` may clobber `self_p`'s
        // header, so both reloads and both bounds checks must stay.
        let mut m_plain = forge_ir::parse::parse_module(&src.replace("  noalias_args 0\n", "")).unwrap();
        let id_p = m_plain.decls.func_by_name("f").unwrap();
        let fp = m_plain.bodies[id_p.index()].as_mut().unwrap();
        let cx_p = PassCtx { decls: &m_plain.decls, level: crate::OptLevel::O3, attrs: None };
        cse(fp, &cx_p);
        forge_ir::verify::verify_module(&m_plain).unwrap();
        let text_p = forge_ir::print::function_to_string(m_plain.body(id_p).unwrap(), Some(&m_plain.decls));
        assert_eq!(text_p.matches("load.i64 v0+920").count(), 2, "{text_p}");
        assert_eq!(text_p.matches("load.i64 v0+928").count(), 2, "{text_p}");
        assert_eq!(text_p.matches("icmp ult").count(), 2, "{text_p}");
    }

    #[test]
    fn cse_keeps_noalias_len_across_buffer_memset_before_late_capture() {
        let src = r#"
decl @grow(i64) import
func @f(i64, i8) -> i64 export {
  noalias_args 0
block0(self_p: i64, byte: i8):
  ptr = load.i64 self_p+8
  len1 = load.i64 self_p+16
  memset ptr, byte, len1
  len2 = load.i64 self_p+16
  brif byte, block1, block2
block1:
  call @grow(self_p)
  jump block2
block2:
  return len2
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(f, &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("load.i64 v0+16").count(), 1, "{text}");
    }

    #[test]
    fn cse_preserves_reload_when_noalias_escapes_in_loop_or_before_load() {
        // Soundness: `self_p` is stored into `g` inside the loop, so on the
        // next iteration `ptr = load g` points to `self_p` and `store 99, ptr`
        // overwrites `self_p`! CSE MUST NOT forward `v1` to `v2`.
        let src = r#"
func @loop_escape(i64, i64, i64) -> i64 local {
  noalias_args 0
block0(self_p: i64, g: i64, n: i64):
  jump block1(n)
block1(i: i64):
  ptr = load.i64 g
  v1 = load.i64 self_p
  k99 = iconst.i64 99
  store k99, ptr
  v2 = load.i64 self_p
  store self_p, g
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(next), block2
block2:
  return v2
}
func @main() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
  ss2 = slot 8 align 8
block0:
  p = stack_addr ss0
  g = stack_addr ss1
  dummy = stack_addr ss2
  k7 = iconst.i64 7
  store k7, p
  store dummy, g
  k2 = iconst.i64 2
  r = call @loop_escape(p, g, k2)
  return r
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("loop_escape").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let main_id = m.decls.func_by_name("main").unwrap();
        let a = run_outcome(&orig, main_id, &[], 500);
        let b = run_outcome(&m, main_id, &[], 500);
        forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("{e}\n{m}"));
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("load.i64 v0").count(), 2, "{text}");
    }

    #[test]
    fn cse_eliminates_slot_reload_in_loop_when_slot_escapes_after_loop() {
        let src = r#"
decl @escape(i64) import
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(q: i64, n: i64):
  p = stack_addr ss0
  store n, p
  jump block1(n)
block1(i: i64):
  x = load.i64 p
  store x, q
  y = load.i64 p
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(next), block2
block2:
  call @escape(p)
  return y
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(f, &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("load.i64").count(), 0, "{text}");
    }

    #[test]
    fn cse_propagates_bounded_conditional_increments_and_eliminates_array_bounds_checks() {
        use forge_interp::{check_refines, run_outcome};
        // 8 conditional increments via acyclic CFG diamonds (`c = 0; if cond_k { c += 1 }`),
        // followed by a loop `for j in 0..c` with `j < 8` bounds check.
        // Both `c7 < 8` (pre-increment) and `j < 8` (loop body) fold to true;
        // `c8 < 8` (post-8th-increment) must NOT fold because `c8` can equal 8!
        let mut src = String::from("func @f(i8, i8, i8, i8, i8, i8, i8, i8) -> i64, i8 export {\nblock0(p0: i8, p1: i8, p2: i8, p3: i8, p4: i8, p5: i8, p6: i8, p7: i8):\n  c0 = iconst.i64 0\n  one = iconst.i64 1\n  k8 = iconst.i64 8\n  brif p0, block1, block2(c0)\n");
        for k in 0..8 {
            let cur = format!("c{k}");
            let inc_b = 2 * k + 1;
            let join_b = 2 * k + 2;
            src.push_str(&format!("block{inc_b}:\n  incv{k} = iadd {cur}, one\n  jump block{join_b}(incv{k})\n"));
            if k + 1 < 8 {
                let next_inc = 2 * (k + 1) + 1;
                let next_join = 2 * (k + 1) + 2;
                src.push_str(&format!(
                    "block{join_b}(c{}: i64):\n  brif p{}, block{next_inc}, block{next_join}(c{})\n",
                    k + 1,
                    k + 1,
                    k + 1
                ));
            }
        }
        src.push_str(
            "block16(c8: i64):\n  maybe_lt8 = icmp ult c8, k8\n  le8 = icmp ule c8, k8\n  brif le8, block17, block21\n\
             block17:\n  jump block18(c0, c0)\n\
             block18(j: i64, acc: i64):\n  in_c = icmp ult j, c8\n  brif in_c, block19, block22\n\
             block19:\n  bc = icmp ult j, k8\n  brif bc, block20, block21\n\
             block20:\n  nacc = iadd acc, j\n  nj = iadd j, one\n  jump block18(nj, nacc)\n\
             block21:\n  trap 1\n\
             block22:\n  return acc, maybe_lt8\n}\n",
        );
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // `c8 <= 8` and `j < 8` both folded; `c8 < 8` and `j < c8` stay.
        assert!(!text.contains("icmp ule"), "c8 <= 8 should fold:\n{text}");
        assert_eq!(text.matches("icmp ").count(), 2, "only `c8 < 8` and `j < c8` should remain:\n{text}");
        for mask_bits in [0u8, 1, 0b10101010, 0xfe, 0xff] {
            let args: Vec<forge_interp::Val> = (0..8).map(|b| forge_interp::Val::i8(((mask_bits >> b) & 1) as i8)).collect();
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    #[test]
    fn cse_dominator_bridge_eliminates_repeated_signed_and_unsigned_range_checks() {
        use forge_interp::{check_refines, run_outcome};
        // After checking `x ult w` (where `w >= 0`), dominated checks `x >= 0`,
        // `x < w`, and repeated `x ult w` all fold to true.
        let src = r#"
func @f(i64, i32) -> i8 export {
block0(x: i64, w32: i32):
  w = uext.i64 w32
  c1 = icmp ult x, w
  brif c1, block1, block2
block1:
  z = iconst.i64 0
  sge0 = icmp sge x, z
  sltw = icmp slt x, w
  ultw = icmp ult x, w
  a = band sge0, sltw
  b = band a, ultw
  return b
block2:
  k0 = iconst.i8 0
  return k0
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(cse(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("icmp ").count(), 1, "all dominated checks should fold:\n{text}");
        for x in [-1i64, 0, 1, 5, 10] {
            for w in [0u32, 1, 5, 10] {
                let args = [forge_interp::Val::i64(x), forge_interp::Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn cse_propagates_nonnull_slice_iterator_pointer_and_deref_args() {
        // Positive: entry `deref_args 0 8` enters a loop whose back-edge passes
        // `nonnull(ptr + 8)`. Null check inside the loop folds to false.
        let pos = r#"
func @f(i64, i64) -> i64 export {
  deref_args 0 8
block0(ptr0: i64, end: i64):
  z = iconst.i64 0
  jump block1(ptr0, z)
block1(ptr: i64, acc: i64):
  done = icmp eq ptr, end
  brif done, block3, block2
block2:
  is_null = icmp eq ptr, z
  brif is_null, block4, block5
block5:
  k8 = iconst.i64 8
  next_raw = iadd ptr, k8
  next = nonnull.i64 next_raw
  nacc = iadd acc, ptr
  jump block1(next, nacc)
block4:
  trap 1
block3:
  return acc
}
"#;
        let mut m = forge_ir::parse::parse_module(pos).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(cse(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("icmp eq").count(), 1, "null check on NonNull loop ptr should fold:\n{text}");

        // Negative: without `nonnull` on the back-edge `next_raw`, wrapping could hit 0 -> keep check!
        let neg = pos.replace("  next = nonnull.i64 next_raw\n", "  next = iadd ptr, k8\n").replace("  next_raw = iadd ptr, k8\n", "");
        let mut m2 = forge_ir::parse::parse_module(&neg).unwrap();
        forge_ir::verify::verify_module(&m2).unwrap();
        let id2 = m2.decls.func_by_name("f").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O2, attrs: None };
        cse(m2.bodies[id2.index()].as_mut().unwrap(), &cx2);
        let text2 = forge_ir::print::function_to_string(m2.body(id2).unwrap(), Some(&m2.decls));
        assert_eq!(text2.matches("icmp eq").count(), 2, "must not fold without nonnull back-edge:\n{text2}");
    }

    #[test]
    fn cse_does_not_infer_arg_nonnull_from_speculatively_hoisted_nonnull() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Counterexample 1: LICM hoists pure `nonnull(p)` out of a loop with
        // `if p == 0 { s += 1 } else { s += nonnull(p) }`. `f(0, 3)` must return 3.
        let licm_src = r#"
func @f(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, s: i64):
  done = icmp uge i, n
  brif done, block5, block2
block2:
  is_null = icmp eq p, z
  brif is_null, block3, block4
block3:
  one = iconst.i64 1
  s1 = iadd s, one
  jump block6(s1)
block4:
  nn = nonnull.i64 p
  s2 = iadd s, nn
  jump block6(s2)
block6(sn: i64):
  one2 = iconst.i64 1
  ni = iadd i, one2
  jump block1(ni, sn)
block5:
  return s
}
"#;
        let orig = forge_ir::parse::parse_module(licm_src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        assert_eq!(run_outcome(&orig, id, &[Val::i64(0), Val::i64(3)], 500).result, Ok(vec![Val::i64(3)]));
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut m = orig.clone();
            crate::optimize_module(&mut m, level);
            forge_ir::verify::verify_module(&m).unwrap();
            for (p, n) in [(0, 3), (5, 3), (0, 0)] {
                let args = [Val::i64(p), Val::i64(n)];
                let a = run_outcome(&orig, id, &args, 500);
                let b = run_outcome(&m, id, &args, 500);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("{level:?} f({p}, {n}): {e}\n{m}"));
            }
        }
        {
            let mut m = orig.clone();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            crate::run_passes(&["licm", "cse"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            forge_ir::verify::verify_module(&m).unwrap();
            assert_eq!(run_outcome(&m, id, &[Val::i64(0), Val::i64(3)], 500).result, Ok(vec![Val::i64(3)]));
        }

        // Counterexample 2: `ifconv` hoists pure `nonnull(p)` out of the first
        // `p == 0` diamond before a second `p == 0` check. `f(0)` must return 107.
        let ifconv_src = r#"
func @f(i64) -> i64 export {
block0(p: i64):
  z = iconst.i64 0
  c1 = icmp eq p, z
  brif c1, block1, block2
block1:
  k7 = iconst.i64 7
  jump block3(k7)
block2:
  nn = nonnull.i64 p
  jump block3(nn)
block3(a: i64):
  c2 = icmp eq p, z
  brif c2, block4, block5
block4:
  k100 = iconst.i64 100
  r1 = iadd a, k100
  return r1
block5:
  return a
}
"#;
        let orig2 = forge_ir::parse::parse_module(ifconv_src).unwrap();
        forge_ir::verify::verify_module(&orig2).unwrap();
        let id2 = orig2.decls.func_by_name("f").unwrap();
        assert_eq!(run_outcome(&orig2, id2, &[Val::i64(0)], 500).result, Ok(vec![Val::i64(107)]));
        {
            let mut m = orig2.clone();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            crate::run_passes(&["ifconv", "cse"], m.bodies[id2.index()].as_mut().unwrap(), &cx);
            forge_ir::verify::verify_module(&m).unwrap();
            assert_eq!(run_outcome(&m, id2, &[Val::i64(0)], 500).result, Ok(vec![Val::i64(107)]));
            assert_eq!(run_outcome(&m, id2, &[Val::i64(5)], 500).result, Ok(vec![Val::i64(5)]));
        }
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut m = orig2.clone();
            crate::optimize_module(&mut m, level);
            forge_ir::verify::verify_module(&m).unwrap();
            for p in [0, 5] {
                let args = [Val::i64(p)];
                let a = run_outcome(&orig2, id2, &args, 500);
                let b = run_outcome(&m, id2, &args, 500);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("{level:?} f({p}): {e}\n{m}"));
            }
        }
    }

    #[test]
    fn offset_order_proves_non_wrapping_and_wrapping_bounds() {
        use forge_interp::{Val, check_refines, run_outcome};

        // When `y = base + 3`, `y >=u 3` proves `base + 3` did not wrap (`base <u y`),
        // so `y <=u len` implies `base <u len`. On the else arm (`y <u 3`), `base + 3`
        // wrapped (`y <u base`), so `base <u y` must fold to false, not true.
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(base: i64, len: i64):
  k = iconst.i64 3
  y = iadd base, k
  nowrap = icmp uge y, k
  brif nowrap, block1, block4
block1:
  in_len = icmp ule y, len
  brif in_len, block2, block3
block2:
  chk = icmp ult base, len
  r = uext.i64 chk
  return r
block3:
  z = iconst.i64 0
  return z
block4:
  wrapped_chk = icmp ult base, y
  r2 = uext.i64 wrapped_chk
  return r2
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["cse", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("icmp ult"), "both derived checks should fold:\n{ir}");
        for (base, len) in [(0u64, 5), (2, 5), (3, 5), (u64::MAX - 2, u64::MAX), (u64::MAX - 1, 10), (u64::MAX, 0)] {
            let args = [Val::u64(base), Val::u64(len)];
            let a = run_outcome(&orig, id, &args, 500);
            let b = run_outcome(&m, id, &args, 500);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("f({base:#x}, {len:#x}): {e}\n{ir}"));
        }
    }

    #[test]
    fn pure_math_libcalls_cse_only_when_sound() {
        let cases: &[(&str, &str, usize)] = &[
            (
                "single block same arg deduplicates",
                r#"
decl @tanf(f32) -> f32 import nounwind
func @f(f32, i64) -> f32 export {
  noalias_args 1
block0(x: f32, p: i64):
  a = call @tanf(x)
  store notrap a, p
  b = call @tanf(x)
  s = fadd a, b
  return s
}
"#,
                1,
            ),
            (
                "diamond without intervening calls deduplicates",
                r#"
decl @tanf(f32) -> f32 import nounwind
func @f(f32, i8) -> f32 export {
block0(x: f32, c: i8):
  a = call @tanf(x)
  brif c, block1, block2
block1:
  k1 = fconst.f32 0x3f800000
  y1 = fadd a, k1
  jump block3(y1)
block2:
  jump block3(a)
block3(acc: f32):
  b = call @tanf(x)
  s = fadd acc, b
  return s
}
"#,
                1,
            ),
            (
                "intervening external call blocks deduplication",
                r#"
decl @tanf(f32) -> f32 import nounwind
decl @bar() import nounwind
func @f(f32) -> f32 export {
block0(x: f32):
  a = call @tanf(x)
  call @bar()
  b = call @tanf(x)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
            (
                "diamond arm with external call blocks deduplication",
                r#"
decl @tanf(f32) -> f32 import nounwind
decl @bar() import nounwind
func @f(f32, i8) -> f32 export {
block0(x: f32, c: i8):
  a = call @tanf(x)
  brif c, block1, block2
block1:
  call @bar()
  jump block2
block2:
  b = call @tanf(x)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
            (
                "intervening fence blocks deduplication",
                r#"
decl @tanf(f32) -> f32 import nounwind
func @f(f32) -> f32 export {
block0(x: f32):
  a = call @tanf(x)
  fence seqcst
  b = call @tanf(x)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
            (
                "errno accessor in function disables math call cse",
                r#"
decl @tanf(f32) -> f32 import nounwind
decl @__errno_location() -> i64 import nounwind
func @f(f32) -> f32 export {
block0(x: f32):
  ep = call @__errno_location()
  a = call @tanf(x)
  z = iconst.i32 0
  store z, ep
  b = call @tanf(x)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
            (
                "different arguments stay distinct",
                r#"
decl @tanf(f32) -> f32 import nounwind
func @f(f32, f32) -> f32 export {
block0(x: f32, y: f32):
  a = call @tanf(x)
  b = call @tanf(y)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
            (
                "non-nounwind import is not cse'd",
                r#"
unwind
decl @tanf(f32) -> f32 import
func @f(f32) -> f32 export {
block0(x: f32):
  a = call @tanf(x)
  b = call @tanf(x)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
            (
                "wrong signature import is not cse'd",
                r#"
decl @tanf(f32, f32) -> f32 import nounwind
func @f(f32) -> f32 export {
block0(x: f32):
  a = call @tanf(x, x)
  b = call @tanf(x, x)
  s = fadd a, b
  return s
}
"#,
                2,
            ),
        ];

        for &(name, src, expect_calls) in cases {
            let mut m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            forge_ir::verify::verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            crate::run_passes(&["cse", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            let tanf_calls = f
                .layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == "tanf"))
                .count();
            assert_eq!(tanf_calls, expect_calls, "{name}:\n{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        }
    }

    #[test]
    fn issue_1275_iter_mut_length_fold_preserves_noalias_and_cses_tanf() {
        let src = r#"
decl @tanf(f32) -> f32 import nounwind
func @f(i64) -> f32 export {
  deref_args 0 32
  noalias_args 0
block0(v: i64):
  nn0 = nonnull.i64 v
  c8 = iconst.i64 8
  c16 = iconst.i64 16
  c2 = iconst.i64 2
  p1 = iadd nn0, c8
  nn1 = nonnull.i64 p1
  p2 = iadd c16, nn0
  len_bytes = isub p2, nn1
  len = ushr len_bytes, c2
  ok = icmp ugt len, c2
  brif ok, block2, block1
block1:
  e0 = load.f32 notrap v+24
  g0 = call @tanf(e0)
  store notrap g0, v
  e1 = load.f32 notrap v+24
  g1 = call @tanf(e1)
  store notrap g1, v+4
  s = fadd g0, g1
  return s
block2:
  z = fconst.f32 0x0
  return z
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        let loads = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count();
        let calls = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count();
        assert_eq!(loads, 1, "expected 1 load of v+24:\n{ir}");
        assert_eq!(calls, 1, "expected 1 tanf call:\n{ir}");
        assert!(!ir.contains("isub"), "same-base isub should fold:\n{ir}");
    }

    #[test]
    fn issue_1286_captured_noalias_aggregate_forwards_load_and_cses_tanf() {
        // Positive 1: `black_box(&s.clock)` captures `noalias` `s` and a loaded
        // branch leaks it; `v = s + vi * 40` with `vi < 16` stays inside
        // `deref_args 0 648`, so `v+32` forwards across `@tanf` and the second
        // `@tanf` is CSE'd.
        let black_box_src = r#"
decl @tanf(f32) -> f32 import nounwind
func @f(i64, i64) -> f32 export {
  deref_args 0 648
  noalias_args 0
  ss0 = slot 8 align 8
block0(s: i64, vi: i64):
  k640 = iconst.i64 640
  clk = iadd s, k640
  sp = stack_addr ss0
  store notrap stack clk, sp
  _bb = load.i64 volatile sp
  k16 = iconst.i64 16
  lt = icmp ult vi, k16
  brif lt, block1, block3
block1:
  k40 = iconst.i64 40
  off = imul vi, k40
  v = iadd s, off
  stage = load.i8 notrap v+37
  brif stage, block2, block3
block2:
  e0 = load.f32 notrap v+32
  g0 = call @tanf(e0)
  store notrap g0, v+16
  e1 = load.f32 notrap v+32
  g1 = call @tanf(e1)
  store notrap g1, v+20
  s0 = fadd g0, g1
  return s0
block3:
  fz = fconst.f32 0x0
  return fz
}
"#;
        // Positive 2: out-of-line capturing call `start_out_of_line(s)` before the voice access.
        let out_of_line_src = format!(
            "decl @start_out_of_line(i64) import\n{}",
            black_box_src.replace(
                "  k640 = iconst.i64 640\n  clk = iadd s, k640\n  sp = stack_addr ss0\n  store notrap stack clk, sp\n  _bb = load.i64 volatile sp\n",
                "  call @start_out_of_line(s)\n",
            )
        );
        for (label, src) in [("black_box", black_box_src), ("out_of_line", out_of_line_src.as_str())] {
            let mut m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            crate::optimize_module(&mut m, crate::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.body(id).unwrap();
            let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
            let tanf_calls = f
                .layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == "tanf"))
                .count();
            assert_eq!(tanf_calls, 1, "{label}: expected 1 tanf call:\n{ir}");
        }

        // Negative 1: an opaque call between the two loads of a captured
        // `noalias` object MUST clobber `v+32` and keep both loads and `tanf` calls.
        let opaque_between = format!(
            "decl @opaque() import\n{}",
            black_box_src.replace("  store notrap g0, v+16\n", "  store notrap g0, v+16\n  call @opaque()\n")
        );
        let mut m_op = forge_ir::parse::parse_module(&opaque_between).unwrap();
        forge_ir::verify::verify_module(&m_op).unwrap();
        crate::optimize_module(&mut m_op, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m_op).unwrap();
        let f_op = m_op.body(m_op.decls.func_by_name("f").unwrap()).unwrap();
        let op_tanf = f_op
            .layout_insts()
            .filter(|&(_, i)| matches!(*f_op.inst(i), InstData::Call { callee, .. } if m_op.decls.func(callee).name == "tanf"))
            .count();
        assert_eq!(op_tanf, 2, "opaque call must clobber captured noalias load:\n{}", forge_ir::print::function_to_string(f_op, Some(&m_op.decls)));

        // Negative 2: out-of-bounds dynamic index (`vi < 17` => `16 * 40 + 32 + 4 > 648`)
        // on a captured + leaked `noalias` aggregate must NOT forward across `@tanf`.
        let oob_src = black_box_src.replace("k16 = iconst.i64 16", "k16 = iconst.i64 17");
        let mut m_oob = forge_ir::parse::parse_module(&oob_src).unwrap();
        forge_ir::verify::verify_module(&m_oob).unwrap();
        crate::optimize_module(&mut m_oob, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m_oob).unwrap();
        let f_oob = m_oob.body(m_oob.decls.func_by_name("f").unwrap()).unwrap();
        let oob_tanf = f_oob
            .layout_insts()
            .filter(|&(_, i)| matches!(*f_oob.inst(i), InstData::Call { callee, .. } if m_oob.decls.func(callee).name == "tanf"))
            .count();
        assert_eq!(oob_tanf, 2, "out-of-bounds dynamic index must not forward across tanf:\n{}", forge_ir::print::function_to_string(f_oob, Some(&m_oob.decls)));

        // Negative 3: raw non-`noalias` pointer may alias TLS `errno`, so a store
        // before `@logf` must NOT forward to a load after `@logf`.
        let raw_errno = r#"
decl @logf(f32) -> f32 import nounwind
func @f(i64, f32) -> i32 export {
block0(ep: i64, x: f32):
  z = iconst.i32 0
  store z, ep
  _y = call @logf(x)
  err = load.i32 ep
  return err
}
"#;
        let mut m_err = forge_ir::parse::parse_module(raw_errno).unwrap();
        forge_ir::verify::verify_module(&m_err).unwrap();
        crate::optimize_module(&mut m_err, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m_err).unwrap();
        let f_err = m_err.body(m_err.decls.func_by_name("f").unwrap()).unwrap();
        let err_loads = f_err.layout_insts().filter(|&(_, i)| matches!(f_err.inst(i), InstData::Load { .. })).count();
        assert_eq!(err_loads, 1, "raw pointer load must survive logf (may alias errno):\n{}", forge_ir::print::function_to_string(f_err, Some(&m_err.decls)));
    }

    #[test]
    fn cse_propagates_nonnull_through_select_backedge() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Positive: `deref_args 0 64` enters a loop whose back-edge selects
        // between `nonnull(...)` and the loop param itself. Both the param and
        // the `select` result are nonzero, so `brif selected` folds.
        let pos = r#"
func @f(i64, i64) -> i64 export {
  deref_args 0 64
block0(p0: i64, n: i64):
  k0 = iconst.i64 0
  k1 = iconst.i64 1
  k8 = iconst.i64 8
  jump block1(k0, p0)
block1(i: i64, best: i64):
  off = imul i, k8
  cand_raw = iadd p0, off
  cand = nonnull.i64 cand_raw
  take = icmp ult i, k1
  sel = select take, cand, best
  ni = iadd i, k1
  done = icmp uge ni, n
  brif done, block2, block1(ni, sel)
block2:
  brif sel, block3, block4
block3:
  return k1
block4:
  return k0
}
"#;
        let orig = forge_ir::parse::parse_module(pos).unwrap();
        let mut m = orig.clone();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("brif ").count(), 1, "exit brif on nonzero select should fold:\n{text}");
        for n in [1i64, 2, 4] {
            let args = [Val::i64(0x1000), Val::i64(n)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Negative: when the selected candidate can be zero, `brif sel` must stay.
        let neg = pos.replace("  cand = nonnull.i64 cand_raw\n", "  cand = iconst.i64 0\n");
        let orig_neg = forge_ir::parse::parse_module(&neg).unwrap();
        let mut m_neg = orig_neg.clone();
        let id_neg = m_neg.decls.func_by_name("f").unwrap();
        let cx_neg = PassCtx { decls: &m_neg.decls, level: crate::OptLevel::O3, attrs: None };
        cse(m_neg.bodies[id_neg.index()].as_mut().unwrap(), &cx_neg);
        forge_ir::verify::verify_module(&m_neg).unwrap();
        let text_neg = forge_ir::print::function_to_string(m_neg.body(id_neg).unwrap(), Some(&m_neg.decls));
        assert_eq!(text_neg.matches("brif ").count(), 2, "nullable select arm must keep exit brif:\n{text_neg}");
        for n in [1i64, 2, 4] {
            let args = [Val::i64(0x1000), Val::i64(n)];
            check_refines(&run_outcome(&orig_neg, id_neg, &args, 500), &run_outcome(&m_neg, id_neg, &args, 500)).unwrap();
        }
    }

    #[test]
    fn forward_pieces_handles_f32_and_f64_loads_and_stores() {
        // 1. `store.i64 -> load.f32` at +0 and +4 forwards without reloading memory.
        let i64_to_f32 = r#"
func @f(i64) -> f32, f32 export {
  ss0 = slot 8 align 8
block0(w: i64):
  p = stack_addr ss0
  store notrap stack w, p
  a = load.f32 notrap stack p
  b = load.f32 notrap stack p+4
  return a, b
}
"#;
        let orig = forge_ir::parse::parse_module(i64_to_f32).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(cse(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { .. })), "{f:?}");
        let bits = u64::from((-0.0f32).to_bits()) | (u64::from(0x7fc0_1234u32) << 32);
        forge_interp::check_refines(&run_outcome(&orig, id, &[Val::i64(bits as i64)], 100), &run_outcome(&m, id, &[Val::i64(bits as i64)], 100)).unwrap();

        // 2. `store.f32 + store.f32 -> load.i64` forwards without reloading memory.
        let f32_to_i64 = r#"
func @f(f32, f32) -> i64 export {
  ss0 = slot 8 align 8
block0(a: f32, b: f32):
  p = stack_addr ss0
  store notrap stack a, p
  store notrap stack b, p+4
  w = load.i64 notrap stack p
  return w
}
"#;
        let orig2 = forge_ir::parse::parse_module(f32_to_i64).unwrap();
        let mut m2 = orig2.clone();
        let id2 = m2.decls.func_by_name("f").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(cse(m2.bodies[id2.index()].as_mut().unwrap(), &cx2));
        forge_ir::verify::verify_module(&m2).unwrap();
        let f2 = m2.body(id2).unwrap();
        assert!(!f2.layout_insts().any(|(_, i)| matches!(*f2.inst(i), InstData::Load { .. })), "{f2:?}");
        let args2 = [Val::f32(-0.0), Val::f32(f32::from_bits(0x7fc0_1234))];
        forge_interp::check_refines(&run_outcome(&orig2, id2, &args2, 100), &run_outcome(&m2, id2, &args2, 100)).unwrap();
    }

    #[test]
    fn wave30_umax_isub_bitcover_siphash_tail_and_negative_guards() {
        use forge_interp::{Val, run_outcome};

        // 1. Positive (SipHash tail + bit-cover + `Isub(v, v) -> 0`):
        //    Structural IR checks (not string-based) verify both `Band` and `Isub(v, v)` disappear.
        let siphash_tail = r#"
func @f(i64) -> i64 export {
block0(rem: i64):
  c8 = iconst.i64 8
  ok = icmp ult rem, c8
  brif ok, block1, block4
block1:
  c7 = iconst.i64 7
  rm = band rem, c7
  need = isub c8, rm
  c1 = iconst.i64 1
  enough = icmp ule need, c1
  brif enough, block2, block3
block2:
  z = isub rem, rem
  ret_hi = iadd rm, z
  return ret_hi
block3:
  left = isub c1, need
  return left
block4:
  z0 = iconst.i64 0
  return z0
}
"#;
        let orig = forge_ir::parse::parse_module(siphash_tail).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f_opt = m.body(id).unwrap();
        assert!(
            !f_opt.layout_insts().any(|(_, i)| matches!(*f_opt.inst(i), InstData::Binary { op: BinaryOp::Band, .. })),
            "rem & 7 should collapse via bit-cover"
        );
        assert!(
            !f_opt.layout_insts().any(|(_, i)| matches!(*f_opt.inst(i), InstData::Binary { op: BinaryOp::Isub, args: [a, b] } if a == b)),
            "isub(v, v) should fold to 0"
        );
        for x in 0..16i64 {
            forge_interp::check_refines(&run_outcome(&orig, id, &[Val::i64(x)], 200), &run_outcome(&m, id, &[Val::i64(x)], 200)).unwrap();
        }

        // 2. Positive (all 6 unsigned `(c - x) cc k` predicates individually driving branches
        //    and folding downstream redundant comparisons, plus `brif (c - x)` and `k > c` boundary).
        let preds = [
            ("eq", "eq", "eq", 5i64),
            ("ne", "ne", "ne", 5i64),
            ("ult", "ult", "ugt", 5i64),
            ("ule", "ule", "uge", 5i64),
            ("ugt", "ugt", "ult", 5i64),
            ("uge", "uge", "ule", 5i64),
        ];
        for &(name, sub_cc, x_cc, expected_t) in &preds {
            let src = format!(r#"
func @sub_{name}(i64) -> i64 export {{
block0(x: i64):
  c8 = iconst.i64 8
  ok = icmp ule x, c8
  brif ok, block1, block3
block1:
  d = isub c8, x
  c3 = iconst.i64 3
  p = icmp {sub_cc} d, c3
  brif p, block2, block3
block2:
  ct = iconst.i64 {expected_t}
  q = icmp {x_cc} x, ct
  r = uext.i64 q
  return r
block3:
  z = iconst.i64 99
  return z
}}
"#);
            let orig_p = forge_ir::parse::parse_module(&src).unwrap();
            let mut mp = orig_p.clone();
            let idp = mp.decls.func_by_name(&format!("sub_{name}")).unwrap();
            let cxp = PassCtx { decls: &mp.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(cse(mp.bodies[idp.index()].as_mut().unwrap(), &cxp));
            forge_ir::verify::verify_module(&mp).unwrap();
            let fp = mp.body(idp).unwrap();
            let b2_icmps = fp.blocks[2].insts.iter().filter(|&&i| matches!(*fp.inst(i), InstData::Icmp { .. })).count();
            assert_eq!(b2_icmps, 0, "sub_{name} must fold implied comparison in block2");
            for x in 0..12i64 {
                forge_interp::check_refines(&run_outcome(&orig_p, idp, &[Val::i64(x)], 200), &run_outcome(&mp, idp, &[Val::i64(x)], 200)).unwrap();
            }
        }

        // 2b. Direct `brif (c - x)` under `x <= c` folds `x < c` on true branch and `x == c` on false branch.
        let brif_sub_src = r#"
func @brif_sub(i64) -> i64 export {
block0(x: i64):
  c8 = iconst.i64 8
  ok = icmp ule x, c8
  brif ok, block1, block4
block1:
  d = isub c8, x
  brif d, block2, block3
block2:
  lt8 = icmp ult x, c8
  r2 = uext.i64 lt8
  return r2
block3:
  eq8 = icmp eq x, c8
  r3 = uext.i64 eq8
  return r3
block4:
  z = iconst.i64 7
  return z
}
"#;
        let orig_bs = forge_ir::parse::parse_module(brif_sub_src).unwrap();
        let mut mbs = orig_bs.clone();
        let idbs = mbs.decls.func_by_name("brif_sub").unwrap();
        let cxbs = PassCtx { decls: &mbs.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(mbs.bodies[idbs.index()].as_mut().unwrap(), &cxbs));
        forge_ir::verify::verify_module(&mbs).unwrap();
        let fbs = mbs.body(idbs).unwrap();
        assert!(!fbs.blocks[2].insts.iter().any(|&i| matches!(*fbs.inst(i), InstData::Icmp { .. })));
        assert!(!fbs.blocks[3].insts.iter().any(|&i| matches!(*fbs.inst(i), InstData::Icmp { .. })));
        for x in 0..12i64 {
            forge_interp::check_refines(&run_outcome(&orig_bs, idbs, &[Val::i64(x)], 200), &run_outcome(&mbs, idbs, &[Val::i64(x)], 200)).unwrap();
        }

        // 2c. Explicit `k > c` boundary on `(c - x) cc k` (`c = 8, k = 10`):
        //     `record_sub_const_cmp` must NOT underflow `c - k`, while `query_constant`
        //     still preserves exact semantics (`8 - x <= 8 < 10`).
        let k_gt_c_src = r#"
func @sub_k_gt_c(i64) -> i64 export {
block0(x: i64):
  c8 = iconst.i64 8
  ok = icmp ule x, c8
  brif ok, block1, block4
block1:
  d = isub c8, x
  c10 = iconst.i64 10
  gt = icmp ugt d, c10
  brif gt, block2, block3
block2:
  r2 = iconst.i64 111
  return r2
block3:
  le = icmp ule d, c10
  r3 = uext.i64 le
  return r3
block4:
  z = iconst.i64 99
  return z
}
"#;
        let orig_kgt = forge_ir::parse::parse_module(k_gt_c_src).unwrap();
        let mut mkgt = orig_kgt.clone();
        let idkgt = mkgt.decls.func_by_name("sub_k_gt_c").unwrap();
        let cxkgt = PassCtx { decls: &mkgt.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = cse(mkgt.bodies[idkgt.index()].as_mut().unwrap(), &cxkgt);
        forge_ir::verify::verify_module(&mkgt).unwrap();
        for x in 0..14i64 {
            forge_interp::check_refines(&run_outcome(&orig_kgt, idkgt, &[Val::i64(x)], 200), &run_outcome(&mkgt, idkgt, &[Val::i64(x)], 200)).unwrap();
        }

        // 3. Positive (scoped dominating singleton substitution: true branch folds `x + 5 -> 10`, sibling keeps `iadd`).
        let singleton_src = r#"
func @h(i64) -> i64 export {
block0(x: i64):
  c5 = iconst.i64 5
  eq5 = icmp eq x, c5
  brif eq5, block1, block2
block1:
  a = iadd x, c5
  return a
block2:
  b = iadd x, c5
  return b
}
"#;
        let orig3 = forge_ir::parse::parse_module(singleton_src).unwrap();
        let mut m3 = orig3.clone();
        let id3 = m3.decls.func_by_name("h").unwrap();
        let cx3 = PassCtx { decls: &m3.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(m3.bodies[id3.index()].as_mut().unwrap(), &cx3));
        forge_ir::verify::verify_module(&m3).unwrap();
        let f3 = m3.body(id3).unwrap();
        assert!(!f3.blocks[1].insts.iter().any(|&i| matches!(*f3.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })));
        assert!(f3.blocks[2].insts.iter().any(|&i| matches!(*f3.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })));
        for x in 0..10i64 {
            forge_interp::check_refines(&run_outcome(&orig3, id3, &[Val::i64(x)], 100), &run_outcome(&m3, id3, &[Val::i64(x)], 100)).unwrap();
        }

        // 4. Positive (`m = 0` bit-cover and `i128` bit-cover).
        let zero_and_i128_src = r#"
func @m0_i128(i32) -> i128 export {
block0(x: i32):
  z = iconst.i32 0
  zm = band x, z
  zm2 = band zm, z
  w = uext.i128 x
  mask32 = iconst.i128 4294967295
  wm = band w, mask32
  z128 = uext.i128 zm2
  res = bor wm, z128
  return res
}
"#;
        let orig_zi = forge_ir::parse::parse_module(zero_and_i128_src).unwrap();
        let mut mzi = orig_zi.clone();
        let idzi = mzi.decls.func_by_name("m0_i128").unwrap();
        let cxzi = PassCtx { decls: &mzi.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(mzi.bodies[idzi.index()].as_mut().unwrap(), &cxzi));
        forge_ir::verify::verify_module(&mzi).unwrap();
        let fzi = mzi.body(idzi).unwrap();
        let i128_bands = fzi.layout_insts().filter(|&(_, i)| {
            matches!(*fzi.inst(i), InstData::Binary { op: BinaryOp::Band, args: [a, _] } if fzi.value_type(a) == Type::I128)
        }).count();
        assert_eq!(i128_bands, 0, "i128 mask32 covering uext.i128(i32) must collapse");
        for x in [0i32, 1, -1, i32::MAX, i32::MIN] {
            forge_interp::check_refines(&run_outcome(&orig_zi, idzi, &[Val::i32(x)], 100), &run_outcome(&mzi, idzi, &[Val::i32(x)], 100)).unwrap();
        }

        // 5. Negative (Astra 6 non-constant-left `Isub` underflow with globally bounded SSA operands):
        //    `a = x & 7` (global umax = 7), `b = y & 7` (global umax = 7), `d = a - b`, `r = d & 15`.
        //    `compute_acyclic_umax` MUST NOT bound `d` because `0 - 1` wraps to `u64::MAX`.
        let neg_isub = r#"
func @neg_global(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  c7 = iconst.i64 7
  a = band x, c7
  b = band y, c7
  d = isub a, b
  c15 = iconst.i64 15
  r = band d, c15
  return r
}
"#;
        let orig4 = forge_ir::parse::parse_module(neg_isub).unwrap();
        let mut m4 = orig4.clone();
        let id4 = m4.decls.func_by_name("neg_global").unwrap();
        let cx4 = PassCtx { decls: &m4.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = cse(m4.bodies[id4.index()].as_mut().unwrap(), &cx4);
        forge_ir::verify::verify_module(&m4).unwrap();
        let f4 = m4.body(id4).unwrap();
        let band_cnt = f4.layout_insts().filter(|&(_, i)| matches!(*f4.inst(i), InstData::Binary { op: BinaryOp::Band, .. })).count();
        assert_eq!(band_cnt, 3, "non-const-left isub must keep outer band:\n{}", forge_ir::print::function_to_string(f4, None));
        forge_interp::check_refines(
            &run_outcome(&orig4, id4, &[Val::i64(0), Val::i64(1)], 100),
            &run_outcome(&m4, id4, &[Val::i64(0), Val::i64(1)], 100),
        ).unwrap();

        // 6. Negative (join bypasses guard, WITH non-entry block params so `compute_acyclic_umax`
        //    actually runs the unique-predecessor walk): `block2(p)` merges an unguarded edge from
        //    `block0` and a guarded edge (`x < 8`) from `block1`, then jumps to `block4(p)`.
        //    The unique-pred walk MUST stop at `block2` and keep `band p, 7` intact.
        let neg_join = r#"
func @neg_join(i64, i64) -> i64 export {
block0(x: i64, c: i64):
  c8 = iconst.i64 8
  brif c, block1, block2(x)
block1:
  ok = icmp ult x, c8
  brif ok, block2(x), block3
block2(p: i64):
  jump block4(p)
block4(q: i64):
  c7 = iconst.i64 7
  r = band q, c7
  return r
block3:
  z = iconst.i64 0
  return z
}
"#;
        let orig_j = forge_ir::parse::parse_module(neg_join).unwrap();
        let mut mj = orig_j.clone();
        let idj = mj.decls.func_by_name("neg_join").unwrap();
        let cxj = PassCtx { decls: &mj.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = cse(mj.bodies[idj.index()].as_mut().unwrap(), &cxj);
        forge_ir::verify::verify_module(&mj).unwrap();
        assert!(mj.body(idj).unwrap().layout_insts().any(|(_, i)| matches!(*mj.body(idj).unwrap().inst(i), InstData::Binary { op: BinaryOp::Band, .. })));
        forge_interp::check_refines(
            &run_outcome(&orig_j, idj, &[Val::i64(15), Val::i64(0)], 100),
            &run_outcome(&mj, idj, &[Val::i64(15), Val::i64(0)], 100),
        ).unwrap();

        // 7. P0-1 regression (Astra 6 shared `ValueList` under branch-local select substitution
        //    exposed by Wave 30 `Band` elimination): two `Return` blocks explicitly share ONE
        //    pooled `ValueList` handle `[s]`; branch-local substitution MUST unshare before writing.
        let shared_ret_src = r#"
func @shared_sel(i64, i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, a: i64, b: i64):
  p = icmp ult x, y
  c1 = iconst.i8 1
  d = band p, c1
  s = select d, a, b
  brif p, block1, block2
block1:
  return s
block2:
  return s
}
"#;
        let mut orig_sr = forge_ir::parse::parse_module(shared_ret_src).unwrap();
        let idsr = orig_sr.decls.func_by_name("shared_sel").unwrap();
        {
            let f = orig_sr.bodies[idsr.index()].as_mut().unwrap();
            let r1 = f.blocks[1].insts[0];
            let r2 = f.blocks[2].insts[0];
            if let InstData::Return { args } = f.insts[r1.index()] {
                // Force both returns to share the exact same pooled `ValueList` handle.
                f.insts[r2.index()] = InstData::Return { args };
            }
        }
        let mut msr = orig_sr.clone();
        let cxsr = PassCtx { decls: &msr.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(cse(msr.bodies[idsr.index()].as_mut().unwrap(), &cxsr));
        forge_ir::verify::verify_module(&msr).unwrap();
        // Both branches must return their own arm (`a` when `x < y`, `b` when `x >= y`).
        for &(x, y, a, b) in &[(1, 5, 111, 222), (5, 1, 111, 222), (3, 3, 111, 222)] {
            forge_interp::check_refines(
                &run_outcome(&orig_sr, idsr, &[Val::i64(x), Val::i64(y), Val::i64(a), Val::i64(b)], 100),
                &run_outcome(&msr, idsr, &[Val::i64(x), Val::i64(y), Val::i64(a), Val::i64(b)], 100),
            ).unwrap();
        }
    }

    /// The four checks `i + j < len` (`j` in `0..4`) of a byte reader, each
    /// after an observable call and failing into a call that reports the
    /// index; `GUARD` (the end of the entry block and blocks of its own)
    /// and `MORE` (blocks after the panics) decide whether they run.
    const READER: &str = r#"
decl @seen(T) import
decl @panic(T, T) import
func @f(T, T) -> T export {
block0(i: T, len: T):
  zero = iconst.T 0
GUARD
block1:
  call @seen(i)
  c0 = icmp ult i, len
  brif c0, block2, block10
block2:
  one = iconst.T 1
  i1 = iadd i, one
  call @seen(i1)
  c1 = icmp ult i1, len
  brif c1, block3, block11
block3:
  two = iconst.T 2
  i2 = iadd i, two
  call @seen(i2)
  c2 = icmp ugt len, i2
  brif c2, block4, block12
block4:
  three = iconst.T 3
  i3 = iadd i, three
  call @seen(i3)
  c3 = icmp ule len, i3
  brif c3, block13, block5
block5:
  r = iadd i3, len
  return r
block9:
  return zero
block10: cold
  call @panic(i, len)
  trap 1
block11: cold
  call @panic(i1, len)
  trap 1
block12: cold
  call @panic(i2, len)
  trap 1
block13: cold
  call @panic(i3, len)
  trap 1
MORE
}
"#;

    /// Runs `cse` on [`READER`] with `T`, `GUARD` and `MORE` replaced, and
    /// checks which of its four checks folded (to the constant that keeps
    /// reading); then runs the original and the result on every pair of
    /// `values`, comparing results, panics (with their index) and calls.
    fn check_reader(ty: &str, guard: &str, more: &str, folded: [bool; 4], values: &[i128]) {
        let src = READER.replace("GUARD", guard.trim_end()).replace("MORE", more.trim_end()).replace("T", ty);
        let original = forge_ir::parse::parse_module(&src).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        for (j, (&want, b)) in folded.iter().zip(check_blocks(f)).enumerate() {
            let term = f.terminator(b).unwrap();
            let InstData::Brif { cond, .. } = *f.inst(term) else { panic!("{f}") };
            // The last check is spelled with the order reversed.
            let keep_reading = u128::from(j != 3);
            let got = iconst_of(f, f.resolve(cond)).map(|(_, k)| k);
            assert_eq!(got, want.then_some(keep_reading), "check {j} of\n{src}\n{f}");
        }
        forge_ir::verify::verify_module(&m).unwrap();
        let body = original.body(id).unwrap();
        let ty = body.value_type(body.block_params(body.layout[0])[0]);
        for &a in values {
            for &b in values {
                let args = [Val::new(ty, mask(ty, a as u128)), Val::new(ty, mask(ty, b as u128))];
                let before = run_outcome(&original, id, &args, 20_000);
                assert!(!before.result.as_ref().is_err_and(|t| t.is_ub()), "{args:?}");
                let after = run_outcome(&m, id, &args, 20_000);
                forge_interp::check_refines(&before, &after).unwrap_or_else(|e| panic!("{e}: {args:?}\n{src}"));
            }
        }
    }

    /// The blocks of [`READER`]'s four checks, in order: the warm ones that
    /// call `@seen`.
    fn check_blocks(f: &Function) -> Vec<Block> {
        let blocks: Vec<Block> = f
            .layout
            .iter()
            .copied()
            .filter(|&b| !f.blocks[b.index()].cold && f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Call { .. })))
            .collect();
        assert_eq!(blocks.len(), 4, "{f}");
        blocks
    }

    fn all_i8() -> Vec<i128> {
        (-128..128).collect()
    }

    /// Values around zero, four and both ends of the signed and unsigned
    /// ranges of a `bits`-wide type (a 32-bit `usize` or a 64-bit one).
    fn edges(bits: u32) -> Vec<i128> {
        let max = (1i128 << bits) - 1;
        let half = 1i128 << (bits - 1);
        let mut v: Vec<i128> = (0..10).collect();
        for k in 0..6 {
            v.extend([max - k, half - 1 - k, half + k]);
        }
        v
    }

    #[test]
    fn difference_window_covers_every_index_of_a_word_read() {
        let order_then = |order: &str, cc: &str, w: u32| {
            format!(
                "  g0 = icmp {order}\n  brif g0, block7, block9\nblock7:\n  d = isub len, i\n  w = iconst.T {w}\n  g1 = icmp {cc} d, w\n  brif g1, block1, block9"
            )
        };
        for (guard, folded) in [
            // `i < len && len - i >= 4`, `i <= len && len - i > 3`.
            (order_then("ult i, len", "uge", 4), [true; 4]),
            (order_then("ule i, len", "ugt", 3), [true; 4]),
            (order_then("ugt len, i", "uge", 5), [true; 4]),
            // Three indices: the fourth read keeps its check and its index.
            (order_then("ule i, len", "uge", 3), [true, true, true, false]),
            (order_then("ult i, len", "uge", 1), [true, false, false, false]),
            // Without `i <= len` the difference wraps (`len - i` is 251 for
            // `i = 10, len = 5`): the first check stays, and the window
            // holds once it passes.
            (order_then("ne len, zero", "uge", 4), [false, true, true, true]),
            (order_then("ne i, len", "uge", 4), [false, true, true, true]),
            // A signed order says nothing about the unsigned one (`i = -1`),
            // but once the first check passes the difference is exact.
            (order_then("slt i, len", "uge", 4), [false, true, true, true]),
            // So does a signed bound on an exact difference.
            (order_then("ult i, len", "sge", 4), [true; 4]),
            (order_then("ult i, len", "sgt", 4), [true; 4]),
        ] {
            check_reader("i8", &guard, "", folded, &all_i8());
        }
        // The other order: the difference first, then `i <= len`.
        let diff_first = "  d = isub len, i\n  w = iconst.T 4\n  g1 = icmp uge d, w\n  brif g1, block7, block9\nblock7:\n  g0 = icmp ule i, len\n  brif g0, block1, block9";
        check_reader("i8", diff_first, "", [true; 4], &all_i8());
        // And both in one condition.
        let both = "  d = isub len, i\n  w = iconst.T 4\n  g1 = icmp uge d, w\n  g0 = icmp ult i, len\n  g = band g0, g1\n  brif g, block1, block9";
        check_reader("i8", both, "", [true; 4], &all_i8());
        // 32- and 64-bit lengths.
        for ty in ["i32", "i64"] {
            let bits = if ty == "i32" { 32 } else { 64 };
            check_reader(ty, &order_then("ult i, len", "uge", 4), "", [true; 4], &edges(bits));
            check_reader(ty, &order_then("ne len, zero", "uge", 4), "", [false, true, true, true], &edges(bits));
            check_reader(ty, &order_then("ule i, len", "uge", 3), "", [true, true, true, false], &edges(bits));
        }
    }

    #[test]
    fn signed_checks_do_not_use_the_unsigned_window() {
        // `len = 200` is negative: `0 <s len` fails though `0 <u len` holds.
        let src_guard = "  g0 = icmp ult i, len\n  brif g0, block7, block9\nblock7:\n  d = isub len, i\n  w = iconst.T 4\n  g1 = icmp uge d, w\n  brif g1, block1, block9";
        let src = READER.replace("c1 = icmp ult i1, len", "c1 = icmp slt i1, len");
        let src = src.replace("GUARD", src_guard).replace("MORE", "").replace("T", "i8");
        let original = forge_ir::parse::parse_module(&src).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        let term = f.terminator(check_blocks(f)[1]).unwrap();
        let InstData::Brif { cond, .. } = *f.inst(term) else { panic!("{f}") };
        assert_eq!(iconst_of(f, f.resolve(cond)), None, "{f}");
        for a in i8::MIN..=i8::MAX {
            for b in i8::MIN..=i8::MAX {
                let args = [Val::i8(a), Val::i8(b)];
                forge_interp::check_refines(&run_outcome(&original, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn sum_window_needs_a_sum_that_does_not_wrap() {
        let then_sum = |pre: &str, sum: &str, cc: &str| {
            format!("{pre}\n  {sum}\n  brif o, block9, block7\nblock7:\n  g = icmp {cc}\n  brif g, block1, block9")
        };
        let checked = |w: u32| format!("  w = iconst.T {w}\n  s, o = uadd_overflow i, w");
        let wrapping = "  w = iconst.T 4\n  s = iadd i, w\n  o = iconst.i8 0";
        for (guard, folded) in [
            // `i.checked_add(4).is_some_and(|e| e <= len)`.
            (then_sum("", &checked(4), "ule s, len"), [true; 4]),
            (then_sum("", &checked(4), "uge len, s"), [true; 4]),
            (then_sum("", &checked(3), "ult s, len"), [true; 4]),
            (then_sum("", &checked(3), "ule s, len"), [true, true, true, false]),
            // The flag on the other edge.
            (
                "  w = iconst.T 4\n  s, o = uadd_overflow i, w\n  brif o, block7, block9\nblock7:\n  g = icmp ule s, len\n  brif g, block1, block9".into(),
                [false; 4],
            ),
            // `i + 4 <= len` alone: `i = -3` reads past `len` with `i + 4 = 1`.
            (then_sum("", wrapping, "ule s, len"), [false; 4]),
            (then_sum("", wrapping, "ult s, len"), [false; 4]),
        ] {
            check_reader("i8", &guard, "", folded, &all_i8());
        }
        // `i <= i + 4` before `i + 4 <= len` proves the sum did not wrap
        // (`a.get(i..i + 4)`), and so does a sum known to be at least 4.
        for first in ["ule i, s", "uge s, w"] {
            let guard = format!("{wrapping}\n  h = icmp {first}\n  brif h, block7, block9\nblock7:\n  g = icmp ule s, len\n  brif g, block1, block9");
            check_reader("i8", &guard, "", [true; 4], &all_i8());
        }
        // `len <= MAX - 4` and `i <= len`: `i + 4` cannot wrap.
        for (limit, folded) in [(-5, [true; 4]), (-4, [false; 4])] {
            let guard = format!(
                "  lim = iconst.T {limit}\n  g0 = icmp ule len, lim\n  brif g0, block6, block9\nblock6:\n  g1 = icmp ule i, len\n  brif g1, block7, block9\nblock7:\n  w = iconst.T 4\n  s = iadd i, w\n  g = icmp ule s, len\n  brif g, block1, block9"
            );
            check_reader("i8", &guard, "", folded, &all_i8());
        }
        for ty in ["i32", "i64"] {
            let bits = if ty == "i32" { 32 } else { 64 };
            check_reader(ty, &then_sum("", &checked(4), "ule s, len"), "", [true; 4], &edges(bits));
            check_reader(ty, &then_sum("", wrapping, "ule s, len"), "", [false; 4], &edges(bits));
        }
    }

    #[test]
    fn loop_that_keeps_four_bytes_in_room_reads_them_unchecked() {
        // let mut i = 0; while len - i >= 4 { a[i]..a[i + 3]; i += STEP }
        for (step, folded) in [
            (4, [true; 4]),
            (3, [true; 4]),
            // A step past the window leaves `i <= len` unproved: the
            // first check stays, and the window holds once it passes.
            (5, [false, true, true, true]),
        ] {
            let src = READER
                .replace("block0(i: T, len: T):\n  zero = iconst.T 0\nGUARD", "block0(len: T, unused: T):\n  zero = iconst.T 0\n  jump block6(zero)")
                .replace("  r = iadd i3, len\n  return r", &format!("  step = iconst.T {step}\n  n = iadd i, step\n  jump block6(n)"))
                .replace(
                    "MORE",
                    "block6(i: T):\n  d = isub len, i\n  w = iconst.T 4\n  g = icmp uge d, w\n  brif g, block1, block9",
                )
                .replace("block9:\n  return zero", "block9:\n  return unused")
                .replace("T", "i8");
            let original = forge_ir::parse::parse_module(&src).unwrap();
            let mut m = original.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            cse(f, &cx);
            for (j, (&want, b)) in folded.iter().zip(check_blocks(f)).enumerate() {
                let term = f.terminator(b).unwrap();
                let InstData::Brif { cond, .. } = *f.inst(term) else { panic!("{f}") };
                let got = iconst_of(f, f.resolve(cond)).map(|(_, k)| k);
                assert_eq!(got, want.then_some(u128::from(j != 3)), "step {step}, check {j}\n{f}");
            }
            forge_ir::verify::verify_module(&m).unwrap();
            for len in i8::MIN..=i8::MAX {
                let args = [Val::i8(len), Val::i8(7)];
                let before = run_outcome(&original, id, &args, 100_000);
                assert!(!matches!(before.result, Err(forge_interp::Trap::StepLimit)), "{args:?}");
                forge_interp::check_refines(&before, &run_outcome(&m, id, &args, 100_000)).unwrap_or_else(|e| panic!("{e}: {args:?}"));
            }
        }
    }

    /// `i128` values around zero, four and both ends of the signed and
    /// unsigned ranges.
    fn edges_i128() -> Vec<i128> {
        let mut v: Vec<i128> = (0..10).collect();
        for k in 0..4 {
            v.extend([-1 - k, i128::MAX - k, i128::MIN + k]);
        }
        v
    }

    /// Runs `cse` on `src`, verifies it and checks that the result refines
    /// `@f` of the original on every pair of `values`.
    fn cse_refines_i128(src: &str, values: &[i128]) -> Module {
        let original = forge_ir::parse::parse_module(src).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        for &a in values {
            for &b in values {
                let args = [Val::i128(a), Val::i128(b)];
                let before = run_outcome(&original, id, &args, 1000);
                forge_interp::check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap_or_else(|e| panic!("{e}: {args:?}\n{src}"));
            }
        }
        m
    }

    #[test]
    fn i128_offset_of_minus_one_is_not_in_the_window() {
        // `i < len && len - i >= 4` proves `[i, i + 4)`; `i - 1` is
        // `i + u128::MAX` in `i128`, below `len` only when `i > 0`.
        for minus_one in ["m = iconst.i128 -1\n  x = iadd i, m", "m = iconst.i128 1\n  x = isub i, m"] {
            let src = format!(
                "func @f(i128, i128) -> i8, i8, i8 export {{
block0(i: i128, len: i128):
  zero = iconst.i8 0
  g0 = icmp ult i, len
  brif g0, block1, block9
block1:
  d = isub len, i
  four = iconst.i128 4
  g1 = icmp uge d, four
  brif g1, block2, block9
block2:
  three = iconst.i128 3
  x3 = iadd i, three
  ok = icmp ult x3, len
  {minus_one}
  lt = icmp ult x, len
  ge = icmp uge x, len
  return ok, lt, ge
block9: cold
  return zero, zero, zero
}}
"
            );
            let m = cse_refines_i128(&src, &edges_i128());
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.body(id).unwrap();
            let ret = f
                .layout
                .iter()
                .filter(|&&b| !f.blocks[b.index()].cold)
                .filter_map(|&b| f.terminator(b))
                .find(|&t| matches!(f.inst(t), InstData::Return { .. }))
                .unwrap();
            let folded: Vec<Option<u128>> = f.inst_args(ret).iter().map(|&v| iconst_of(f, f.resolve(v)).map(|(_, k)| k)).collect();
            // The window holds (`i + 3 < len` folds), and neither check on
            // `i - 1` does.
            assert_eq!(folded, [Some(1), None, None], "{f}");
            let got = run_outcome(&m, id, &[Val::i128(0), Val::i128(4)], 1000).result.unwrap();
            assert_eq!(got, [Val::i8(1), Val::i8(0), Val::i8(1)], "{f}");
        }
    }

    #[test]
    fn checked_sum_of_i128_minus_one_gives_no_window() {
        // `uadd_overflow i, -1` is clear only for `i = 0`, and the strict
        // check on its sum adds one past `u128::MAX`. The check comes
        // before the flag is known, so it stays and its edge records it.
        for sum in ["s, o = uadd_overflow i, m", "s, o = uadd_overflow m, i"] {
            for check in ["ult s, len", "ugt len, s"] {
                let src = format!(
                    "func @f(i128, i128) -> i8 export {{
block0(i: i128, len: i128):
  zero = iconst.i8 0
  m = iconst.i128 -1
  {sum}
  g = icmp {check}
  brif o, block9, block1
block1:
  brif g, block2, block9
block2:
  c = icmp ult i, len
  return c
block9:
  return zero
}}
"
                );
                cse_refines_i128(&src, &edges_i128());
            }
        }
    }

    #[test]
    fn word_read_behind_proved_checks_keeps_no_check() {
        // `if i < len && len - i >= 4 { u32::from_le_bytes([a[i], .., a[i + 3]]) }`,
        // through the whole pipeline: the checks fold. The bytes stay four
        // loads, see `vecload::join_bytes`.
        let mut body = String::new();
        let mut cold = String::new();
        for j in 0..4 {
            let idx = if j == 0 { "i".to_string() } else { format!("i{j}") };
            if j > 0 {
                body += &format!("  k{j} = iconst.i64 {j}\n  i{j} = iadd i, k{j}\n");
            }
            body += &format!("  c{j} = icmp ult {idx}, len\n  brif c{j}, block{}, block{}\nblock{}:\n", 10 + j, 20 + j, 10 + j);
            body += &format!("  a{j} = iadd p, {idx}\n  b{j} = load.i8 notrap aligned a{j}\n  e{j} = uext.i32 b{j}\n");
            cold += &format!("block{}: cold\n  call @panic({idx}, len)\n  trap 1\n", 20 + j);
        }
        let src = format!(
            r#"
decl @panic(i64, i64) import
func @read(i64, i64, i64) -> i32 export {{
block0(p: i64, len: i64, i: i64):
  zero = iconst.i32 0
  g0 = icmp ult i, len
  brif g0, block1, block9
block1:
  d = isub len, i
  four = iconst.i64 4
  g1 = icmp uge d, four
  brif g1, block2, block9
block2:
{body}  s8 = iconst.i32 8
  s16 = iconst.i32 16
  s24 = iconst.i32 24
  h1 = ishl e1, s8
  h2 = ishl e2, s16
  h3 = ishl e3, s24
  o1 = bor e0, h1
  o2 = bor o1, h2
  w = bor o2, h3
  return w
block9:
  return zero
{cold}}}
func @drive(i64, i64) -> i32 export {{
  ss0 = slot 8 align 8
block0(i: i64, len: i64):
  p = stack_addr ss0
  bytes = iconst.i64 {}
  store bytes, p
  r = call @read(p, len, i)
  return r
}}
"#,
            0x0807_0605_0403_0201u64
        );
        let original = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&original).unwrap();
        let mut m = original.clone();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("read").unwrap();
        let f = m.body(id).unwrap();
        let insts: Vec<InstData> = f.layout_insts().map(|(_, i)| *f.inst(i)).collect();
        assert!(!insts.iter().any(|d| matches!(d, InstData::Call { .. })), "{f}");
        assert_eq!(insts.iter().filter(|d| matches!(d, InstData::Load { .. })).count(), 4, "{f}");
        assert!(!insts.iter().any(|d| matches!(d, InstData::Load { ty: Type::I32, .. })), "{f}");
        let drive = m.decls.func_by_name("drive").unwrap();
        let wrap = |k: u64| u64::MAX - k;
        for i in (0..10).chain((0..4).map(wrap)) {
            // The buffer has 8 bytes: lengths past it would read outside it.
            for len in 0..=8 {
                let args = [Val::u64(i), Val::u64(len)];
                let before = run_outcome(&original, drive, &args, 1000);
                assert!(!before.result.as_ref().is_err_and(|t| t.is_ub()), "{args:?}");
                forge_interp::check_refines(&before, &run_outcome(&m, drive, &args, 1000)).unwrap_or_else(|e| panic!("{e}: {args:?}"));
            }
        }
    }
}
