//! Instruction combining: constant folding, algebraic identities,
//! canonicalization and strength reduction.
//!
//! Visits blocks in reverse post-order (definitions before uses, except
//! loop-carried block params) and rewrites each instruction until it is
//! stable. New instructions are inserted right before the one being
//! simplified. Float identities are limited to bit-exact ones (none beyond
//! constant folding): NaN payloads are preserved exactly.

mod affine;

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::fold;
use crate::magic::{self, UMagic};
use crate::util::*;
use crate::PassCtx;

enum Act {
    Keep,
    /// Replace the (single) result with this value and delete.
    Replace(Value),
    /// Replace both results (overflow ops) and delete.
    Replace2(Value, Value),
    /// Delete an instruction without results.
    Delete,
    /// Replace the instruction data (results unchanged) and retry.
    Rewrite(InstData),
    /// Replace the data of an instruction this one alone reads, through a
    /// chain of single uses (results unchanged), and retry this one.
    RewriteOperand(Inst, InstData),
}

struct Cx<'a> {
    f: &'a mut Function,
    out: &'a mut Vec<Inst>,
    decls: &'a ModuleDecls,
    data: &'a crate::devirt::DataReader<'a>,
    /// `memcmp` calls whose result is only compared with zero for (in)equality.
    memcmp_eq: &'a [Inst],
    /// `memcmp` calls whose result is only compared with zero (any order).
    memcmp_sign: &'a [Inst],
    uses: &'a mut [u32],
    /// Definition-site unsigned upper bounds recorded before strength-reducing
    /// `udiv`/`urem` (`u128::MAX` = unknown).
    known_umax: &'a mut Vec<u128>,
    /// Block-scoped unsigned upper bounds from dominating branches.
    dom_bounds: &'a [(UpperBound, u128)],
    /// Block containing the instruction currently being simplified.
    cur_block: Block,
    /// The instructions of `cur_block` before the walk.
    old: &'a [Inst],
    /// Until the first edit, the visited instructions are still in `old`.
    unchanged_prefix: usize,
    /// Block of the instructions made by the walk and of those that were in
    /// a block [`Self::same_block`] filled in (`Block::INVALID` or absent for
    /// the others).
    inst_block: &'a mut Vec<Block>,
    /// The last block filled in.
    filled: &'a mut Block,
    /// Edges of the function (`None` for a single block, which has no loop).
    cfg: Option<&'a forge_ir::analysis::Cfg>,
    /// Terminator of `cur_block`, whose instructions are detached while it
    /// is rewritten.
    cur_term: Option<Inst>,
}

impl Cx<'_> {
    fn umax(&self, v: Value) -> u128 {
        umax_bounded(self.f, v, 0, 4, self.known_umax, self.dom_bounds)
    }
    fn record_umax(&mut self, v: Value, bound: u128) {
        let rv = self.f.resolve(v);
        let full = mask(self.f.value_type(rv), u128::MAX);
        if bound >= full {
            return;
        }
        let idx = rv.index();
        if idx >= self.known_umax.len() {
            self.known_umax.resize(idx + 1, u128::MAX);
        }
        self.known_umax[idx] = self.known_umax[idx].min(bound);
    }
    fn record_block(&mut self, i: Inst) {
        let idx = i.index();
        if idx >= self.inst_block.len() {
            self.inst_block.resize(idx + 1, Block::INVALID);
        }
        self.inst_block[idx] = self.cur_block;
    }
    /// Few blocks have a sum that asks: a block is only filled in then.
    fn same_block(&mut self, v: Value) -> bool {
        let Some(i) = self.f.value_inst(self.f.resolve(v)) else { return false };
        if *self.filled != self.cur_block {
            *self.filled = self.cur_block;
            if self.inst_block.len() < self.f.insts.len() {
                self.inst_block.resize(self.f.insts.len(), Block::INVALID);
            }
            for &i in self.old {
                self.inst_block[i.index()] = self.cur_block;
            }
        }
        self.inst_block.get(i.index()).copied() == Some(self.cur_block)
    }
    /// Whether `v` is computed from a block parameter `p` to which some edge
    /// passes a value computed from the result of `inst`. `inst` is then a
    /// step of the recurrence `p` carries from trip to trip of a loop (`acc'
    /// = acc + x`), and `v` is ready only after the previous trip's step.
    fn carried_through(&self, v: Value, inst: Inst) -> bool {
        let Some(cfg) = self.cfg else { return false };
        let f = &*self.f;
        let r = f.first_result(inst);
        computed_from(f, v, |w| {
            let ValueDef::Param(h, k) = f.value_def(w) else { return false };
            cfg.preds(h).iter().any(|&pb| {
                let Some(t) = (if pb == self.cur_block { self.cur_term } else { f.terminator(pb) }) else { return false };
                (0..num_edges(f, t)).any(|e| {
                    let dest = edge(f, t, e);
                    dest.block == h && f.list(dest.args).get(usize::from(k)).is_some_and(|&a| computed_from(f, a, |w| w == r))
                })
            })
        })
    }
    fn konst(&mut self, ty: Type, bits: u128) -> Option<Value> {
        let (i, v) = make_const(self.f, ty, bits)?;
        self.record_block(i);
        self.out.push(i);
        Some(v)
    }
    /// [`Self::konst`] for a 128-bit value the IR cannot hold in one `iconst`
    /// (`Iconst` stores a sign-extended `i64`): build it from two halves.
    fn wide_const(&mut self, ty: Type, bits: u128) -> Option<Value> {
        if let Some(v) = self.konst(ty, bits) {
            return Some(v);
        }
        if ty != Type::I128 {
            return None;
        }
        let lo = self.konst(Type::I64, bits as u64 as u128)?;
        let hi = self.konst(Type::I64, (bits >> 64) as u64 as u128)?;
        let lo = self.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: lo }, ty);
        let hi = self.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: hi }, ty);
        let s = self.konst(ty, 64)?;
        let hi = self.bin(BinaryOp::Ishl, hi, s);
        Some(self.bin(BinaryOp::Bor, lo, hi))
    }
    fn vkonst(&mut self, bits: u128) -> Value {
        let (i, v) = make_vconst(self.f, bits);
        self.record_block(i);
        self.out.push(i);
        v
    }
    fn vc(&self, v: Value) -> Option<u128> {
        vconst_of(self.f, v)
    }
    fn ins(&mut self, d: InstData, ty: Type) -> Value {
        let (i, v) = make1(self.f, d, ty);
        count_new_uses(self.f, self.uses, i);
        self.record_block(i);
        self.out.push(i);
        v
    }
    fn bin(&mut self, op: BinaryOp, a: Value, b: Value) -> Value {
        let ty = self.f.value_type(a);
        self.ins(InstData::Binary { op, args: [a, b] }, ty)
    }
    fn bin_imm(&mut self, op: BinaryOp, a: Value, imm: u128) -> Option<Value> {
        let ty = self.f.value_type(a);
        let c = self.konst(ty, mask(ty, imm))?;
        Some(self.bin(op, a, c))
    }
    fn ty(&self, v: Value) -> Type {
        self.f.value_type(v)
    }
    fn ic(&self, v: Value) -> Option<u128> {
        iconst_of(self.f, v).map(|(_, b)| b)
    }
    fn def(&self, v: Value) -> Option<InstData> {
        self.f.value_inst_data(v).copied()
    }
    fn single_use(&self, v: Value) -> bool {
        self.uses.get(self.f.resolve(v).index()) == Some(&1)
    }
    /// `(x, k, bits of k)` when `v` is a sum `x + k` with one constant operand
    /// that only the current instruction, in the same block, uses.
    fn single_use_add_const(&mut self, v: Value) -> Option<(Value, Value, u128)> {
        if !self.single_use(v) {
            return None;
        }
        let Some(InstData::Binary { op: BinaryOp::Iadd, args: [l, r] }) = self.def(v) else { return None };
        let sum = match (self.ic(l), self.ic(r)) {
            (None, Some(k)) => (l, r, k),
            (Some(k), None) => (r, l, k),
            _ => return None,
        };
        self.same_block(v).then_some(sum)
    }
}

/// Instructions [`computed_from`] looks through.
const MAX_FROM: u32 = 16;

/// Whether `pred` holds for `v` or for a value `v` is computed from, looking
/// through up to [`MAX_FROM`] instructions (`false` past that).
fn computed_from(f: &Function, v: Value, mut pred: impl FnMut(Value) -> bool) -> bool {
    let mut stack: SmallVec<[Value; 8]> = SmallVec::new();
    stack.push(v);
    let mut budget = MAX_FROM;
    while let Some(v) = stack.pop() {
        let v = f.resolve(v);
        if pred(v) {
            return true;
        }
        let Some(i) = f.value_inst(v) else { continue };
        if budget == 0 {
            return false;
        }
        budget -= 1;
        f.for_each_arg(i, |a| stack.push(a));
    }
    false
}

// Track an upper bound on uses during the walk, which detaches the block
// being rewritten. Removed uses may be counted until the next pass.
fn count_new_uses(f: &Function, uses: &mut [u32], inst: Inst) {
    f.for_each_arg(inst, |v| {
        if let Some(n) = uses.get_mut(f.resolve(v).index()) {
            *n = n.saturating_add(1);
        }
    });
}

fn replace_uses(f: &mut Function, uses: &mut [u32], from: Value, to: Value) {
    let n = uses[from.index()];
    if let Some(to_uses) = uses.get_mut(f.resolve(to).index()) {
        *to_uses = to_uses.saturating_add(n);
    }
    f.replace_uses(from, to);
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // First, so that the folds below see the value behind a redundant mask.
    let stripped = crate::boolmask::strip(f);
    let mut chains = false;
    let changed = combine_inner(f, cx.decls, true, &mut chains) | stripped;
    if !cx.decls.x86_64 || f.opt_size != OptSize::None {
        return changed;
    }
    debug_assert!(chains || !f.layout_insts().any(|(_, i)| affine_chain(f, i).is_some()));
    // The combiner conservatively accumulates counts as it rewrites. Recheck
    // affine multiply chains against the resulting live layout, where dead
    // operands no longer make single-use values look shared.
    let affine = chains && fold_affine_multiply_chains(f);
    changed | affine
}

fn is_imul(d: &InstData) -> bool {
    matches!(d, InstData::Binary { op: BinaryOp::Imul, .. })
}

/// `((value * m) + d) * k` computed by `inst`, both multiplications costly.
struct AffineChain {
    ty: Type,
    sum: Value,
    product: Value,
    value: Value,
    m: u128,
    d: u128,
    k: u128,
}

fn affine_chain(f: &Function, inst: Inst) -> Option<AffineChain> {
    // `(x, k)` when `data` is `x op k` or `k op x`.
    let by_const = |data: Option<&InstData>, op: BinaryOp| match data {
        Some(&InstData::Binary { op: o, args: [a, b] }) if o == op => match iconst_of(f, b) {
            Some((_, k)) => Some((a, k)),
            None => iconst_of(f, a).map(|(_, k)| (b, k)),
        },
        _ => None,
    };
    let (sum, k) = by_const(Some(f.inst(inst)), BinaryOp::Imul)?;
    let ty = f.value_type(sum);
    let costly = |k: u128| sext(ty, k).unsigned_abs() >= 16 && !k.is_power_of_two();
    if !matches!(ty, Type::I32 | Type::I64) || !costly(k) {
        return None;
    }
    let (product, d) = by_const(f.value_inst_data(sum), BinaryOp::Iadd)?;
    let (value, m) = by_const(f.value_inst_data(product), BinaryOp::Imul)?;
    costly(m).then_some(AffineChain { ty, sum, product, value, m, d, k })
}

fn fold_affine_multiply_chains(f: &mut Function) -> bool {
    use BinaryOp::{Iadd, Imul};
    let mut counts = None;
    let mut plans = Vec::new();
    for (block, inst) in f.layout_insts() {
        let Some(AffineChain { ty, sum, product, value, m, d, k }) = affine_chain(f, inst) else { continue };
        let uses = counts.get_or_insert_with(|| f.use_counts());
        let single_here = |v: Value| {
            let v = f.resolve(v);
            uses[v.index()] == 1
                && f.value_inst(v)
                    .is_some_and(|i| f.block_insts(block).contains(&i))
        };
        if single_here(sum) && single_here(product) {
            plans.push((
                block,
                inst,
                ty,
                value,
                mask(ty, m.wrapping_mul(k)),
                mask(ty, d.wrapping_mul(k)),
            ));
        }
    }
    // ((x * m) + d) * k = x * (m * k) + (d * k), modulo 2^w.
    // Both original multiplies are costly, both intermediates die, and
    // size-optimized functions keep their original constant materializations.
    for &(block, inst, ty, value, scale, offset) in &plans {
        let (scale_inst, scale_value) = make_const(f, ty, scale).expect("32/64-bit constant");
        let (offset_inst, offset_value) = make_const(f, ty, offset).expect("32/64-bit constant");
        let (mul_inst, mul_value) = make1(
            f,
            InstData::Binary {
                op: Imul,
                args: [value, scale_value],
            },
            ty,
        );
        let body = &mut f.blocks[block.index()].insts;
        let at = body.iter().position(|&i| i == inst).expect("live multiply");
        body.splice(at..at, [scale_inst, offset_inst, mul_inst]);
        f.insts[inst.index()] = InstData::Binary {
            op: Iadd,
            args: [mul_value, offset_value],
        };
    }
    !plans.is_empty()
}

/// Distributes a shared `(x + c) << k` whose sum is used only by constant
/// left shifts, when every shift feeds plain adds whose results are used only
/// as memory addresses. Each `(base + (x << k)) + (c << k)` keeps the constant
/// at the outer add so instruction selection folds it into a displacement and
/// CSE can share `x << k` across the unrolled copies.
fn distribute_shared_shifts(f: &mut Function, uses: &[u32]) -> bool {
    #[derive(Clone)]
    struct ShiftUse {
        block: Block,
        inst: Inst,
        sh: Value,
        amt: u32,
    }
    let mut sums: FxHashMap<Value, (Block, Value, u128, Type)> = FxHashMap::default();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(i) else { continue };
            let raw = f.first_result(i);
            // Resolved operands may name another value through an alias left by
            // an earlier replacement; only key live, unaliased definitions that
            // have at least two uses (a plan needs two shift uses).
            if f.resolve(raw) != raw || uses.get(raw.index()).copied().unwrap_or(0) < 2 {
                continue;
            }
            let ty = f.value_type(raw);
            if !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            let a0 = f.resolve(a0);
            let a1 = f.resolve(a1);
            let (x, c) = if let Some((_, c)) = iconst_of(f, a1) && iconst_of(f, a0).is_none() {
                (a0, c)
            } else if let Some((_, c)) = iconst_of(f, a0) && iconst_of(f, a1).is_none() {
                (a1, c)
            } else {
                continue;
            };
            sums.insert(raw, (b, x, c, ty));
        }
    }
    if sums.is_empty() {
        return false;
    }
    let mut shift_uses: FxHashMap<Value, Vec<ShiftUse>> = FxHashMap::default();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Binary { op: BinaryOp::Ishl, args: [a, sh] } = *f.inst(i) else { continue };
            let av = f.resolve(a);
            let raw = f.first_result(i);
            // A dead aliased shift still mentions its operands; skipping it
            // leaves their use counts unmatched below, rejecting the plan.
            if f.resolve(raw) != raw {
                continue;
            }
            let Some(&(sb, _, _, sty)) = sums.get(&av) else { continue };
            let sh = f.resolve(sh);
            if sb == b
                && f.value_type(raw) == sty
                && let Some((_, k)) = iconst_of(f, sh)
                && let Some(amt) = u32::try_from(k % u128::from(sty.bits())).ok()
                && amt > 0
                && u128::from(amt) < u128::from(sty.bits())
            {
                shift_uses.entry(av).or_default().push(ShiftUse { block: b, inst: i, sh, amt });
            }
        }
    }
    let mut plans = Vec::new();
    let mut interesting: FxHashSet<Value> = FxHashSet::default();
    for (&sumv, &(_, x, c, ty)) in &sums {
        let Some(su) = shift_uses.get(&sumv) else { continue };
        // Every recorded use of the sum must be one of these valid shifts:
        // non-shift uses, cross-block/dead/aliased shifts, duplicate self uses,
        // and uses as a shift amount all leave the total count larger.
        if su.len() < 2 || uses.get(sumv.index()).copied().unwrap_or(0) as usize != su.len() {
            continue;
        }
        for u in su {
            interesting.insert(f.first_result(u.inst));
        }
        plans.push((x, c, ty, su.clone()));
    }
    if plans.is_empty() {
        return false;
    }
    let mut result_uses: FxHashMap<Value, Vec<(Block, Inst)>> = FxHashMap::default();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let mut vals: SmallVec<[Value; 2]> = SmallVec::new();
            f.for_each_arg(i, |v| {
                let rv = f.resolve(v);
                if interesting.contains(&rv) && !vals.contains(&rv) {
                    vals.push(rv);
                }
            });
            for rv in vals {
                result_uses.entry(rv).or_default().push((b, i));
            }
        }
    }
    // Values produced by the address adds fed by a shift result.
    let mut outer_vals: FxHashSet<Value> = FxHashSet::default();
    for ru in result_uses.values() {
        for &(_, ui) in ru {
            let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(ui) else { continue };
            if f.resolve(f.first_result(ui)) != f.first_result(ui) {
                continue;
            }
            let a0 = f.resolve(a0);
            let a1 = f.resolve(a1);
            let base = if interesting.contains(&a0) { a1 } else if interesting.contains(&a1) { a0 } else { continue };
            if !interesting.contains(&base) && iconst_of(f, base).is_none() {
                outer_vals.insert(f.first_result(ui));
            }
        }
    }
    if outer_vals.is_empty() {
        return false;
    }
    // Count each outer add's total uses and uses as a memory address.
    let mut counts: FxHashMap<Value, (u32, u32)> =
        outer_vals.iter().map(|&v| (v, (0, 0))).collect();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let rv = f.resolve(v);
                if let Some(c) = counts.get_mut(&rv) {
                    c.0 += 1;
                }
            });
            let addr = match *f.inst(i) {
                InstData::Load { addr, .. }
                | InstData::Store { addr, .. }
                | InstData::AtomicLoad { addr, .. }
                | InstData::AtomicStore { addr, .. }
                | InstData::AtomicRmw { addr, .. }
                | InstData::AtomicCas { addr, .. } => Some(f.resolve(addr)),
                _ => None,
            };
            if let Some(a) = addr && let Some(c) = counts.get_mut(&a) {
                c.1 += 1;
            }
        }
    }
    let address_only = |v: Value| {
        counts.get(&v).is_some_and(|&(total, addr)| total > 0 && total == addr)
    };
    let mut changed = false;
    for (x, c, ty, uses) in plans {
        // All shift uses of this plan must feed address adds; otherwise leave
        // the sum and its shifts unchanged (no instruction growth).
        let mut all_clean = true;
        for u in &uses {
            let r = f.first_result(u.inst);
            let Some(ru) = result_uses.get(&r) else { all_clean = false; break };
            if ru.is_empty() {
                all_clean = false;
                break;
            }
            for &(_, ui) in ru {
                let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(ui) else {
                    all_clean = false;
                    break;
                };
                let a0 = f.resolve(a0);
                let a1 = f.resolve(a1);
                let base = if a0 == r {
                    a1
                } else if a1 == r {
                    a0
                } else {
                    all_clean = false;
                    break;
                };
                if base == r
                    || f.value_type(base) != ty
                    || iconst_of(f, base).is_some()
                    || interesting.contains(&base)
                    || !address_only(f.first_result(ui))
                {
                    all_clean = false;
                    break;
                }
            }
            if !all_clean {
                break;
            }
        }
        if !all_clean {
            continue;
        }
        for u in uses {
            let r = f.first_result(u.inst);
            let ru = result_uses.get(&r).cloned().unwrap_or_default();
            let cb = mask(ty, c.wrapping_shl(u.amt));
            *f.inst_mut(u.inst) = InstData::Binary { op: BinaryOp::Ishl, args: [x, u.sh] };
            let (ci, cv) = make_const(f, ty, cb).expect("constant fits");
            let pos = f.blocks[u.block.index()].insts.iter().position(|&z| z == u.inst).unwrap();
            f.blocks[u.block.index()].insts.insert(pos, ci);
            for (ub, ui) in ru {
                let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(ui) else { unreachable!() };
                let a0 = f.resolve(a0);
                let a1 = f.resolve(a1);
                let base = if a0 == r { a1 } else { a0 };
                let (ni, nv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, r] }, ty);
                let upos = f.blocks[ub.index()].insts.iter().position(|&z| z == ui).unwrap();
                f.blocks[ub.index()].insts.insert(upos, ni);
                *f.inst_mut(ui) = InstData::Binary { op: BinaryOp::Iadd, args: [nv, cv] };
            }
            changed = true;
        }
    }
    changed
}

#[derive(Default)]
struct CombineScratch {
    affine_blocks: SmallVec<[Block; 4]>,
    out: Vec<Inst>,
    uses: Vec<u32>,
    inst_block: Vec<Block>,
    memcmp_eq: Vec<Inst>,
    memcmp_sign: Vec<Inst>,
    memcmp_calls: Vec<(Value, Inst, bool)>,
    known_umax: Vec<u128>,
    /// The multiplications of the layout, and some that are not in it.
    muls: Vec<Inst>,
}

thread_local! {
    static COMBINE_SCRATCH: std::cell::RefCell<CombineScratch> = std::cell::RefCell::new(CombineScratch::default());
}

pub fn combine(f: &mut Function, decls: &ModuleDecls) -> bool {
    combine_inner(f, decls, false, &mut false)
}

/// `chains` is set when `f` is left with an [`affine_chain`].
fn combine_inner(
    f: &mut Function,
    decls: &ModuleDecls,
    run_vecload: bool,
    chains: &mut bool,
) -> bool {
    let mut sc = COMBINE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    // A call of `memcmp`, told by the callee's declaration rather than a
    // lookup by name: the function cache keys a body by what it names.
    let is_memcmp = |callee: FuncId| decls.func(callee).name == "memcmp";
    let threeway = crate::options().threeway_fold;
    let data = crate::devirt::DataReader::new(decls);
    let entry = f.entry_block();
    let mut changed = false;

    // Single fused scan: count uses AND detect whether `vecload::run`,
    // `vecload::join_bytes`, `fold_ord_params`, `simplify_remainder_tests`, or
    // `memcmp` eq-only analysis could apply. On >95% of calls none of the
    // pre-passes apply, eliminating 3 full-function walks.
    let mut resolved = crate::util::pipe_operands_resolved(f);
    let mut has_v128_cand = false;
    let mut has_bor = false;
    let mut has_bytes_bor = false;
    let mut has_rem = false;
    let mut has_non_entry_int_param = false;
    let mut has_float_bitcast = false;
    let has_call_indirect = std::cell::Cell::new(false);
    // A symbol's address is passed to a block parameter.
    let has_symbol_edge = std::cell::Cell::new(false);
    // A never-null stack address is passed to a block parameter or is a
    // select arm (see `fold_truth_stack_args`).
    let has_stack_truth_cand = std::cell::Cell::new(false);
    // A `brif` tests a param of a block with a second param (see
    // `fold_implied_params`).
    let has_implied_cand = std::cell::Cell::new(false);
    // A left shift could feed the shared-shift distribution prepass.
    let has_shift = std::cell::Cell::new(false);

    let scan_uses = |f: &Function,
                     sc: &mut CombineScratch,
                     resolved: bool,
                     check_pre: bool,
                     has_v128_cand: &mut bool,
                     has_bor: &mut bool,
                     has_bytes_bor: &mut bool,
                     has_rem: &mut bool,
                     has_non_entry_int_param: &mut bool,
                     has_float_bitcast: &mut bool| {
        sc.affine_blocks.clear();
        sc.uses.clear();
        sc.uses.resize(f.values.len(), 0);
        sc.inst_block.clear();
        sc.muls.clear();
        sc.memcmp_eq.clear();
        sc.memcmp_sign.clear();
        sc.memcmp_calls.clear();
        macro_rules! bump {
            ($v:expr) => {{
                let v = if resolved { $v } else { f.resolve($v) };
                sc.uses[v.index()] += 1;
            }};
        }
        macro_rules! bump_edge {
            ($v:expr) => {{
                let v = if resolved { $v } else { f.resolve($v) };
                sc.uses[v.index()] += 1;
                if check_pre && !has_symbol_edge.get() && matches!(f.value_inst_data(v), Some(InstData::SymbolAddr { .. })) {
                    has_symbol_edge.set(true);
                }
                if check_pre && !has_stack_truth_cand.get() && nonnull_stack_addr(f, v) {
                    has_stack_truth_cand.set(true);
                }
            }};
        }
        for &b in &f.layout {
            if check_pre && threeway && !*has_non_entry_int_param && Some(b) != entry {
                *has_non_entry_int_param = f.block_params(b).iter().any(|&p| f.value_type(p).is_int());
            }
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Lifetime { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart
                    | InstData::ReturnAddress => {}
                    InstData::Unary { op, ty, arg } => {
                        if check_pre && op == UnaryOp::Bitcast && matches!(ty, Type::F32 | Type::F64) {
                            *has_float_bitcast = true;
                        }
                        if check_pre && run_vecload && op == UnaryOp::Bitcast && ty == Type::V128 {
                            *has_v128_cand = true;
                        }
                        bump!(arg);
                    }
                    InstData::Splat { arg, .. } => bump!(arg),
                    InstData::Load { ty, addr, .. } => {
                        if check_pre && run_vecload && ty == Type::V128 {
                            *has_v128_cand = true;
                        }
                        bump!(addr);
                    }
                    InstData::AtomicLoad { addr, .. } => bump!(addr),
                    InstData::Binary { op: BinaryOp::Imul, args }
                    | InstData::VBinary { op: BinaryOp::Imul, args, .. } => {
                        if is_imul(f.inst(i)) {
                            sc.muls.push(i);
                        }
                        if sc.affine_blocks.last() != Some(&b) && affine::candidate(f, args) {
                            sc.affine_blocks.push(b);
                        }
                        bump!(args[0]);
                        bump!(args[1]);
                    }
                    InstData::Binary { op, args: [a, b2] } => {
                        if check_pre && op == BinaryOp::Ishl {
                            has_shift.set(true);
                        }
                        if matches!(op, BinaryOp::Urem | BinaryOp::Srem) {
                            *has_rem = true;
                        } else if check_pre && op == BinaryOp::Bor {
                            *has_bor = true;
                            if run_vecload && !*has_bytes_bor && matches!(f.value_type(a), Type::I16 | Type::I32 | Type::I64) {
                                *has_bytes_bor = true;
                            }
                        }
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        if check_pre && !has_stack_truth_cand.get() && (nonnull_stack_addr(f, a) || nonnull_stack_addr(f, b2)) {
                            has_stack_truth_cand.set(true);
                        }
                        bump!(cond);
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::InsertLane { shape, args: [a, b2], .. } => {
                        if check_pre
                            && run_vecload
                            && matches!(shape, VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4 | VecShape::I64x2 | VecShape::F32x4 | VecShape::F64x2)
                        {
                            *has_v128_cand = true;
                        }
                        bump!(a);
                        bump!(b2);
                    }
                    InstData::Call { callee, args } => {
                        for &v in f.list(args) {
                            bump!(v);
                        }
                        if is_memcmp(callee) && f.num_results(i) == 1 {
                            sc.memcmp_calls.push((f.first_result(i), i, true));
                        }
                    }
                    InstData::CallIndirect { callee, args, .. } => {
                        has_call_indirect.set(true);
                        bump!(callee);
                        for &v in f.list(args) {
                            bump!(v);
                        }
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            bump_edge!(v);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        if check_pre && !has_implied_cand.get() && implied_test_of(f, cond).is_some() {
                            has_implied_cand.set(true);
                        }
                        bump!(cond);
                        for &v in f.list(then_dest.args) {
                            bump_edge!(v);
                        }
                        for &v in f.list(else_dest.args) {
                            bump_edge!(v);
                        }
                    }
                    InstData::Switch { arg, table } => {
                        bump!(arg);
                        let t = &f.switches[table.index()];
                        for dest in t.cases.iter().map(|(_, dest)| dest).chain([&t.default]) {
                            for &v in f.list(dest.args) {
                                bump_edge!(v);
                            }
                        }
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        for &v in f.list(normal.args) {
                            bump_edge!(v);
                        }
                        for &v in f.list(unwind.args) {
                            bump_edge!(v);
                        }
                    }
                    InstData::Return { args } => {
                        for &v in f.list(args) {
                            bump!(v);
                        }
                    }
                    _ => {
                        f.for_each_arg(i, |v| bump!(v));
                    }
                }
            }
        }
    };

    scan_uses(
        f,
        &mut sc,
        resolved,
        true,
        &mut has_v128_cand,
        &mut has_bor,
        &mut has_bytes_bor,
        &mut has_rem,
        &mut has_non_entry_int_param,
        &mut has_float_bitcast,
    );
    let distributed = !decls.ptr_32 && has_shift.get() && distribute_shared_shifts(f, &sc.uses);
    if distributed {
        changed = true;
    }
    let mut pre_changed = distributed;
    if has_v128_cand && crate::vecload::run(f) {
        pre_changed = true;
    }
    if has_bytes_bor {
        let byte_loads = crate::load_combine::joins_any_parts(f, decls);
        let tables = (!decls.datas.is_empty()).then_some(&data);
        pre_changed |= crate::vecload::join_bytes_with_policy(f, byte_loads, tables);
    }
    if has_float_bitcast {
        pre_changed |= crate::float_params::retype(f);
        pre_changed |= split_float_words(f);
    }
    if has_non_entry_int_param && fold_ord_params(f) {
        pre_changed = true;
    }
    if has_stack_truth_cand.get() && fold_truth_stack_args(f) {
        pre_changed = true;
    }
    if f.opt_size == OptSize::None && has_implied_cand.get() && fold_implied_params(f) {
        pre_changed = true;
    }
    if has_non_entry_int_param && has_bor && simplify_dead_param_bitfields(f) {
        pre_changed = true;
    }
    // A vtable or a callee known through a join: only looked for where an
    // indirect call is left, or a join may be given one address.
    if (has_call_indirect.get() || has_symbol_edge.get()) && crate::options().devirt && crate::devirt::run(f, &data) {
        pre_changed = true;
    }
    if pre_changed {
        changed = true;
        resolved = false;
        has_rem = false;
    }

    let ana = if f.layout.len() > 1 { Some(crate::util::analyses_rpo(f)) } else { None };
    let single_block = if f.layout.len() == 1 { [f.layout[0]] } else { [Block::INVALID] };
    let order: &[Block] = match &ana {
        Some(a) => a.rpo(),
        None if f.layout.len() == 1 => &single_block,
        None => &[],
    };
    if order.len() != f.layout.len() {
        // Unreachable blocks are dropped so every remaining use is visited
        // after its definition (RPO) and gets resolved below.
        let mut keep = BitSet::new(f.blocks.len());
        for b in order {
            keep.insert(b.index());
        }
        f.layout.retain(|b| keep.contains(b.index()));
        crate::util::pipe_fast_mark_cfg_dirty();
        changed = true;
        pre_changed = true;
    }
    if pre_changed {
        let (mut d0, mut d1, mut d2, mut d3, mut d4) = (false, false, false, false, false);
        scan_uses(f, &mut sc, resolved, false, &mut d0, &mut d1, &mut d2, &mut has_rem, &mut d3, &mut d4);
    }
    let composed = !sc.affine_blocks.is_empty() && {
        // A chain stays in the block of its root: the others are not looked up.
        sc.inst_block.resize(f.insts.len(), Block::INVALID);
        for &b in &sc.affine_blocks {
            for &i in f.block_insts(b) {
                sc.inst_block[i.index()] = b;
            }
        }
        affine::run(f, &sc.affine_blocks, &sc.uses, &mut sc.inst_block)
    };
    if (has_rem && simplify_remainder_tests(f, &sc.uses)) || composed {
        changed = true;
        let (mut d0, mut d1, mut d2, mut d3, mut d4, mut d5) = (false, false, false, false, false, false);
        scan_uses(f, &mut sc, false, false, &mut d0, &mut d1, &mut d2, &mut d3, &mut d4, &mut d5);
    }
    if !sc.memcmp_calls.is_empty() {
        finish_memcmp_use_sets(f, &mut sc.memcmp_calls, &mut sc.memcmp_eq, &mut sc.memcmp_sign);
    }
    // Operands only need resolving once something has been replaced (passes
    // leave no aliased operands behind).
    let mut alias_bloom = 0u64;
    let dom_bounds = if order.len() > 1 { DomUpperBounds::compute(f, order, ana.as_ref().unwrap()) } else { None };
    let mut cur_bounds: SmallVec<[(UpperBound, u128); 8]> = SmallVec::new();
    let CombineScratch { affine_blocks, mut out, mut uses, mut inst_block, memcmp_eq, memcmp_sign, memcmp_calls, mut known_umax, mut muls } = sc;
    known_umax.clear();
    let mut filled = Block::INVALID;
    let made_from = f.insts.len();
    for &b in order {
        cur_bounds.clear();
        if let Some(db) = &dom_bounds {
            db.fill_for_block(f, b, &mut cur_bounds);
        }
        let mut old = std::mem::take(&mut f.blocks[b.index()].insts);
        let cur_term = old.last().copied().filter(|&t| f.inst(t).is_terminator());
        let mut dirty_out = false;
        out.clear();
        for (idx, &inst) in old.iter().enumerate() {
            if alias_bloom != 0 {
                resolve_args_bloom(f, inst, alias_bloom);
            }
            // Fast skip for instruction kinds `simplify` never transforms.
            let skip = match *f.inst(inst) {
                InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Lifetime { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart
                | InstData::ReturnAddress
                | InstData::Jump { .. }
                | InstData::Return { .. }
                | InstData::Invoke { .. } => true,
                InstData::Iconst { ty, imm } => {
                    matches!(ty, Type::I64 | Type::I128) || (imm >= 0 && (imm as u64) <= ty.mask())
                }
                InstData::Load { addr, .. } => {
                    let a = if resolved { addr } else { f.resolve(addr) };
                    !matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::SymbolAddr { .. }
                                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                                | InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. }
                        )
                    )
                }
                InstData::Store { addr, .. } => {
                    let a = if resolved { addr } else { f.resolve(addr) };
                    !matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::Binary { op: BinaryOp::Iadd, .. }
                                | InstData::Unary { op: UnaryOp::NonNull, .. }
                        )
                    )
                }
                InstData::Call { .. } => {
                    old.get(idx + 1).is_some_and(|&next| matches!(*f.inst(next), InstData::Invoke { .. }))
                }
                _ => false,
            };
            if skip {
                if dirty_out {
                    out.push(inst);
                }
                continue;
            }
            let mut iters = 0;
            loop {
                let prev_len = out.len();
                let act = {
                    let mut c = Cx {
                        f,
                        out: &mut out,
                        decls,
                        data: &data,
                        memcmp_eq: &memcmp_eq,
                        memcmp_sign: &memcmp_sign,
                        uses: &mut uses,
                        known_umax: &mut known_umax,
                        dom_bounds: &cur_bounds,
                        cur_block: b,
                        old: &old,
                        unchanged_prefix: if dirty_out { 0 } else { idx },
                        inst_block: &mut inst_block,
                        filled: &mut filled,
                        cfg: ana.as_deref().map(|a| &a.cfg),
                        cur_term,
                    };
                    simplify(&mut c, inst)
                };
                if !dirty_out && (out.len() != prev_len || !matches!(act, Act::Keep)) {
                    dirty_out = true;
                    let added = out.len();
                    out.reserve(old.len().saturating_sub(idx) + idx);
                    out.resize(idx + added, Inst::INVALID);
                    out.copy_within(0..added, idx);
                    out[..idx].copy_from_slice(&old[..idx]);
                }
                match act {
                    Act::Keep => {
                        if dirty_out {
                            out.push(inst);
                        }
                        break;
                    }
                    Act::Replace(v) => {
                        let r = f.first_result(inst);
                        replace_uses(f, &mut uses, r, v);
                        alias_bloom |= 1u64 << (r.0 & 63);
                        changed = true;
                        break;
                    }
                    Act::Replace2(a, b2) => {
                        let (r0, r1) = (f.result(inst, 0), f.result(inst, 1));
                        replace_uses(f, &mut uses, r0, a);
                        replace_uses(f, &mut uses, r1, b2);
                        alias_bloom |= (1u64 << (r0.0 & 63)) | (1u64 << (r1.0 & 63));
                        changed = true;
                        break;
                    }
                    Act::Delete => {
                        changed = true;
                        break;
                    }
                    Act::Rewrite(d) => {
                        if d.is_terminator() {
                            crate::util::pipe_fast_mark_cfg_dirty();
                        }
                        if is_imul(&d) {
                            muls.push(inst);
                        }
                        // Edges taken from one table entry get a list each.
                        f.insts[inst.index()] = f.privatize_edges(d);
                        count_new_uses(f, &mut uses, inst);
                        changed = true;
                        iters += 1;
                        if iters >= 8 {
                            out.push(inst);
                            break;
                        }
                    }
                    Act::RewriteOperand(i, d) => {
                        f.insts[i.index()] = f.privatize_edges(d);
                        count_new_uses(f, &mut uses, i);
                        changed = true;
                        iters += 1;
                        if iters >= 8 {
                            out.push(inst);
                            break;
                        }
                    }
                }
            }
        }
        if dirty_out {
            old.clear();
            f.blocks[b.index()].insts = std::mem::replace(&mut out, old);
        } else {
            f.blocks[b.index()].insts = old;
        }
    }
    muls.extend((made_from..f.insts.len()).map(Inst::new).filter(|&i| is_imul(f.inst(i))));
    *chains = muls.iter().any(|&i| affine_chain(f, i).is_some());
    if out.capacity() > 1 << 16 {
        // Drop oversized scratch capacity instead of retaining it in TLS.
        #[allow(clippy::new_instead_of_clear)]
        {
            out = Vec::new();
        }
    }
    if uses.capacity() <= 1 << 16
        && inst_block.capacity() <= 1 << 16
        && memcmp_eq.capacity() <= 1 << 16
        && memcmp_sign.capacity() <= 1 << 16
        && memcmp_calls.capacity() <= 1 << 16
        && known_umax.capacity() <= 1 << 16
        && muls.capacity() <= 1 << 16
    {
        let _ = COMBINE_SCRATCH.try_with(|s| {
            *s.borrow_mut() = CombineScratch { affine_blocks, out, uses, inst_block, memcmp_eq, memcmp_sign, memcmp_calls, known_umax, muls };
        });
    }
    changed
}

/// Eliminates dead high-bit read-modify-writes on loop-carried integer block
/// parameters (`next = (param & clear_mask) | low`, as produced by SROA for
/// narrow fields inside padded words like `RangeInclusive::exhausted`) when no
/// use of `param` anywhere in the function can observe any bit in `clear_mask`.
fn simplify_dead_param_bitfields(f: &mut Function) -> bool {
    struct Cand {
        bor_inst: Inst,
        band_inst: Inst,
        pv: Value,
        low: Value,
        pb: Block,
        pi: usize,
        clear_mask: u128,
    }
    let Some(entry) = f.entry_block() else { return false };
    let mut cands: SmallVec<[Cand; 4]> = SmallVec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Binary { op: BinaryOp::Bor, args: [x, y] } = *f.inst(i) else { continue };
            for (masked, low) in [(x, y), (y, x)] {
                let mv = f.resolve(masked);
                let ValueDef::Result(bi, 0) = f.value_def(mv) else { continue };
                let InstData::Binary { op: BinaryOp::Band, args: [ba, bb] } = *f.inst(bi) else { continue };
                let (pv, clear_mask) = if let Some((_, k)) = iconst_of(f, bb) {
                    (f.resolve(ba), k)
                } else if let Some((_, k)) = iconst_of(f, ba) {
                    (f.resolve(bb), k)
                } else {
                    continue;
                };
                if clear_mask == 0 {
                    continue;
                }
                let ValueDef::Param(pb, pi) = f.value_def(pv) else { continue };
                if pb == entry || !f.value_type(pv).is_int() {
                    continue;
                }
                if possible_bits(f, low, 0) & clear_mask != 0 {
                    continue;
                }
                cands.push(Cand {
                    bor_inst: i,
                    band_inst: bi,
                    pv,
                    low: f.resolve(low),
                    pb,
                    pi: pi as usize,
                    clear_mask,
                });
                break;
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let only_edge_to_param = |f: &Function, i: Inst, target: Value, pb: Block, pi: usize| -> bool {
        let d = f.inst(i);
        match *d {
            InstData::Jump { .. } | InstData::Invoke { .. } => {}
            InstData::Brif { cond, .. } if f.resolve(cond) != target => {}
            InstData::Switch { arg, .. } if f.resolve(arg) != target => {}
            _ => return false,
        }
        (0..num_edges(f, i)).all(|e| {
            let bc = edge(f, i, e);
            f.list(bc.args)
                .iter()
                .enumerate()
                .all(|(idx, &av)| f.resolve(av) != target || (bc.block == pb && idx == pi))
        })
    };
    let mut changed = false;
    let mut dead_bors: SmallVec<[Inst; 4]> = SmallVec::new();
    for Cand { bor_inst, band_inst, pv, low, pb, pi, clear_mask } in cands {
        let bor_val = f.first_result(bor_inst);
        let band_val = f.first_result(band_inst);
        let mut ok = true;
        'scan: for &b in &f.layout {
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                // Check uses of `band_val`: must only be `bor_inst`.
                if i != bor_inst {
                    let mut bad = false;
                    f.for_each_arg(i, |v| {
                        if f.resolve(v) == band_val {
                            bad = true;
                        }
                    });
                    if bad {
                        ok = false;
                        break 'scan;
                    }
                }
                // Check uses of `bor_val` and `pv`.
                let mut uses_bor = false;
                let mut uses_p = false;
                f.for_each_arg(i, |v| {
                    let vr = f.resolve(v);
                    if vr == bor_val {
                        uses_bor = true;
                    }
                    if vr == pv {
                        uses_p = true;
                    }
                });
                if uses_bor && !only_edge_to_param(f, i, bor_val, pb, pi) {
                    ok = false;
                    break 'scan;
                }
                if uses_p && i != band_inst {
                    let safe_use = match *d {
                        InstData::Unary { op: UnaryOp::Trunc, ty: nt, arg } if f.resolve(arg) == pv => {
                            mask(nt, u128::MAX) & clear_mask == 0
                        }
                        InstData::Binary { op: BinaryOp::Band, args: [a, b2] } => {
                            let other = if f.resolve(a) == pv { b2 } else { a };
                            iconst_of(f, other).is_some_and(|(_, k)| k & clear_mask == 0)
                        }
                        _ => only_edge_to_param(f, i, pv, pb, pi),
                    };
                    if !safe_use {
                        ok = false;
                        break 'scan;
                    }
                }
            }
        }
        if ok {
            f.replace_uses(bor_val, low);
            dead_bors.push(bor_inst);
            changed = true;
        }
    }
    if !dead_bors.is_empty() {
        resolve_aliases(f);
        for &b in &f.layout {
            f.blocks[b.index()].insts.retain(|i| !dead_bors.contains(i));
        }
    }
    changed
}

/// Replaces 64-bit loads whose 32-bit halves are bitcast to floats with typed
/// float loads at the original load's exact program point. Eliminates int->FP
/// domain crossings (`movd`/`shr`), lets x86-64 fold loads into
/// `ucomiss`/`addss`, and exposes contiguous `load.f32` streams to SLP
/// vectorization. `float_params` handles whole words read as floats.
fn split_float_words(f: &mut Function) -> bool {
    // Zero-allocation fast gate: skip building `users` unless at least one
    // `bitcast.f32` reads a 32-bit half of a non-volatile `load.i64`.
    let has_cand = f.layout.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| {
            let InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F32, arg } = *f.inst(i) else { return false };
            let a = f.resolve(arg);
            match f.value_inst_data(a) {
                Some(InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: t_arg }) => {
                    let ta = f.resolve(*t_arg);
                    match f.value_inst_data(ta) {
                        Some(InstData::Load { ty: Type::I64, flags, .. }) if !flags.contains(MemFlags::VOLATILE) => true,
                        Some(InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [la, sh] })
                            if iconst_of(f, *sh).map(|(_, k)| k) == Some(32) =>
                        {
                            matches!(
                                f.value_inst_data(f.resolve(*la)),
                                Some(InstData::Load { ty: Type::I64, flags, .. }) if !flags.contains(MemFlags::VOLATILE)
                            )
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        })
    });
    if !has_cand {
        return false;
    }
    let mut users: Vec<SmallVec<[Inst; 4]>> = vec![SmallVec::new(); f.values.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| users[f.resolve(v).index()].push(i));
        }
    }
    let mut inserts: Vec<(Block, usize, SmallVec<[Inst; 2]>)> = Vec::new();
    let mut removed = BitSet::new(f.insts.len());

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let n = f.blocks[b.index()].insts.len();
        for pos in 0..n {
            let ld = f.blocks[b.index()].insts[pos];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(ld) else { continue };
            if flags.contains(MemFlags::VOLATILE) || ty != Type::I64 {
                continue;
            }
            let ld_val = f.first_result(ld);
            if users[ld_val.index()].is_empty() {
                continue;
            }
            let addr = f.resolve(addr);
            let nflags = flags.without(MemFlags::BOOL);

            // Little-endian: low half at `offset`, high half at `offset + 4`.
            let Some(hi_off) = offset.checked_add(4) else { continue };
            let mut lo_truncs: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut hi_shifts: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut has_store = false;
            let mut ok = true;
            for &u in &users[ld_val.index()] {
                match *f.inst(u) {
                    InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, .. } => lo_truncs.push(u),
                    InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [a, s] }
                        if f.resolve(a) == ld_val && iconst_of(f, s).map(|(_, k)| k) == Some(32) =>
                    {
                        hi_shifts.push(u);
                    }
                    InstData::Store { value, addr: sa, .. } if f.resolve(value) == ld_val && f.resolve(sa) != ld_val => {
                        has_store = true;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || (lo_truncs.is_empty() && hi_shifts.is_empty()) {
                continue;
            }

            let mut lo_bitcasts: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut lo_has_int = false;
            for &t in &lo_truncs {
                for &u in &users[f.first_result(t).index()] {
                    if matches!(*f.inst(u), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F32, .. }) {
                        lo_bitcasts.push(u);
                    } else {
                        lo_has_int = true;
                    }
                }
            }

            let mut hi_truncs: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut hi_bitcasts: SmallVec<[Inst; 2]> = SmallVec::new();
            let mut hi_has_int = false;
            let mut hi_ok = true;
            for &s in &hi_shifts {
                for &tu in &users[f.first_result(s).index()] {
                    if matches!(*f.inst(tu), InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, .. }) {
                        hi_truncs.push(tu);
                    } else {
                        hi_ok = false;
                        break;
                    }
                }
                if !hi_ok {
                    break;
                }
            }
            if !hi_ok {
                continue;
            }
            for &t in &hi_truncs {
                for &u in &users[f.first_result(t).index()] {
                    if matches!(*f.inst(u), InstData::Unary { op: UnaryOp::Bitcast, ty: Type::F32, .. }) {
                        hi_bitcasts.push(u);
                    } else {
                        hi_has_int = true;
                    }
                }
            }

            if (lo_bitcasts.is_empty() && hi_bitcasts.is_empty())
                || (lo_has_int && !lo_bitcasts.is_empty())
                || (hi_has_int && !hi_bitcasts.is_empty())
            {
                continue;
            }

            let mut batch: SmallVec<[Inst; 2]> = SmallVec::new();
            if !lo_bitcasts.is_empty() {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::F32, flags: nflags, addr, offset }, Type::F32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for u in lo_bitcasts {
                    f.replace_uses(f.first_result(u), nv);
                    removed.insert(u.index());
                }
                for t in lo_truncs {
                    removed.insert(t.index());
                }
            } else if !has_store && lo_has_int {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::I32, flags: nflags, addr, offset }, Type::I32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for t in lo_truncs {
                    f.replace_uses(f.first_result(t), nv);
                    removed.insert(t.index());
                }
            } else if !has_store {
                for t in lo_truncs {
                    removed.insert(t.index());
                }
            }

            if !hi_bitcasts.is_empty() {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::F32, flags: nflags.shifted(4), addr, offset: hi_off }, Type::F32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for u in hi_bitcasts {
                    f.replace_uses(f.first_result(u), nv);
                    removed.insert(u.index());
                }
                for t in hi_truncs {
                    removed.insert(t.index());
                }
                for s in hi_shifts {
                    removed.insert(s.index());
                }
            } else if !has_store && hi_has_int {
                let (ni, nv) = make1(f, InstData::Load { ty: Type::I32, flags: nflags.shifted(4), addr, offset: hi_off }, Type::I32);
                f.copy_loc(ld, ni);
                batch.push(ni);
                for t in hi_truncs {
                    f.replace_uses(f.first_result(t), nv);
                    removed.insert(t.index());
                }
                for s in hi_shifts {
                    removed.insert(s.index());
                }
            } else if !has_store {
                for t in hi_truncs {
                    removed.insert(t.index());
                }
                for s in hi_shifts {
                    removed.insert(s.index());
                }
            }

            if !batch.is_empty() {
                inserts.push((b, pos + 1, batch));
            }
            if !has_store {
                removed.insert(ld.index());
            }
        }
    }

    if inserts.is_empty() {
        return false;
    }
    inserts.sort_unstable_by_key(|(b, idx, _)| (*b, std::cmp::Reverse(*idx)));
    for (b, idx, batch) in inserts {
        f.blocks[b.index()].insts.splice(idx..idx, batch);
    }
    for &b in &f.layout {
        f.blocks[b.index()].insts.retain(|i| !removed.contains(i.index()));
    }
    resolve_aliases(f);
    true
}

/// Block params and select results that are only tested for truthiness
/// (every use is a truthiness position of [`for_each_non_truth_arg`]) get
/// `1` in place of a never-null stack address ([`nonnull_stack_addr`]).
/// `chunks.peek().is_none()` merges `&self.peeked`, an address inside the
/// `Peekable`'s slot, with null in a param that only a `brif` reads: that
/// edge is the only use that keeps `sroa` from promoting the iterator (its
/// `chunk_size` stays in memory and its tag checks stay in the loop).
/// Lean: `truthArgs_sim` (any CFG, back edges and several predecessors
/// included; select arms in `inst_rel`); `truthArgs_needs_truth_only` and
/// `truthArgs_needs_nonnull` show why each guard is needed.
fn fold_truth_stack_args(f: &mut Function) -> bool {
    let mut non_truth = BitSet::new(f.values.len());
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            for_each_non_truth_arg(f, i, |v| {
                non_truth.insert(f.resolve(v).index());
            });
        }
    }
    // A value read only through truthiness positions (an aliased one is read
    // through its target instead: leave it alone).
    let truth_only = |f: &Function, v: Value| f.resolve(v) == v && !non_truth.contains(v.index());
    let entry = f.entry_block();
    let mut plan: Vec<(Block, Inst)> = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let hit = match *f.inst(i) {
                InstData::Select { args: [x, y], .. } => {
                    (nonnull_stack_addr(f, x) || nonnull_stack_addr(f, y)) && truth_only(f, f.first_result(i))
                }
                // Not `switch`: its table may be shared by several terminators.
                InstData::Jump { .. } | InstData::Brif { .. } => {
                    let mut hit = false;
                    f.for_each_dest(i, |bc| {
                        if Some(bc.block) == entry {
                            return;
                        }
                        let ps = f.block_params(bc.block);
                        for (k, &a) in f.list(bc.args).iter().enumerate() {
                            hit |= nonnull_stack_addr(f, a) && ps.get(k).is_some_and(|&p| truth_only(f, p));
                        }
                    });
                    hit
                }
                _ => false,
            };
            if hit {
                plan.push((b, i));
            }
        }
    }
    if plan.is_empty() {
        return false;
    }
    for (b, i) in plan {
        let mut one: Option<(Type, Value)> = None;
        let mut new_insts: SmallVec<[Inst; 1]> = SmallVec::new();
        let mut one_of = |f: &mut Function, ty: Type| -> Option<Value> {
            if let Some((t, v)) = one
                && t == ty
            {
                return Some(v);
            }
            let (ci, cv) = make_const(f, ty, 1)?;
            new_insts.push(ci);
            one = Some((ty, cv));
            Some(cv)
        };
        match *f.inst(i) {
            InstData::Select { cond, args: [x, y] } => {
                let ty = f.value_type(x);
                let mut arm = |f: &mut Function, v: Value| if nonnull_stack_addr(f, v) { one_of(f, ty).unwrap_or(v) } else { v };
                let (x2, y2) = (arm(f, x), arm(f, y));
                *f.inst_mut(i) = InstData::Select { cond, args: [x2, y2] };
            }
            // Never a `switch` (see the plan above): `for_each_dest_mut`
            // would write into a table other terminators may share.
            InstData::Jump { .. } | InstData::Brif { .. } => {
                let mut dests: SmallVec<[(Block, ValueList); 2]> = SmallVec::new();
                f.for_each_dest(i, |bc| dests.push((bc.block, bc.args)));
                let mut lists: SmallVec<[Option<ValueList>; 2]> = SmallVec::new();
                for (db, args) in dests {
                    if Some(db) == entry {
                        lists.push(None);
                        continue;
                    }
                    let mut vals: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(args));
                    let mut changed = false;
                    for (k, v) in vals.iter_mut().enumerate() {
                        let p = f.block_params(db).get(k).copied();
                        if nonnull_stack_addr(f, *v)
                            && p.is_some_and(|p| truth_only(f, p))
                            && let Some(c) = one_of(f, f.value_type(*v))
                        {
                            *v = c;
                            changed = true;
                        }
                    }
                    lists.push(changed.then(|| f.make_list(&vals)));
                }
                let mut idx = 0;
                f.for_each_dest_mut(i, |bc| {
                    if let Some(Some(l)) = lists.get(idx) {
                        bc.args = *l;
                    }
                    idx += 1;
                });
            }
            _ => unreachable!("fold_truth_stack_args plans only selects, jumps and brifs"),
        }
        let insts = &mut f.blocks[b.index()].insts;
        let at = insts.iter().position(|&x| x == i).unwrap_or(insts.len());
        insts.splice(at..at, new_insts);
    }
    true
}

/// Most params of a block whose pairs [`fold_implied_params`] considers.
const IMPLIED_MAX_PARAMS: usize = 8;

/// `cond`, a `brif` condition, as `(block, index)` of a param of a non-entry
/// block with `2..=IMPLIED_MAX_PARAMS` params: where [`fold_implied_params`]
/// may pass a constant on the edge taken when it is nonzero.
fn implied_test_of(f: &Function, cond: Value) -> Option<(Block, usize)> {
    match f.value_def(f.resolve(cond)) {
        ValueDef::Param(b, i) if Some(b) != f.entry_block() && (2..=IMPLIED_MAX_PARAMS).contains(&f.block_params(b).len()) => {
            Some((b, usize::from(i)))
        }
        _ => None,
    }
}

/// `p != 0` implies `q == k`, for two params `p` and `q` of one block
/// (indexes `i`, `j`).
#[derive(Clone, Copy)]
struct Implied {
    b: Block,
    i: usize,
    j: usize,
    ty: Type,
    k: u128,
    live: bool,
}

/// Two params `p`, `q` of one block such that every edge into the block
/// passes the constant 0 for `p`, or the constant `k` for `q`, or two params
/// of one block that already satisfy `p' != 0 => q' == k`: then `p != 0`
/// implies `q == k` wherever both are visible (a block's params are bound
/// together and never reassigned; the largest such set of pairs is kept, so
/// loop-carried pairs qualify). On the edge a `brif p` takes when `p` is
/// nonzero, `q` is passed as `k`.
///
/// `Peekable<ChunksExact>` keeps the peeked `Option<&[T]>` as such a pair:
/// its pointer is null exactly when nothing was peeked, and every chunk is
/// `chunk_size` long, so once the loop knows the chunk's length its bounds
/// and null checks fold away.
///
/// Lean: `implied_sim` (any CFG, back edges included); `implied_needs_edge_guard`,
/// `implied_needs_then_edge` and `implied_needs_same_k` show why each guard is
/// needed.
fn fold_implied_params(f: &mut Function) -> bool {
    const MAX_PARAMS: usize = IMPLIED_MAX_PARAMS;
    const MAX_FACTS: usize = 256;
    if f.opt_size != OptSize::None {
        return false;
    }
    let Some(entry) = f.entry_block() else { return false };
    let param_of = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(b, i) if b != entry => Some((b, usize::from(i))),
        _ => None,
    };
    // Only where a `brif` tests a param of a block with a second param.
    let mut needed: FxHashSet<(Block, usize)> = FxHashSet::default();
    let mut work: SmallVec<[(Block, usize); 8]> = SmallVec::new();
    for &b in &f.layout {
        if let Some(&InstData::Brif { cond, .. }) = f.terminator(b).map(|t| f.inst(t))
            && let Some(ti) = implied_test_of(f, cond)
            && needed.insert(ti)
        {
            work.push(ti);
        }
    }
    if work.is_empty() {
        return false;
    }
    let mut incoming: Vec<SmallVec<[ValueList; 2]>> = vec![SmallVec::new(); f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| incoming[bc.block.index()].push(bc.args));
        }
    }
    let zero = |f: &Function, v: Value| iconst_of(f, f.resolve(v)).is_some_and(|(_, c)| c == 0);
    // Candidate pairs: unaliased params, `q` an integer, `p` 0 on some edge
    // or passed a candidate pair on some edge.
    let shape_ok = |f: &Function, b: Block| {
        let ps = f.block_params(b);
        b != entry
            && (2..=MAX_PARAMS).contains(&ps.len())
            && !incoming[b.index()].is_empty()
            && incoming[b.index()].iter().all(|&l| f.list(l).len() == ps.len())
    };
    let pair_ok = |f: &Function, b: Block, i: usize, j: usize| {
        let ps = f.block_params(b);
        i != j && f.resolve(ps[i]) == ps[i] && f.resolve(ps[j]) == ps[j] && f.value_type(ps[j]).is_int()
    };
    // Backward closure of `(b, i)` that are `brif`-tested or transitively feed one.
    while let Some((b, i)) = work.pop() {
        if !shape_ok(f, b) {
            continue;
        }
        for &l in &incoming[b.index()] {
            if let Some((b2, i2)) = param_of(f, f.list(l)[i])
                && shape_ok(f, b2)
                && needed.insert((b2, i2))
            {
                work.push((b2, i2));
            }
        }
    }
    let mut facts: Vec<Implied> = Vec::new();
    // `(block, i, j)` -> index into `facts`.
    let mut index: FxHashMap<(Block, usize, usize), usize> = FxHashMap::default();
    'seed: for &b in &f.layout {
        if !shape_ok(f, b) {
            continue;
        }
        let n = f.block_params(b).len();
        for i in 0..n {
            if !needed.contains(&(b, i)) {
                continue;
            }
            if !incoming[b.index()].iter().any(|&l| zero(f, f.list(l)[i])) {
                continue;
            }
            for j in 0..n {
                if !pair_ok(f, b, i, j) {
                    continue;
                }
                let ty = f.value_type(f.block_params(b)[j]);
                if !incoming[b.index()]
                    .iter()
                    .any(|&l| !zero(f, f.list(l)[i]) && iconst_of(f, f.resolve(f.list(l)[j])).is_some_and(|(t, _)| t == ty))
                {
                    continue;
                }
                if facts.len() == MAX_FACTS {
                    break 'seed;
                }
                index.insert((b, i, j), facts.len());
                facts.push(Implied { b, i, j, ty, k: 0, live: false });
            }
        }
    }
    if facts.is_empty() {
        return false;
    }
    // A pair passed on to another block's params.
    for _ in 0..MAX_PARAMS {
        let mut grew = false;
        'grow: for &b in &f.layout {
            if !shape_ok(f, b) {
                continue;
            }
            let n = f.block_params(b).len();
            for &l in &incoming[b.index()] {
                for i in 0..n {
                    if !needed.contains(&(b, i)) {
                        continue;
                    }
                    for j in 0..n {
                        if !pair_ok(f, b, i, j) || index.contains_key(&(b, i, j)) {
                            continue;
                        }
                        if let (Some((b2, i2)), Some((b3, j2))) = (param_of(f, f.list(l)[i]), param_of(f, f.list(l)[j]))
                            && b2 == b3
                            && index.contains_key(&(b2, i2, j2))
                        {
                            if facts.len() == MAX_FACTS {
                                break 'grow;
                            }
                            index.insert((b, i, j), facts.len());
                            facts.push(Implied { b, i, j, ty: f.value_type(f.block_params(b)[j]), k: 0, live: false });
                            grew = true;
                        }
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    let find = |b: Block, i: usize, j: usize| index.get(&(b, i, j)).copied();
    // `k` of each pair: a constant `q` on an edge where `p` is not 0, or
    // the `k` of the pair the edge passes.
    for _ in 0..facts.len() + 1 {
        let mut grew = false;
        for n in 0..facts.len() {
            if facts[n].live {
                continue;
            }
            let Implied { b, i, j, ty, .. } = facts[n];
            let Some(&l) = incoming[b.index()].iter().find(|&&l| !zero(f, f.list(l)[i])) else {
                continue;
            };
            let (a, c) = (f.list(l)[i], f.list(l)[j]);
            let k = match iconst_of(f, f.resolve(c)) {
                Some((t, k)) if t == ty => Some(k),
                Some(_) => None,
                None => match (param_of(f, a), param_of(f, c)) {
                    (Some((b2, i2)), Some((b3, j2))) if b2 == b3 => {
                        find(b2, i2, j2).filter(|&m| facts[m].live && facts[m].ty == ty).map(|m| facts[m].k)
                    }
                    _ => None,
                },
            };
            if let Some(k) = k {
                facts[n].k = k;
                facts[n].live = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    // Keep only pairs every edge supports (the largest such set).
    loop {
        let mut dropped = false;
        for n in 0..facts.len() {
            let x = facts[n];
            if !x.live {
                continue;
            }
            let ok = incoming[x.b.index()].iter().all(|&l| {
                let (a, c) = (f.list(l)[x.i], f.list(l)[x.j]);
                zero(f, a)
                    || iconst_of(f, f.resolve(c)) == Some((x.ty, x.k))
                    || match (param_of(f, a), param_of(f, c)) {
                        (Some((b2, i2)), Some((b3, j2))) if b2 == b3 => find(b2, i2, j2)
                            .is_some_and(|m| facts[m].live && facts[m].ty == x.ty && facts[m].k == x.k),
                        _ => false,
                    }
            });
            if !ok {
                facts[n].live = false;
                dropped = true;
            }
        }
        if !dropped {
            break;
        }
    }
    if !facts.iter().any(|x| x.live) {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let bb = f.layout[bi];
        let Some(t) = f.terminator(bb) else { continue };
        let InstData::Brif { cond, then_dest, .. } = *f.inst(t) else { continue };
        let Some((b, i)) = param_of(f, cond) else { continue };
        let ps = f.block_params(b);
        let qs: SmallVec<[(Value, Type, u128); 2]> =
            facts.iter().filter(|x| x.live && x.b == b && x.i == i).map(|x| (ps[x.j], x.ty, x.k)).collect();
        if qs.is_empty() {
            continue;
        }
        let mut vals: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(then_dest.args));
        let mut new_insts: SmallVec<[Inst; 2]> = SmallVec::new();
        for v in vals.iter_mut() {
            let r = f.resolve(*v);
            if let Some(&(_, ty, k)) = qs.iter().find(|&&(q, _, _)| q == r)
                && let Some((ci, cv)) = make_const(f, ty, k)
            {
                new_insts.push(ci);
                *v = cv;
            }
        }
        if new_insts.is_empty() {
            continue;
        }
        let l = f.make_list(&vals);
        if let InstData::Brif { then_dest, .. } = f.inst_mut(t) {
            then_dest.args = l;
        }
        let insts = &mut f.blocks[bb.index()].insts;
        let at = insts.iter().position(|&x| x == t).unwrap_or(insts.len());
        insts.splice(at..at, new_insts);
        changed = true;
    }
    changed
}

/// Most tests of one param that [`fold_ord_params`] turns into params of
/// their own (each an i8 param, against the one it removes).
const ORD_PARAM_TESTS: usize = 2;

/// A block param that only receives three-way comparisons (`Ordering`s,
/// see [`ord3`]) or constants, and is only tested against constants
/// (`icmp cc p, k` on either side, or `brif p`): each test moves to the
/// incoming edges, where it is a compare of that edge's operands or a
/// constant, and the param goes away.
///
/// ```text
/// a:  o1 = (x > y) - (x < y)            a:  t1 = x < y
///     brif (x != y), j(o1), b               brif (x != y), j(t1), b
/// b:  o2 = (z > w) - (z < w)     =>     b:  t2 = z < w
///     jump j(o2)                            jump j(t2)
/// j(o): n = o != 2  ; Option niche      j(t): n = 1
///       lt = o < 0                            lt = t
/// ```
/// Lexicographic `cmp` chains (tuples, derived `PartialOrd::lt`, sort
/// comparators) merge their `Ordering`s in a param before testing it,
/// often more than once (`partial_cmp`'s `None` niche, then the sign):
/// otherwise each way in materializes the `Ordering` (`cset`, `csinv`) and
/// the join sign-extends and compares it. Tests that agree on every edge
/// share a param; one decided the same way on every edge is a constant.
/// `jump_thread`'s `sink_ord_compares` only takes a param with one use.
fn fold_ord_params(f: &mut Function) -> bool {
    let entry = f.entry_block();
    // Fast pre-check: an ord3 param requires at least one non-entry block
    // with an integer param AND at least one incoming edge arg that is an
    // ord3 expression. This avoids building `incoming_edges` on >99% of functions.
    if !f.layout.iter().any(|&b| Some(b) != entry && f.block_params(b).iter().any(|&p| f.value_type(p).is_int())) {
        return false;
    }
    let mut has_ord_edge = false;
    'scan: for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| {
            if has_ord_edge || Some(bc.block) == entry || bc.args.is_empty() {
                return;
            }
            for &a in f.list(bc.args) {
                if ord3(f, a, 0).is_some() {
                    has_ord_edge = true;
                    return;
                }
            }
        });
        if has_ord_edge {
            break 'scan;
        }
    }
    if !has_ord_edge {
        return false;
    }
    let mut incoming: Option<IncomingEdges> = None;
    let mut changed = false;
    // One param per round: a rewrite changes the uses the next one sees.
    for _ in 0..64 {
        let Some(found) = find_ord_param(f, entry, &mut incoming) else { break };
        let edges = &incoming.as_ref().unwrap()[found.block.index()];
        apply_ord_param(f, found, edges);
        changed = true;
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// A param for [`fold_ord_params`]: its block and index, the distinct
/// tests (each one's outcome on every incoming edge, a constant or the
/// compare of that edge's operands), and its uses with the test each makes.
struct OrdParam {
    block: Block,
    index: u16,
    tests: Vec<Vec<Result<bool, InstData>>>,
    uses: Vec<(Block, Inst, usize)>,
}

fn find_ord_param(f: &Function, entry: Option<Block>, incoming: &mut Option<IncomingEdges>) -> Option<OrdParam> {
    let mut cands: Vec<(Block, u16, Value)> = Vec::new();
    for &b in &f.layout {
        if Some(b) == entry || !f.block_params(b).iter().any(|&p| f.value_type(p).is_int()) {
            continue;
        }
        let edges = &incoming.get_or_insert_with(|| incoming_edges(f))[b.index()];
        if edges.is_empty() || edges.iter().any(|&(t, _)| matches!(f.inst(t), InstData::Invoke { .. })) {
            continue;
        }
        // Two switches sharing one SwitchRef share its edge argument lists;
        // inserting predecessor-local compares would violate SSA dominance.
        let shared_switch = edges.iter().enumerate().any(|(i, &(t1, _))| {
            let InstData::Switch { table: s1, .. } = *f.inst(t1) else { return false };
            edges[i + 1..].iter().any(|&(t2, _)| t2 != t1 && matches!(*f.inst(t2), InstData::Switch { table: s2, .. } if s2 == s1))
        });
        if shared_switch {
            continue;
        }
        for (pi, &p) in f.block_params(b).iter().enumerate() {
            let ty = f.value_type(p);
            if !ty.is_int() {
                continue;
            }
            let mut ord = false;
            let ok = edges.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi]);
                if f.value_type(a) != ty {
                    return false;
                }
                if iconst_of(f, a).is_some() {
                    return true;
                }
                let is_ord = ord3(f, a, 0).is_some();
                ord |= is_ord;
                is_ord
            });
            if ok && ord {
                cands.push((b, pi as u16, p));
            }
        }
    }
    if cands.is_empty() {
        return None;
    }
    // Uses of the candidates: (block, inst), each inst once.
    let mut slot = vec![usize::MAX; f.values.len()];
    for (n, &(_, _, p)) in cands.iter().enumerate() {
        slot[p.index()] = n;
    }
    let mut uses: Vec<Vec<(Block, Inst)>> = vec![Vec::new(); cands.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let n = slot[f.resolve(v).index()];
                if n != usize::MAX && uses[n].last() != Some(&(b, i)) {
                    uses[n].push((b, i));
                }
            });
        }
    }
    let edges_of = |b: Block| &incoming.as_ref().unwrap()[b.index()];
    'cand: for (n, &(b, pi, p)) in cands.iter().enumerate() {
        let ty = f.value_type(p);
        let mut asked: Vec<(IntCC, u128)> = Vec::new();
        let mut which: Vec<usize> = Vec::new();
        for &(_, i) in &uses[n] {
            let test = match *f.inst(i) {
                InstData::Icmp { cc, args: [l, r] } => {
                    let (l, r) = (f.resolve(l), f.resolve(r));
                    match (l == p, r == p) {
                        (true, false) => (cc, iconst_of(f, r).map(|c| c.1)),
                        (false, true) => (cc.swap(), iconst_of(f, l).map(|c| c.1)),
                        _ => continue 'cand,
                    }
                }
                // `brif p` tests the whole value against zero.
                InstData::Brif { cond, then_dest, else_dest }
                    if f.resolve(cond) == p
                        && !f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&a| f.resolve(a) == p) =>
                {
                    (IntCC::Ne, Some(0))
                }
                _ => continue 'cand,
            };
            let (cc, Some(k)) = test else { continue 'cand };
            let at = asked.iter().position(|&t| t == (cc, k)).unwrap_or_else(|| {
                asked.push((cc, k));
                asked.len() - 1
            });
            which.push(at);
        }
        if asked.is_empty() {
            continue;
        }
        // Each test's outcome on every edge.
        let mut outcomes: Vec<Vec<Result<bool, InstData>>> = Vec::with_capacity(asked.len());
        for &(cc, k) in &asked {
            let test = |v: u128| fold::icmp(cc, ty, v, k);
            let mut out = Vec::new();
            for &(t, e) in edges_of(b) {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                let r = match iconst_of(f, a) {
                    Some((_, c)) => Ok(test(c)),
                    None => match ord_test(f, a, test) {
                        Some(r) => r,
                        None => continue 'cand,
                    },
                };
                out.push(r);
            }
            outcomes.push(out);
        }
        // Tests with the same outcomes everywhere share a param.
        let mut tests: Vec<Vec<Result<bool, InstData>>> = Vec::new();
        let mut merged = vec![0; asked.len()];
        for (t, out) in outcomes.into_iter().enumerate() {
            merged[t] = tests.iter().position(|o| *o == out).unwrap_or_else(|| {
                tests.push(out);
                tests.len() - 1
            });
        }
        let params = tests.iter().filter(|o| ord_outcome_const(o).is_none()).count();
        if params > ORD_PARAM_TESTS || f.block_params(b).len() + params > u16::MAX as usize {
            continue;
        }
        let uses = uses[n].iter().zip(&which).map(|(&(ub, i), &t)| (ub, i, merged[t])).collect();
        return Some(OrdParam { block: b, index: pi, tests, uses });
    }
    None
}

/// The value of a test that every edge decides the same way.
fn ord_outcome_const(o: &[Result<bool, InstData>]) -> Option<bool> {
    let Ok(first) = *o.first()? else { return None };
    o.iter().all(|r| *r == Ok(first)).then_some(first)
}

fn apply_ord_param(f: &mut Function, found: OrdParam, edges: &[(Inst, u32)]) {
    let OrdParam { block: b, index: pi, tests, uses } = found;
    // A new param for each test that is not a constant.
    let news: Vec<Result<Value, bool>> = tests
        .iter()
        .map(|o| match ord_outcome_const(o) {
            Some(c) => Err(c),
            None => Ok(f.append_block_param(b, Type::I8)),
        })
        .collect();
    for (ei, &(t, e)) in edges.iter().enumerate() {
        let pred = f.layout.iter().copied().find(|&pb| f.terminator(pb) == Some(t)).unwrap();
        let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for (o, n) in tests.iter().zip(&news) {
            if n.is_err() {
                continue;
            }
            let (i, v) = match o[ei] {
                Ok(c) => make_const(f, Type::I8, c as u128).unwrap(),
                Err(d) => make1(f, d, Type::I8),
            };
            insts.push(i);
            vals.push(v);
        }
        let at = f.blocks[pred.index()].insts.len() - 1;
        f.blocks[pred.index()].insts.splice(at..at, insts);
        append_edge_args(f, t, e as usize, &vals);
    }
    for (ub, i, t) in uses {
        let pos = f.block_insts(ub).iter().position(|&x| x == i).unwrap();
        let v = match news[t] {
            Ok(np) => np,
            Err(c) => {
                let (ci, cv) = make_const(f, Type::I8, c as u128).unwrap();
                f.blocks[ub.index()].insts.insert(pos, ci);
                cv
            }
        };
        if let InstData::Brif { cond, .. } = f.inst_mut(i) {
            *cond = v;
        } else {
            let old = f.first_result(i);
            f.replace_uses(old, v);
            f.blocks[ub.index()].insts.retain(|&x| x != i);
        }
    }
    let mut keep = vec![true; f.block_params(b).len()];
    keep[pi as usize] = false;
    remove_block_params(f, b, &keep, edges);
}

/// Fold tests that depend on the remainder before strength reduction
/// expands it into a quotient, multiply and subtract.
/// Leave direct truth tests alone: folding them before if-conversion changed
/// loop schedules and regressed cycles despite reducing instruction counts.
fn simplify_remainder_tests(f: &mut Function, uses: &[u32]) -> bool {
    type SiblingDivs = SmallVec<[(bool, Value, Type, u128); 4]>;
    let mut changed = false;
    let mut sibling_divs: Option<SiblingDivs> = None;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[idx];
            let InstData::Icmp { cc, args: [a, rhs] } = *f.inst(i) else {
                idx += 1;
                continue;
            };
            if cc.is_signed() {
                idx += 1;
                continue;
            }
            let (cc, tested, bound) = if let Some((_, k)) = iconst_of(f, rhs) {
                (cc, a, k)
            } else if let Some((_, k)) = iconst_of(f, a) {
                (cc.swap(), rhs, k)
            } else {
                idx += 1;
                continue;
            };
            if bound != 0
                && let Some(t) = remainder_bound_test(f, cc, tested, bound)
            {
                f.insts[i.index()] = InstData::Iconst { ty: Type::I8, imm: i64::from(t) };
                changed = true;
                idx += 1;
                continue;
            }
            // Signed and unsigned power-of-two divisors divide the input
            // exactly when its low bits are zero; non-power-of-two divisors
            // use Granlund-Montgomery exact divisibility when the remainder
            // has a single use and no sibling `udiv`/`sdiv` shares the quotient.
            let tested_r = f.resolve(tested);
            if bound == 0
                && matches!(cc, IntCC::Eq | IntCC::Ne)
                && let Some(&InstData::Binary { op: op @ (BinaryOp::Srem | BinaryOp::Urem), args: [x, d] }) = f.value_inst_data(tested_r)
                && let Some((ty, k)) = iconst_of(f, d)
                && ty.bits() <= 64
            {
                let x = f.resolve(x);
                let divisor = if op == BinaryOp::Srem { sext(ty, k).unsigned_abs() } else { k };
                if divisor.is_power_of_two()
                    && let Some((ki, kv)) = make_const(f, ty, divisor - 1)
                {
                    let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [x, kv] }, ty);
                    f.copy_loc(i, ki);
                    f.copy_loc(i, mi);
                    f.blocks[b.index()].insts.splice(idx..idx, [ki, mi]);
                    match &mut f.insts[i.index()] {
                        InstData::Icmp { args, .. } => {
                            for v in args { if *v == tested { *v = mv; } }
                        }
                        _ => unreachable!(),
                    }
                    changed = true;
                    idx += 3;
                    continue;
                }
                if uses.get(tested_r.index()).copied() == Some(1) {
                    let is_signed = op == BinaryOp::Srem;
                    let divs = sibling_divs.get_or_insert_with(|| {
                        let mut out = SmallVec::new();
                        for &blk in &f.layout {
                            for &inst in f.block_insts(blk) {
                                if let InstData::Binary { op: dop @ (BinaryOp::Udiv | BinaryOp::Sdiv), args: [dx, dd] } = *f.inst(inst)
                                    && let Some((dty, dk)) = iconst_of(f, dd)
                                {
                                    out.push((dop == BinaryOp::Sdiv, f.resolve(dx), dty, dk));
                                }
                            }
                        }
                        out
                    });
                    let has_sibling = divs.iter().any(|&(s, dx, dty, dk)| s == is_signed && dx == x && dty == ty && dk == k);
                    if !has_sibling {
                        let new_cc = if cc == IntCC::Eq { IntCC::Ule } else { IntCC::Ugt };
                        let mut new_insts: SmallVec<[Inst; 8]> = SmallVec::new();
                        let built = if is_signed {
                            magic::signed_divisible(sext(ty, k), ty.bits()).and_then(|p| {
                                let (invi, invv) = make_const(f, ty, p.inv)?;
                                let (mi, prod) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [x, invv] }, ty);
                                // CRITICAL: add `a << k` BEFORE `rotr` (rotating first is unsound for even divisors).
                                let (addi, addv) = make_const(f, ty, p.addend)?;
                                let (si, sum) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [prod, addv] }, ty);
                                new_insts.extend([invi, mi, addi, si]);
                                let lhs = if p.shift > 0 {
                                    let (shi, shv) = make_const(f, ty, p.shift as u128)?;
                                    let (ri, rv) = make1(f, InstData::Binary { op: BinaryOp::Rotr, args: [sum, shv] }, ty);
                                    new_insts.extend([shi, ri]);
                                    rv
                                } else {
                                    sum
                                };
                                let (bi, bv) = make_const(f, ty, p.bound)?;
                                new_insts.push(bi);
                                Some((lhs, bv))
                            })
                        } else {
                            magic::unsigned_divisible(k, ty.bits()).and_then(|p| {
                                let (invi, invv) = make_const(f, ty, p.inv)?;
                                let (mi, prod) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [x, invv] }, ty);
                                new_insts.extend([invi, mi]);
                                let lhs = if p.shift > 0 {
                                    let (shi, shv) = make_const(f, ty, p.shift as u128)?;
                                    let (ri, rv) = make1(f, InstData::Binary { op: BinaryOp::Rotr, args: [prod, shv] }, ty);
                                    new_insts.extend([shi, ri]);
                                    rv
                                } else {
                                    prod
                                };
                                let (bi, bv) = make_const(f, ty, p.qmax)?;
                                new_insts.push(bi);
                                Some((lhs, bv))
                            })
                        };
                        if let Some((lhs, bound_v)) = built {
                            for &ni in &new_insts {
                                f.copy_loc(i, ni);
                            }
                            let added = new_insts.len();
                            f.blocks[b.index()].insts.splice(idx..idx, new_insts);
                            f.insts[i.index()] = InstData::Icmp { cc: new_cc, args: [lhs, bound_v] };
                            changed = true;
                            idx += added + 1;
                            continue;
                        }
                    }
                }
            }
            idx += 1;
        }
    }
    changed
}

/// An unsigned remainder by a nonzero constant is below the divisor.
/// This range survives zero extension (common for narrow Rust indices).
fn remainder_bound_test(f: &Function, cc: IntCC, mut rem: Value, k: u128) -> Option<bool> {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(rem) else { break };
        rem = arg;
    }
    let &InstData::Binary { op: BinaryOp::Urem, args: [_, d] } = f.value_inst_data(rem)? else { return None };
    let max = iconst_of(f, d)?.1.checked_sub(1)?;
    icmp_unsigned_limit(cc, max, k)
}

fn icmp_unsigned_limit(cc: IntCC, max: u128, k: u128) -> Option<bool> {
    match cc {
        IntCC::Ult | IntCC::Ne if max < k => Some(true),
        IntCC::Uge | IntCC::Eq if max < k => Some(false),
        IntCC::Ule if max <= k => Some(true),
        IntCC::Ugt if max <= k => Some(false),
        _ => None,
    }
}

fn is_bool(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Icmp { .. } | InstData::Fcmp { .. }))
        || (f.value_type(v) == Type::I8 && umax_of(f, v, 0) <= 1)
}

/// Flipping the only possible set bit inverts a nonzero test. Keep
/// any other uses of the XOR intact, including the numeric result.
fn flipped_bit(c: &Cx, cond: Value) -> Option<Value> {
    let InstData::Binary {
        op: BinaryOp::Bxor,
        args: [a, b],
    } = c.def(cond)?
    else {
        return None;
    };
    let (x, bit) = if let Some(bit) = c.ic(b) {
        (a, bit)
    } else {
        (b, c.ic(a)?)
    };
    (bit.is_power_of_two() && possible_bits(c.f, x, 0) == bit).then_some(x)
}

/// The bits of `v` that may be set.
pub(crate) fn possible_bits(f: &Function, v: Value, depth: u32) -> u128 {
    let ty = f.value_type(v);
    let full = mask(ty, u128::MAX);
    if !ty.is_int() {
        return u128::MAX;
    }
    if depth > 4 {
        return full;
    }
    let from_umax = |f: &Function| {
        let um = umax_of(f, v, depth);
        if um == 0 { 0 } else { (u128::MAX >> um.leading_zeros()) & full }
    };
    let Some(d) = f.value_inst_data(v) else { return full };
    match *d {
        InstData::Iconst { .. } => iconst_of(f, v).unwrap().1,
        InstData::Binary { op, args: [a, b] } => match op {
            BinaryOp::Band => possible_bits(f, a, depth + 1) & possible_bits(f, b, depth + 1),
            BinaryOp::Bor | BinaryOp::Bxor => possible_bits(f, a, depth + 1) | possible_bits(f, b, depth + 1),
            BinaryOp::Ishl => match iconst_of(f, b) {
                Some((_, s)) if s < ty.bits() as u128 => (possible_bits(f, a, depth + 1) << s) & full,
                _ => full,
            },
            BinaryOp::Ushr => match iconst_of(f, b) {
                Some((_, s)) if s < ty.bits() as u128 => possible_bits(f, a, depth + 1) >> s,
                _ => from_umax(f),
            },
            _ => from_umax(f),
        },
        // Extensions and truncations keep the bits of their operand (a
        // field masked when it was packed, read back through a narrower or
        // wider type).
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => possible_bits(f, arg, depth + 1) & full,
        // The bits above the operand are copies of its sign bit.
        InstData::Unary { op: UnaryOp::Sext, arg, .. } => {
            let from = mask(f.value_type(arg), u128::MAX);
            let p = possible_bits(f, arg, depth + 1) & from;
            if p & (from ^ (from >> 1)) == 0 { p } else { p | (full & !from) }
        }
        InstData::Select { args: [a, b], .. } => (possible_bits(f, a, depth + 1) | possible_bits(f, b, depth + 1)) & full,
        _ => from_umax(f),
    }
}

/// What can stand for a value where only some of its bits are read.
enum Demanded {
    /// Nothing simpler than the value itself.
    Same,
    Val(Value),
    Const(u128),
}

/// A value or constant that agrees with `v` on the bits of `want`, found
/// by leaving out the `or`, `xor` and `and` operands that cannot change
/// those bits.
fn demanded(f: &Function, v: Value, want: u128, depth: u32) -> Demanded {
    let v = f.resolve(v);
    if let Some((_, k)) = iconst_of(f, v) {
        return Demanded::Const(k);
    }
    if !f.value_type(v).is_int() || depth > 6 {
        return Demanded::Same;
    }
    if possible_bits(f, v, 0) & want == 0 {
        return Demanded::Const(0);
    }
    let through = |x: Value| match demanded(f, x, want, depth + 1) {
        Demanded::Same => Demanded::Val(f.resolve(x)),
        d => d,
    };
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] })
            if possible_bits(f, x, 0) & possible_bits(f, y, 0) == 0 =>
        {
            if possible_bits(f, x, 0) & want == 0 {
                through(y)
            } else if possible_bits(f, y, 0) & want == 0 {
                through(x)
            } else {
                Demanded::Same
            }
        }
        // Bits that the constant sets anyway.
        Some(&InstData::Binary { op: BinaryOp::Bor, args: [_, y] }) if iconst_of(f, y).is_some_and(|(_, k)| !k & want == 0) => {
            Demanded::Const(want)
        }
        Some(&InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] }) => {
            if possible_bits(f, x, 0) & want == 0 {
                through(y)
            } else if possible_bits(f, y, 0) & want == 0 {
                through(x)
            } else {
                Demanded::Same
            }
        }
        Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] }) => {
            let through_mask = |x: Value, k: u128| {
                let sub = want & k;
                if sub == want {
                    return through(x);
                }
                let cleared = want & !k;
                match demanded(f, x, sub, depth + 1) {
                    Demanded::Const(c) => Demanded::Const(c & k),
                    Demanded::Val(w) if possible_bits(f, w, 0) & cleared == 0 => Demanded::Val(w),
                    Demanded::Same if possible_bits(f, x, 0) & cleared == 0 => Demanded::Val(f.resolve(x)),
                    _ => Demanded::Same,
                }
            };
            if let Some((_, k)) = iconst_of(f, y) {
                through_mask(x, k)
            } else if let Some((_, k)) = iconst_of(f, x) {
                through_mask(y, k)
            } else {
                Demanded::Same
            }
        }
        _ => Demanded::Same,
    }
}

/// A value that agrees with `v` on the bits of `want`, rebuilt without
/// the `xor`, `or` and `and` constants that cannot change those bits
/// anywhere in the tree of bit operations (`and`, `or`, `xor`, `not`)
/// that only feeds the bits read. `!(x ^ k) & m` is `!x & m` when `k`
/// has no bit of `m`: the SWAR test of a byte, `(c ^ b) - 0x01.. & !(c
/// ^ b) & 0x80..`, whose tested byte has its top bit clear. `None` when
/// nothing is left out. Only single-use nodes are rebuilt.
fn narrow_demanded(c: &mut Cx, v: Value, want: u128, depth: u32) -> Option<Value> {
    let v = c.f.resolve(v);
    if depth > 8 || !c.f.value_type(v).is_int() {
        return None;
    }
    if possible_bits(c.f, v, 0) & want == 0 {
        return (c.ic(v) != Some(0)).then(|| c.konst(c.ty(v), 0)).flatten();
    }
    let d = c.def(v)?;
    // An operand that leaves the wanted bits as they are: no new node.
    if let InstData::Binary { op: op @ (BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Band), args: [x, y] } = d
        && let Some(k) = c.ic(y)
    {
        let skip = match op {
            BinaryOp::Band => k & want == want,
            _ => k & want == 0,
        };
        if skip {
            let x = c.f.resolve(x);
            return Some(narrow_demanded(c, x, want, depth + 1).unwrap_or(x));
        }
    }
    if !c.single_use(v) {
        return None;
    }
    match d {
        InstData::Binary { op: op @ (BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Band), args: [x, y] } => {
            // For `band`, narrow `x` using `y`'s known-zero bits first, then
            // compute `y`'s demand from the *narrowed* `x` so both sides
            // never drop the same zeroing mask simultaneously.
            let wx = if op == BinaryOp::Band { want & possible_bits(c.f, y, 0) } else { want };
            let nx = narrow_demanded(c, x, wx, depth + 1);
            let x_after = nx.unwrap_or(x);
            let wy = if op == BinaryOp::Band { want & possible_bits(c.f, x_after, 0) } else { want };
            let ny = narrow_demanded(c, y, wy, depth + 1);
            if nx.is_none() && ny.is_none() {
                return None;
            }
            let y_after = ny.unwrap_or(y);
            match op {
                BinaryOp::Bor | BinaryOp::Bxor => {
                    if c.ic(x_after) == Some(0) {
                        return Some(y_after);
                    }
                    if c.ic(y_after) == Some(0) {
                        return Some(x_after);
                    }
                    Some(c.bin(op, x_after, y_after))
                }
                BinaryOp::Band => {
                    if let Some(k) = c.ic(y_after)
                        && possible_bits(c.f, x_after, 0) & !k == 0
                    {
                        return Some(x_after);
                    }
                    Some(c.bin(op, x_after, y_after))
                }
                _ => unreachable!(),
            }
        }
        InstData::Unary { op: UnaryOp::Bnot, ty, arg } => {
            let n = narrow_demanded(c, arg, want, depth + 1)?;
            Some(c.ins(InstData::Unary { op: UnaryOp::Bnot, ty, arg: n }, ty))
        }
        _ => None,
    }
}

/// Do `a` and `b` hold the same value: the same value, or the same pure
/// operation on the same operands (`!x` written twice)?
fn same_value(f: &Function, a: Value, b: Value) -> bool {
    let (a, b) = (f.resolve(a), f.resolve(b));
    if a == b {
        return true;
    }
    match (f.value_inst_data(a), f.value_inst_data(b)) {
        (Some(&InstData::Unary { op, ty, arg }), Some(&InstData::Unary { op: op2, ty: ty2, arg: arg2 })) => {
            op == op2 && ty == ty2 && f.resolve(arg) == f.resolve(arg2) && op == UnaryOp::Bnot
        }
        _ => false,
    }
}

/// A bound on a sum also bounds each operand when the sum cannot wrap.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UpperBound {
    Scalar(Value),
    Sum(Value, Value),
}

impl UpperBound {
    fn applies(self, f: &Function, v: Value) -> bool {
        match self {
            Self::Scalar(x) => x == v,
            Self::Sum(x, y) => {
                if x == v || y == v {
                    return true;
                }
                let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(v) else {
                    return false;
                };
                let pair = (f.resolve(a), f.resolve(b));
                pair == (x, y) || pair == (y, x)
            }
        }
    }
}

/// Dominating branch upper bounds (`icmp` + `brif` targeting a
/// single-predecessor block), stored as two persistent linked chains per block
/// (unsigned upper bounds `u(x) <= k` and non-negative signed upper bounds
/// `s(x) <= k`).
struct DomUpperBounds {
    umax_arena: Vec<(UpperBound, u128, u32)>,
    block_umax: Vec<u32>,
}

#[derive(Clone, Copy)]
enum BranchFact {
    Umax(Value, u128),
    Smax(Value, u128),
    Fits(Value, Value, u128),
}

impl DomUpperBounds {
    fn compute(f: &Function, order: &[Block], ana: &crate::util::Analyses) -> Option<Self> {
        let cfg = &ana.cfg;
        let mut raw_facts: Vec<(Block, BranchFact)> = Vec::new();
        for &b in order {
            let Some(term) = f.terminator(b) else { continue };
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
            if then_dest.block == else_dest.block {
                continue;
            }
            let then_single = cfg.preds(then_dest.block).len() == 1;
            let else_single = cfg.preds(else_dest.block).len() == 1;
            if !then_single && !else_single {
                continue;
            }
            let Some(&InstData::Icmp { cc, args: [lhs, rhs] }) = f.value_inst_data(f.resolve(cond)) else { continue };
            let (x, cc, k) = match (iconst_of(f, lhs), iconst_of(f, rhs)) {
                (None, None) => {
                    // On the edge x <= K - y the sum is bounded by K only
                    // if the subtraction cannot wrap. Check that below,
                    // once the bounds from all dominators are available.
                    for (x, space, pred) in [(lhs, rhs, cc), (rhs, lhs, cc.swap())] {
                        let dest = match pred {
                            IntCC::Ule if then_single => then_dest.block,
                            IntCC::Ugt if else_single => else_dest.block,
                            _ => continue,
                        };
                        if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [k, y] }) =
                            f.value_inst_data(f.resolve(space))
                            && let Some((_, limit)) = iconst_of(f, k)
                        {
                            raw_facts.push((dest, BranchFact::Fits(f.resolve(x), f.resolve(y), limit)));
                        }
                    }
                    continue;
                }
                (None, Some((_, k))) => (f.resolve(lhs), cc, k),
                (Some((_, k)), None) => (f.resolve(rhs), cc.swap(), k),
                _ => continue,
            };
            let ty = f.value_type(x);
            if !ty.is_int() {
                continue;
            }
            let full = mask(ty, u128::MAX);
            let smax = fold::signed_max_bits(ty);
            let push_unsigned = |raw_facts: &mut Vec<(Block, BranchFact)>, target: Block, val: Value, bound: u128| {
                let vty = f.value_type(val);
                let vfull = mask(vty, u128::MAX);
                if bound < vfull {
                    raw_facts.push((target, BranchFact::Umax(val, bound)));
                }
                match f.value_inst_data(val) {
                    Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
                        let a = f.resolve(arg);
                        let afull = mask(f.value_type(a), u128::MAX);
                        let ab = bound.min(afull);
                        if ab < afull {
                            raw_facts.push((target, BranchFact::Umax(a, ab)));
                        }
                    }
                    Some(&InstData::Unary { op: UnaryOp::Sext, arg, .. })
                        if bound <= fold::signed_max_bits(vty) =>
                    {
                        let a = f.resolve(arg);
                        let asmax = fold::signed_max_bits(f.value_type(a));
                        let ab = bound.min(asmax);
                        if ab < mask(f.value_type(a), u128::MAX) {
                            raw_facts.push((target, BranchFact::Umax(a, ab)));
                        }
                    }
                    // Modular range check `(base - lo) <=u bound` with `lo + bound <= full`
                    // proves `lo <=u base <=u lo + bound`.
                    Some(&InstData::Binary { op: BinaryOp::Isub, args: [base, c] }) => {
                        if let Some((_, lo)) = iconst_of(f, c)
                            && let Some(hi) = lo.checked_add(bound)
                            && hi < vfull
                        {
                            raw_facts.push((target, BranchFact::Umax(f.resolve(base), hi)));
                        }
                    }
                    Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b2] }) => {
                        let pair = iconst_of(f, b2)
                            .map(|(_, off)| (a, off))
                            .or_else(|| iconst_of(f, a).map(|(_, off)| (b2, off)));
                        if let Some((base, off)) = pair {
                            let lo = mask(vty, off.wrapping_neg());
                            if let Some(hi) = lo.checked_add(bound)
                                && hi < vfull
                            {
                                raw_facts.push((target, BranchFact::Umax(f.resolve(base), hi)));
                            }
                        }
                    }
                    _ => {}
                }
            };
            let push_signed = |raw_facts: &mut Vec<(Block, BranchFact)>, target: Block, val: Value, bound: u128| {
                raw_facts.push((target, BranchFact::Smax(val, bound)));
                if let Some(&InstData::Unary { op: UnaryOp::Sext, arg, .. }) = f.value_inst_data(val) {
                    let a = f.resolve(arg);
                    let asmax = fold::signed_max_bits(f.value_type(a));
                    if bound <= asmax {
                        raw_facts.push((target, BranchFact::Smax(a, bound)));
                    }
                }
            };
            match cc {
                IntCC::Ule if then_single => push_unsigned(&mut raw_facts, then_dest.block, x, k),
                IntCC::Ult if then_single && k > 0 => push_unsigned(&mut raw_facts, then_dest.block, x, k - 1),
                IntCC::Ugt if else_single => push_unsigned(&mut raw_facts, else_dest.block, x, k),
                IntCC::Uge if else_single && k > 0 => push_unsigned(&mut raw_facts, else_dest.block, x, k - 1),
                IntCC::Eq if then_single => push_unsigned(&mut raw_facts, then_dest.block, x, k),
                IntCC::Ne if else_single => push_unsigned(&mut raw_facts, else_dest.block, x, k),
                IntCC::Sle => {
                    let sk = sext(ty, k);
                    if then_single && sk >= 0 {
                        push_signed(&mut raw_facts, then_dest.block, x, sk as u128);
                    }
                    if else_single && sk >= -1 && smax < full {
                        push_unsigned(&mut raw_facts, else_dest.block, x, smax);
                    }
                }
                IntCC::Slt => {
                    let sk = sext(ty, k);
                    if then_single && sk > 0 {
                        push_signed(&mut raw_facts, then_dest.block, x, (sk - 1) as u128);
                    }
                    if else_single && sk >= 0 && smax < full {
                        push_unsigned(&mut raw_facts, else_dest.block, x, smax);
                    }
                }
                IntCC::Sgt => {
                    let sk = sext(ty, k);
                    if then_single && sk >= -1 && smax < full {
                        push_unsigned(&mut raw_facts, then_dest.block, x, smax);
                    }
                    if else_single && sk >= 0 {
                        push_signed(&mut raw_facts, else_dest.block, x, sk as u128);
                    }
                }
                IntCC::Sge => {
                    let sk = sext(ty, k);
                    if then_single && sk >= 0 && smax < full {
                        push_unsigned(&mut raw_facts, then_dest.block, x, smax);
                    }
                    if else_single && sk > 0 {
                        push_signed(&mut raw_facts, else_dest.block, x, (sk - 1) as u128);
                    }
                }
                _ => {}
            }
        }
        if raw_facts.is_empty() {
            return None;
        }
        let dt = ana.dom(f);
        let mut by_block: Vec<SmallVec<[BranchFact; 2]>> = vec![SmallVec::new(); f.blocks.len()];
        for (blk, fact) in raw_facts {
            if dt.idom(blk).is_some() {
                by_block[blk.index()].push(fact);
            }
        }
        let mut umax_arena: Vec<(UpperBound, u128, u32)> = Vec::new();
        let mut smax_arena: Vec<(UpperBound, u128, u32)> = Vec::new();
        let mut block_umax = vec![u32::MAX; f.blocks.len()];
        let mut block_smax = vec![u32::MAX; f.blocks.len()];
        let lookup = |arena: &[(UpperBound, u128, u32)], mut head: u32, v: Value| -> Option<u128> {
            let mut best = None;
            let mut steps = 0;
            while head != u32::MAX && steps < 32 {
                let (bv, k, prev) = arena[head as usize];
                if bv == UpperBound::Scalar(v) {
                    best = Some(best.map_or(k, |b: u128| b.min(k)));
                }
                head = prev;
                steps += 1;
            }
            best
        };
        for &b in order {
            let mut uh = dt.idom(b).map_or(u32::MAX, |p| block_umax[p.index()]);
            let mut sh = dt.idom(b).map_or(u32::MAX, |p| block_smax[p.index()]);
            for &fact in &by_block[b.index()] {
                match fact {
                    BranchFact::Fits(x, y, limit) => {
                        if lookup(&umax_arena, uh, y).is_some_and(|k| k <= limit)
                            || umax_of(f, y, 0) <= limit
                        {
                            let idx = umax_arena.len() as u32;
                            umax_arena.push((UpperBound::Sum(x, y), limit, uh));
                            uh = idx;
                        }
                    }
                    BranchFact::Umax(v, k) => {
                        let mut eff = k;
                        if eff <= fold::signed_max_bits(f.value_type(v))
                            && let Some(sk) = lookup(&smax_arena, sh, v)
                        {
                            eff = eff.min(sk);
                        }
                        if lookup(&umax_arena, uh, v).is_none_or(|old| eff < old) {
                            let idx = umax_arena.len() as u32;
                            umax_arena.push((UpperBound::Scalar(v), eff, uh));
                            uh = idx;
                        }
                    }
                    BranchFact::Smax(v, sk) => {
                        if lookup(&smax_arena, sh, v).is_none_or(|old| sk < old) {
                            let idx = smax_arena.len() as u32;
                            smax_arena.push((UpperBound::Scalar(v), sk, sh));
                            sh = idx;
                        }
                        let smax_ty = fold::signed_max_bits(f.value_type(v));
                        let nonneg = lookup(&umax_arena, uh, v).is_some_and(|u| u <= smax_ty)
                            || umax_of(f, v, 0) <= smax_ty;
                        if nonneg && lookup(&umax_arena, uh, v).is_none_or(|old| sk < old) {
                            let idx = umax_arena.len() as u32;
                            umax_arena.push((UpperBound::Scalar(v), sk, uh));
                            uh = idx;
                        }
                    }
                }
            }
            block_umax[b.index()] = uh;
            block_smax[b.index()] = sh;
        }
        if umax_arena.is_empty() {
            return None;
        }
        Some(Self { umax_arena, block_umax })
    }

    fn fill_for_block(&self, f: &Function, b: Block, out: &mut SmallVec<[(UpperBound, u128); 8]>) {
        let mut head = self.block_umax[b.index()];
        let mut steps = 0;
        while head != u32::MAX && steps < 32 {
            let (v, k, prev) = self.umax_arena[head as usize];
            let rv = match v {
                UpperBound::Scalar(x) => UpperBound::Scalar(f.resolve(x)),
                UpperBound::Sum(x, y) => UpperBound::Sum(f.resolve(x), f.resolve(y)),
            };
            if let Some(entry) = out.iter_mut().find(|(ev, _)| *ev == rv) {
                entry.1 = entry.1.min(k);
            } else if out.len() < 16 {
                out.push((rv, k));
            }
            head = prev;
            steps += 1;
        }
    }
}

/// High 128 bits of the 256-bit unsigned product `a * b`.
fn umulhi_u128(a: u128, b: u128) -> u128 {
    let m = u128::from(u64::MAX);
    let (a0, a1) = (a & m, a >> 64);
    let (b0, b1) = (b & m, b >> 64);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & m) + (p10 & m);
    p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64)
}

/// An upper bound on the unsigned value of `v`.
pub fn umax_of(f: &Function, v: Value, depth: u32) -> u128 {
    umax_upto(f, v, depth, 4)
}

/// `umax_of` looking `limit` instructions deep.
pub fn umax_upto(f: &Function, v: Value, depth: u32, limit: u32) -> u128 {
    umax_bounded(f, v, depth, limit, &[], &[])
}

fn umax_bounded(
    f: &Function,
    v: Value,
    depth: u32,
    limit: u32,
    known_umax: &[u128],
    dom_bounds: &[(UpperBound, u128)],
) -> u128 {
    let umax_of = |f: &Function, v: Value, depth: u32| umax_bounded(f, v, depth, limit, known_umax, dom_bounds);
    let rv = f.resolve(v);
    let ty = f.value_type(rv);
    let full = mask(ty, u128::MAX);
    if ty.is_float() {
        return full;
    }
    let mut cap = full;
    if let Some(&k) = known_umax.get(rv.index()) {
        cap = cap.min(k);
    }
    for &(bv, k) in dom_bounds {
        if bv.applies(f, rv) {
            cap = cap.min(k);
        }
    }
    if cap == 0 || depth > limit {
        return cap;
    }
    let Some(d) = f.value_inst_data(rv) else { return cap };
    let r = match *d {
        InstData::Iconst { ty, imm } => mask(ty, imm as i128 as u128),
        InstData::Icmp { .. } | InstData::Fcmp { .. } => 1,
        InstData::Overflow { .. } if matches!(f.values[rv.index()].def, ValueDef::Result(_, 1)) => 1,
        InstData::VBitmask { shape, .. } => (1 << shape.lanes()) - 1,
        InstData::Load { flags, .. } if flags.contains(MemFlags::BOOL) => 1,
        // A narrowed value is at most what it was, and at most what the
        // narrow type holds (the `min` below): `(w >> 40) as u32` fits 24 bits.
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => umax_of(f, arg, depth + 1),
        // Sign-extended from a value whose sign bit is clear: zero-extended.
        InstData::Unary { op: UnaryOp::Sext, arg, .. } => {
            let m = umax_of(f, arg, depth + 1);
            if m <= fold::signed_max_bits(f.value_type(arg)) { m } else { full }
        }
        InstData::Unary { op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, ty, .. } => ty.bits() as u128,
        InstData::Binary { op, args: [a, b] } => match op {
            BinaryOp::Band | BinaryOp::Umin => {
                let ma = umax_of(f, a, depth + 1);
                if ma == 0 { 0 } else { ma.min(umax_of(f, b, depth + 1)) }
            }
            BinaryOp::Urem => match iconst_of(f, b) {
                Some((_, c)) if c != 0 => {
                    let bound = c - 1;
                    if bound == 0 { 0 } else { bound.min(umax_of(f, a, depth + 1)) }
                }
                _ => umax_of(f, a, depth + 1),
            },
            BinaryOp::Ushr => match iconst_of(f, b) {
                Some((_, c)) => umax_of(f, a, depth + 1) >> (c % ty.bits() as u128),
                None => umax_of(f, a, depth + 1),
            },
            BinaryOp::Ishl => match iconst_of(f, b) {
                Some((_, c)) if c < ty.bits() as u128 => {
                    let m = umax_of(f, a, depth + 1);
                    if m.leading_zeros() as u128 >= c + (128 - ty.bits() as u128) { m << c } else { full }
                }
                _ => full,
            },
            BinaryOp::Udiv => match iconst_of(f, b) {
                Some((_, c)) if c != 0 => umax_of(f, a, depth + 1) / c,
                _ => umax_of(f, a, depth + 1),
            },
            BinaryOp::Sdiv => match iconst_of(f, b) {
                Some((_, c)) if c != 0 && c <= fold::signed_max_bits(ty) => {
                    let ma = umax_of(f, a, depth + 1);
                    if ma <= fold::signed_max_bits(ty) { ma / c } else { full }
                }
                _ => full,
            },
            BinaryOp::Srem => match iconst_of(f, b) {
                Some((_, c)) if c != 0 && c <= fold::signed_max_bits(ty) => {
                    let ma = umax_of(f, a, depth + 1);
                    if ma <= fold::signed_max_bits(ty) { (c - 1).min(ma) } else { full }
                }
                _ => full,
            },
            BinaryOp::Imul => {
                let ma = umax_of(f, a, depth + 1);
                if ma == 0 {
                    0
                } else {
                    let mb = umax_of(f, b, depth + 1);
                    match ma.checked_mul(mb) {
                        Some(p) if p <= full => p,
                        _ => full,
                    }
                }
            }
            BinaryOp::Umulhi => {
                let ma = umax_of(f, a, depth + 1);
                if ma == 0 {
                    0
                } else {
                    let mb = umax_of(f, b, depth + 1);
                    let w = ty.bits();
                    if w <= 64 { (ma * mb) >> w } else { umulhi_u128(ma, mb) }
                }
            }
            BinaryOp::Bor | BinaryOp::Bxor => {
                let ma = umax_of(f, a, depth + 1);
                if ma == full {
                    full
                } else {
                    let mb = umax_of(f, b, depth + 1);
                    let m = ma.max(mb);
                    // Both bitwise results are at most the mathematical
                    // sum. This keeps gaps below a high tag bit visible.
                    let bits = if m == 0 { 0 } else { full >> (m.leading_zeros() - (128 - ty.bits())) };
                    bits.min(ma.saturating_add(mb))
                }
            }
            // A constant minus a bounded count (e.g. width - clz) cannot
            // wrap if the count is at most the constant.
            BinaryOp::Isub => match iconst_of(f, a) {
                Some((_, k)) if umax_of(f, b, depth + 1) <= k => k,
                _ => full,
            },
            BinaryOp::Iadd => {
                let x = umax_of(f, a, depth + 1);
                if x >= full {
                    full
                } else {
                    let y = umax_of(f, b, depth + 1);
                    match x.checked_add(y) {
                        Some(s) if s <= full => s,
                        _ => full,
                    }
                }
            }
            BinaryOp::Umax => umax_of(f, a, depth + 1).max(umax_of(f, b, depth + 1)),
            BinaryOp::Smax => {
                let smax = fold::signed_max_bits(ty);
                let ma = umax_of(f, a, depth + 1);
                let mb = umax_of(f, b, depth + 1);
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
        InstData::Select { args: [a, b], .. } => {
            let ma = umax_of(f, a, depth + 1);
            if ma >= full { full } else { ma.max(umax_of(f, b, depth + 1)) }
        }
        _ => full,
    };
    r.min(cap)
}

fn simplify(c: &mut Cx, inst: Inst) -> Act {
    let d = *c.f.inst(inst);
    match d {
        InstData::Iconst { ty, imm } => {
            let canon = match const_data(ty, mask(ty, imm as i128 as u128)) {
                Some(InstData::Iconst { imm, .. }) => imm,
                _ => imm,
            };
            if canon != imm { Act::Rewrite(InstData::Iconst { ty, imm: canon }) } else { Act::Keep }
        }
        InstData::Unary { op, ty, arg } => simplify_unary(c, op, ty, arg),
        InstData::Binary { op, args } => simplify_binary(c, inst, op, args),
        InstData::Fma { args: [a, b, z] } => {
            if let (Some((ty, x)), Some((_, y)), Some((_, w))) = (const_of(c.f, a), const_of(c.f, b), const_of(c.f, z))
                && let Some(r) = fold::fma(ty, x, y, w)
                && let Some(v) = c.konst(ty, r)
            {
                return Act::Replace(v);
            }
            Act::Keep
        }
        InstData::Overflow { op, args } => simplify_overflow(c, op, args),
        InstData::Icmp { cc, args } => simplify_icmp(c, inst, cc, args),
        InstData::Fcmp { cc, args: [a, b] } => {
            if let (Some((ty, x)), Some((_, y))) = (const_of(c.f, a), const_of(c.f, b))
                && let Some(v) = c.konst(Type::I8, fold::fcmp(cc, ty, x, y) as u128)
            {
                return Act::Replace(v);
            }
            Act::Keep
        }
        InstData::Select { cond, args: [a, b] } => simplify_select(c, cond, a, b),
        InstData::Load { ty, flags, addr, offset } => {
            if !flags.contains(MemFlags::VOLATILE)
                && let Some(v) = fold_const_load(c, ty, addr, offset)
            {
                return Act::Replace(v);
            }
            if let Some((base, off)) = fold_addr(c, addr, offset) {
                return Act::Rewrite(InstData::Load { ty, flags, addr: base, offset: off });
            }
            Act::Keep
        }
        InstData::Switch { arg, table } => simplify_switch(c, inst, arg, table),
        InstData::Splat { .. }
        | InstData::ExtractLane { .. }
        | InstData::InsertLane { .. }
        | InstData::VUnary { .. }
        | InstData::VBinary { .. }
        | InstData::VFma { .. }
        | InstData::VIcmp { .. }
        | InstData::VFcmp { .. }
        | InstData::VSelect { .. }
        | InstData::Shuffle { .. }
        | InstData::VReduce { .. }
        | InstData::VBitmask { .. }
        | InstData::VConcat { .. }
        | InstData::VHalf { .. } => simplify_vector(c, d),
        InstData::Store { flags, value, addr, offset } => {
            if let Some((base, off)) = fold_addr(c, addr, offset) {
                return Act::Rewrite(InstData::Store { flags, value, addr: base, offset: off });
            }
            Act::Keep
        }
        InstData::CallIndirect { sig, callee, args } => {
            if let Some(InstData::SymbolAddr { sym: Symbol::Func(fid), offset: 0 }) = c.def(callee)
                && fid.index() < c.decls.funcs.len()
                && c.decls.func(fid).sig == c.f.sigs[sig.index()]
            {
                return Act::Rewrite(InstData::Call { callee: fid, args });
            }
            Act::Keep
        }
        InstData::Call { callee, args } => simplify_call(c, inst, callee, args),
        InstData::MemOp { kind, args: [dst, src, len] } => match c.ic(len) {
            Some(0) => Act::Delete,
            Some(n) if n <= MAX_MEMOP_INLINE => {
                if expand_memop(c, kind, dst, src, n as u64) { Act::Delete } else { Act::Keep }
            }
            Some(_) if kind == MemOpKind::Move => {
                // Inlining can expose distinct stack slots. Let memcpyopt
                // build the source directly in the destination when it dies.
                match (c.def(dst), c.def(src)) {
                    (Some(InstData::StackAddr { slot: d, .. }), Some(InstData::StackAddr { slot: s, .. })) if d != s => {
                        Act::Rewrite(InstData::MemOp { kind: MemOpKind::Copy, args: [dst, src, len] })
                    }
                    _ => Act::Keep,
                }
            }
            _ => Act::Keep,
        },
        InstData::Brif { cond, then_dest, else_dest } => {
            if let Some(cv) = c.ic(cond) {
                return Act::Rewrite(InstData::Jump { dest: if cv != 0 { then_dest } else { else_dest } });
            }
            if known_nonzero(c.f, c.decls, cond) {
                return Act::Rewrite(InstData::Jump { dest: then_dest });
            }
            if let Some(x) = flipped_bit(c, cond) {
                return Act::Rewrite(InstData::Brif { cond: x, then_dest: else_dest, else_dest: then_dest });
            }
            // brif on an Ordering: x != y.
            if let Some((x, y, _, vals)) = ord3(c.f, cond, 0)
                && vals[1] == 0
                && vals[0] != 0
                && vals[2] != 0
            {
                let ne = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
                return Act::Rewrite(InstData::Brif { cond: ne, then_dest, else_dest });
            }
            match c.def(cond) {
                Some(InstData::Icmp { cc: cc @ (IntCC::Ne | IntCC::Eq), args: [x, y] }) if c.ic(y) == Some(0) => {
                    let (t, e) = if cc == IntCC::Ne { (then_dest, else_dest) } else { (else_dest, then_dest) };
                    Act::Rewrite(InstData::Brif { cond: x, then_dest: t, else_dest: e })
                }
                Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
                    Act::Rewrite(InstData::Brif { cond: arg, then_dest, else_dest })
                }
                Some(InstData::Select { cond: sc, args: [x, y] }) => {
                    // Truthiness of each arm: constants, or provably nonzero
                    // (e.g. `Option<&T>` = select(done, null, nonnull(p))).
                    let truth = |c: &Cx, v: Value, on_true: bool| match c.ic(v) {
                        Some(k) => Some(k != 0),
                        None => (known_nonzero(c.f, c.decls, v) || compare_at(c.f, sc, v, 0) == Some(!on_true)).then_some(true),
                    };
                    let fold_arm = |c: &mut Cx, arm: Value| -> Act {
                        // If `cond` (the select) and `sc` (its compare) become dead,
                        // count how many uses of `arm` vanish with them so a single-use
                        // `iadd`/`isub` arm folds straight to `icmp ne`.
                        let mut dead_uses = 0u32;
                        let rarm = c.f.resolve(arm);
                        if c.single_use(cond) {
                            if c.f.resolve(x) == rarm {
                                dead_uses += 1;
                            }
                            if c.f.resolve(y) == rarm {
                                dead_uses += 1;
                            }
                            if c.single_use(sc)
                                && let Some(si) = c.f.value_inst(sc)
                            {
                                c.f.for_each_arg(si, |a| {
                                    if c.f.resolve(a) == rarm {
                                        dead_uses += 1;
                                    }
                                });
                            }
                        }
                        let rem = c.uses.get(rarm.index()).copied().unwrap_or(0).saturating_sub(dead_uses);
                        if rem == 0
                            && let Some(ne) = fold_brif_add_sub(c, arm)
                        {
                            return Act::Rewrite(InstData::Brif { cond: ne, then_dest, else_dest });
                        }
                        Act::Rewrite(InstData::Brif { cond: arm, then_dest, else_dest })
                    };
                    match (truth(c, x, true), truth(c, y, false)) {
                        (Some(p), Some(q)) if p != q => {
                            let (t, e) = if p { (then_dest, else_dest) } else { (else_dest, then_dest) };
                            Act::Rewrite(InstData::Brif { cond: sc, then_dest: t, else_dest: e })
                        }
                        (Some(true), Some(true)) => Act::Rewrite(InstData::Jump { dest: then_dest }),
                        (Some(false), Some(false)) => Act::Rewrite(InstData::Jump { dest: else_dest }),
                        // `(sc ? nonzero : y) != 0` when `y == 0 => !sc` is just `y != 0`
                        // (clamped/niche enum tags like `(tag - 3 > 2) ? 1 : tag - 3`).
                        (Some(true), None) if compare_at(c.f, sc, y, 0) == Some(false) => fold_arm(c, y),
                        (None, Some(true)) if compare_at(c.f, sc, x, 0) == Some(true) => fold_arm(c, x),
                        _ => Act::Keep,
                    }
                }
                Some(InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }) if c.single_use(cond) => {
                    if let Some(ne) = fold_brif_add_sub(c, cond) {
                        Act::Rewrite(InstData::Brif { cond: ne, then_dest, else_dest })
                    } else {
                        Act::Keep
                    }
                }
                _ => Act::Keep,
            }
        }
        _ => Act::Keep,
    }
}

fn fold_brif_add_sub(c: &mut Cx, cond: Value) -> Option<Value> {
    if !c.ty(cond).is_int() || c.ty(cond).bits() > 64 {
        return None;
    }
    match c.def(cond) {
        Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
            if let Some(k) = c.ic(y)
                && let Some(neg) = c.konst(c.ty(cond), mask(c.ty(cond), k.wrapping_neg()))
            {
                Some(c.ins(InstData::Icmp { cc: IntCC::Ne, args: [x, neg] }, Type::I8))
            } else if let Some(k) = c.ic(x)
                && let Some(neg) = c.konst(c.ty(cond), mask(c.ty(cond), k.wrapping_neg()))
            {
                Some(c.ins(InstData::Icmp { cc: IntCC::Ne, args: [y, neg] }, Type::I8))
            } else {
                None
            }
        }
        Some(InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
            Some(c.ins(InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8))
        }
        _ => None,
    }
}

/// `memcmp`/`bcmp` of a constant length up to this many bytes, whose result
/// is only compared with zero, becomes loads + xor/or.
pub(crate) const MAX_MEMCMP_INLINE: u128 = 32;

/// The argument of a length call that can be replaced at this site.
pub(crate) fn strlen_argument(f: &Function, decls: &ModuleDecls, inst: Inst) -> Option<Value> {
    let InstData::Call { callee, args } = *f.inst(inst) else {
        return None;
    };
    let d = decls.func(callee);
    let &[ptr] = f.list(args) else { return None };
    (d.name == "strlen"
        && d.linkage == Linkage::Import
        && !decls.may_unwind(callee)
        && f.num_results(inst) == 1
        && f.value_type(f.first_result(inst)) == f.ptr_ty()
        && f.value_type(ptr) == f.ptr_ty())
    .then_some(ptr)
}

/// A short string at a fixed offset into immutable storage. The nul must
/// also be part of the final byte sequence, not a linker placeholder.
pub(crate) fn literal_strlen(f: &Function, decls: &ModuleDecls, ptr: Value) -> Option<usize> {
    literal_strlen_with_reader(f, decls, ptr, &crate::devirt::DataReader::new(decls))
}

fn literal_strlen_with_reader(
    f: &Function,
    decls: &ModuleDecls,
    ptr: Value,
    reader: &crate::devirt::DataReader,
) -> Option<usize> {
    let (crate::alias::Base::Sym(Symbol::Data(d)), off) = crate::alias::decompose(f, ptr, 0) else {
        return None;
    };
    let data = decls.datas.get(d.index())?;
    if data.kind != forge_ir::DataKind::ReadOnly || !data.linkage.has_final_contents() {
        return None;
    }
    let bytes = data.bytes.get(usize::try_from(off).ok()?..)?;
    let len = bytes.iter().take(4096).position(|&b| b == 0)?;
    reader.read_plain_bytes(f.ptr_32, d, off, len + 1)?;
    Some(len)
}

/// A fortified memory routine returns its destination after testing
/// unsigned length <= capacity. Preserve the call unless that test is
/// provably true. SIZE_MAX is the ABI sentinel for an unknown object size.
fn checked_memory(c: &mut Cx, inst: Inst, callee: FuncId, args: ValueList, kind: MemOpKind) -> Act {
    let d = &c.decls.funcs[callee.index()];
    let ptr = c.f.ptr_ty();
    let src_ty = if kind == MemOpKind::Set {
        Type::I32
    } else {
        ptr
    };
    if c.f.ptr_32
        || d.linkage != Linkage::Import
        || d.wasm_import.is_some()
        || c.decls.may_unwind(callee)
        || d.sig.call_conv != CallConv::Default
        || d.sig.variadic_from.is_some()
        || d.sig.params != [ptr, src_ty, ptr, ptr].map(AbiParam::new)
        || d.sig.returns != [AbiParam::new(ptr)]
        || c.f.num_results(inst) != 1
    {
        return Act::Keep;
    }
    let &[dst, src, len, capacity] = c.f.list(args) else {
        return Act::Keep;
    };
    let fits = c.f.resolve(len) == c.f.resolve(capacity)
        || c.ic(capacity)
            .is_some_and(|cap| cap == u64::MAX as u128 || c.ic(len).is_some_and(|n| n <= cap));
    if !fits {
        return Act::Keep;
    }
    let src = if kind == MemOpKind::Set {
        c.ins(
            InstData::Unary {
                op: UnaryOp::Trunc,
                ty: Type::I8,
                arg: src,
            },
            Type::I8,
        )
    } else {
        src
    };
    let op = c.f.make_inst(
        InstData::MemOp {
            kind,
            args: [dst, src, len],
        },
        &[],
    );
    count_new_uses(c.f, c.uses, op);
    c.record_block(op);
    c.out.push(op);
    Act::Replace(dst)
}

fn simplify_call(c: &mut Cx, inst: Inst, callee: FuncId, args: ValueList) -> Act {
    // `alloc::alloc::alloc` calls this empty function of the allocator shim
    // before every `__rust_alloc`, only so that linking fails without the
    // shim. It does nothing at run time (LLVM drops it under LTO); the
    // allocation that follows still needs the allocator symbols at link time.
    if c.f.list(args).is_empty() && c.f.num_results(inst) == 0 && crate::heapfwd::callee_is(c.decls, callee, "__rust_no_alloc_shim_is_unstable_v2") {
        return Act::Delete;
    }
    // is_val_statically_known(x): true once x is a constant.
    if c.decls.funcs.get(callee.index()).is_some_and(|d| d.name.starts_with("__forge_is_constant") && d.linkage == Linkage::Import) {
        let known = c.f.list(args).first().is_some_and(|&a| {
            let a = c.f.resolve(a);
            const_of(c.f, a).is_some() || matches!(c.f.value_inst_data(a), Some(InstData::SymbolAddr { .. }))
        });
        if known && c.f.num_results(inst) == 1 {
            return c.konst(Type::I8, 1).map_or(Act::Keep, Act::Replace);
        }
        return Act::Keep;
    }
    let Some(d) = c.decls.funcs.get(callee.index()) else { return Act::Keep };
    if d.linkage == Linkage::Import && c.f.num_results(inst) == 1 && matches!(d.name.as_str(), "__powisf2" | "__powidf2") {
        let ty = if d.name == "__powisf2" { Type::F32 } else { Type::F64 };
        return simplify_powi(c, inst, ty, args);
    }
    match d.name.as_str() {
        "__memcpy_chk" => return checked_memory(c, inst, callee, args, MemOpKind::Copy),
        "__memmove_chk" => return checked_memory(c, inst, callee, args, MemOpKind::Move),
        "__memset_chk" => return checked_memory(c, inst, callee, args, MemOpKind::Set),
        _ => {}
    }
    if let Some(ptr) = strlen_argument(c.f, c.decls, inst)
        && let Some(n) = literal_strlen_with_reader(c.f, c.decls, ptr, c.data)
    {
        return c
            .konst(c.f.ptr_ty(), n as u128)
            .map_or(Act::Keep, Act::Replace);
    }
    let is_bcmp = d.name == "bcmp";
    if !(is_bcmp || d.name == "memcmp") || d.linkage != Linkage::Import || c.f.num_results(inst) != 1 {
        return Act::Keep;
    }
    let &[a, b, len] = c.f.list(args) else { return Act::Keep };
    let Some(n) = c.ic(len) else { return Act::Keep };
    if n > MAX_MEMCMP_INLINE {
        return Act::Keep;
    }
    let r = c.f.first_result(inst);
    let rty = c.ty(r);
    if n == 0 {
        return c.konst(rty, 0).map_or(Act::Keep, Act::Replace);
    }
    // memcmp's sign carries the ordering, but not its value: the three-way
    // form computes the sign (-1, 0 or 1), not memcmp's exact result (the
    // difference of the first differing bytes), so it may stand in for the
    // call only where every use reads the result as a sign.
    if !is_bcmp && !c.memcmp_eq.contains(&inst) {
        return if n <= MAX_MEMCMP_ORDER_INLINE && c.memcmp_sign.contains(&inst) {
            memcmp_order(c, a, b, n as u32, rty)
        } else {
            Act::Keep
        };
    }
    let n = n as u32;
    let size = [8u32, 4, 2, 1].into_iter().find(|&s| s <= n).unwrap();
    let ty = Type::int(size * 8).unwrap();
    // Chunks of `size` bytes; the last one may overlap the previous.
    let mut offs: smallvec::SmallVec<[i32; 4]> = (0..n / size).map(|k| (k * size) as i32).collect();
    if !n.is_multiple_of(size) {
        offs.push((n - size) as i32);
    }
    let fl = MemFlags::default();
    let mut acc = None;
    for off in offs {
        let la = c.ins(InstData::Load { ty, flags: fl, addr: a, offset: off }, ty);
        let lb = c.ins(InstData::Load { ty, flags: fl, addr: b, offset: off }, ty);
        let x = c.bin(BinaryOp::Bxor, la, lb);
        acc = Some(match acc {
            None => x,
            Some(p) => c.bin(BinaryOp::Bor, p, x),
        });
    }
    let zero = c.konst(ty, 0).unwrap();
    let ne = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [acc.unwrap(), zero] }, Type::I8);
    let v = if rty == Type::I8 { ne } else { c.ins(InstData::Unary { op: UnaryOp::Uext, ty: rty, arg: ne }, rty) };
    Act::Replace(v)
}

/// Maximum FP operations (`fmul` + optional reciprocal `fdiv`) emitted when
/// expanding `__powisf2` / `__powidf2` for a constant `i32` exponent.
const MAX_POWI_OPS: u32 = 4;

/// Expand `__powisf2(a, k)` / `__powidf2(a, k)` for small constant exponents
/// into the binary-exponentiation `fmul` chain (and `1.0 / r` for `k < 0`)
/// matching compiler-rt's `__powi{s,d}f2`.
fn simplify_powi(c: &mut Cx, inst: Inst, ty: Type, args: ValueList) -> Act {
    let &[a, b] = c.f.list(args) else { return Act::Keep };
    if c.ty(a) != ty || c.ty(b) != Type::I32 || c.ty(c.f.first_result(inst)) != ty {
        return Act::Keep;
    }
    let Some(k_bits) = c.ic(b) else { return Act::Keep };
    let k = k_bits as i32;
    let m = k.unsigned_abs();
    let muls = if m <= 1 { 0 } else { (31 - m.leading_zeros()) + (m.count_ones() - 1) };
    let ops = muls + u32::from(k < 0);
    if m > 16 || ops > MAX_POWI_OPS {
        return Act::Keep;
    }
    let one_bits = match ty {
        Type::F32 => 1.0f32.to_bits() as u128,
        Type::F64 => 1.0f64.to_bits() as u128,
        _ => return Act::Keep,
    };
    if m == 0 {
        return c.konst(ty, one_bits).map_or(Act::Keep, Act::Replace);
    }
    let mut base = c.f.resolve(a);
    let mut acc: Option<Value> = None;
    let mut rem = m;
    while rem != 0 {
        if rem & 1 != 0 {
            acc = Some(match acc {
                None => base,
                Some(r) => c.bin(BinaryOp::Fmul, r, base),
            });
        }
        rem >>= 1;
        if rem != 0 {
            base = c.bin(BinaryOp::Fmul, base, base);
        }
    }
    let r = acc.unwrap();
    let res = if k < 0 {
        let Some(one) = c.konst(ty, one_bits) else { return Act::Keep };
        c.bin(BinaryOp::Fdiv, one, r)
    } else {
        r
    };
    Act::Replace(res)
}

/// `memcmp` of a constant length up to this many bytes whose sign is used
/// (the `Ord` of a byte array: a UUID, a hash, a short key) becomes loads,
/// byte swaps and a three-way compare.
const MAX_MEMCMP_ORDER_INLINE: u128 = 16;

/// The ordering of two runs of `n` bytes (1 to 16), without a call nor a
/// branch: each run is read as one or two big-endian integers (the second
/// may overlap the first: the bytes they share are equal when it decides),
/// and the first pair that differs is compared, as `(x > y) - (x < y)`
/// (which [`ord3`] recognizes in the tests of the result).
fn memcmp_order(c: &mut Cx, a: Value, b: Value, n: u32, rty: Type) -> Act {
    if !rty.is_int() || rty.bits() < 8 {
        return Act::Keep;
    }
    let size = [8u32, 4, 2, 1].into_iter().find(|&s| s <= n).unwrap();
    // One chunk, two (the second ending at `n`), or too many for this form.
    let offs: smallvec::SmallVec<[i32; 2]> = match n {
        _ if n == size => smallvec::smallvec![0],
        _ if n <= 2 * size => smallvec::smallvec![0, (n - size) as i32],
        _ => return Act::Keep,
    };
    let ty = Type::int(size * 8).unwrap();
    let fl = MemFlags::default();
    let be = |c: &mut Cx, p: Value, off: i32| {
        let l = c.ins(InstData::Load { ty, flags: fl, addr: p, offset: off }, ty);
        if size == 1 { l } else { c.ins(InstData::Unary { op: UnaryOp::Bswap, ty, arg: l }, ty) }
    };
    let (mut x, mut y) = (be(c, a, offs[0]), be(c, b, offs[0]));
    if let Some(&off) = offs.get(1) {
        let (x1, y1) = (be(c, a, off), be(c, b, off));
        let ne = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
        x = c.ins(InstData::Select { cond: ne, args: [x, x1] }, ty);
        y = c.ins(InstData::Select { cond: ne, args: [y, y1] }, ty);
    }
    let gt = c.ins(InstData::Icmp { cc: IntCC::Ugt, args: [x, y] }, Type::I8);
    let lt = c.ins(InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
    let ext = |c: &mut Cx, v: Value| if rty == Type::I8 { v } else { c.ins(InstData::Unary { op: UnaryOp::Uext, ty: rty, arg: v }, rty) };
    let (gt, lt) = (ext(c, gt), ext(c, lt));
    Act::Replace(c.bin(BinaryOp::Isub, gt, lt))
}

/// Filters `memcmp` calls (collected during the use-count pass) into those
/// whose result is only used by `icmp eq/ne` against zero or as a branch
/// condition (`eq`), and those whose every use reads at most its sign, an
/// `icmp` against zero (`sign`: the three-way expansion returns -1, 0 or 1,
/// not memcmp's exact result).
fn finish_memcmp_use_sets(f: &Function, calls: &mut [(Value, Inst, bool)], eq: &mut Vec<Inst>, sign: &mut Vec<Inst>) {
    let is_zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
    let mut sign_ok = vec![true; calls.len()];
    // Few values are the result of such a call: most stop here.
    let bit = |v: Value| 1u64 << (v.index() % 64);
    let results = calls.iter().fold(0, |m, c| m | bit(c.0));
    for (_, i) in f.layout_insts() {
        let (ok_use, sign_use) = match *f.inst(i) {
            InstData::Icmp { cc, args: [x, y] } => {
                let zero_side = if is_zero(y) { Some(f.resolve(x)) } else if is_zero(x) { Some(f.resolve(y)) } else { None };
                (matches!(cc, IntCC::Eq | IntCC::Ne).then_some(zero_side).flatten(), zero_side)
            }
            // Branch on truthiness (`brif (icmp ne r, 0)` is folded to this).
            InstData::Brif { cond, then_dest, else_dest } => {
                let c = f.resolve(cond);
                let in_args = [then_dest, else_dest].iter().any(|d| f.list(d.args).iter().any(|&a| f.resolve(a) == c));
                ((!in_args).then_some(c), None)
            }
            _ => (None, None),
        };
        f.for_each_arg(i, |v| {
            let v = f.resolve(v);
            if results & bit(v) == 0 {
                return;
            }
            if Some(v) != ok_use {
                for c in calls.iter_mut().filter(|c| c.0 == v) {
                    c.2 = false;
                }
            }
            if Some(v) != sign_use {
                for (k, _) in calls.iter().enumerate().filter(|(_, c)| c.0 == v) {
                    sign_ok[k] = false;
                }
            }
        });
    }
    eq.extend(calls.iter().filter(|c| c.2).map(|c| c.1));
    sign.extend(calls.iter().zip(&sign_ok).filter(|&(_, &ok)| ok).map(|(c, _)| c.1));
}

/// Constant-length memory operations up to this size become loads/stores.
const MAX_MEMOP_INLINE: u128 = 64;

/// Expands a small memcpy/memmove/memset between non-stack pointers (stack
/// slots are left to SROA, which chunks along their field layout).
///
/// On x86-64, constant-length `memcpy` of 16 bytes or more from a non-data
/// source stays a `MemOp` so `memcpyopt`, inlining/SROA, and the x86-64
/// backend's 16-byte SSE2 `movups` lowering handle it directly without
/// scalarizing into GPR pairs. Other targets (such as AArch64 and wasm32)
/// expand `memcpy` to scalar chunks, and `memmove` always expands to scalar
/// chunks so small loop-carried arrays stay promotable to registers and avoid
/// store-to-load forwarding stalls.
fn expand_memop(c: &mut Cx, kind: MemOpKind, dst: Value, src: Value, len: u64) -> bool {
    use crate::alias::{Base, decompose};
    let is_slot = |c: &Cx, v: Value| matches!(decompose(c.f, v, 0).0, Base::Slot(_));
    if is_slot(c, dst) || (kind != MemOpKind::Set && is_slot(c, src)) {
        return false;
    }
    if c.decls.x86_64
        && !c.f.ptr_32
        && kind == MemOpKind::Copy
        && len >= 16
        && !matches!(decompose(c.f, src, 0).0, Base::Sym(Symbol::Data(_)))
    {
        return false;
    }
    let mut chunks: smallvec::SmallVec<[(i32, Type); 8]> = smallvec::SmallVec::new();
    let mut p = 0u64;
    while p < len {
        let sz = [8u64, 4, 2, 1].into_iter().find(|&s| s <= len - p).unwrap();
        chunks.push((p as i32, Type::int(sz as u32 * 8).unwrap()));
        p += sz;
    }
    let fl = MemFlags::default();
    match kind {
        MemOpKind::Set => {
            let byte = src;
            let kb = c.ic(byte);
            for &(off, ty) in &chunks {
                let splat = (0..ty.bytes()).fold(0u128, |acc, _| (acc << 8) | 1);
                let v = match kb {
                    Some(k) => c.konst(ty, splat * k).unwrap(),
                    None if ty == Type::I8 => byte,
                    None => {
                        let e = c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: byte }, ty);
                        let m = c.konst(ty, splat).unwrap();
                        c.bin(BinaryOp::Imul, e, m)
                    }
                };
                let si = c.f.make_inst(InstData::Store { flags: fl, value: v, addr: dst, offset: off }, &[]);
                c.out.push(si);
            }
        }
        MemOpKind::Copy | MemOpKind::Move => {
            let mut vals: smallvec::SmallVec<[Value; 8]> = smallvec::SmallVec::new();
            for &(off, ty) in &chunks {
                vals.push(c.ins(InstData::Load { ty, flags: fl, addr: src, offset: off }, ty));
            }
            for (&(off, _), &v) in chunks.iter().zip(&vals) {
                let si = c.f.make_inst(InstData::Store { flags: fl, value: v, addr: dst, offset: off }, &[]);
                c.out.push(si);
            }
        }
    }
    true
}

/// Loads from defined read-only data at a constant offset fold to the bytes
/// (or to a `symbol_addr` for a pointer-sized load of a relocation). A
/// vector folds only to zero or all-ones, which need no memory of their
/// own; a 256- or 512-bit one to a `splat` of that 64-bit constant.
fn fold_const_load(c: &mut Cx, ty: Type, addr: Value, offset: i32) -> Option<Value> {
    let (base, off) = crate::alias::decompose(c.f, addr, offset as i64);
    let crate::alias::Base::Sym(Symbol::Data(d)) = base else { return None };
    if matches!(ty, Type::V256 | Type::V512) {
        let bytes = c.data.read_plain_bytes(c.f.ptr_32, d, off, ty.bytes() as usize)?;
        let word = match bytes {
            [0, ..] => 0,
            [0xFF, ..] => u128::from(u64::MAX),
            _ => return None,
        };
        if bytes.iter().any(|&b| b != bytes[0]) {
            return None;
        }
        let shape = VecShape::with_lane(Type::I64, ty.bits())?;
        let arg = c.konst(Type::I64, word)?;
        return Some(c.ins(InstData::Splat { shape, arg }, ty));
    }
    match c.data.read_slot(c.f.ptr_32, d, off, ty)? {
        crate::devirt::Slot::Addr(sym, offset) => Some(c.ins(InstData::SymbolAddr { sym, offset }, ty)),
        crate::devirt::Slot::Bits(bits) if ty == Type::V128 => (bits == 0 || bits == u128::MAX).then(|| c.vkonst(bits)),
        crate::devirt::Slot::Bits(bits) => c.konst(ty, bits),
    }
}

/// A switch can consume the guard or the unguarded value directly when
/// the constant arm and every live case agree on the default destination.
pub(crate) fn guarded_switch(f: &Function, arg: Value, table: SwitchRef) -> Option<InstData> {
    if let Some(InstData::Select { cond, args: arms }) = f.value_inst_data(arg).copied() {
        for (v, other, on_true) in [(arms[0], arms[1], true), (arms[1], arms[0], false)] {
            let Some((_, other)) = iconst_of(f, other) else { continue };
            let t = &f.switches[table.index()];
            // If only the constant arm can hit the single case, the
            // range check itself selects the destination.
            if let [(key, dest)] = t.cases.as_slice()
                && u128::from(*key) == other
                && compare_at(f, cond, v, other) == Some(!on_true)
            {
                let (then_dest, else_dest) = if on_true { (t.default, *dest) } else { (*dest, t.default) };
                return Some(InstData::Brif { cond, then_dest, else_dest });
            }
            // Outside the range the select gives the default. Switching
            // directly on v also gives the default there if every case
            // value implies the guard of the variable arm.
            if t.cases.len() <= 16
                && t.cases.iter().all(|&(k, _)| u128::from(k) != other && compare_at(f, cond, v, u128::from(k)) == Some(on_true))
            {
                return Some(InstData::Switch { arg: v, table });
            }
        }
    }
    None
}

/// The switch's two possible destinations as a `brif`, or a `jump` when
/// both values pick the same table entry (one edge, one list: a `brif`
/// would give both of its edges that list, see
/// [`forge_ir::Function::first_shared_pool_entry`]).
fn two_way(cond: Value, t: BlockCall, e: BlockCall) -> Act {
    if t == e {
        return Act::Rewrite(InstData::Jump { dest: t });
    }
    Act::Rewrite(InstData::Brif { cond, then_dest: t, else_dest: e })
}

fn simplify_switch(c: &mut Cx, inst: Inst, arg: Value, table: SwitchRef) -> Act {
    let dest_for = |c: &Cx, k: u128| -> BlockCall {
        let t = &c.f.switches[table.index()];
        t.cases.iter().find(|(v, _)| *v as u128 == k).map_or(t.default, |(_, bc)| *bc)
    };
    if let Some(InstData::Select { cond, args: [x, y] }) = c.def(arg)
        && let (Some(kx), Some(ky)) = (c.ic(x), c.ic(y))
    {
        let (t, e) = (dest_for(c, kx), dest_for(c, ky));
        return two_way(cond, t, e);
    }
    if let Some(term) = guarded_switch(c.f, arg, table) {
        return Act::Rewrite(term);
    }
    if c.umax(arg) <= 1 {
        let (t, e) = (dest_for(c, 1), dest_for(c, 0));
        return two_way(arg, t, e);
    }
    if let Some(InstData::Unary { op: UnaryOp::Uext, arg: y, .. }) = c.def(arg) {
        let m = mask(c.ty(y), u128::MAX);
        if c.f.switches[table.index()].cases.iter().any(|&(v, _)| (v as u128) > m) {
            crate::util::switch_mut(c.f, inst).cases.retain(|(v, _)| (*v as u128) <= m);
        }
        let InstData::Switch { table, .. } = *c.f.inst(inst) else { unreachable!() };
        return Act::Rewrite(InstData::Switch { arg: y, table });
    }
    Act::Keep
}

/// Folds a constant address addition into a memory access offset where
/// the target can preserve the effective-address semantics.
///
/// Not with 32-bit pointers: the fold would be sound there (the access
/// offset wraps modulo 2^32 like the `iadd`), but wasm32 already moves a
/// small offset of a `notrap` access into its memarg and adds any other
/// one at the access, so each access then recomputes what one shared sum
/// held (`sort` at `-Oz`: 4% more instructions executed).
fn fold_addr(c: &Cx, addr: Value, offset: i32) -> Option<(Value, i32)> {
    // Memory accesses don't need the non-null fact: look through it.
    if let Some(InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = c.def(addr) {
        return Some(fold_addr(c, arg, offset).unwrap_or((arg, offset)));
    }
    if !c.f.ptr_32
        && let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = c.def(addr)
        && let Some(k) = c.ic(y)
    {
        let o = (offset as i64).checked_add(k as u64 as i64)?;
        let o = i32::try_from(o).ok()?;
        return Some((x, o));
    }
    None
}

/// Integer bits a float type holds exactly: the significand, including the
/// implicit leading one.
fn exact_int_bits(f: Type) -> u32 {
    match f {
        Type::F16 => 11,
        Type::F32 => 24,
        Type::F64 => 53,
        Type::F128 => 113,
        _ => 0,
    }
}

/// Bound the input of a shifted sum across a join. Use only facts at the
/// incoming definitions. In particular, a bound in the current block need
/// not hold before a back edge. Never follow a parameter recursively.
fn sum_input_bound(c: &Cx, v: Value) -> Option<u128> {
    let f = &*c.f;
    let ValueDef::Param(h, k) = f.value_def(f.resolve(v)) else {
        return Some(umax_upto(f, v, 0, 1));
    };
    if Some(h) == f.entry_block() {
        return None;
    }
    let preds = c.cfg?.preds(h);
    let mut budget = 8usize;
    if preds.is_empty() || preds.len() > budget {
        return None;
    }
    let mut bound = 0;
    for &p in preds {
        let term = if p == c.cur_block { c.cur_term } else { f.terminator(p) }?;
        if matches!(f.inst(term), InstData::Invoke { .. }) {
            return None;
        }
        let n = num_edges(f, term);
        budget = budget.checked_sub(n)?;
        let mut found = false;
        for i in 0..n {
            let dest = edge(f, term, i);
            if dest.block == h {
                let arg = *f.list(dest.args).get(usize::from(k))?;
                bound = bound.max(umax_upto(f, arg, 0, 1));
                found = true;
            }
        }
        if !found {
            return None;
        }
    }
    Some(bound)
}

/// A right-shifted sum fits a narrower unsigned type if its maximum
/// fits after the shift. For an arithmetic shift the sum's sign bit must
/// stay clear as well. Reject overflow before applying either bound.
fn shifted_sum_fits(c: &Cx, v: Value, narrow: Type) -> bool {
    let Some(InstData::Binary { op: shift @ (BinaryOp::Sshr | BinaryOp::Ushr), args: [sum, amount] }) = c.def(v) else { return false };
    let Some(distance) = c.ic(amount) else { return false };
    let Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = c.def(sum) else { return false };
    let ty = c.ty(sum);
    if !ty.is_int() {
        return false;
    }
    let Some(max) = sum_input_bound(c, x).and_then(|a| a.checked_add(sum_input_bound(c, y)?)) else { return false };
    let limit = if shift == BinaryOp::Sshr { fold::signed_max_bits(ty) } else { mask(ty, u128::MAX) };
    max <= limit && (max >> (distance % u128::from(ty.bits()))) <= mask(narrow, u128::MAX)
}

fn simplify_unary(c: &mut Cx, op: UnaryOp, ty: Type, arg: Value) -> Act {
    use UnaryOp::*;
    let from = c.ty(arg);
    if op == NonNull && known_nonzero(c.f, c.decls, arg) {
        return Act::Replace(arg);
    }
    if let Some((_, x)) = const_of(c.f, arg) {
        if let Some(r) = fold::unary(op, from, ty, x)
            && let Some(v) = c.konst(ty, r)
        {
            return Act::Replace(v);
        }
        return Act::Keep;
    }
    // trunc((k - ext(x)) - ext(y)) = trunc(k) - (x + y) modulo 2^32.
    // This exposes the same sum as an update of the running position.
    // Keep each extension's sign up to the result width and leave shared
    // differences or arithmetic in an earlier block alone.
    if op == Trunc
        && ty == Type::I32
        && from == Type::I64
        && let Some(InstData::Binary { op: BinaryOp::Isub, args: [left, y] }) = c.def(arg)
        && let Some(InstData::Binary { op: BinaryOp::Isub, args: [base, x] }) = c.def(left)
        && let Some(k) = c.ic(base)
        && let Some(InstData::Unary { op: px @ (Uext | Sext), arg: x, .. }) = c.def(x)
        && let Some(InstData::Unary { op: py @ (Uext | Sext), arg: y, .. }) = c.def(y)
        && c.single_use(arg) && c.single_use(left) && c.same_block(left)
        && let Some(base) = c.konst(ty, mask(ty, k))
    {
        let extend = |c: &mut Cx, op, arg| {
            if c.ty(arg) == ty { arg } else { c.ins(InstData::Unary { op, ty, arg }, ty) }
        };
        let x = extend(c, px, x);
        let y = extend(c, py, y);
        let sum = c.bin(BinaryOp::Iadd, x, y);
        return Act::Rewrite(InstData::Binary { op: BinaryOp::Isub, args: [base, sum] });
    }
    // An i128 expression can be constant without fitting in iconst.
    // Once narrowed it fits in one immediate, including either half
    // of a widening product.
    if op == Trunc
        && from == Type::I128
        && let Some(bits) = const128(c.f, arg, 0)
        && let Some(value) = c.konst(ty, mask(ty, bits))
    {
        return Act::Replace(value);
    }
    if op == UToF && from.is_int() && c.umax(arg) <= fold::signed_max_bits(from) {
        return Act::Rewrite(InstData::Unary { op: SToF, ty, arg });
    }
    let Some(inner) = c.def(arg) else { return Act::Keep };
    match (op, inner) {
        (Ineg, InstData::Unary { op: Ineg, arg: y, .. })
        | (Bnot, InstData::Unary { op: Bnot, arg: y, .. })
        | (Fneg, InstData::Unary { op: Fneg, arg: y, .. }) => Act::Replace(y),
        // `-(x >>_u (w - 1))` broadcasts the sign bit (`x >>_s (w - 1)`).
        (Ineg, InstData::Binary { op: BinaryOp::Ushr, args: [x, k] })
            if ty.is_int() && c.ic(k) == Some((ty.bits() - 1) as u128) =>
        {
            Act::Rewrite(InstData::Binary { op: BinaryOp::Sshr, args: [x, k] })
        }
        (Bitcast, InstData::Unary { op: Bitcast, arg: y, .. }) if c.ty(y) == ty => Act::Replace(y),
        (Uext, InstData::Unary { op: Uext, arg: y, .. }) | (Sext, InstData::Unary { op: Uext, arg: y, .. }) => {
            Act::Rewrite(InstData::Unary { op: Uext, ty, arg: y })
        }
        (Sext, InstData::Unary { op: Sext, arg: y, .. }) => Act::Rewrite(InstData::Unary { op: Sext, ty, arg: y }),
        // A bounded 32-bit index plus a displacement. Move the displacement
        // past the extension so a later scale can fold it into the address.
        // Prove the *unbiased* operand small enough: a bound on the sum
        // alone cannot rule out wrapping in the original addition.
        (Sext | Uext, InstData::Binary { op: BinaryOp::Iadd, .. })
            if from == Type::I32 && ty == Type::I64
                && let Some((x, _, k)) = c.single_use_add_const(arg)
                // Keep it encodable as a signed displacement even at scale 8.
                && k <= (i32::MAX as u128 >> 3)
                && c.umax(x) + k <= if op == Sext { i32::MAX as u128 } else { u32::MAX as u128 } =>
        {
            let wide = c.ins(InstData::Unary { op: Uext, ty, arg: x }, ty);
            let bias = c.konst(ty, k).unwrap();
            Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [wide, bias] })
        }
        // Word operations already clear the upper half on x86-64 and arm64.
        (Sext, _) if from == Type::I32 && ty == Type::I64 && c.umax(arg) <= i32::MAX as u128 => {
            Act::Rewrite(InstData::Unary { op: Uext, ty, arg })
        }
        // A signed integer that is exact in the float comes back unchanged:
        // `ftos_sat.iN (stof.fF x)` cannot saturate or round when every value
        // of the source type is representable in `F` and fits in `N`, so it
        // is the input itself or its sign extension.
        (FToSSat, InstData::Unary { op: SToF, arg: y, .. })
            if ty.is_int()
                && c.ty(y).is_int()
                && c.ty(y).bits() <= exact_int_bits(from)
                && ty.bits() >= c.ty(y).bits() =>
        {
            if ty == c.ty(y) {
                Act::Replace(y)
            } else {
                Act::Rewrite(InstData::Unary { op: Sext, ty, arg: y })
            }
        }
        // Narrowed and widened again, and it fitted all along (a state id
        // taken out of a transition word: `(t >> 43) as u32 as usize`, or a
        // high byte `(w >> 24) as u8 as usize`).
        (Uext, InstData::Unary { op: Trunc, arg: y, .. })
            if c.umax(y) <= mask(from, u128::MAX) || shifted_sum_fits(c, y, from) => {
            let yt = c.ty(y);
            if yt == ty {
                Act::Replace(y)
            } else if yt.bits() < ty.bits() {
                Act::Rewrite(InstData::Unary { op: Uext, ty, arg: y })
            } else {
                Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y })
            }
        }
        (Trunc, InstData::Unary { op: iop @ (Uext | Sext), arg: y, .. }) => {
            let yt = c.ty(y);
            if yt == ty {
                Act::Replace(y)
            } else if yt.bits() > ty.bits() {
                Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y })
            } else {
                Act::Rewrite(InstData::Unary { op: iop, ty, arg: y })
            }
        }
        (Trunc, InstData::Unary { op: Trunc, arg: y, .. }) => Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y }),
        // A promoted load updated by a constant and immediately truncated
        // only uses the low bits of both operands. Expose a same-width
        // update to instruction selection. The original memory operations
        // and their flags stay in place, including intervening stores.
        (Trunc, InstData::Binary { op: bin @ (BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args: [a, b] })
            if ty.is_int() && ty.bits() <= 64 && c.single_use(arg)
                && let Some((imm, extended, left)) = c.ic(a).map(|k| (k, b, true)).or_else(|| c.ic(b).map(|k| (k, a, false)))
                && let Some(InstData::Unary { op: Uext | Sext, arg: x, .. }) = c.def(extended)
                && c.ty(x) == ty && c.single_use(extended)
                && matches!(c.def(x), Some(InstData::Load { .. }))
                && let Some(k) = c.konst(ty, mask(ty, imm)) =>
        {
            Act::Rewrite(InstData::Binary { op: bin, args: if left { [k, x] } else { [x, k] } })
        }
        (Trunc, InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args: [a, b] })
            if let Some(InstData::Unary { op: Uext | Sext, arg: x, .. }) = c.def(a)
                && let Some(InstData::Unary { op: Uext | Sext, arg: y, .. }) = c.def(b)
                && c.ty(x) == ty && c.ty(y) == ty =>
        {
            Act::Rewrite(InstData::Binary { op, args: [x, y] })
        }
        // Demanded-bits extraction: `trunc.ty (w >> k)` only reads bits
        // `[k, k + ty.bits())` of `w`. Strip OR/XOR terms whose bits lie
        // outside that window (both lower and higher packed fields) and cancel
        // matching left shifts (e.g. packed `Option<SmallStruct>`).
        (Trunc, InstData::Binary { op: BinaryOp::Ushr, args: [w, k] }) if ty.is_int() && ty.bits() <= 64 => {
            if let Some(k) = c.ic(k)
                && k < from.bits() as u128
                && ty.bits() as u128 <= from.bits() as u128 - k
            {
                match shifted_window_source(c, w, k as u32, ty.bits(), 0) {
                    Some(WindowSrc::Zero) => return c.konst(ty, 0).map_or(Act::Keep, Act::Replace),
                    Some(WindowSrc::Val(v)) => {
                        return if c.ty(v) == ty {
                            Act::Replace(v)
                        } else {
                            Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: v })
                        };
                    }
                    Some(WindowSrc::Shifted(v, s)) => {
                        if let Some(sh) = c.bin_imm(BinaryOp::Ushr, v, u128::from(s)) {
                            return Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: sh });
                        }
                    }
                    None => {}
                }
            }
            Act::Keep
        }
        // trunc of a value assembled from pieces: only the low piece counts.
        // Nothing below a left shift or a mask of the high bits.
        (Trunc, _) if ty.is_int() && ty.bits() <= 64 && c.ic(arg).is_none() && low_bits_zero(c, arg, ty.bits()) => {
            c.konst(ty, 0).map_or(Act::Keep, Act::Replace)
        }
        (Trunc, _) if ty.is_int() && ty.bits() <= 64 => match low_bits_source(c, arg, ty.bits(), 0) {
            Some(y) if c.ty(y) == ty => Act::Replace(y),
            Some(y) => Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y }),
            None => {
                let want = mask(ty, u128::MAX);
                match demanded(c.f, arg, want, 0) {
                    Demanded::Const(v) => c.konst(ty, v & want).map_or(Act::Keep, Act::Replace),
                    Demanded::Val(y) if c.ty(y) == from && y != c.f.resolve(arg) => {
                        Act::Rewrite(InstData::Unary { op: Trunc, ty, arg: y })
                    }
                    _ => Act::Keep,
                }
            }
        },
        _ => Act::Keep,
    }
}

enum WindowSrc {
    Zero,
    Val(Value),
    Shifted(Value, u32),
}

/// Finds a simpler source for the `bits`-wide bitfield at offset `shift` of `w`
/// (`trunc.bits(w >> shift)`). Only returns `Some` when at least one outer
/// packing operation (OR/XOR with disjoint bits, redundant mask, shift, or
/// zero-extension) was peeled away.
fn shifted_window_source(c: &Cx, w: Value, shift: u32, bits: u32, depth: u32) -> Option<WindowSrc> {
    if depth > 6 {
        return None;
    }
    let width = c.ty(w).bits();
    if !c.ty(w).is_int() || shift + bits > width {
        return None;
    }
    let win_mask = mask(Type::int(bits)?, u128::MAX) << shift;
    if possible_bits(c.f, w, 0) & win_mask == 0 {
        return Some(WindowSrc::Zero);
    }
    let inner = match c.def(w)? {
        InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [p, q] } => {
            if possible_bits(c.f, p, 0) & win_mask == 0 {
                (q, shift)
            } else if possible_bits(c.f, q, 0) & win_mask == 0 {
                (p, shift)
            } else {
                return None;
            }
        }
        InstData::Binary { op: BinaryOp::Band, args: [p, q] } => {
            let peel = |x: Value, m: u128| {
                if m & win_mask == win_mask {
                    return Some((x, shift));
                }
                match demanded(c.f, x, win_mask & m, 0) {
                    Demanded::Val(w2) if possible_bits(c.f, w2, 0) & (win_mask & !m) == 0 => Some((w2, shift)),
                    Demanded::Same if possible_bits(c.f, x, 0) & (win_mask & !m) == 0 => Some((x, shift)),
                    _ => None,
                }
            };
            if let Some(m) = c.ic(q) {
                peel(p, m)?
            } else {
                peel(q, c.ic(p)?)?
            }
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [v, s] } => {
            let s = c.ic(s)?;
            if s <= u128::from(shift) {
                (v, shift - s as u32)
            } else {
                return None;
            }
        }
        InstData::Binary { op: BinaryOp::Ushr, args: [v, s] } => {
            let s = c.ic(s)?;
            let new_shift = u128::from(shift) + s;
            if new_shift + u128::from(bits) <= u128::from(width) {
                (v, new_shift as u32)
            } else {
                return None;
            }
        }
        InstData::Unary { op: UnaryOp::Uext, arg, .. } if c.ty(arg).bits() >= shift + bits => (arg, shift),
        _ => return None,
    };
    let (v, s) = inner;
    if s == 0 {
        return Some(WindowSrc::Val(v));
    }
    Some(shifted_window_source(c, v, s, bits, depth + 1).unwrap_or(WindowSrc::Shifted(v, s)))
}

/// Whether the low `bits` bits of `v` are zero: a constant, a left shift by
/// at least `bits`, or a mask without low bits.
fn low_bits_zero(c: &Cx, v: Value, bits: u32) -> bool {
    let low = (1u128 << bits) - 1;
    if let Some(k) = c.ic(v) {
        return k & low == 0;
    }
    match c.def(v) {
        Some(InstData::Binary { op: BinaryOp::Ishl, args: [_, s] }) => {
            c.ic(s).is_some_and(|s| s >= bits as u128 && s < c.ty(v).bits() as u128)
        }
        Some(InstData::Binary { op: BinaryOp::Band, args: [x, y] }) => {
            c.ic(y).is_some_and(|k| k & low == 0) || c.ic(x).is_some_and(|k| k & low == 0)
        }
        _ => false,
    }
}

/// A value other than `v`, at least `bits` wide, with the same low `bits`
/// bits: looks through `or`/`xor` with values whose low bits are zero (an
/// SROA'd wide slot rebuilt as `lo | hi << 32`), masks that keep the low
/// bits, and extensions.
fn low_bits_source(c: &Cx, v: Value, bits: u32, depth: u32) -> Option<Value> {
    if depth > 4 {
        return None;
    }
    let low = (1u128 << bits) - 1;
    let next = match c.def(v)? {
        InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] } => {
            if low_bits_zero(c, y, bits) {
                x
            } else if low_bits_zero(c, x, bits) {
                y
            } else {
                return None;
            }
        }
        InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
            if c.ic(y).is_some_and(|k| k & low == low) {
                x
            } else if c.ic(x).is_some_and(|k| k & low == low) {
                y
            } else {
                return None;
            }
        }
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg: y, .. } if depth > 0 && c.ty(y).bits() >= bits => y,
        _ => return None,
    };
    Some(low_bits_source(c, next, bits, depth + 1).unwrap_or(next))
}

/// The value `a | b` puts back together from its two parts: `lo | hi << k`
/// is `x` when `lo` is the low `k` bits of `x` and `hi` has the bits above
/// them (a word split in halves by SROA or a piecewise copy and rebuilt
/// unchanged, also through a copy that sat 4 bytes off the words).
fn rejoined(c: &Cx, a: Value, b: Value) -> Option<Value> {
    let ty = c.ty(a);
    let w = ty.bits();
    if !ty.is_int() || w > 64 {
        return None;
    }
    for (lo, hi) in [(a, b), (b, a)] {
        if let Some(InstData::Binary { op: BinaryOp::Band, args: [x, m] }) = c.def(hi)
            && let Some(m) = c.ic(m)
            && m != 0
        {
            let k = m.trailing_zeros();
            let all = mask(ty, u128::MAX);
            if k > 0 && k < w && m == (all & (all << k)) {
                let x = c.f.resolve(x);
                if c.ty(x) == ty && low_part(c, lo, k) == Some(x) {
                    return Some(x);
                }
            }
        }
        let Some(InstData::Binary { op: BinaryOp::Ishl, args: [h, k] }) = c.def(hi) else { continue };
        let Some(k) = c.ic(k).filter(|&k| k > 0 && k < w as u128) else { continue };
        let k = k as u32;
        let Some(x) = low_part(c, lo, k) else { continue };
        if c.ty(x) == ty && (shifted_part(c, h, k) == Some(x) || shifted_part_matches_shifted(c, h, k, x)) {
            return Some(x);
        }
    }
    None
}

/// `x` when `v` is the low `k` bits of `x`, zero-extended: `uext (trunc x)`,
/// `x & mask`, or `(p | x << s) >> s` with `p` below `1 << s` and `s` the
/// bits above `k`.
fn low_part(c: &Cx, v: Value, k: u32) -> Option<Value> {
    let w = c.ty(v).bits();
    let x = match c.def(v)? {
        InstData::Unary { op: UnaryOp::Uext, arg: t, .. } if c.ty(t).bits() == k => match c.def(t)? {
            InstData::Unary { op: UnaryOp::Trunc, arg: x, .. } => x,
            _ => return None,
        },
        InstData::Binary { op: BinaryOp::Band, args: [x, m] } if c.ic(m) == Some((1u128 << k) - 1) => x,
        InstData::Binary { op: BinaryOp::Ushr, args: [o, s] } if c.ic(s) == Some((w - k) as u128) => {
            let InstData::Binary { op: BinaryOp::Bor, args: [p, q] } = c.def(o)? else { return None };
            let mut found = None;
            for (p, q) in [(p, q), (q, p)] {
                if let Some(InstData::Binary { op: BinaryOp::Ishl, args: [x, s2] }) = c.def(q)
                    && c.ic(s2) == Some((w - k) as u128)
                    && umax_of(c.f, p, 0) < 1u128 << (w - k)
                {
                    found = Some(x);
                    break;
                }
            }
            found?
        }
        _ => return None,
    };
    Some(c.f.resolve(x))
}

/// `x` when the low bits of `h` that a left shift by `k` keeps are those of
/// `x >> k`.
fn shifted_part(c: &Cx, h: Value, k: u32) -> Option<Value> {
    let w = c.ty(h).bits();
    let mut src = h;
    if let Some(InstData::Unary { op: UnaryOp::Uext, arg: t, .. }) = c.def(src)
        && c.ty(t).bits() >= w - k
        && let Some(InstData::Unary { op: UnaryOp::Trunc, arg: y, .. }) = c.def(t)
        && c.ty(y).bits() == w
    {
        src = y;
    }
    for cand in [Some(src), low_bits_source(c, src, w - k, 0)].into_iter().flatten() {
        if let Some(InstData::Binary { op: BinaryOp::Ushr, args: [x, k2] }) = c.def(cand)
            && c.ic(k2) == Some(k as u128)
        {
            return Some(c.f.resolve(x));
        }
    }
    None
}

/// True when `h` equals `x >> k` (in the low `w - k` bits) for a shifted value
/// `x = ishl(base_ext, s)` (with `s < k`) whose upper bits above `k + tb` are
/// proven zero, and `h` was peeled by demanded-bits extraction down to
/// `uext(trunc.tb(base >> (k - s)))` (or `uext(base >> (k - s))`).
fn shifted_part_matches_shifted(c: &Cx, h: Value, k: u32, x: Value) -> bool {
    let w = c.ty(h).bits();
    let (h_bits, h_inner) = match c.def(h) {
        Some(InstData::Unary { op: UnaryOp::Uext, arg: t, .. }) => {
            let tb = c.ty(t).bits();
            let inner = match c.def(t) {
                Some(InstData::Unary { op: UnaryOp::Trunc, arg: y, .. }) => y,
                _ => t,
            };
            (tb, inner)
        }
        _ => (w - k, h),
    };
    let top = k.saturating_add(h_bits);
    if top < w && (possible_bits(c.f, x, 0) >> top) != 0 {
        return false;
    }
    let Some(InstData::Binary { op: BinaryOp::Ushr, args: [u_base, u_shift] }) = c.def(h_inner) else {
        return false;
    };
    let Some(u_shift) = c.ic(u_shift) else { return false };
    let u_base = c.f.resolve(u_base);
    if u_base == x && u_shift == u128::from(k) {
        return true;
    }
    let Some(InstData::Binary { op: BinaryOp::Ishl, args: [x_arg, s] }) = c.def(x) else {
        return false;
    };
    let Some(s) = c.ic(s).filter(|&s| s > 0 && s < u128::from(k)) else {
        return false;
    };
    if u_shift != u128::from(k) - s {
        return false;
    }
    let x_base = match c.def(x_arg) {
        Some(InstData::Unary { op: UnaryOp::Uext, arg: b, .. }) => c.f.resolve(b),
        _ => c.f.resolve(x_arg),
    };
    x_base == u_base && u_shift < u128::from(c.ty(x_base).bits())
}

/// The bits of `1 / c` when `c` (bits of an `f32`/`f64`) is a power of two,
/// either sign, and both it and its reciprocal are normal numbers.
fn pow2_reciprocal(ty: Type, c: u128) -> Option<u128> {
    let (mant_bits, exp_bits) = match ty {
        Type::F32 => (23, 8),
        Type::F64 => (52, 11),
        _ => return None,
    };
    let exp_max = (1u128 << exp_bits) - 1;
    let bias = exp_max >> 1;
    let sign = c & (1 << (mant_bits + exp_bits));
    let exp = (c >> mant_bits) & exp_max;
    if c & ((1 << mant_bits) - 1) != 0 || exp == 0 || exp == exp_max {
        return None;
    }
    let inv = (2 * bias).checked_sub(exp).filter(|&e| e != 0 && e < exp_max)?;
    Some(sign | inv << mant_bits)
}

/// The `bit_rotate` pass: two shifts that make a rotation become one `rotl`
/// or `rotr` ([`rotation`]); `dce` removes the shifts nothing else reads.
///
/// Not a rule of [`run`], which comes before the vectorizers: they take the
/// two shifts of any width and amount, but a rotation only on AArch64, and
/// only of an `i32` by a constant. Coming late also leaves a rotation that is
/// read in part (its low byte, its top bit) to the rules that keep only the
/// shift those bits come from.
pub fn rotations(f: &mut Function, cx: &PassCtx) -> bool {
    // (The other targets have no rotation of 8 or 16 bits.)
    let narrow = cx.decls.x86_64;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 0;
        while k < f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let rot = match *f.inst(i) {
                InstData::Binary { op: op @ (BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd), args } => rotation(f, op, args).map(|d| (d, 0)),
                InstData::Unary { op: UnaryOp::Trunc, ty: ty @ (Type::I8 | Type::I16), arg } if narrow => narrow_rotation(f, b, k, ty, arg),
                _ => None,
            };
            if let Some((rot, added)) = rot {
                *f.inst_mut(i) = rot;
                changed = true;
                k += added;
            }
            k += 1;
        }
    }
    changed
}

/// `(x << n) | (x >> (w - n))` as `rotl x, n`, and its mirror as `rotr x, n`
/// (the only way to write a rotation in C). The halves do not overlap for a
/// constant `n`, so `^` and `+` join them as well. For a variable `n` that is
/// a multiple of `w` both halves are `x` (amounts are taken modulo `w`): only
/// `|` gives `x` then, as the rotation does.
pub(crate) fn rotation(f: &Function, op: BinaryOp, [a, b]: [Value; 2]) -> Option<InstData> {
    use BinaryOp::*;
    let &InstData::Binary { op: p @ (Ishl | Ushr), args: [x, n] } = f.value_inst_data(a)? else { return None };
    let &InstData::Binary { op: q @ (Ishl | Ushr), args: [y, m] } = f.value_inst_data(b)? else { return None };
    let w = f.value_type(a).bits();
    if p == q || !matches!(w, 32 | 64) {
        return None;
    }
    let ic = |v: Value| iconst_of(f, v).map(|(_, k)| k);
    let low = u128::from(w - 1);
    let x = if same_value(f, x, y) || rotation_half(f, x, y, q, m) {
        x
    } else if rotation_half(f, y, x, p, n) {
        y
    } else {
        return None;
    };
    let rotate = |shift: BinaryOp, amount: Value| {
        let op = if shift == Ishl { Rotl } else { Rotr };
        Some(InstData::Binary { op, args: [x, amount] })
    };
    if let (Some(n1), Some(m1)) = (ic(n), ic(m)) {
        let whole = (n1 & low) + (m1 & low) == u128::from(w);
        // (The left shift's amount, whichever half comes first.)
        return if !whole { None } else if p == Ishl { rotate(p, n) } else { rotate(q, m) };
    }
    if op != Bor {
        return None;
    }
    // The part of an amount that decides its value modulo `w`.
    let strip = |mut v: Value| {
        loop {
            v = match f.value_inst_data(v) {
                Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. }) => arg,
                // (`cse` may have put the mask first.)
                Some(&InstData::Binary { op: Band, args: [y, k] }) if ic(k).is_some_and(|k| k & low == low) => y,
                Some(&InstData::Binary { op: Band, args: [k, y] }) if ic(k).is_some_and(|k| k & low == low) => y,
                _ => return f.resolve(v),
            };
        }
    };
    let negated = |v: Value| match *f.value_inst_data(strip(v))? {
        InstData::Unary { op: UnaryOp::Ineg, arg, .. } => Some(strip(arg)),
        InstData::Binary { op: Isub, args: [k, y] } if ic(k)? & low == 0 => Some(strip(y)),
        _ => None,
    };
    if negated(m) == Some(strip(n)) {
        rotate(p, n)
    } else if negated(n) == Some(strip(m)) {
        rotate(q, m)
    } else {
        None
    }
}

/// The rotation of an `ty` value written with wider shifts, as C does it: the
/// `ty` part `wide` ends in, of `(x >> n) | (x << (-n & (w - 1)))` or its
/// mirror, where `x` is a `ty` value extended with zeros and `n` is below its
/// width `w`. (An `n` of zero gives `x | x`.) The rotation replaces the `at`-th
/// instruction of `b`, after truncations of `x` and `n` where there are none.
/// Also returns how many instructions that adds.
fn narrow_rotation(f: &mut Function, b: Block, at: usize, ty: Type, wide: Value) -> Option<(InstData, usize)> {
    let (op, x, amount) = narrow_rotation_parts(f, ty, wide)?;
    let old = f.block_insts(b)[at];
    let mut added = 0;
    let args = [x, amount].map(|v| {
        if f.value_type(v) == ty {
            return v;
        }
        // (Only the amount modulo `w` counts.)
        let d = match iconst_of(f, v).and_then(|(_, k)| const_data(ty, mask(ty, k))) {
            Some(k) => k,
            None => InstData::Unary { op: UnaryOp::Trunc, ty, arg: v },
        };
        let n = f.make_inst(d, &[ty]);
        f.blocks[b.index()].insts.insert(at + added, n);
        f.copy_loc(old, n);
        added += 1;
        f.first_result(n)
    });
    Some((InstData::Binary { op, args }, added))
}

/// The direction, value and amount of a [`narrow_rotation`].
fn narrow_rotation_parts(f: &Function, ty: Type, wide: Value) -> Option<(BinaryOp, Value, Value)> {
    use BinaryOp::*;
    let w = u128::from(ty.bits());
    let ic = |v: Value| iconst_of(f, v).map(|(_, k)| k);
    // Only the low `w` bits count.
    let low_part = |mut v: Value| {
        while let Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. }) = f.value_inst_data(v)
            && f.value_type(arg).bits() >= ty.bits()
        {
            v = arg;
        }
        f.resolve(v)
    };
    let &InstData::Binary { op: Bor, args: [a, b] } = f.value_inst_data(low_part(wide))? else { return None };
    let shift = |v: Value| match *f.value_inst_data(low_part(v))? {
        InstData::Binary { op: op @ (Ishl | Ushr | Sshr), args: [x, n] } => Some((op, x, n)),
        _ => None,
    };
    let (mut l, mut r) = (shift(a)?, shift(b)?);
    if l.0 != Ishl {
        std::mem::swap(&mut l, &mut r);
    }
    let ((Ishl, lx, ln), (right @ (Ushr | Sshr), rx, rn)) = (l, r) else { return None };
    // What is shifted right has zeros above, and no sign to copy: that of a
    // value as narrow as `ty` is one of the bits below `w`.
    let bits = possible_bits(f, rx, 0);
    let copies_sign = right == Sshr && bits >> (f.value_type(rx).bits() - 1) != 0;
    if low_part(lx) != low_part(rx) || bits >> w != 0 || copies_sign {
        return None;
    }
    let x = match f.value_inst_data(rx) {
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.value_type(arg) == ty => f.resolve(arg),
        _ => f.resolve(rx),
    };
    if let (Some(n), Some(m)) = (ic(ln), ic(rn)) {
        return (n < w && m < w && n + m == w).then_some((Rotl, x, ln));
    }
    // An amount `y & (w - 1)`: `y`, and whether it is negated.
    let amount = |v: Value| {
        let InstData::Binary { op: Band, args: [y, k] } = *f.value_inst_data(v)? else { return None };
        let (y, k) = if ic(k).is_some() { (y, k) } else { (k, y) };
        if ic(k)? != w - 1 {
            return None;
        }
        Some(match f.value_inst_data(y) {
            Some(&InstData::Unary { op: UnaryOp::Ineg, arg, .. }) => (f.resolve(arg), true),
            Some(&InstData::Binary { op: Isub, args: [k, arg] }) if ic(k).is_some_and(|k| k & (w - 1) == 0) => (f.resolve(arg), true),
            _ => (f.resolve(y), false),
        })
    };
    // (Masked before it is negated, or not.)
    let same = |n: Value, m: Value| {
        let bare = |v: Value| amount(v).filter(|a| !a.1).map_or(f.resolve(v), |a| a.0);
        bare(n) == bare(m)
    };
    let ((la, lneg), (ra, rneg)) = (amount(ln)?, amount(rn)?);
    match (lneg, rneg) {
        (true, false) if same(la, ra) => Some((Rotr, x, rn)),
        (false, true) if same(la, ra) => Some((Rotl, x, ln)),
        _ => None,
    }
}

/// Whether `shift` by the constant `n` gives the same for `half` as for the
/// rotation `whole`: `half` is the one of its two shifts that all the bits
/// kept come from, which is all that the simplifications leave there.
fn rotation_half(f: &Function, whole: Value, half: Value, shift: BinaryOp, n: Value) -> bool {
    use BinaryOp::*;
    let ic = |v: Value| iconst_of(f, v).map(|(_, k)| k);
    let Some(&InstData::Binary { op: op @ (Rotl | Rotr), args: [x, k] }) = f.value_inst_data(whole) else { return false };
    let Some(&InstData::Binary { op: kept @ (Ishl | Ushr), args: [y, j] }) = f.value_inst_data(half) else { return false };
    let (Some(k), Some(j), Some(n)) = (ic(k), ic(j), ic(n)) else { return false };
    let w = u128::from(f.value_type(whole).bits());
    // The amount of the shift that goes the same way as `half`.
    let k = if (op == Rotl) == (kept == Ishl) { k % w } else { w - k % w };
    // `half` is right from bit `j` up (`ishl`) or below `w - j` (`ushr`).
    shift != kept && k == j && (j..w).contains(&n) && same_value(f, x, y)
}

/// In wrapping arithmetic, x - (x - k) = k. Distribute across one or two
/// private selects when every other arm is the same y and a live x - y
/// already dominates the result. Keep the order and polarity of both tests.
fn selected_difference(c: &mut Cx, x: Value, rhs: Value) -> Option<InstData> {
    let InstData::Select { cond, args } = c.def(rhs)? else { return None };
    if !c.single_use(rhs) || !c.same_block(rhs) {
        return None;
    }
    let x = c.f.resolve(x);
    for i in 0..2 {
        let y = c.f.resolve(args[1 - i]);
        let arm = args[i];
        if !c.single_use(arm) || !c.same_block(arm) {
            continue;
        }
        let (sub, nested) = match c.def(arm) {
            Some(InstData::Select { cond: inner, args: pair }) => {
                let Some(j) = pair.iter().position(|&v| c.f.resolve(v) == y) else { continue };
                (pair[1 - j], Some((inner, j)))
            }
            _ => (arm, None),
        };
        let Some(InstData::Binary { op: BinaryOp::Isub, args: [base, k] }) = c.def(sub) else { continue };
        if c.f.resolve(base) != x || !c.single_use(sub) || !c.same_block(sub) {
            continue;
        }
        let prior = c.old[..c.unchanged_prefix].iter().chain(c.out.iter());
        let Some(diff) = prior.rev().take(24).find_map(|&ins| {
            let InstData::Binary { op: BinaryOp::Isub, args: [p, q] } = *c.f.inst(ins) else { return None };
            let v = c.f.first_result(ins);
            (c.f.resolve(p) == x && c.f.resolve(q) == y && c.uses.get(v.index()).is_some_and(|&n| n > 0)).then_some(v)
        }) else { continue };
        let mut result = [diff; 2];
        result[i] = if let Some((inner, j)) = nested {
            let mut pair = [k; 2];
            pair[j] = diff;
            c.ins(InstData::Select { cond: inner, args: pair }, c.ty(x))
        } else {
            k
        };
        return Some(InstData::Select { cond, args: result });
    }
    None
}

fn simplify_binary(c: &mut Cx, inst: Inst, op: BinaryOp, [a, b]: [Value; 2]) -> Act {
    use BinaryOp::*;
    let ty = c.ty(a);
    let ca = const_of(c.f, a).map(|x| x.1);
    let cb = const_of(c.f, b).map(|x| x.1);
    if let (Some(x), Some(y)) = (ca, cb) {
        if let Some(r) = fold::binary(op, ty, x, y)
            && let Some(v) = c.konst(ty, r)
        {
            return Act::Replace(v);
        }
        return Act::Keep;
    }
    if op.is_float() {
        // x * 2.0 is exactly x + x, and an add has a shorter latency.
        if matches!(op, Fmul | FmulFast) {
            let add_op = if op == FmulFast { FaddFast } else { Fadd };
            let two = match ty {
                Type::F64 => Some(2.0f64.to_bits() as u128),
                Type::F32 => Some(2.0f32.to_bits() as u128),
                _ => None,
            };
            if two.is_some() && cb == two {
                return Act::Rewrite(InstData::Binary { op: add_op, args: [a, a] });
            }
            if two.is_some() && ca == two {
                return Act::Rewrite(InstData::Binary { op: add_op, args: [b, b] });
            }
        }
        // x / 2^k is exactly x * 2^-k when both are normal: each is the one
        // rounding of the same real number (NaN, inf and zero included).
        if op == Fdiv
            && let Some(c_bits) = cb
            && let Some(r_bits) = pow2_reciprocal(ty, c_bits)
            && let Some(r) = c.konst(ty, r_bits)
        {
            return Act::Rewrite(InstData::Binary { op: Fmul, args: [a, r] });
        }
        return Act::Keep;
    }
    let w = ty.bits();
    let all = mask(ty, u128::MAX);
    // Canonicalize constants to the right.
    if op.is_commutative() && ca.is_some() {
        return Act::Rewrite(InstData::Binary { op, args: [b, a] });
    }
    let zero = |c: &mut Cx| c.konst(ty, 0).map_or(Act::Keep, Act::Replace);
    if ty == Type::I8 && matches!(op, Band | Bor)
        && let Some(act) = combine_compares(c, op, a, b)
    {
        return act;
    }
    if a == b {
        match op {
            Isub | Bxor => return zero(c),
            Band | Bor | Smin | Smax | Umin | Umax => return Act::Replace(a),
            Udiv | Sdiv => return c.konst(ty, 1).map_or(Act::Keep, Act::Replace),
            Urem | Srem => return zero(c),
            _ => {}
        }
    }
    if let Some(k) = ca {
        // Non-commutative op with a constant left operand.
        match op {
            Isub if k == 0 => return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: b }),
            // C - (x + K) = (C - K) - x, including wrapping shift counts.
            // Keep a shared sum, and leave an unencodable wide constant alone.
            Isub if let Some((x, _, offset)) = c.single_use_add_const(b)
                && let Some(base) = c.konst(ty, mask(ty, k.wrapping_sub(offset))) =>
            {
                return Act::Rewrite(InstData::Binary { op: Isub, args: [base, x] });
            }
            Ishl | Ushr | Sshr | Rotl | Rotr if k == 0 => return Act::Replace(a),
            Sshr | Rotl | Rotr if k == all => return Act::Replace(a),
            Udiv | Urem | Sdiv | Srem if k == 0 => return Act::Replace(a),
            _ => {}
        }
    }
    // Shift amounts are taken modulo the width: `x >> (y & (w - 1))` is
    // `x >> y`.
    if matches!(op, Ishl | Ushr | Sshr | Rotl | Rotr)
        && matches!(w, 32 | 64)
        && let Some(InstData::Binary { op: Band, args: [y, m] }) = c.def(b)
        && let Some(k) = c.ic(m)
        && k & (w as u128 - 1) == w as u128 - 1
        && c.f.value_type(y) == c.f.value_type(b)
    {
        return Act::Rewrite(InstData::Binary { op, args: [a, y] });
    }
    // Patterns on the defining instructions.
    let da = c.def(a);
    let db = c.def(b);
    // C integer promotions can separate a condition from both of its
    // comparisons. Extend their combined 0/1 result once. A branch can
    // discard that last extension and use the compare flags directly.
    if matches!(op, Band | Bor | Bxor)
        && let Some(InstData::Unary {
            op: UnaryOp::Uext,
            arg: x,
            ..
        }) = da
        && let Some(InstData::Unary {
            op: UnaryOp::Uext,
            arg: y,
            ..
        }) = db
        && is_bool(c.f, x)
        && is_bool(c.f, y)
        && c.single_use(a)
        && c.single_use(b)
    {
        let arg = c.ins(InstData::Binary { op, args: [x, y] }, Type::I8);
        return Act::Rewrite(InstData::Unary {
            op: UnaryOp::Uext,
            ty,
            arg,
        });
    }
    // Shifting back or masking off clears the low bits; adding the exact
    // complement mask cannot carry, so the add is a bitwise OR on `x`.
    if op == Iadd && (cb.is_some() || ty == Type::I128) {
        for (shift, m, imm) in [(da, b, cb), (db, a, ca)] {
            if let Some(InstData::Binary { op: Band, args: [x, km] }) = shift
                && let Some(mask_v) = c.ic(km)
                && let Some(mv) = imm.or_else(|| const128(c.f, m, 0))
                && (mask_v & mv) == 0
                && (mask_v | mv) == all
            {
                return Act::Rewrite(InstData::Binary { op: Bor, args: [x, m] });
            }
            if let Some(InstData::Binary { op: Ishl, args: [hi, l] }) = shift
                && let Some(InstData::Binary { op: Ushr, args: [x, r] }) = c.def(hi)
                && let Some(k) = c.ic(l)
                && k > 0 && k < u128::from(w) && c.ic(r) == Some(k)
                && imm.or_else(|| const128(c.f, m, 0)) == Some((1u128 << k) - 1)
            {
                return Act::Rewrite(InstData::Binary { op: Bor, args: [x, m] });
            }
        }
    }
    // Fields of one word put back together: `x & k1 | x & k2` is
    // `x & (k1 | k2)`, also with another field in between (`x & k1 |
    // (y | x & k2)`: a word of bitfields rebuilt with one field replaced).
    if op == Bor
        && let Some(x) = rejoined(c, a, b)
    {
        return Act::Replace(x);
    }
    if op == Bor {
        for (p, q) in [(a, b), (b, a)] {
            let Some(InstData::Binary { op: Band, args: [x, k1] }) = c.def(p) else { continue };
            let Some(k1) = c.ic(k1) else { continue };
            let x = c.f.resolve(x);
            let same_word = |c: &Cx, v: Value| match c.def(v) {
                Some(InstData::Binary { op: Band, args: [x2, k2] }) if c.f.resolve(x2) == x => c.ic(k2),
                _ => None,
            };
            if let Some(k2) = same_word(c, q) {
                return c.konst(ty, k1 | k2).map_or(Act::Keep, |kv| Act::Rewrite(InstData::Binary { op: Band, args: [x, kv] }));
            }
            let Some(InstData::Binary { op: Bor, args: [r, s] }) = c.def(q) else { continue };
            for (m, y) in [(r, s), (s, r)] {
                if let Some(k2) = same_word(c, m) {
                    let Some(kv) = c.konst(ty, k1 | k2) else { return Act::Keep };
                    let masked = c.bin(Band, x, kv);
                    return Act::Rewrite(InstData::Binary { op: Bor, args: [y, masked] });
                }
            }
        }
    }
    // A common operand of two masks is taken out: `(p & n) | (q & n)` is
    // `(p | q) & n`, the same with `^` (the `!x` of several SWAR byte
    // tests, `(x - k) & !x`, once the tested bytes are dropped from it).
    if matches!(op, Bor | Bxor)
        && c.single_use(a)
        && c.single_use(b)
        && let Some(InstData::Binary { op: Band, args: [p0, p1] }) = da
        && let Some(InstData::Binary { op: Band, args: [q0, q1] }) = db
    {
        for (p, n, q, m) in [(p0, p1, q0, q1), (p1, p0, q0, q1), (p0, p1, q1, q0), (p1, p0, q1, q0)] {
            if same_value(c.f, n, m) {
                let pq = c.bin(op, p, q);
                return Act::Rewrite(InstData::Binary { op: Band, args: [pq, n] });
            }
        }
    }
    // Wrapping arithmetic modulo 2^n depends only on the low n bits of
    // either operand. Leave masks used by other instructions intact.
    if op == Band
        && let Some(low) = cb
        && low != 0 && low.wrapping_add(1).is_power_of_two()
        && let Some(InstData::Binary { op: arith @ (Iadd | Isub | Imul), args: [x, y] }) = da
        && c.single_use(a) && c.same_block(a)
    {
        let unmask = |v| match c.def(v) {
            Some(InstData::Binary { op: Band, args: [src, k] }) if c.ic(k).is_some_and(|k| k & low == low) => src,
            _ => v,
        };
        let args = [unmask(x), unmask(y)];
        if args != [x, y] {
            let result = c.bin(arith, args[0], args[1]);
            return Act::Rewrite(InstData::Binary { op: Band, args: [result, b] });
        }
    }
    // (k - x) mod 2^n = -x mod 2^n when k is a multiple of 2^n.
    if op == Band
        && let Some(low) = cb
        && low != 0 && low.wrapping_add(1).is_power_of_two()
        && let Some(InstData::Binary { op: Isub, args: [base, x] }) = da
        && let Some(k) = c.ic(base)
        && k & low == 0 && c.single_use(a) && c.same_block(a)
    {
        let neg = c.ins(InstData::Unary { op: UnaryOp::Ineg, ty, arg: x }, ty);
        return Act::Rewrite(InstData::Binary { op: Band, args: [neg, b] });
    }
    // The low bits of a slot address follow from the slot's alignment
    // (`fmt::Arguments` tags the low bit of the pointer to its pieces).
    if op == Band
        && let Some(k) = cb
        && let Some(InstData::StackAddr { slot, offset }) = da
    {
        let align = c.f.slots[slot.index()].align.max(1) as u128;
        if align.is_power_of_two() && k < align {
            return c.konst(ty, offset as i64 as u128 & k).map_or(Act::Keep, Act::Replace);
        }
    }
    // Opposite scaled indices cancel in wrapping arithmetic:
    // (base + (-i << s)) + ((i << s) + off) = base + off.
    // Unrolling a backward walk from the end of a subslice exposes this
    // pair when indexing from the split point.
    if op == Iadd && cb.is_none() {
        for (base, index) in [(a, db), (b, da)] {
            if let Some(InstData::Binary { op: Iadd, args: [scaled, off] }) = index
                && let Some(InstData::Binary { op: Ishl, args: [i, s] }) = c.def(scaled)
                && let Some(InstData::Binary { op: Iadd, args: [p, back] }) = c.def(crate::unroll::strip_nonnull(c.f, base))
                && let Some(InstData::Binary { op: Ishl, args: [neg, t] }) = c.def(back)
                && same_value(c.f, s, t)
                && let Some(InstData::Unary { op: UnaryOp::Ineg, arg, .. }) = c.def(neg)
                && c.f.resolve(arg) == c.f.resolve(i)
            {
                return Act::Rewrite(InstData::Binary { op, args: [p, off] });
            }
        }
    }
    // Same-base constant difference: `(base + o1) - (base + o2) => o1 - o2`,
    // looking through `nonnull`, constant `iadd`/`isub`, `stack_addr`,
    // `symbol_addr`, and `tls_addr` (exact in wrapping two's-complement
    // arithmetic; folds `slice::IterMut` lengths `end - start` for both
    // local stack arrays and `&mut` struct fields).
    if op == Isub
        && ty.is_int()
        && let Some(d) = same_base_const_diff(c.f, a, b, ty)
    {
        return c.konst(ty, d).map_or(Act::Keep, Act::Replace);
    }
    match (op, da, db) {
        (Iadd, _, Some(InstData::Unary { op: UnaryOp::Ineg, arg: y, .. })) => {
            return Act::Rewrite(InstData::Binary { op: Isub, args: [a, y] });
        }
        (Iadd, Some(InstData::Unary { op: UnaryOp::Ineg, arg: x, .. }), _) => {
            return Act::Rewrite(InstData::Binary { op: Isub, args: [b, x] });
        }
        (Isub, _, Some(InstData::Unary { op: UnaryOp::Ineg, arg: y, .. })) => {
            return Act::Rewrite(InstData::Binary { op: Iadd, args: [a, y] });
        }
        (Isub, Some(InstData::Binary { op: Iadd, args: [x, y] }), _) if y == b => return Act::Replace(x),
        (Isub, Some(InstData::Binary { op: Iadd, args: [x, y] }), _) if x == b => return Act::Replace(y),
        (Isub, Some(InstData::Binary { op: Iadd, args: [inner, k] }), _)
            if c.ic(k).is_some()
                && let Some(InstData::Binary { op: Iadd, args: [x, y] }) = c.def(inner)
                && (c.f.resolve(x) == c.f.resolve(b) || c.f.resolve(y) == c.f.resolve(b)) =>
        {
            let rem = if c.f.resolve(x) == c.f.resolve(b) { y } else { x };
            return Act::Rewrite(InstData::Binary { op: Iadd, args: [rem, k] });
        }
        // x - (x + y)  =>  -y, and x - (x + (y + C))  =>  (-C) - y
        (Isub, _, Some(InstData::Binary { op: Iadd, args: [x, y] })) if x == a || y == a => {
            let rem = if x == a { y } else { x };
            if let Some((y, _, k)) = c.single_use_add_const(rem)
                && let Some(neg_k) = c.konst(ty, mask(ty, k.wrapping_neg()))
            {
                return Act::Rewrite(InstData::Binary { op: Isub, args: [neg_k, y] });
            }
            return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: rem });
        }
        (Isub, _, Some(InstData::Binary { op: Iadd, args: [inner, k] }))
            if let Some(kv) = c.ic(k)
                && let Some(InstData::Binary { op: Iadd, args: [x, y] }) = c.def(inner)
                && (c.f.resolve(x) == c.f.resolve(a) || c.f.resolve(y) == c.f.resolve(a)) =>
        {
            let rem = if c.f.resolve(x) == c.f.resolve(a) { y } else { x };
            if let Some(neg_k) = c.konst(ty, mask(ty, kv.wrapping_neg())) {
                return Act::Rewrite(InstData::Binary { op: Isub, args: [neg_k, rem] });
            }
        }
        (Iadd, Some(InstData::Binary { op: Isub, args: [x, y] }), _) if y == b => return Act::Replace(x),
        (Iadd, _, Some(InstData::Binary { op: Isub, args: [x, y] })) if y == a => return Act::Replace(x),
        // (x - y) - (x - w)  =>  w - y
        (Isub, Some(InstData::Binary { op: Isub, args: [x, y] }), Some(InstData::Binary { op: Isub, args: [z, w] }))
            if c.f.resolve(x) == c.f.resolve(z) =>
        {
            return Act::Rewrite(InstData::Binary { op: Isub, args: [w, y] });
        }
        (Isub, Some(InstData::Binary { op: Isub, args: [x, y] }), _) if x == b => {
            return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: y });
        }
        // a - (a - y) => y (including equal constants in distinct iconst nodes),
        // and c1 - (c2 - y) => y + (c1 - c2).
        (Isub, _, Some(InstData::Binary { op: Isub, args: [x, y] }))
            if c.f.resolve(a) == c.f.resolve(x) || (ca.is_some() && ca == c.ic(x)) =>
        {
            return Act::Replace(y);
        }
        (Isub, _, Some(InstData::Binary { op: Isub, args: [x, y] }))
            if ca.is_some() && c.ic(x).is_some() =>
        {
            let diff = mask(ty, ca.unwrap().wrapping_sub(c.ic(x).unwrap()));
            if let Some(k) = c.konst(ty, diff) {
                return Act::Rewrite(InstData::Binary { op: Iadd, args: [y, k] });
            }
        }
        // (x + k)*n - x*n  =>  k*n   (exact in wrapping arithmetic; slice
        // lengths like `&v[i*n..(i+1)*n]`), same for shifts.
        (Isub, Some(InstData::Binary { op: op1 @ (Imul | Ishl), args: [p, q] }), Some(InstData::Binary { op: op2, args: [r, t] }))
            if op1 == op2 =>
        {
            let pairs: &[(Value, Value, Value, Value)] =
                if op1 == Imul { &[(p, q, r, t), (q, p, r, t), (p, q, t, r), (q, p, t, r)] } else { &[(p, q, r, t)] };
            for &(x1, n1, x2, n2) in pairs {
                if n1 != n2 {
                    continue;
                }
                if let Some(d) = const_diff(c, x1, x2) {
                    // result = op1(d, n)
                    let Some(dv) = c.konst(ty, d) else { break };
                    return Act::Rewrite(InstData::Binary { op: op1, args: if op1 == Imul { [n1, dv] } else { [dv, n1] } });
                }
            }
        }
        _ => {}
    }
    // Move a constant out of a single-use same-block inner add so the constant
    // stays outermost: `(x + C) + y -> (x + y) + C` and `(x + k1) + (y + k2) ->
    // (x + y) + (k1 + k2)`. Keeping the constant outer lets CSE share `x + y`
    // and lets load/store and backend addressing fold the displacement. The
    // same-block guard avoids undoing loop-invariant sums hoisted into a
    // preheader by `reassoc::loop_operands` + `licm`, and the single-use guard
    // guarantees instruction count never grows.
    //
    // `(x + C) + y` puts one more addition between `y` and the sum. When the
    // sum is a step of a recurrence `y` is computed from (`acc' = acc + (x +
    // 1)`), that addition is on the path from trip to trip, and `acc` is no
    // longer an operand of its update, which is what `loop_vectorize` and
    // `reassoc` take for a reduction: such a `y` keeps its place.
    //
    // A single constant also has to be below 2^24 in magnitude, the range of
    // two AArch64 `add` immediates. A larger one takes a register wherever it
    // is added, and no load or store offset there holds it, so moving it only
    // delays `y`. SHA rounds add `K_t` to a value that is ready early, and
    // their dependency chain runs through the later addends: `(e + K_t) + w +
    // f + rotl(a, 5)`. Merging two constants drops an addition and delays
    // neither `x` nor `y`, so it takes constants of any size.
    if op == Iadd && ca.is_none() && cb.is_none() {
        let near = |k: u128| mask(ty, k).min(mask(ty, k.wrapping_neg())) < 1 << 24;
        match (c.single_use_add_const(a), c.single_use_add_const(b)) {
            (Some((x, _, k1)), Some((y, _, k2))) => {
                let sum = mask(ty, k1.wrapping_add(k2));
                if sum == 0 {
                    return Act::Rewrite(InstData::Binary { op: Iadd, args: [x, y] });
                }
                if let Some(kv) = c.konst(ty, sum) {
                    let xy = c.bin(Iadd, x, y);
                    return Act::Rewrite(InstData::Binary { op: Iadd, args: [xy, kv] });
                }
            }
            (Some((x, kv, k)), None) if near(k) && !c.carried_through(b, inst) => {
                let xy = c.bin(Iadd, x, b);
                return Act::Rewrite(InstData::Binary { op: Iadd, args: [xy, kv] });
            }
            (None, Some((y, kv, k))) if near(k) && !c.carried_through(a, inst) => {
                let xy = c.bin(Iadd, a, y);
                return Act::Rewrite(InstData::Binary { op: Iadd, args: [xy, kv] });
            }
            _ => {}
        }
    }
    // x + (x ? 0 : replacement) only adds zero to a live value.
    // The same identity holds for OR and XOR at any integer width.
    if ty.is_int() && matches!(op, Iadd | Bor | Bxor) {
        for (x, choice, def) in [(a, b, db), (b, a, da)] {
            let Some(InstData::Select {
                cond,
                args: [yes, no],
            }) = def
            else {
                continue;
            };
            if !c.single_use(choice) {
                continue;
            }
            let x = c.f.resolve(x);
            let invert = if c.f.resolve(cond) == x {
                false
            } else if let Some(InstData::Icmp { cc, args: [p, q] }) = c.def(cond)
                && matches!(cc, IntCC::Eq | IntCC::Ne)
                && (c.f.resolve(p) == x && c.ic(q) == Some(0)
                    || c.f.resolve(q) == x && c.ic(p) == Some(0))
            {
                cc == IntCC::Eq
            } else {
                continue;
            };
            let (live, replacement) = if invert { (no, yes) } else { (yes, no) };
            if c.ic(live) == Some(0) {
                return Act::Rewrite(InstData::Select {
                    cond: x,
                    args: [x, replacement],
                });
            }
        }
    }
    if op == Isub && ty.is_int() && matches!(db, Some(InstData::Select { .. }))
        && let Some(d) = selected_difference(c, a, b)
    {
        return Act::Rewrite(d);
    }
    // Distribute `x + select(c, a, b)` when one arm is 0 (and `x` is not itself
    // a select) into `select(c, x + a, x + b)` so `0` eliminates an add and
    // lets `x + y` reuse an existing midpoint (`binary_search_by`: `mid = base
    // + half; base = base + select(c, 0, half)` -> `select(c, base, mid)`).
    if op == Iadd && ty.is_int() && !matches!(da, Some(InstData::Select { .. })) && matches!(db, Some(InstData::Select { .. }))
        || op == Iadd && ty.is_int() && matches!(da, Some(InstData::Select { .. })) && !matches!(db, Some(InstData::Select { .. }))
    {
        let (x, sv) = if matches!(db, Some(InstData::Select { .. })) { (a, b) } else { (b, a) };
        if c.single_use(sv)
            && let Some(InstData::Select { cond: sc1, args: [sa, sb] }) = c.def(sv)
        {
            let find_add = |c: &Cx, p: Value, q: Value| -> Option<Value> {
                let (pr, qr) = (c.f.resolve(p), c.f.resolve(q));
                c.out.iter().rev().take(24).find_map(|&ii| {
                    let matched = matches!(
                        *c.f.inst(ii),
                        InstData::Binary { op: BinaryOp::Iadd, args: [u, v] }
                            if (c.f.resolve(u) == pr && c.f.resolve(v) == qr)
                                || (c.f.resolve(u) == qr && c.f.resolve(v) == pr)
                    );
                    if !matched {
                        return None;
                    }
                    let res = c.f.first_result(ii);
                    (c.uses.get(res.index()).copied().unwrap_or(0) >= 1).then_some(res)
                })
            };
            // Single-level: `x + select(c, 0, y)` -> `select(c, x, sum)` only when
            // a live `sum = x + y` already exists in the block (`binary_search_by`:
            // `mid = base + half; base = base + select(c, 0, half)` -> `select(c, base, mid)`).
            // Reusing a live `sum` guarantees `uses[sum] >= 2`, which keeps this
            // rule disjoint from conditional-accumulation (`select(c, x + y, x)`
            // -> `x + select(c, y, 0)` when `x + y` is single-use).
            if c.ic(sa) == Some(0)
                && !matches!(c.def(sb), Some(InstData::Select { .. }))
                && let Some(sum) = find_add(c, x, sb)
            {
                return Act::Rewrite(InstData::Select { cond: sc1, args: [x, sum] });
            }
            if c.ic(sb) == Some(0)
                && !matches!(c.def(sa), Some(InstData::Select { .. }))
                && let Some(sum) = find_add(c, x, sa)
            {
                return Act::Rewrite(InstData::Select { cond: sc1, args: [sum, x] });
            }
            // Two-level: `x + select(c1, y, select(c2, 0, y))` -> `select(c1, x + y, select(c2, x, x + y))`.
            for (y_arm, inner_arm, y_is_then) in [(sa, sb, true), (sb, sa, false)] {
                if c.single_use(inner_arm)
                    && !matches!(c.def(y_arm), Some(InstData::Select { .. }))
                    && let Some(InstData::Select { cond: sc2, args: [ia, ib] }) = c.def(inner_arm)
                {
                    let yr = c.f.resolve(y_arm);
                    let (z_is_then, ok) = if c.ic(ia) == Some(0) && c.f.resolve(ib) == yr {
                        (true, true)
                    } else if c.ic(ib) == Some(0) && c.f.resolve(ia) == yr {
                        (false, true)
                    } else {
                        (false, false)
                    };
                    if ok {
                        let sum = find_add(c, x, y_arm).unwrap_or_else(|| c.bin(Iadd, x, y_arm));
                        let inner = c.ins(
                            InstData::Select { cond: sc2, args: if z_is_then { [x, sum] } else { [sum, x] } },
                            ty,
                        );
                        return Act::Rewrite(InstData::Select {
                            cond: sc1,
                            args: if y_is_then { [sum, inner] } else { [inner, sum] },
                        });
                    }
                }
            }
        }
    }
    // Lattice absorption & idempotence for integer min/max:
    // `umin(x, umax(x, y)) -> x`, `umin(x, umin(x, y)) -> umin(x, y)`, and duals.
    if matches!(op, Umin | Umax | Smin | Smax) {
        let dual = match op {
            Umin => Umax,
            Umax => Umin,
            Smin => Smax,
            Smax => Smin,
            _ => unreachable!(),
        };
        for (x, other, dother) in [(a, b, db), (b, a, da)] {
            if let Some(InstData::Binary { op: inner_op, args: [p, q] }) = dother {
                let (xr, pr, qr) = (c.f.resolve(x), c.f.resolve(p), c.f.resolve(q));
                if pr == xr || qr == xr {
                    if inner_op == dual {
                        return Act::Replace(x);
                    }
                    if inner_op == op {
                        return Act::Replace(other);
                    }
                }
            }
        }
    }
    let Some(k) = cb else { return Act::Keep };
    let sk = sext(ty, k);
    match op {
        Iadd => {
            if k == 0 {
                return Act::Replace(a);
            }
            // Two's complement, including the minimum signed value.
            if k == 1
                && let Some(InstData::Unary { op: UnaryOp::Bnot, arg, .. }) = da
            {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg });
            }
            let ko = k as u64 as i64;
            match da {
                Some(InstData::StackAddr { slot, offset }) => {
                    // Check the step before adding it: a step wider than i32
                    // cannot move an i32 offset, and offset + step would
                    // overflow i64 (wrapping to a value that still misses).
                    if ko.unsigned_abs() < 1 << 31
                        && let Some(o) = i32::try_from(i64::from(offset) + ko).ok()
                    {
                        return Act::Rewrite(InstData::StackAddr { slot, offset: o });
                    }
                }
                Some(InstData::SymbolAddr { sym, offset }) => {
                    // As above, for a symbol address's offset.
                    if ko.unsigned_abs() < 1 << 31
                        && let Some(o) = i32::try_from(i64::from(offset) + ko).ok()
                    {
                        return Act::Rewrite(InstData::SymbolAddr { sym, offset: o });
                    }
                }
                _ => {}
            }
            // A displacement is not merged into a wide constant (beyond a
            // signed 32-bit displacement) on 64-bit targets: `(x + W) + 8`
            // keeps `x + W`, the address of an object in a fixed-address
            // arena that the accesses to its other fields share, and each
            // access folds its field offset into its displacement
            // (`fold_addr`). As `x + (W + 8)` every field needs its own
            // 64-bit constant (`movabs` on x86-64, `movz`+`movk` on AArch64)
            // and its own register, and CSE no longer sees the shared sum.
            // A sum only this addition reads is merged: there is nothing to
            // share, and its one access lowers the same either way.
            let wide_ok = !c.f.ptr_32 && !c.single_use(a);
            let keeps_wide = |k1: u128| {
                wide_ok
                    && ty == Type::I64
                    && i32::try_from(sk).is_ok()
                    && i32::try_from(sext(ty, k1)).is_err()
            };
            if let Some(InstData::Binary { op: Iadd, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
                && !keeps_wide(k1)
                && let Some(v) = c.konst(ty, k.wrapping_add(k1))
            {
                return Act::Rewrite(InstData::Binary { op: Iadd, args: [x, v] });
            }
            // nonnull(x + k1) + k  =>  x + (k1 + k): pointer steps of an
            // unrolled slice iteration (`ptr.add(1)` is `nonnull(p + 1)`).
            if let Some(InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = da
                && let Some(InstData::Binary { op: Iadd, args: [x, y] }) = c.def(arg)
            {
                let (base, k1) = if let Some(k1) = c.ic(y) {
                    (Some(x), k1)
                } else if let Some(k1) = c.ic(x) {
                    (Some(y), k1)
                } else {
                    (None, 0)
                };
                if let Some(base) = base
                    && !keeps_wide(k1)
                    && let Some(v) = c.konst(ty, k.wrapping_add(k1))
                {
                    return Act::Rewrite(InstData::Binary { op: Iadd, args: [base, v] });
                }
            }
            if let Some(InstData::Binary { op: Isub, args: [x, y] }) = da {
                // ((x + c) - y) - c and (x - (y + c)) + c both give
                // x - y, also when an increment of a slice index wraps.
                if let Some(InstData::Binary { op: Iadd, args: [base, offset] }) = c.def(x)
                    && c.ic(offset) == Some(mask(ty, k.wrapping_neg()))
                {
                    return Act::Rewrite(InstData::Binary { op: Isub, args: [base, y] });
                }
                if let Some(InstData::Binary { op: Iadd, args: [base, offset] }) = c.def(y)
                    && c.ic(offset) == Some(k)
                {
                    return Act::Rewrite(InstData::Binary { op: Isub, args: [x, base] });
                }
                // (k1 - y) + k  =>  (k1 + k) - y
                if let Some(k1) = c.ic(x)
                    && let Some(v) = c.konst(ty, k.wrapping_add(k1))
                {
                    return Act::Rewrite(InstData::Binary { op: Isub, args: [v, y] });
                }
            }
            Act::Keep
        }
        Isub => {
            if k == 0 {
                return Act::Replace(a);
            }
            match c.konst(ty, k.wrapping_neg()) {
                Some(v) => Act::Rewrite(InstData::Binary { op: Iadd, args: [a, v] }),
                None => Act::Keep,
            }
        }
        Imul => {
            if k == 0 {
                return Act::Replace(b);
            }
            if k == 1 {
                return Act::Replace(a);
            }
            if k == all {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: a });
            }
            if k.is_power_of_two() {
                return c
                    .konst(ty, k.trailing_zeros() as u128)
                    .map_or(Act::Keep, |s| Act::Rewrite(InstData::Binary { op: Ishl, args: [a, s] }));
            }
            if let Some(InstData::Binary { op: Imul, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
                && let Some(v) = c.konst(ty, k.wrapping_mul(k1))
            {
                return Act::Rewrite(InstData::Binary { op: Imul, args: [x, v] });
            }
            if let Some(InstData::Binary { op: Ishl, args: [x, y] }) = da
                && let Some(s) = c.ic(y)
                && let Some(v) = c.konst(ty, k.wrapping_shl(s as u32 % w))
            {
                return Act::Rewrite(InstData::Binary { op: Imul, args: [x, v] });
            }
            Act::Keep
        }
        Band => {
            if k == 0 {
                return Act::Replace(b);
            }
            if k == all {
                return Act::Replace(a);
            }
            let um = umax_of(c.f, a, 0);
            let mut maybe = if um == 0 { 0 } else { u128::MAX >> um.leading_zeros() };
            // A left shift leaves zeros below (a payload packed above its
            // tag byte, masked again when the word is taken apart).
            if let Some(InstData::Binary { op: Ishl, args: [_, s] }) = da
                && let Some(s) = c.ic(s)
                && s < w as u128
            {
                maybe &= all << s;
            }
            // The bits masks, shifts, extensions and selects leave (a field
            // masked when it was packed and masked again when read back,
            // through a narrower type: `(w >> 40) as u32 & 0xff_ffff`).
            maybe &= possible_bits(c.f, a, 0);
            if maybe & !k == 0 {
                // `a` only has bits inside the mask.
                return Act::Replace(a);
            }
            // The mask keeps none of the bits an arithmetic shift fills with
            // the sign: a logical shift gives the same bits, and `(x >> s) &
            // m` is then one bitfield extract (`ubfx`), not `asr` + `and`.
            if let Some(InstData::Binary { op: Sshr, args: [x, s] }) = da
                && let Some(n) = c.ic(s)
                && n > 0
                && n < w as u128
                && k & !(all >> n) == 0
            {
                let u = c.bin(Ushr, x, s);
                return Act::Rewrite(InstData::Binary { op: Band, args: [u, b] });
            }
            // Only the bits of the mask are read: what `a` ors in or masks
            // off elsewhere is skipped (a 32-bit field put into a word
            // piece by piece, then taken out again).
            match demanded(c.f, a, k, 0) {
                Demanded::Val(x) if c.ty(x) == ty && x != c.f.resolve(a) => {
                    return Act::Rewrite(InstData::Binary { op, args: [x, b] });
                }
                Demanded::Const(v) => {
                    if let Some(v) = c.konst(ty, v & k) {
                        return Act::Replace(v);
                    }
                }
                _ => {}
            }
            // The same deeper in a tree of bit operations that only feeds
            // this mask.
            if let Some(x) = narrow_demanded(c, a, k, 0) {
                return Act::Rewrite(InstData::Binary { op, args: [x, b] });
            }
            reassoc_bitop(c, op, a, k, da)
        }
        Bor => {
            if k == 0 {
                return Act::Replace(a);
            }
            if k == all {
                return Act::Replace(b);
            }
            // The mask only clears bits that `k` sets again (a flag set in a
            // bit field): (x & k1) | k => x | k.
            if let Some(InstData::Binary { op: Band, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
                && possible_bits(c.f, x, 0) & !k1 & !k == 0
            {
                return Act::Rewrite(InstData::Binary { op, args: [x, b] });
            }
            reassoc_bitop(c, op, a, k, da)
        }
        Bxor => {
            if k == 0 {
                return Act::Replace(a);
            }
            if k == all {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Bnot, ty, arg: a });
            }
            if k == 1 {
                // Boolean not of a comparison: invert the comparison.
                match da {
                    Some(InstData::Icmp { cc, args }) => {
                        return Act::Rewrite(InstData::Icmp { cc: cc.inverse(), args });
                    }
                    Some(InstData::Fcmp { cc, args }) => {
                        let inv = match cc {
                            FloatCC::Eq => Some(FloatCC::Ne),
                            FloatCC::Ne => Some(FloatCC::Eq),
                            FloatCC::Ord => Some(FloatCC::Uno),
                            FloatCC::Uno => Some(FloatCC::Ord),
                            _ => None,
                        };
                        if let Some(cc) = inv {
                            return Act::Rewrite(InstData::Fcmp { cc, args });
                        }
                    }
                    _ => {}
                }
            }
            reassoc_bitop(c, op, a, k, da)
        }
        Ishl | Ushr | Sshr | Rotl | Rotr => {
            let amt = k % w as u128;
            if amt == 0 {
                return Act::Replace(a);
            }
            if amt != k {
                return c.konst(ty, amt).map_or(Act::Keep, |v| Act::Rewrite(InstData::Binary { op, args: [a, v] }));
            }
            // `(x << k) >> k` and `((x << k) | low) >> k` (or `^`/`+` when
            // `low < (1 << k)` so low bits cannot reach bit `k` or carry into it):
            // fold directly to `x` (when high bits are already zero) or `x & mask`.
            if op == Ushr {
                let unpack_shift = |v: Value| -> Option<Value> {
                    if let Some(InstData::Binary { op: Ishl, args: [x, y] }) = c.def(v)
                        && c.ic(y) == Some(amt)
                    {
                        return Some(x);
                    }
                    if let Some(InstData::Binary { op: Bor | Bxor | Iadd, args: [p, q] }) = c.def(v) {
                        let low_bound = 1u128.checked_shl(amt as u32);
                        let low_fits = |u: Value| {
                            low_bound.is_some_and(|lim| umax_of(c.f, u, 0) < lim)
                                || possible_bits(c.f, u, 0) & (all & (all << amt)) == 0
                        };
                        for (hi, lo) in [(p, q), (q, p)] {
                            if let Some(InstData::Binary { op: Ishl, args: [x, y] }) = c.def(hi)
                                && c.ic(y) == Some(amt)
                                && low_fits(lo)
                            {
                                return Some(x);
                            }
                        }
                    }
                    None
                };
                if let Some(x) = unpack_shift(a) {
                    if umax_of(c.f, x, 0) <= all >> amt {
                        return Act::Replace(x);
                    }
                    if let Some(m) = c.konst(ty, all >> amt) {
                        return Act::Rewrite(InstData::Binary { op: Band, args: [x, m] });
                    }
                }
            }
            // `(x >> k) << k` -> `x & (-1 << k)`.
            if op == Ishl
                && let Some(InstData::Binary { op: Ushr | Sshr, args: [x, y] }) = da
                && c.ic(y).is_some_and(|k1| k1 % w as u128 == amt)
                && let Some(m) = c.konst(ty, all & (all << amt))
            {
                return Act::Rewrite(InstData::Binary { op: Band, args: [x, m] });
            }
            if matches!(op, Ishl | Ushr) {
                if let Some(InstData::Binary { op: op2, args: [x, y] }) = da
                    && op2 == op
                    && let Some(k1) = c.ic(y)
                {
                    let k1 = k1 % w as u128;
                    let tot = k1 + amt;
                    if tot >= w as u128 {
                        return zero(c);
                    }
                    if let Some(v) = c.konst(ty, tot) {
                        return Act::Rewrite(InstData::Binary { op, args: [x, v] });
                    }
                }
                if op == Ushr && umax_of(c.f, a, 0) >> amt == 0 {
                    return zero(c);
                }
            }
            // `(x + c0) << amt` -> `(x << amt) + (c0 << amt)` when `x + c0`
            // has one use: keeps the constant offset on the outside so
            // addressing modes fold it into a displacement, nested shifts
            // combine (`((j << 1) + 1) << 3` -> `(j << 4) + 8`), and CSE
            // shares `x << amt` across sibling accesses.
            if op == Ishl
                && c.single_use(a)
                && let Some(InstData::Binary { op: Iadd, args: [x0, x1] }) = da
                && let Some((x, c0)) = c.ic(x1).map(|k0| (x0, k0)).or_else(|| c.ic(x0).map(|k0| (x1, k0)))
            {
                let sc = c0.wrapping_shl(amt as u32) & all;
                if sc == 0 {
                    return Act::Rewrite(InstData::Binary { op: Ishl, args: [x, b] });
                }
                if let Some(shifted_c) = c.konst(ty, sc) {
                    let sx = c.bin(Ishl, x, b);
                    return Act::Rewrite(InstData::Binary { op: Iadd, args: [sx, shifted_c] });
                }
            }
            if op == Sshr
                && let Some(InstData::Binary { op: Sshr, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
            {
                let tot = ((k1 % w as u128) + amt).min(w as u128 - 1);
                if let Some(v) = c.konst(ty, tot) {
                    return Act::Rewrite(InstData::Binary { op, args: [x, v] });
                }
            }
            // Only the bits the shift keeps are read: an `or`/`xor` operand
            // without such bits, or a mask that keeps them all, is left out
            // (`(x & 0xff) << 56`, `(lo | hi << 32) >> 32`).
            if matches!(op, Ishl | Ushr | Sshr) {
                let want = if op == Ishl { all >> amt } else { all & (all << amt) };
                match demanded(c.f, a, want, 0) {
                    Demanded::Val(x) if c.ty(x) == ty && x != c.f.resolve(a) => {
                        return Act::Rewrite(InstData::Binary { op, args: [x, b] });
                    }
                    Demanded::Const(v) => {
                        if let Some(r) = fold::binary(op, ty, v, amt)
                            && let Some(v) = c.konst(ty, r)
                        {
                            return Act::Replace(v);
                        }
                    }
                    _ => {}
                }
            }
            Act::Keep
        }
        Udiv => {
            if k == 1 {
                return Act::Replace(a);
            }
            if k == 0 {
                return Act::Keep;
            }
            let max = c.umax(a);
            if max < k {
                return zero(c);
            }
            let q_max = max / k;
            if k.is_power_of_two() {
                if let Some(s) = c.konst(ty, k.trailing_zeros() as u128) {
                    let r = c.f.first_result(inst);
                    c.record_umax(r, q_max);
                    return Act::Rewrite(InstData::Binary { op: Ushr, args: [a, s] });
                }
                return Act::Keep;
            }
            match udiv_const(c, a, k, max) {
                Some(q) => {
                    c.record_umax(q, q_max);
                    Act::Replace(q)
                }
                None => {
                    let r = c.f.first_result(inst);
                    c.record_umax(r, q_max);
                    Act::Keep
                }
            }
        }
        Urem => {
            if k == 1 {
                return zero(c);
            }
            if k == 0 {
                return Act::Keep;
            }
            let max = c.umax(a);
            if max < k {
                return Act::Replace(a);
            }
            let r_max = (k - 1).min(max);
            if k.is_power_of_two() {
                if let Some(m) = c.konst(ty, k - 1) {
                    let r = c.f.first_result(inst);
                    c.record_umax(r, r_max);
                    return Act::Rewrite(InstData::Binary { op: Band, args: [a, m] });
                }
                return Act::Keep;
            }
            if max / k == 1 {
                if let (Some(kv), Some(neg_kv), Some(zv)) =
                    (c.wide_const(ty, k), c.wide_const(ty, mask(ty, k.wrapping_neg())), c.konst(ty, 0))
                {
                    let ge = c.ins(InstData::Icmp { cc: IntCC::Uge, args: [a, kv] }, Type::I8);
                    let adj = c.ins(InstData::Select { cond: ge, args: [neg_kv, zv] }, ty);
                    let r = c.f.first_result(inst);
                    c.record_umax(r, r_max);
                    return Act::Rewrite(InstData::Binary { op: Iadd, args: [a, adj] });
                }
                return Act::Keep;
            }
            match udiv_const(c, a, k, max) {
                Some(q) => {
                    let Some(kv) = c.wide_const(ty, k) else { return Act::Keep };
                    let p = c.bin(Imul, q, kv);
                    let r = c.f.first_result(inst);
                    c.record_umax(r, r_max);
                    Act::Rewrite(InstData::Binary { op: Isub, args: [a, p] })
                }
                None => Act::Keep,
            }
        }
        Sdiv => {
            if sk == 1 {
                return Act::Replace(a);
            }
            if sk == -1 {
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Ineg, ty, arg: a });
            }
            if k == 0 {
                return Act::Keep;
            }
            if sk > 0 && c.umax(a) <= fold::signed_max_bits(ty) {
                return Act::Rewrite(InstData::Binary { op: Udiv, args: [a, b] });
            }
            match sdiv_const(c, a, sk) {
                Some(q) => Act::Replace(q),
                None => Act::Keep,
            }
        }
        Srem => {
            if sk == 1 || sk == -1 {
                return zero(c);
            }
            if k == 0 {
                return Act::Keep;
            }
            if sk > 0 && c.umax(a) <= fold::signed_max_bits(ty) {
                return Act::Rewrite(InstData::Binary { op: Urem, args: [a, b] });
            }
            let Some(q) = sdiv_const(c, a, sk) else { return Act::Keep };
            let p = if sk.unsigned_abs().is_power_of_two() {
                let Some(s) = c.konst(ty, sk.unsigned_abs().trailing_zeros() as u128) else { return Act::Keep };
                let t = c.bin(Ishl, q, s);
                if sk < 0 { c.ins(InstData::Unary { op: UnaryOp::Ineg, ty, arg: t }, ty) } else { t }
            } else {
                let Some(kv) = c.konst(ty, k) else { return Act::Keep };
                c.bin(Imul, q, kv)
            };
            Act::Rewrite(InstData::Binary { op: Isub, args: [a, p] })
        }
        Umin => {
            if k == 0 {
                return Act::Replace(b);
            }
            if k == all || c.umax(a) <= k {
                return Act::Replace(a);
            }
            if let Some(InstData::Binary { op: Umin, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
            {
                if k1 <= k {
                    return Act::Replace(a);
                }
                return Act::Rewrite(InstData::Binary { op: Umin, args: [x, b] });
            }
            if let Some(InstData::Binary { op: Umax, args: [_, y] }) = da
                && let Some(k1) = c.ic(y)
                && k <= k1
            {
                return Act::Replace(b);
            }
            Act::Keep
        }
        Umax => {
            if k == 0 {
                return Act::Replace(a);
            }
            if k == all || c.umax(a) <= k {
                return Act::Replace(b);
            }
            if let Some(InstData::Binary { op: Umax, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
            {
                if k1 >= k {
                    return Act::Replace(a);
                }
                return Act::Rewrite(InstData::Binary { op: Umax, args: [x, b] });
            }
            if let Some(InstData::Binary { op: Umin, args: [_, y] }) = da
                && let Some(k1) = c.ic(y)
                && k1 <= k
            {
                return Act::Replace(b);
            }
            Act::Keep
        }
        Smin => {
            if k == fold::signed_min_bits(ty) {
                return Act::Replace(b);
            }
            if k == fold::signed_max_bits(ty) {
                return Act::Replace(a);
            }
            if let Some(InstData::Binary { op: Smin, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
            {
                if sext(ty, k1) <= sk {
                    return Act::Replace(a);
                }
                return Act::Rewrite(InstData::Binary { op: Smin, args: [x, b] });
            }
            if let Some(InstData::Binary { op: Smax, args: [_, y] }) = da
                && let Some(k1) = c.ic(y)
                && sk <= sext(ty, k1)
            {
                return Act::Replace(b);
            }
            Act::Keep
        }
        Smax => {
            if k == fold::signed_max_bits(ty) {
                return Act::Replace(b);
            }
            if k == fold::signed_min_bits(ty) {
                return Act::Replace(a);
            }
            if let Some(InstData::Binary { op: Smax, args: [x, y] }) = da
                && let Some(k1) = c.ic(y)
            {
                if sext(ty, k1) >= sk {
                    return Act::Replace(a);
                }
                return Act::Rewrite(InstData::Binary { op: Smax, args: [x, b] });
            }
            if let Some(InstData::Binary { op: Smin, args: [_, y] }) = da
                && let Some(k1) = c.ic(y)
                && sext(ty, k1) <= sk
            {
                return Act::Replace(b);
            }
            Act::Keep
        }
        Umulhi | Smulhi => {
            if k == 0 {
                return Act::Replace(b);
            }
            if op == Umulhi && k == 1 {
                return zero(c);
            }
            Act::Keep
        }
        _ => Act::Keep,
    }
}

/// If `a` and `b` are constant offsets from the same base (through `nonnull`,
/// constant `iadd`/`isub`, `stack_addr`, `symbol_addr`, `tls_addr`), returns
/// `a - b` masked to `ty`. Exact in wrapping two's-complement arithmetic.
fn same_base_const_diff(f: &Function, a: Value, b: Value, ty: Type) -> Option<u128> {
    #[derive(PartialEq, Eq)]
    enum Base {
        Slot(StackSlot),
        Sym(Symbol),
        Tls(DataId),
        Val(Value),
    }
    fn split(f: &Function, mut v: Value) -> Option<(Base, u128)> {
        let mut off = 0u128;
        for _ in 0..16 {
            v = f.resolve(v);
            match f.value_inst_data(v) {
                Some(&InstData::StackAddr { slot, offset }) => {
                    return Some((Base::Slot(slot), off.wrapping_add(i64::from(offset) as i128 as u128)));
                }
                Some(&InstData::SymbolAddr { sym, offset }) => {
                    return Some((Base::Sym(sym), off.wrapping_add(i64::from(offset) as i128 as u128)));
                }
                Some(&InstData::TlsAddr { data }) => return Some((Base::Tls(data), off)),
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = arg,
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    if let Some((_, k)) = iconst_of(f, y) {
                        off = off.wrapping_add(k);
                        v = x;
                    } else if let Some((_, k)) = iconst_of(f, x) {
                        off = off.wrapping_add(k);
                        v = y;
                    } else {
                        return Some((Base::Val(v), off));
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                    if let Some((_, k)) = iconst_of(f, y) {
                        off = off.wrapping_sub(k);
                        v = x;
                    } else {
                        return Some((Base::Val(v), off));
                    }
                }
                _ => return Some((Base::Val(v), off)),
            }
        }
        None
    }
    let (ba, oa) = split(f, a)?;
    let (bb, ob) = split(f, b)?;
    (ba == bb).then(|| mask(ty, oa.wrapping_sub(ob)))
}

/// If `a - b` is a known constant (`a = b + k`, `b = a + k`, both constants).
fn const_diff(c: &Cx, a: Value, b: Value) -> Option<u128> {
    if a == b {
        return Some(0);
    }
    let ty = c.ty(a);
    if let (Some(x), Some(y)) = (c.ic(a), c.ic(b)) {
        return Some(mask(ty, x.wrapping_sub(y)));
    }
    same_base_const_diff(c.f, a, b, ty)
}

fn reassoc_bitop(c: &mut Cx, op: BinaryOp, _a: Value, k: u128, da: Option<InstData>) -> Act {
    if let Some(InstData::Binary { op: op2, args: [x, y] }) = da
        && op2 == op
        && let Some(k1) = c.ic(y)
    {
        let ty = c.ty(x);
        let r = match op {
            BinaryOp::Band => k & k1,
            BinaryOp::Bor => k | k1,
            _ => k ^ k1,
        };
        if let Some(v) = c.konst(ty, r) {
            return Act::Rewrite(InstData::Binary { op, args: [x, v] });
        }
    }
    Act::Keep
}

/// `a / k` (unsigned, k not a power of two, k > 1, k <= max) via a reciprocal.
fn udiv_const(c: &mut Cx, a: Value, k: u128, max: u128) -> Option<Value> {
    let ty = c.ty(a);
    let w = ty.bits();
    if max / k == 1 {
        // Quotient is 0 or 1.
        let kv = c.wide_const(ty, k)?;
        let cmp = c.ins(InstData::Icmp { cc: IntCC::Uge, args: [a, kv] }, Type::I8);
        return Some(if ty == Type::I8 { cmp } else { c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: cmp }, ty) });
    }
    // A 128-bit reciprocal expands to several word-sized products, far
    // larger than a helper call, unless the dividend fits 64 bits.
    if w == 128 && c.f.opt_size == OptSize::Size && max > u64::MAX as u128 {
        return None;
    }
    // Under `-Oz` (`MinSize`), keep scalar division/remainder by a
    // non-power-of-two constant as a hardware div (or libcall for `i128`)
    // instead of expanding into a larger magic-multiply sequence (matching
    // LLVM's `isIntDivCheap` under `MinSize`).
    if c.f.opt_size == OptSize::MinSize {
        // A 128-bit dividend known to fit 64 bits still avoids the
        // `__udivti3` call: one 64-bit hardware divide (`k <= max`).
        if w == 128 && max <= u64::MAX as u128 {
            let x64 = narrow_to_i64(c, a, UnaryOp::Uext);
            let kv = c.konst(Type::I64, k)?;
            let q64 = c.bin(BinaryOp::Udiv, x64, kv);
            return Some(c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: q64 }, ty));
        }
        return None;
    }
    if w < 32 {
        // Widen to i32 and use the narrowest valid sequence for `max`.
        let x = c.ins(InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: a }, Type::I32);
        let q = if let Some((m, shift)) = magic::low_product(k, 32, max) {
            let product = c.bin_imm(BinaryOp::Imul, x, m)?;
            c.bin_imm(BinaryOp::Ushr, product, shift as u128)?
        } else {
            udiv_magic(c, x, k, 32, w.min(128 - max.leading_zeros()))?
        };
        return Some(c.ins(InstData::Unary { op: UnaryOp::Trunc, ty, arg: q }, ty));
    }
    let as_i32 = |c: &mut Cx, v: Value| -> Value {
        if let Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) = c.def(v) {
            let at = c.ty(arg);
            if at == Type::I32 {
                return c.f.resolve(arg);
            }
            if at.bits() < 32 {
                return c.ins(InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg }, Type::I32);
            }
        }
        c.ins(InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: v }, Type::I32)
    };
    // Narrow bounded dividends to 32-bit low-product multiply when the product
    // fits in u32 (avoiding 64-bit multiplies and REX.W prefixes).
    if max <= u32::MAX as u128
        && let Some((m, shift)) = magic::low_product(k, 32, max)
    {
        if w == 32 {
            let product = c.bin_imm(BinaryOp::Imul, a, m)?;
            return c.bin_imm(BinaryOp::Ushr, product, shift as u128);
        }
        let x32 = as_i32(c, a);
        let product = c.bin_imm(BinaryOp::Imul, x32, m)?;
        let q32 = c.bin_imm(BinaryOp::Ushr, product, shift as u128)?;
        return Some(c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: q32 }, ty));
    }
    if w <= 64
        && let Some((m, shift)) = magic::low_product(k, w, max)
    {
        let product = c.bin_imm(BinaryOp::Imul, a, m)?;
        return c.bin_imm(BinaryOp::Ushr, product, shift as u128);
    }
    // Narrow 64-bit / 128-bit dividends known <= u32::MAX to 32-bit magic
    // multiply (avoids 64-bit `movabs` + 128-bit `mul` / `umulh`).
    if w > 32 && max <= u32::MAX as u128 {
        let x32 = as_i32(c, a);
        let q32 = udiv_magic(c, x32, k, 32, 32.min(128 - max.leading_zeros()))?;
        return Some(c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: q32 }, ty));
    }
    // Narrow 128-bit dividends known <= u64::MAX to 64-bit magic multiply.
    if w == 128 && max <= u64::MAX as u128 {
        let x64 = narrow_to_i64(c, a, UnaryOp::Uext);
        let q64 = if let Some((m, shift)) = magic::low_product(k, 64, max) {
            let product = c.bin_imm(BinaryOp::Imul, x64, m)?;
            c.bin_imm(BinaryOp::Ushr, product, shift as u128)?
        } else {
            udiv_magic(c, x64, k, 64, 64.min(128 - max.leading_zeros()))?
        };
        return Some(c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: q64 }, ty));
    }
    udiv_magic(c, a, k, w, w.min(128 - max.leading_zeros()))
}

fn udiv_magic(c: &mut Cx, x: Value, k: u128, n: u32, input_bits: u32) -> Option<Value> {
    use BinaryOp::*;
    match magic::unsigned(k, n, input_bits.max(1)) {
        UMagic::Simple { pre, m, post } => {
            let x1 = if pre > 0 { c.bin_imm(Ushr, x, pre as u128)? } else { x };
            let ty = c.ty(x);
            let mv = c.wide_const(ty, m)?;
            let h = c.bin(Umulhi, x1, mv);
            if post > 0 { c.bin_imm(Ushr, h, post as u128) } else { Some(h) }
        }
        // The two words of the same multiply and a low-word carry map
        // to MUL, ADD and ADC on x86-64. This shortens the dependency
        // chain compared with subtract, shift, add and shift.
        UMagic::Add { post, .. } if n == 64 && c.decls.x86_64 && c.f.opt_size == OptSize::None => {
            // Let P = 2^(64 + post), M = floor(P/k), E = P mod k.
            // The rounded-up multiplier failed at this shift, so
            // k - E > 2^post and 0 < E < 2^post. Then
            //   x P <= (x + 1)(P - E) < (x + 1) P
            // and floor((x + 1) M / P) = floor(x / k). Add M to
            // the full product so even x = UINT64_MAX works.
            let p = 1u128 << (64 + post);
            debug_assert!(!p.is_multiple_of(k) && p % k <= 1u128 << post);
            let multiplier = c.wide_const(Type::I64, p / k)?;
            let hi = c.bin(Umulhi, x, multiplier);
            let lo = c.bin(Imul, x, multiplier);
            let add = c.f.make_inst(
                InstData::Overflow { op: OverflowOp::Uadd, args: [lo, multiplier] },
                &[Type::I64, Type::I8],
            );
            count_new_uses(c.f, c.uses, add);
            c.record_block(add);
            c.out.push(add);
            let arg = c.f.result(add, 1);
            let carry = c.ins(InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64);
            let biased = c.bin(Iadd, hi, carry);
            c.bin_imm(Ushr, biased, post as u128)
        }
        UMagic::Add { m, post } => {
            let ty = c.ty(x);
            let mv = c.wide_const(ty, m)?;
            let t = c.bin(Umulhi, x, mv);
            let d = c.bin(Isub, x, t);
            let d1 = c.bin_imm(Ushr, d, 1)?;
            let s = c.bin(Iadd, d1, t);
            if post > 0 { c.bin_imm(Ushr, s, post as u128) } else { Some(s) }
        }
    }
}

/// The low 64 bits of the 128-bit `a`, looking through an extension `ext`
/// from exactly 64 bits (so `trunc(ext(x)) = x`).
fn narrow_to_i64(c: &mut Cx, a: Value, ext: UnaryOp) -> Value {
    match c.def(a) {
        Some(InstData::Unary { op, arg, .. }) if op == ext && c.ty(arg) == Type::I64 => c.f.resolve(arg),
        _ => c.ins(InstData::Unary { op: UnaryOp::Trunc, ty: Type::I64, arg: a }, Type::I64),
    }
}

/// `a / k` (signed, |k| >= 2).
fn sdiv_const(c: &mut Cx, a: Value, k: i128) -> Option<Value> {
    use BinaryOp::*;
    let ty = c.ty(a);
    let w = ty.bits();
    let ak = k.unsigned_abs();
    if w == 128
        && let Some(q) = sdiv_const_128(c, a, k)
    {
        return q;
    }
    if ak.is_power_of_two() {
        let s = ak.trailing_zeros();
        if s >= w {
            return None;
        }
        // q = (a + ((a >>s (w-1)) >>u (w-s))) >>s s; negated for k < 0.
        // Exact for every 1 <= s <= w-1 (`k = MIN` included: the shifted
        // quotient by 2^(w-1) is -1 for MIN, else 0, and its negation is
        // `a / MIN`).
        let sign = c.bin_imm(Sshr, a, (w - 1) as u128)?;
        let bias = c.bin_imm(Ushr, sign, (w - s) as u128)?;
        let t = c.bin(Iadd, a, bias);
        let q = c.bin_imm(Sshr, t, s as u128)?;
        return Some(if k < 0 { c.ins(InstData::Unary { op: UnaryOp::Ineg, ty, arg: q }, ty) } else { q });
    }
    // Under `-Oz` (`MinSize`), keep scalar signed division/remainder by a
    // non-power-of-two constant as a hardware div instead of expanding into
    // a larger magic-multiply sequence. At `-Os` that holds for the 128-bit
    // reciprocal alone, as in `udiv_const`.
    if c.f.opt_size == OptSize::MinSize || (w == 128 && c.f.opt_size == OptSize::Size) {
        return None;
    }
    if w < 32 {
        let x = c.ins(InstData::Unary { op: UnaryOp::Sext, ty: Type::I32, arg: a }, Type::I32);
        let q = sdiv_magic(c, x, k, 32)?;
        return Some(c.ins(InstData::Unary { op: UnaryOp::Trunc, ty, arg: q }, ty));
    }
    sdiv_magic(c, a, k, w)
}

/// The 128-bit cases of [`sdiv_const`] that differ from the generic
/// sequences: `Some(result)` decides, `None` falls through to them.
fn sdiv_const_128(c: &mut Cx, a: Value, k: i128) -> Option<Option<Value>> {
    let ty = c.ty(a);
    // `a / MIN` is 1 when `a == MIN` and 0 otherwise: one compare instead
    // of three 128-bit shifts and a negation (both are exact).
    if k == i128::MIN {
        let Some(kv) = c.wide_const(ty, k as u128) else { return Some(None) };
        let eq = c.ins(InstData::Icmp { cc: IntCC::Eq, args: [a, kv] }, Type::I8);
        return Some(Some(c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: eq }, ty)));
    }
    // A dividend sign-extended from 64 bits or fewer: the quotient of the
    // 64-bit division, sign-extended. `|k| >= 2` cannot overflow it, and
    // under `-Oz` the narrow division stays one hardware divide instead
    // of a `__divti3` call.
    if let Some(InstData::Unary { op: UnaryOp::Sext, arg, .. }) = c.def(a)
        && c.ty(arg).is_int()
        && c.ty(arg).bits() <= 64
        && let Ok(k64) = i64::try_from(k)
    {
        let x64 = if c.ty(arg) == Type::I64 {
            c.f.resolve(arg)
        } else {
            c.ins(InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg }, Type::I64)
        };
        let q64 = match sdiv_const(c, x64, i128::from(k64)) {
            Some(q) => q,
            None => {
                let kv = c.konst(Type::I64, k64 as u64 as u128)?;
                c.bin(BinaryOp::Sdiv, x64, kv)
            }
        };
        return Some(Some(c.ins(InstData::Unary { op: UnaryOp::Sext, ty, arg: q64 }, ty)));
    }
    None
}

/// Granlund-Montgomery signed division of the `n`-bit `x` by `k`
/// (`2 <= |k| < 2^(n-1)`, `|k|` not a power of two, `n` up to 128).
fn sdiv_magic(c: &mut Cx, x: Value, k: i128, n: u32) -> Option<Value> {
    use BinaryOp::*;
    let ty = c.ty(x);
    let ak = k.unsigned_abs();
    if ak < 2 || ak.is_power_of_two() || ak >= 1u128 << (n - 1) {
        return None;
    }
    let (m, s) = magic::signed(k, n);
    // Translation validation: rewrite only what the Lean proof covers.
    if !magic::signed_magic_exact(k, n, m, s) {
        return None;
    }
    let ms = sext(ty, m);
    let mv = c.wide_const(ty, m)?;
    let mut q = c.bin(Smulhi, x, mv);
    if k > 0 && ms < 0 {
        q = c.bin(Iadd, q, x);
    }
    if k < 0 && ms > 0 {
        q = c.bin(Isub, q, x);
    }
    if s > 0 {
        q = c.bin_imm(Sshr, q, s as u128)?;
    }
    let t = c.bin_imm(Ushr, q, (n - 1) as u128)?;
    Some(c.bin(Iadd, q, t))
}

fn simplify_overflow(c: &mut Cx, op: OverflowOp, [a, b]: [Value; 2]) -> Act {
    use OverflowOp::*;
    let ty = c.ty(a);
    let (ca, cb) = (c.ic(a), c.ic(b));
    if let (Some(x), Some(y)) = (ca, cb) {
        let (r, o) = fold::overflow(op, ty, x, y);
        if let (Some(v), Some(fl)) = (c.konst(ty, r), c.konst(Type::I8, o as u128)) {
            return Act::Replace2(v, fl);
        }
        return Act::Keep;
    }
    let commutative = matches!(op, Uadd | Sadd | Umul | Smul);
    if commutative && ca.is_some() {
        return Act::Rewrite(InstData::Overflow { op, args: [b, a] });
    }
    if matches!(op, Usub | Ssub)
        && a == b
        && let (Some(value), Some(flag)) = (c.konst(ty, 0), c.konst(Type::I8, 0))
    {
        return Act::Replace2(value, flag);
    }
    if let Some(k) = cb {
        let keep = match op {
            Uadd | Sadd | Usub | Ssub => k == 0,
            Umul | Smul => k == 1,
        };
        if keep && let Some(z) = c.konst(Type::I8, 0) {
            return Act::Replace2(a, z);
        }
        if matches!(op, Umul | Smul)
            && k == 0
            && let Some(z) = c.konst(Type::I8, 0)
        {
            return Act::Replace2(b, z);
        }
        // `x * 2^n`, unsigned (`Layout::array::<T>(len)`, a capacity times
        // the size of an element): a shift, and it overflows when one of
        // the top `n` bits of `x` is set. No multiplication, no high half.
        if op == Umul && k.is_power_of_two() && ty.is_int() && ty.bits() <= 64 {
            let (n, bits) = (k.trailing_zeros(), ty.bits());
            if n >= 1
                && n < bits
                && let (Some(p), Some(hi), Some(z)) =
                    (c.bin_imm(BinaryOp::Ishl, a, n as u128), c.bin_imm(BinaryOp::Ushr, a, (bits - n) as u128), c.konst(ty, 0))
            {
                let o = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [hi, z] }, Type::I8);
                return Act::Replace2(p, o);
            }
        }
    }
    let plain = match op {
        Uadd if c.umax(a) <= mask(ty, u128::MAX) - c.umax(b) => Some(BinaryOp::Iadd),
        Usub if unsigned_min(c, a, 0) >= c.umax(b) => Some(BinaryOp::Isub),
        Sadd | Ssub => {
            let (alo, ahi) = signed_bounds(c, a);
            let (blo, bhi) = signed_bounds(c, b);
            let (plain, low_rhs, high_rhs) = if op == Sadd { (BinaryOp::Iadd, blo, bhi) } else { (BinaryOp::Isub, bhi, blo) };
            // The extremal sums or differences bound all the mathematical
            // results. `overflow` also checks the endpoints at width 128.
            (!fold::overflow(op, ty, alo, low_rhs).1 && !fold::overflow(op, ty, ahi, high_rhs).1).then_some(plain)
        }
        _ => None,
    };
    if let Some(plain) = plain && let Some(z) = c.konst(Type::I8, 0) {
        return Act::Replace2(c.bin(plain, a, b), z);
    }
    Act::Keep
}

fn unsigned_min(c: &Cx, v: Value, depth: u32) -> u128 {
    if depth > 4 {
        return 0;
    }
    match c.def(v) {
        Some(InstData::Iconst { .. }) => c.ic(v).unwrap(),
        Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => unsigned_min(c, arg, depth + 1),
        Some(InstData::Binary { op: BinaryOp::Ishl, args: [x, shift] })
            if let Some(n) = c.ic(shift)
                && n < c.ty(v).bits().into()
                && c.umax(x) <= mask(c.ty(v), u128::MAX) >> n =>
        {
            unsigned_min(c, x, depth + 1) << n
        }
        Some(InstData::Binary { op: BinaryOp::Bor | BinaryOp::Umax, args: [a, b] }) => {
            unsigned_min(c, a, depth + 1).max(unsigned_min(c, b, depth + 1))
        }
        Some(InstData::Select { args: [a, b], .. }) => unsigned_min(c, a, depth + 1).min(unsigned_min(c, b, depth + 1)),
        _ => 0,
    }
}

/// Signed lower and upper bounds represented by their original type's bits.
fn signed_bounds(c: &Cx, v: Value) -> (u128, u128) {
    if let Some(k) = c.ic(v) {
        return (k, k);
    }
    let ty = c.ty(v);
    let hi = umax_of(c.f, v, 0);
    if hi <= fold::signed_max_bits(ty) {
        return (0, hi);
    }
    let from = match c.def(v) {
        Some(InstData::Unary { op: UnaryOp::Sext, arg, .. }) => c.ty(arg),
        _ => ty,
    };
    let lo = mask(ty, sext(from, fold::signed_min_bits(from)) as u128);
    (lo, fold::signed_max_bits(from))
}

/// `v` is a three-way comparison `(x > y) - (x < y)` (an `Ordering`),
/// possibly extended or truncated: returns `x`, `y`, whether the compares
/// are signed, and `v`'s bits for Less, Equal, Greater.
pub(crate) fn ord3(f: &Function, v: Value, depth: u32) -> Option<(Value, Value, bool, [u128; 3])> {
    let v = f.resolve(v);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Unary { op: op @ (UnaryOp::Sext | UnaryOp::Uext | UnaryOp::Trunc), ty, arg } if depth < 4 => {
            let from = f.value_type(arg);
            let (x, y, s, vals) = ord3(f, arg, depth + 1)?;
            let m = |k: u128| fold::unary(op, from, ty, k);
            Some((x, y, s, [m(vals[0])?, m(vals[1])?, m(vals[2])?]))
        }
        InstData::Binary { op: BinaryOp::Isub, args: [p, q] } => {
            let ty = f.value_type(v);
            if !ty.is_int() {
                return None;
            }
            // Each side: icmp (possibly zero-extended).
            let cmp = |w: Value| -> Option<(IntCC, Value, Value)> {
                let w = f.resolve(w);
                match *f.value_inst_data(w)? {
                    InstData::Icmp { cc, args: [a, b] } => Some((cc, f.resolve(a), f.resolve(b))),
                    InstData::Unary { op: UnaryOp::Uext, arg, .. } => match *f.value_inst_data(f.resolve(arg))? {
                        InstData::Icmp { cc, args: [a, b] } => Some((cc, f.resolve(a), f.resolve(b))),
                        _ => None,
                    },
                    _ => None,
                }
            };
            let (c1, a1, b1) = cmp(p)?;
            let (mut c2, a2, b2) = cmp(q)?;
            if (a2, b2) == (b1, a1) {
                c2 = c2.swap();
            } else if (a2, b2) != (a1, b1) {
                return None;
            }
            let k = |x: i64| mask(ty, x as i128 as u128);
            match (c1, c2) {
                (IntCC::Sgt, IntCC::Slt) | (IntCC::Ugt, IntCC::Ult) => Some((a1, b1, c1.is_signed(), [k(-1), k(0), k(1)])),
                (IntCC::Slt, IntCC::Sgt) | (IntCC::Ult, IntCC::Ugt) => Some((a1, b1, c1.is_signed(), [k(1), k(0), k(-1)])),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Value of `v` if it is an i128 constant expression (constants combined
/// with `bor`/`band`/`bxor`/`ishl`/`ushr`/`iadd`: wide constants are built
/// that way since `iconst` holds 64 bits).
fn const128(f: &Function, v: Value, depth: u32) -> Option<u128> {
    if depth > 8 {
        return None;
    }
    let v = f.resolve(v);
    if let Some((_, k)) = const_of(f, v) {
        return Some(k);
    }
    // The low half of a wide constant may be a zero-extended negative i64.
    if let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(v)? {
        return iconst_of(f, arg).map(|(_, bits)| bits);
    }
    let InstData::Binary { op, args: [a, b] } = *f.value_inst_data(v)? else { return None };
    let ty = f.value_type(v);
    let (x, y) = (const128(f, a, depth + 1)?, const128(f, b, depth + 1)?);
    fold::binary(op, ty, x, y)
}

/// A test `p` of the value of a three-way comparison `t` (see [`ord3`]):
/// a constant, or the compare of its operands.
pub(crate) fn ord_test(f: &Function, t: Value, p: impl Fn(u128) -> bool) -> Option<Result<bool, InstData>> {
    let (x, y, signed, vals) = ord3(f, t, 0)?;
    let r = vals.map(p);
    let s = signed;
    let new_cc = match r {
        [a, b, d] if a == b && b == d => return Some(Ok(a)),
        [true, false, false] => if s { IntCC::Slt } else { IntCC::Ult },
        [false, false, true] => if s { IntCC::Sgt } else { IntCC::Ugt },
        [true, true, false] => if s { IntCC::Sle } else { IntCC::Ule },
        [false, true, true] => if s { IntCC::Sge } else { IntCC::Uge },
        [false, true, false] => IntCC::Eq,
        [true, false, true] => IntCC::Ne,
        _ => return None,
    };
    Some(Err(InstData::Icmp { cc: new_cc, args: [x, y] }))
}

/// `k` holds the most significant bits of the integer type `ty` (a run of
/// ones from the top bit down, neither empty nor all of `ty`), so
/// `(x & k) == k` is just `x >= k`.
fn high_mask(k: u128, ty: Type) -> bool {
    if !ty.is_int() {
        return false;
    }
    let width = ty.bits();
    let all = if width >= 128 { u128::MAX } else { (1u128 << width) - 1 };
    let m = k & all;
    let low = all ^ m;
    m != 0 && low != 0 && low & low.wrapping_add(1) == 0
}

/// Compare the offset in its original width when both the input and the
/// entire tested range fit the narrow type. For x < base, narrowing wraps
/// the result into [2^N - base, 2^N). Those values and the original unsigned
/// difference are all above the limit, even for a signed test after uext.
fn unnarrow_offset(c: &Cx, cc: IntCC, v: Value, bound: Value) -> Option<InstData> {
    let InstData::Unary {
        op: UnaryOp::Uext,
        arg: small,
        ..
    } = c.def(v)?
    else {
        return None;
    };
    let InstData::Unary {
        op: UnaryOp::Trunc,
        arg: diff,
        ..
    } = c.def(small)?
    else {
        return None;
    };
    let wide = c.ty(v);
    if c.ty(diff) != wide {
        return None;
    }
    let InstData::Binary { op, args: [a, b] } = c.def(diff)? else {
        return None;
    };
    let (x, base) = match op {
        BinaryOp::Isub => (a, c.ic(b)?),
        BinaryOp::Iadd => {
            let (x, off) = if let Some(k) = c.ic(b) {
                (a, k)
            } else {
                (b, c.ic(a)?)
            };
            (x, mask(wide, off.wrapping_neg()))
        }
        _ => return None,
    };
    let max = mask(c.ty(small), u128::MAX);
    if c.ic(bound)? > max.checked_sub(base)? || umax_of(c.f, x, 0) > max {
        return None;
    }
    let cc = match cc {
        IntCC::Slt => IntCC::Ult,
        IntCC::Sle => IntCC::Ule,
        IntCC::Sgt => IntCC::Ugt,
        IntCC::Sge => IntCC::Uge,
        other => other,
    };
    Some(InstData::Icmp {
        cc,
        args: [diff, bound],
    })
}

fn simplify_icmp(c: &mut Cx, inst: Inst, cc: IntCC, [a, b]: [Value; 2]) -> Act {
    let ty = c.ty(a);
    let ca = c.ic(a);
    let cb = c.ic(b);
    let res = |c: &mut Cx, x: bool| c.konst(Type::I8, x as u128).map_or(Act::Keep, Act::Replace);
    if let (Some(x), Some(y)) = (ca, cb) {
        return res(c, fold::icmp(cc, ty, x, y));
    }
    // `(c ? addr : 0) != 0` is `c != 0` and `(c ? 0 : addr) != 0` is
    // `c == 0` for a never-null stack address, `==` the inverse: the
    // `Option<&T>` of `Peekable::peek` tested by `is_none` (Lean
    // `fold_icmp_select_stack_correct`; the arm that is not the address must
    // be the constant zero, `fold_icmp_select_needs_zero_arm`).
    if matches!(cc, IntCC::Eq | IntCC::Ne)
        && cb == Some(0)
        && let Some(InstData::Select { cond, args: [x, y] }) = c.def(c.f.resolve(a))
    {
        let addr_when = if nonnull_stack_addr(c.f, x) && c.ic(y) == Some(0) {
            Some(true)
        } else if c.ic(x) == Some(0) && nonnull_stack_addr(c.f, y) {
            Some(false)
        } else {
            None
        };
        if let Some(when) = addr_when {
            // The result is `cond != 0` exactly when `!=` meets the address arm
            // on `cond` being true, or `==` meets it on `cond` being false.
            let ne = (cc == IntCC::Ne) == when;
            if ne && c.ty(cond) == Type::I8 && is_bool(c.f, cond) {
                return Act::Replace(cond);
            }
            let Some(z) = c.konst(c.ty(cond), 0) else { return Act::Keep };
            return Act::Rewrite(InstData::Icmp { cc: if ne { IntCC::Ne } else { IntCC::Eq }, args: [cond, z] });
        }
    }
    // A horizontal unsigned maximum is zero iff all lanes are zero.
    // If only that fact is observable, XOR can replace the all-bits-set
    // inequality mask. This saves the inversion after a SIMD equality.
    if matches!(cc, IntCC::Eq | IntCC::Ne) && (ca == Some(0) || cb == Some(0)) {
        let v = if cb == Some(0) { a } else { b };
        if let Some(InstData::VReduce { op: BinaryOp::Umax, shape, arg }) = c.def(v)
            && c.single_use(v)
            && c.single_use(arg)
            && let Some(InstData::VIcmp { cc: IntCC::Ne, shape: cmp, args: [x, y] }) = c.def(arg)
            && cmp == shape
            && let (Some(mask), Some(reduce)) = (c.f.value_inst(arg), c.f.value_inst(v))
        {
            let operand = match (is_zero_vector(c, x), is_zero_vector(c, y)) {
                (true, _) => Some(y),
                (_, true) => Some(x),
                _ => None,
            };
            if let Some(arg) = operand {
                return Act::RewriteOperand(reduce, InstData::VReduce { op: BinaryOp::Umax, shape, arg });
            }
            return Act::RewriteOperand(mask, InstData::VBinary { op: BinaryOp::Bxor, shape, args: [x, y] });
        }
    }
    if cb.is_some()
        && let Some(test) = unnarrow_offset(c, cc, a, b)
    {
        return Act::Rewrite(test);
    }
    if ca.is_some()
        && let Some(test) = unnarrow_offset(c, cc.swap(), b, a)
    {
        return Act::Rewrite(test);
    }
    // (x & C) == C  =>  x >= C (and != becomes <) when C is a mask of the
    // high bits: every bit of C sits above every bit outside it, so x has
    // all of the bits of C set exactly when x is at least C. NaN-boxing tag
    // tests (`(bits & BOX_MASK) == BOX_MASK`) are the common case.
    if matches!(cc, IntCC::Eq | IntCC::Ne) {
        let band = |v: Value| -> Option<(Value, Value)> {
            let v = c.f.resolve(v);
            match *c.f.value_inst_data(v)? {
                InstData::Binary { op: BinaryOp::Band, args: [p, q] } => {
                    if c.ic(q).is_some() {
                        Some((p, q))
                    } else if c.ic(p).is_some() {
                        Some((q, p))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let Some((x, m, k)) = band(a).map(|(x, m)| (x, m, b)).or_else(|| band(b).map(|(x, m)| (x, m, a)))
            && let Some(mask) = c.ic(m)
            && c.ic(k) == Some(mask)
            && high_mask(mask, ty)
        {
            let cc = if cc == IntCC::Eq { IntCC::Uge } else { IntCC::Ult };
            return Act::Rewrite(InstData::Icmp { cc, args: [x, m] });
        }
    }
    // (x ^ y) ==/!= 0  =>  x ==/!= y
    if matches!(cc, IntCC::Eq | IntCC::Ne)
        && cb == Some(0)
        && let Some(&InstData::Binary { op: BinaryOp::Bxor, args: [x, y] }) = c.f.value_inst_data(c.f.resolve(a))
    {
        return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
    }
    // Same-base constant-offset equality: `(base + o1) ==/!= (base + o2)`
    // folds to `(o1 == o2)` modulo `2^W`, unconditionally.
    if matches!(cc, IntCC::Eq | IntCC::Ne)
        && ty.is_int()
        && let Some(d) = same_base_const_diff(c.f, a, b, ty)
    {
        let eq = d == 0;
        return res(c, if cc == IntCC::Eq { eq } else { !eq });
    }
    // Same-slot pointer equality cancellation:
    // `(stack_addr ss+o1) + x ==/!= (stack_addr ss+o2)` => `x ==/!= (o2 - o1)`
    // (modular addition cancels identical bases unconditionally; also removes
    // dead dynamic end-pointer uses after unrolling slice iterators, enabling SROA).
    if matches!(cc, IntCC::Eq | IntCC::Ne) && ty.is_int() && ty.bits() <= 64 {
        let split_slot = |v: Value| -> Option<(StackSlot, i64, Option<Value>)> {
            let v = c.f.resolve(v);
            match c.def(v)? {
                InstData::StackAddr { slot, offset } => Some((slot, i64::from(offset), None)),
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    if let Some(InstData::StackAddr { slot, offset }) = c.def(x) {
                        Some((slot, i64::from(offset), Some(y)))
                    } else if let Some(InstData::StackAddr { slot, offset }) = c.def(y) {
                        Some((slot, i64::from(offset), Some(x)))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let (Some((sa, oa, da)), Some((sb, ob, db))) = (split_slot(a), split_slot(b))
            && sa == sb
        {
            match (da, db) {
                (None, None) => {
                    let eq = mask(ty, oa as u64 as u128) == mask(ty, ob as u64 as u128);
                    return res(c, if cc == IntCC::Eq { eq } else { !eq });
                }
                (Some(x), None) => {
                    if let Some(k) = c.konst(ty, mask(ty, ob.wrapping_sub(oa) as u64 as u128)) {
                        return Act::Rewrite(InstData::Icmp { cc, args: [x, k] });
                    }
                }
                (None, Some(y)) => {
                    if let Some(k) = c.konst(ty, mask(ty, oa.wrapping_sub(ob) as u64 as u128)) {
                        return Act::Rewrite(InstData::Icmp { cc, args: [y, k] });
                    }
                }
                (Some(x), Some(y)) if oa == ob => {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
                }
                _ => {}
            }
        }
    }
    // `(C & (1 << x)) ==/!= 0` on i128 with a constant C (an
    // ASCII class bitmap, `unicode-ident`'s ASCII_CONTINUE): test the bit in
    // the right 64-bit half.
    if ty == Type::I128 && matches!(cc, IntCC::Eq | IntCC::Ne) && (ca == Some(0) || cb == Some(0)) {
        let t = if cb == Some(0) { a } else { b };
        if let Some(&InstData::Binary { op: BinaryOp::Band, args: [p, q] }) = c.f.value_inst_data(c.f.resolve(t)) {
            for (m, sh) in [(p, q), (q, p)] {
                let Some(k) = const128(c.f, m, 0) else { continue };
                let Some(&InstData::Binary { op: BinaryOp::Ishl, args: [one, x] }) = c.f.value_inst_data(c.f.resolve(sh)) else { continue };
                // (Shift amounts are taken modulo 128.)
                if c.ic(one) != Some(1) {
                    continue;
                }
                let x64 = c.ins(InstData::Unary { op: UnaryOp::Trunc, ty: Type::I64, arg: x }, Type::I64);
                let (Some(lo), Some(hi), Some(c64), Some(c63), Some(one64)) = (
                    c.konst(Type::I64, k & u64::MAX as u128),
                    c.konst(Type::I64, k >> 64),
                    c.konst(Type::I64, 64),
                    c.konst(Type::I64, 63),
                    c.konst(Type::I64, 1),
                ) else {
                    continue;
                };
                let b6 = c.bin(BinaryOp::Band, x64, c64);
                let Some(z0) = c.konst(Type::I64, 0) else { continue };
                let up = c.ins(InstData::Icmp { cc: IntCC::Ne, args: [b6, z0] }, Type::I8);
                let half = c.ins(InstData::Select { cond: up, args: [hi, lo] }, Type::I64);
                let s6 = c.bin(BinaryOp::Band, x64, c63);
                let sh2 = c.bin(BinaryOp::Ushr, half, s6);
                let bit = c.bin(BinaryOp::Band, sh2, one64);
                let Some(z) = c.konst(Type::I64, 0) else { continue };
                return Act::Rewrite(InstData::Icmp { cc, args: [bit, z] });
            }
        }
    }
    // A three-way comparison against a constant: compare the operands; a
    // select between such values (or constants): compare each arm.
    for (t, k, cc2) in [(a, cb, cc), (b, ca, cc.swap())] {
        let Some(k) = k else { continue };
        // An interval or two-key test can insert an offset or mask
        // before control-flow simplification exposes the Ordering.
        let (t, adjust) = match c.def(t) {
            Some(InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Band), args: [x, y] })
                if let Some(imm) = c.ic(y) =>
            {
                (x, Some((op, imm)))
            }
            _ => (t, None),
        };
        let test = |v| {
            let v = adjust.map_or(v, |(op, imm)| fold::binary(op, ty, v, imm).unwrap());
            fold::icmp(cc2, ty, v, k)
        };
        if let Some(r) = ord_test(c.f, t, test) {
            return match r {
                Ok(x) => res(c, x),
                Err(d) => Act::Rewrite(d),
            };
        }
        let Some(&InstData::Select { cond, args: [p, q] }) = c.f.value_inst_data(c.f.resolve(t)) else { continue };
        if let (Some(p), Some(q)) = (c.ic(p), c.ic(q)) {
            let (p, q) = (test(p), test(q));
            if p == q {
                return res(c, p);
            }
            if p && is_bool(c.f, cond) {
                return Act::Replace(cond);
            }
            // Select accepts any integer condition. Preserve its full
            // zero/nonzero test when producing an i8 comparison result.
            let Some(z) = c.konst(c.ty(cond), 0) else { return Act::Keep };
            return Act::Rewrite(InstData::Icmp { cc: if p { IntCC::Ne } else { IntCC::Eq }, args: [cond, z] });
        }
        let (rp, rq) = (ord_test(c.f, p, test), ord_test(c.f, q, test));
        let arm = |c: &mut Cx, v: Value, r: Option<Result<bool, InstData>>| -> Option<Value> {
            match r {
                Some(Ok(x)) => c.konst(Type::I8, x as u128),
                Some(Err(d)) => Some(c.ins(d, Type::I8)),
                None => {
                    let x = c.ic(v)?;
                    c.konst(Type::I8, test(x) as u128)
                }
            }
        };
        if rp.is_none() && rq.is_none() {
            continue;
        }
        if (rp.is_none() && c.ic(p).is_none()) || (rq.is_none() && c.ic(q).is_none()) {
            continue;
        }
        let (Some(ip), Some(iq)) = (arm(c, p, rp), arm(c, q, rq)) else { continue };
        return Act::Rewrite(InstData::Select { cond, args: [ip, iq] });
    }
    if a == b {
        return res(c, matches!(cc, IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge));
    }
    if let Some(InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg: x, .. }) = c.def(a)
        && let Some(InstData::Unary { op, arg: y, .. }) = c.def(b)
        && ext == op && c.ty(x) == c.ty(y)
    {
        // Zero extension puts the source's unsigned order in the wider
        // type's nonnegative range. Sign extension preserves both orders.
        let cc = if ext == UnaryOp::Uext {
            match cc {
                IntCC::Slt => IntCC::Ult,
                IntCC::Sle => IntCC::Ule,
                IntCC::Sgt => IntCC::Ugt,
                IntCC::Sge => IntCC::Uge,
                _ => cc,
            }
        } else {
            cc
        };
        return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
    }
    // Two addresses into the same symbol (`symbol_addr @s+k`, through
    // constant adds): equality is decided by the offsets.
    if matches!(cc, IntCC::Eq | IntCC::Ne) && ty == Type::I64 {
        let (ba, oa) = crate::alias::decompose(c.f, a, 0);
        let (bb, ob) = crate::alias::decompose(c.f, b, 0);
        if let (crate::alias::Base::Sym(x), crate::alias::Base::Sym(y)) = (ba, bb)
            && x == y
        {
            return res(c, (oa == ob) == (cc == IntCC::Eq));
        }
    }
    // `x - k > x` holds only when the subtraction wraps: `x < k` (the
    // start `len - k` of a slice tested against `len`: a test of `len`
    // above then decides it). Not the wrap test of a sum, `x + k < x`:
    // that one is an `adds` and a branch.
    if ca.is_none() && cb.is_none() && ty.is_int() && ty != Type::I128 && matches!(cc, IntCC::Ugt | IntCC::Ule | IntCC::Ult | IntCC::Uge) {
        for (sum, x, cc) in [(a, b, cc), (b, a, cc.swap())] {
            if let Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = c.def(c.f.resolve(sum))
                && c.f.resolve(p) == c.f.resolve(x)
                && let Some(k) = c.ic(q)
                && k > fold::signed_max_bits(ty)
            {
                // No wrap is `x >= -k`; with it the "sum" is above `x`.
                let wraps = matches!(cc, IntCC::Ugt | IntCC::Uge);
                if let Some(kv) = c.konst(ty, mask(ty, k.wrapping_neg())) {
                    return Act::Rewrite(InstData::Icmp { cc: if wraps { IntCC::Ult } else { IntCC::Uge }, args: [x, kv] });
                }
            }
        }
    }
    if ca.is_some() {
        return Act::Rewrite(InstData::Icmp { cc: cc.swap(), args: [b, a] });
    }
    let Some(k) = cb else { return Act::Keep };
    if k == 0 && known_nonzero(c.f, c.decls, a) {
        match cc {
            IntCC::Eq | IntCC::Ule => return res(c, false),
            IntCC::Ne | IntCC::Ugt => return res(c, true),
            _ => {}
        }
    }
    let all = mask(ty, u128::MAX);
    let smin = fold::signed_min_bits(ty);
    let smax = fold::signed_max_bits(ty);
    // Trivially true/false comparisons against the type's extremes.
    match (cc, k) {
        (IntCC::Ult, 0) => return res(c, false),
        (IntCC::Ugt, _) if k == all => return res(c, false),
        (IntCC::Uge, 0) => return res(c, true),
        (IntCC::Ule, _) if k == all => return res(c, true),
        (IntCC::Slt, _) if k == smin => return res(c, false),
        (IntCC::Sge, _) if k == smin => return res(c, true),
        (IntCC::Sle, _) if k == smax => return res(c, true),
        (IntCC::Sgt, _) if k == smax => return res(c, false),
        _ => {}
    }
    // Range facts.
    let um = c.umax(a);
    if let Some(t) = icmp_unsigned_limit(cc, um, k) {
        return res(c, t);
    }
    if cc.is_signed() {
        // Unsigned bounds preserve signed order within either sign half.
        let min = if um <= smax { 0 } else { unsigned_min(c, a, 0) };
        if um <= smax || min >= smin {
            let lo = fold::icmp(cc, ty, min, k);
            if lo == fold::icmp(cc, ty, um, k) {
                return res(c, lo);
            }
        }
    }
    // Canonical forms.
    match (cc, k) {
        (IntCC::Ult, 1) | (IntCC::Ule, 0) => {
            if let Some(z) = c.konst(ty, 0) {
                return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [a, z] });
            }
        }
        (IntCC::Ugt, 0) | (IntCC::Uge, 1) => {
            if let Some(z) = c.konst(ty, 0) {
                return Act::Rewrite(InstData::Icmp { cc: IntCC::Ne, args: [a, z] });
            }
        }
        _ => {}
    }
    // `Popcnt` / `Clz` / `Ctz` comparison elimination (peeling `uext`/`trunc`
    // when the source width <= 64, since counts in `[0, 64]` fit non-negatively
    // in every integer type `I8..=I128`).
    if ty.is_int() {
        let bitop = match c.def(a) {
            Some(InstData::Unary { op: op @ (UnaryOp::Popcnt | UnaryOp::Clz | UnaryOp::Ctz), arg: x, .. }) => {
                Some((op, c.f.resolve(x)))
            }
            Some(InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg: inner, .. }) => match c.def(inner) {
                Some(InstData::Unary { op: op @ (UnaryOp::Popcnt | UnaryOp::Clz | UnaryOp::Ctz), arg: x, .. })
                    if c.ty(x).bits() <= 64 =>
                {
                    Some((op, c.f.resolve(x)))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((bop, x)) = bitop {
            let xty = c.ty(x);
            let xw = u128::from(xty.bits());
            let xall = mask(xty, u128::MAX);
            // Counts are always in `[0, xw] <= smax`; non-negative signed compares
            // match their unsigned counterparts (negative `k` already folded above).
            let ucc = if cc.is_signed() {
                if sext(ty, k) < 0 {
                    // Folded above unless hidden behind trunc; handle cleanly.
                    let is_lt_zero = matches!(cc, IntCC::Slt | IntCC::Sle);
                    return res(c, !is_lt_zero);
                }
                match cc {
                    IntCC::Slt => IntCC::Ult,
                    IntCC::Sle => IntCC::Ule,
                    IntCC::Sgt => IntCC::Ugt,
                    IntCC::Sge => IntCC::Uge,
                    _ => cc,
                }
            } else {
                cc
            };
            if let Some(t) = icmp_unsigned_limit(ucc, xw, k) {
                return res(c, t);
            }
            match bop {
                UnaryOp::Popcnt => {
                    match (ucc, k) {
                        (IntCC::Eq | IntCC::Ne, 0) => {
                            if let Some(z) = c.konst(xty, 0) {
                                return Act::Rewrite(InstData::Icmp { cc: ucc, args: [x, z] });
                            }
                        }
                        (IntCC::Eq | IntCC::Uge, v) if v == xw => {
                            if let Some(all_v) = c.konst(xty, xall) {
                                return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [x, all_v] });
                            }
                        }
                        (IntCC::Ugt, v) if v + 1 == xw => {
                            if let Some(all_v) = c.konst(xty, xall) {
                                return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [x, all_v] });
                            }
                        }
                        (IntCC::Ne | IntCC::Ult, v) if v == xw => {
                            if let Some(all_v) = c.konst(xty, xall) {
                                return Act::Rewrite(InstData::Icmp { cc: IntCC::Ne, args: [x, all_v] });
                            }
                        }
                        (IntCC::Ule, v) if v + 1 == xw => {
                            if let Some(all_v) = c.konst(xty, xall) {
                                return Act::Rewrite(InstData::Icmp { cc: IntCC::Ne, args: [x, all_v] });
                            }
                        }
                        (IntCC::Ule, 1) | (IntCC::Ult, 2) => {
                            if let (Some(one), Some(z)) = (c.konst(xty, 1), c.konst(xty, 0)) {
                                let xm1 = c.bin(BinaryOp::Isub, x, one);
                                let cleared = c.bin(BinaryOp::Band, x, xm1);
                                return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [cleared, z] });
                            }
                        }
                        (IntCC::Ugt, 1) | (IntCC::Uge, 2) => {
                            if let (Some(one), Some(z)) = (c.konst(xty, 1), c.konst(xty, 0)) {
                                let xm1 = c.bin(BinaryOp::Isub, x, one);
                                let cleared = c.bin(BinaryOp::Band, x, xm1);
                                return Act::Rewrite(InstData::Icmp { cc: IntCC::Ne, args: [cleared, z] });
                            }
                        }
                        (IntCC::Eq | IntCC::Ne, 1) => {
                            if known_nonzero(c.f, c.decls, x) {
                                if let (Some(one), Some(z)) = (c.konst(xty, 1), c.konst(xty, 0)) {
                                    let xm1 = c.bin(BinaryOp::Isub, x, one);
                                    let cleared = c.bin(BinaryOp::Band, x, xm1);
                                    return Act::Rewrite(InstData::Icmp { cc: ucc, args: [cleared, z] });
                                }
                            } else if let Some(one) = c.konst(xty, 1) {
                                let xm1 = c.bin(BinaryOp::Isub, x, one);
                                let xr = c.bin(BinaryOp::Bxor, x, xm1);
                                let new_cc = if ucc == IntCC::Eq { IntCC::Ult } else { IntCC::Uge };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [xm1, xr] });
                            }
                        }
                        _ => {}
                    }
                }
                UnaryOp::Clz => {
                    // Threshold `clz(x) >=u t` (with `eq_ge` = true) or `clz(x) <u t` (`eq_ge` = false).
                    let thresh = match ucc {
                        IntCC::Uge => Some((k, true)),
                        IntCC::Ult => Some((k, false)),
                        IntCC::Ugt if k < xw => Some((k + 1, true)),
                        IntCC::Ule if k < xw => Some((k + 1, false)),
                        IntCC::Eq if k == xw => Some((xw, true)),
                        IntCC::Ne if k == xw => Some((xw, false)),
                        _ => None,
                    };
                    if let Some((t, is_ge)) = thresh {
                        if t == xw {
                            if let Some(z) = c.konst(xty, 0) {
                                let new_cc = if is_ge { IntCC::Eq } else { IntCC::Ne };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, z] });
                            }
                        } else if t >= 1
                            && t < xw
                            && xty.bits() <= 64
                            && let Some(bound) = c.konst(xty, 1u128 << (xw - t))
                        {
                            let new_cc = if is_ge { IntCC::Ult } else { IntCC::Uge };
                            return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, bound] });
                        }
                    } else if matches!(ucc, IntCC::Eq | IntCC::Ne)
                        && k == 0
                        && let Some(z) = c.konst(xty, 0)
                    {
                        let new_cc = if ucc == IntCC::Eq { IntCC::Slt } else { IntCC::Sge };
                        return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, z] });
                    }
                }
                UnaryOp::Ctz => {
                    let thresh = match ucc {
                        IntCC::Uge => Some((k, true)),
                        IntCC::Ult => Some((k, false)),
                        IntCC::Ugt if k < xw => Some((k + 1, true)),
                        IntCC::Ule if k < xw => Some((k + 1, false)),
                        IntCC::Eq if k == xw => Some((xw, true)),
                        IntCC::Ne if k == xw => Some((xw, false)),
                        _ => None,
                    };
                    if let Some((t, is_ge)) = thresh {
                        if t == xw {
                            if let Some(z) = c.konst(xty, 0) {
                                let new_cc = if is_ge { IntCC::Eq } else { IntCC::Ne };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, z] });
                            }
                        } else if t >= 1
                            && t < xw
                            && xty.bits() <= 64
                            && let (Some(m), Some(z)) = (c.konst(xty, (1u128 << t) - 1), c.konst(xty, 0))
                        {
                            let masked = c.bin(BinaryOp::Band, x, m);
                            let new_cc = if is_ge { IntCC::Eq } else { IntCC::Ne };
                            return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [masked, z] });
                        }
                    } else if matches!(ucc, IntCC::Eq | IntCC::Ne)
                        && k == 0
                        && let (Some(one), Some(z)) = (c.konst(xty, 1), c.konst(xty, 0))
                    {
                        let masked = c.bin(BinaryOp::Band, x, one);
                        let new_cc = if ucc == IntCC::Eq { IntCC::Ne } else { IntCC::Eq };
                        return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [masked, z] });
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    // Shift-compare elimination: `(x >>u sh) cc C` and `(x >>s sh) cc C`.
    if ty.is_int() && ty.bits() <= 64 {
        let w = ty.bits();
        match c.def(a) {
            Some(InstData::Binary { op: BinaryOp::Ushr, args: [x, sh_v] })
                if let Some(sh_raw) = c.ic(sh_v) =>
            {
                let sh = (sh_raw % u128::from(w)) as u32;
                if sh > 0 && sh < w {
                    let max_shifted = all >> sh;
                    let lo_ones = (1u128 << sh) - 1;
                    // `x >>u sh` with `sh >= 1` is non-negative (`<= smax`), so
                    // non-negative signed compares match unsigned compares.
                    let ucc = if cc.is_signed() {
                        match cc {
                            IntCC::Slt => IntCC::Ult,
                            IntCC::Sle => IntCC::Ule,
                            IntCC::Sgt => IntCC::Ugt,
                            IntCC::Sge => IntCC::Uge,
                            _ => cc,
                        }
                    } else {
                        cc
                    };
                    match ucc {
                        IntCC::Eq | IntCC::Ne if k == 0 => {
                            if let Some(lim) = c.konst(ty, 1u128 << sh) {
                                let new_cc = if ucc == IntCC::Eq { IntCC::Ult } else { IntCC::Uge };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, lim] });
                            }
                        }
                        IntCC::Eq | IntCC::Ne if k == max_shifted => {
                            if let Some(lim) = c.konst(ty, mask(ty, all << sh)) {
                                let new_cc = if ucc == IntCC::Eq { IntCC::Uge } else { IntCC::Ult };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, lim] });
                            }
                        }
                        IntCC::Ult | IntCC::Uge if k > 0 && k <= max_shifted => {
                            if let Some(lim) = c.konst(ty, k << sh) {
                                return Act::Rewrite(InstData::Icmp { cc: ucc, args: [x, lim] });
                            }
                        }
                        IntCC::Ule | IntCC::Ugt if k <= max_shifted => {
                            if let Some(lim) = c.konst(ty, (k << sh) | lo_ones) {
                                return Act::Rewrite(InstData::Icmp { cc: ucc, args: [x, lim] });
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some(InstData::Binary { op: BinaryOp::Sshr, args: [x, sh_v] })
                if let Some(sh_raw) = c.ic(sh_v) =>
            {
                let sh = (sh_raw % u128::from(w)) as u32;
                if sh > 0 && sh < w {
                    let lo_ones = (1u128 << sh) - 1;
                    let sk = sext(ty, k);
                    let min_r = -(1i128 << (w - 1 - sh));
                    let max_r = (1i128 << (w - 1 - sh)) - 1;
                    match cc {
                        IntCC::Eq | IntCC::Ne if k == 0 => {
                            if let Some(lim) = c.konst(ty, 1u128 << sh) {
                                let new_cc = if cc == IntCC::Eq { IntCC::Ult } else { IntCC::Uge };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, lim] });
                            }
                        }
                        IntCC::Eq | IntCC::Ne if k == all => {
                            if let Some(lim) = c.konst(ty, mask(ty, all << sh)) {
                                let new_cc = if cc == IntCC::Eq { IntCC::Uge } else { IntCC::Ult };
                                return Act::Rewrite(InstData::Icmp { cc: new_cc, args: [x, lim] });
                            }
                        }
                        IntCC::Eq | IntCC::Ne if sk < min_r || sk > max_r => {
                            return res(c, cc == IntCC::Ne);
                        }
                        IntCC::Slt | IntCC::Sge if k == 0 => {
                            return Act::Rewrite(InstData::Icmp { cc, args: [x, b] });
                        }
                        IntCC::Slt | IntCC::Sge => {
                            let shifted = mask(ty, k << sh);
                            if fold::binary(BinaryOp::Sshr, ty, shifted, u128::from(sh)) == Some(k) {
                                if let Some(lim) = c.konst(ty, shifted) {
                                    return Act::Rewrite(InstData::Icmp { cc, args: [x, lim] });
                                }
                            } else if sk < min_r {
                                return res(c, cc == IntCC::Sge);
                            } else if sk > max_r {
                                return res(c, cc == IntCC::Slt);
                            }
                        }
                        IntCC::Sle | IntCC::Sgt => {
                            let shifted = mask(ty, k << sh);
                            if fold::binary(BinaryOp::Sshr, ty, shifted, u128::from(sh)) == Some(k) {
                                if let Some(lim) = c.konst(ty, shifted | lo_ones) {
                                    return Act::Rewrite(InstData::Icmp { cc, args: [x, lim] });
                                }
                            } else if sk < min_r {
                                return res(c, cc == IntCC::Sgt);
                            } else if sk > max_r {
                                return res(c, cc == IntCC::Sle);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    // Min/Max threshold stripping & bound folding:
    // `umin(x, k1) <u k2 -> x <u k2` (when `k2 <=u k1`), `umax(x, k1) >=u k2 -> true`
    // (when `k2 <=u k1`), and signed/equality duals.
    if ty.is_int()
        && let Some(InstData::Binary { op: mm @ (BinaryOp::Umin | BinaryOp::Umax | BinaryOp::Smin | BinaryOp::Smax), args: [x, y] }) = c.def(a)
        && let Some(k1) = c.ic(y)
    {
        match mm {
            BinaryOp::Umin if !cc.is_signed() => {
                if k < k1 {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, b] });
                } else if k == k1 {
                    match cc {
                        IntCC::Ult | IntCC::Uge => return Act::Rewrite(InstData::Icmp { cc, args: [x, b] }),
                        IntCC::Eq => return Act::Rewrite(InstData::Icmp { cc: IntCC::Uge, args: [x, b] }),
                        IntCC::Ne => return Act::Rewrite(InstData::Icmp { cc: IntCC::Ult, args: [x, b] }),
                        IntCC::Ule => return res(c, true),
                        IntCC::Ugt => return res(c, false),
                        _ => {}
                    }
                }
            }
            BinaryOp::Umax if !cc.is_signed() => {
                if k < k1 {
                    return res(c, matches!(cc, IntCC::Uge | IntCC::Ugt | IntCC::Ne));
                } else if k == k1 {
                    match cc {
                        IntCC::Uge => return res(c, true),
                        IntCC::Ult => return res(c, false),
                        IntCC::Ugt | IntCC::Ule => return Act::Rewrite(InstData::Icmp { cc, args: [x, b] }),
                        IntCC::Eq => return Act::Rewrite(InstData::Icmp { cc: IntCC::Ule, args: [x, b] }),
                        IntCC::Ne => return Act::Rewrite(InstData::Icmp { cc: IntCC::Ugt, args: [x, b] }),
                        _ => {}
                    }
                } else {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, b] });
                }
            }
            BinaryOp::Smin if cc.is_signed() || matches!(cc, IntCC::Eq | IntCC::Ne) => {
                let (sk1, sk2) = (sext(ty, k1), sext(ty, k));
                if sk2 > sk1 {
                    return res(c, matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Ne));
                } else if sk2 == sk1 {
                    match cc {
                        IntCC::Sle => return res(c, true),
                        IntCC::Sgt => return res(c, false),
                        IntCC::Slt | IntCC::Sge => return Act::Rewrite(InstData::Icmp { cc, args: [x, b] }),
                        IntCC::Eq => return Act::Rewrite(InstData::Icmp { cc: IntCC::Sge, args: [x, b] }),
                        IntCC::Ne => return Act::Rewrite(InstData::Icmp { cc: IntCC::Slt, args: [x, b] }),
                        _ => {}
                    }
                } else {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, b] });
                }
            }
            BinaryOp::Smax if cc.is_signed() || matches!(cc, IntCC::Eq | IntCC::Ne) => {
                let (sk1, sk2) = (sext(ty, k1), sext(ty, k));
                if sk2 < sk1 {
                    return res(c, matches!(cc, IntCC::Sge | IntCC::Sgt | IntCC::Ne));
                } else if sk2 == sk1 {
                    match cc {
                        IntCC::Sge => return res(c, true),
                        IntCC::Slt => return res(c, false),
                        IntCC::Sgt | IntCC::Sle => return Act::Rewrite(InstData::Icmp { cc, args: [x, b] }),
                        IntCC::Eq => return Act::Rewrite(InstData::Icmp { cc: IntCC::Sle, args: [x, b] }),
                        IntCC::Ne => return Act::Rewrite(InstData::Icmp { cc: IntCC::Sgt, args: [x, b] }),
                        _ => {}
                    }
                } else {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, b] });
                }
            }
            _ => {}
        }
    }
    if matches!(cc, IntCC::Eq | IntCC::Ne) && ty.is_int() {
        let maybe = possible_bits(c.f, a, 0);
        // A bit of `k` that `a` cannot have: never equal (`x & 0xf0 == 1`).
        if k & !maybe != 0 {
            return res(c, cc == IntCC::Ne);
        }
    }
    if matches!(cc, IntCC::Eq | IntCC::Ne) {
        let da = c.def(a);
        // Boolean producers compared with 0/1.
        if is_bool(c.f, a) && (k == 0 || k == 1) {
            let same = (cc == IntCC::Ne) == (k == 0);
            if same {
                return Act::Replace(a);
            }
            match da {
                Some(InstData::Icmp { cc: icc, args }) => {
                    return Act::Rewrite(InstData::Icmp { cc: icc.inverse(), args });
                }
                Some(InstData::Fcmp { cc: fcc, args }) => {
                    let inv = match fcc {
                        FloatCC::Eq => Some(FloatCC::Ne),
                        FloatCC::Ne => Some(FloatCC::Eq),
                        FloatCC::Ord => Some(FloatCC::Uno),
                        FloatCC::Uno => Some(FloatCC::Ord),
                        _ => None,
                    };
                    if let Some(inv) = inv {
                        return Act::Rewrite(InstData::Fcmp { cc: inv, args });
                    }
                }
                _ => {}
            }
        }
        match da {
            Some(InstData::Unary { op: UnaryOp::Uext, arg: y, .. }) => {
                let yt = c.ty(y);
                if k > mask(yt, u128::MAX) {
                    return res(c, cc == IntCC::Ne);
                }
                if let Some(kv) = c.konst(yt, k) {
                    return Act::Rewrite(InstData::Icmp { cc, args: [y, kv] });
                }
            }
            Some(InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                // The latch needs the increment anyway. Keep its comparison
                // on the next value so the old counter can die at the add and
                // the vectorizer sees the same counter on the test and edge.
                if let Some(k1) = c.ic(y) {
                    if k1 == 1 && c.decls.x86_64 && !c.f.ptr_32 && c.f.opt_size == OptSize::None
                        && let ValueDef::Param(h, i) = c.f.value_def(c.f.resolve(x))
                        && h == c.cur_block
                        && let Some(t) = c.cur_term
                        && let InstData::Brif { cond, then_dest, else_dest } = *c.f.inst(t)
                        && c.f.resolve(cond) == c.f.first_result(inst)
                        && [then_dest, else_dest].iter().any(|d| {
                            d.block == h && c.f.list(d.args).get(usize::from(i)).is_some_and(|&v| c.f.resolve(v) == a)
                        })
                    {
                        return Act::Keep;
                    }
                    if let Some(kv) = c.konst(ty, k.wrapping_sub(k1)) {
                        return Act::Rewrite(InstData::Icmp { cc, args: [x, kv] });
                    }
                }
            }
            Some(InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) if k == 0 => {
                // `(x - y) == 0` <=> `x == y` unconditionally in modular arithmetic.
                return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
            }
            Some(InstData::Binary { op: BinaryOp::Bxor, args: [x, y] }) => {
                if let Some(k1) = c.ic(y)
                    && let Some(kv) = c.konst(ty, k ^ k1)
                {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, kv] });
                }
                if k == 0 {
                    return Act::Rewrite(InstData::Icmp { cc, args: [x, y] });
                }
            }
            Some(InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) if ty.bits() <= 64 => {
                if let Some(cv) = c.ic(y)
                    && cv != 0
                {
                    if cv & 1 == 1 {
                        // Invertible odd multiply: `(x * C) ==/!= K` <=> `x ==/!= (K * C^-1)`.
                        let inv = magic::mod_inv(cv, ty.bits());
                        if let Some(kv) = c.konst(ty, mask(ty, k.wrapping_mul(inv))) {
                            return Act::Rewrite(InstData::Icmp { cc, args: [x, kv] });
                        }
                    } else {
                        // Even multiply `C = C_odd << s`: misaligned `K` is impossible;
                        // `K == 0` tests the low `W - s` bits of `x`.
                        let s = cv.trailing_zeros();
                        if s < ty.bits() {
                            if k & ((1u128 << s) - 1) != 0 {
                                return res(c, cc == IntCC::Ne);
                            }
                            if k == 0
                                && let Some(m) = c.konst(ty, all >> s)
                            {
                                let masked = c.bin(BinaryOp::Band, x, m);
                                return Act::Rewrite(InstData::Icmp { cc, args: [masked, b] });
                            }
                        }
                    }
                }
            }
            // Niche-decoded discriminants: (c ? x : k2) == k with k2 != k
            // is c && x == k (and the mirrored form).
            Some(InstData::Select { cond, args: [x, y] }) => {
                let arm = match (c.ic(x), c.ic(y)) {
                    (_, Some(k2)) if k2 != k => Some((cond, x, false)),
                    (Some(k1), _) if k1 != k => Some((cond, y, true)),
                    _ => None,
                };
                if let Some((cond, v, negate)) = arm {
                    let kv = c.konst(ty, k).unwrap();
                    let e = c.ins(InstData::Icmp { cc: IntCC::Eq, args: [v, kv] }, Type::I8);
                    let cond = if negate {
                        let z = c.konst(c.ty(cond), 0).unwrap();
                        c.ins(InstData::Icmp { cc: IntCC::Eq, args: [cond, z] }, Type::I8)
                    } else if !is_bool(c.f, cond) {
                        let z = c.konst(c.ty(cond), 0).unwrap();
                        c.ins(InstData::Icmp { cc: IntCC::Ne, args: [cond, z] }, Type::I8)
                    } else {
                        cond
                    };
                    let both = c.bin(BinaryOp::Band, cond, e);
                    if cc == IntCC::Eq {
                        return Act::Replace(both);
                    }
                    let z = c.konst(Type::I8, 0).unwrap();
                    return Act::Rewrite(InstData::Icmp { cc: IntCC::Eq, args: [both, z] });
                }
            }
            _ => {}
        }
    }
    Act::Keep
}

/// Evaluate a comparison when `v == k`. If both expressions are offsets
/// of the same integer, the substitution holds modulo that integer's width.
/// In a decoded niche tag, e.g. `(x-9 <= 2) ? x-8 : 0`, substituting 8
/// proves that the true arm cannot be zero.
fn compare_at(f: &Function, cmp: Value, v: Value, k: u128) -> Option<bool> {
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(cmp)? else { return None };
    let (x, cc, bound) = match iconst_of(f, y) {
        Some((_, k)) => (x, cc, k),
        None => (y, cc.swap(), iconst_of(f, x)?.1),
    };
    let split = |v| match f.value_inst_data(v).copied() {
        Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) => iconst_of(f, q).map_or((v, 0), |(_, off)| (p, off)),
        _ => (v, 0),
    };
    let (xb, xo) = split(x);
    let (vb, vo) = if xb == v { (v, 0) } else { split(v) };
    if vb != xb { return None; }
    let ty = f.value_type(x);
    Some(fold::icmp(cc, ty, mask(ty, k.wrapping_sub(vo).wrapping_add(xo)), bound))
}

/// Result of matching a two-sided signed range check `(x >=s 0) && (x <s/<=s/<u/<=u n)`
/// (or its `||` dual), including widened `x` (`sext`/`uext`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct NonnegUpperMatch {
    /// Value compared in the combined unsigned check (`f.value_type(x) == f.value_type(n)`).
    pub(crate) x: Value,
    /// Upper bound value.
    pub(crate) n: Value,
    /// Combined unsigned comparison (`Ult`/`Ule` for `&&`, `Uge`/`Ugt` for `||`).
    pub(crate) combined: IntCC,
    /// Type whose `signed_max_bits` the upper bound `n` must not exceed.
    /// Equal to `f.value_type(n)` unless `x` is a `uext` of a narrower signed
    /// value, in which case `n` must fit in that narrower type's signed max.
    pub(crate) bound_ty: Type,
}

/// True if `v` is provably non-negative as a signed integer (its sign bit is 0).
pub(crate) fn is_nonnegative(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    let ty = f.value_type(v);
    ty.is_int() && umax_of(f, v, 0) <= fold::signed_max_bits(ty)
}

/// Matches a two-sided signed range check `(x >=s 0) && (x <s n)` (or `<=s`,
/// `<u`, `<=u`, or `||` dual `(x <s 0) || (x >=s n)` / `>s` / `>=u` / `>u`),
/// including when the upper check compares `sext(x)` or `uext(x)` in a wider
/// integer type.
/// Does not check `n <= signed_max_bits(bound_ty)` (the caller verifies from
/// static `umax` or dominating facts).
pub(crate) fn match_nonneg_upper_check(
    f: &Function,
    cc1: IntCC,
    args1: [Value; 2],
    cc2: IntCC,
    args2: [Value; 2],
    outside: bool,
) -> Option<NonnegUpperMatch> {
    use IntCC::*;
    let (cc1, cc2) = if outside { (cc1.inverse(), cc2.inverse()) } else { (cc1, cc2) };
    let a1 = [f.resolve(args1[0]), f.resolve(args1[1])];
    let a2 = [f.resolve(args2[0]), f.resolve(args2[1])];
    let is_sge_zero = |cc: IntCC, args: [Value; 2]| -> Option<Value> {
        let ty = f.value_type(args[0]);
        if !ty.is_int() {
            return None;
        }
        let neg1 = mask(ty, u128::MAX);
        match cc {
            Sge if iconst_of(f, args[1]).is_some_and(|(_, k)| k == 0) => Some(args[0]),
            Sgt if iconst_of(f, args[1]).is_some_and(|(_, k)| k == neg1) => Some(args[0]),
            Sle if iconst_of(f, args[0]).is_some_and(|(_, k)| k == 0) => Some(args[1]),
            Slt if iconst_of(f, args[0]).is_some_and(|(_, k)| k == neg1) => Some(args[1]),
            _ => None,
        }
    };
    // Match `cand` against `x`: exact match, `sext(x)` (bound_ty = ty(cand)),
    // or `uext(x)` (bound_ty = ty(x)).
    let matches_x = |x: Value, cand: Value| -> Option<Type> {
        if cand == x {
            return Some(f.value_type(cand));
        }
        match f.value_inst_data(cand) {
            Some(&InstData::Unary { op: UnaryOp::Sext, arg, .. }) if f.resolve(arg) == x => {
                Some(f.value_type(cand))
            }
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.resolve(arg) == x => {
                Some(f.value_type(x))
            }
            _ => None,
        }
    };
    let is_upper_of = |x: Value, cc: IntCC, args: [Value; 2]| -> Option<(Value, Value, bool, Type)> {
        if matches!(cc, Slt | Sle | Ult | Ule)
            && let Some(bound_ty) = matches_x(x, args[0])
        {
            Some((args[0], args[1], matches!(cc, Slt | Ult), bound_ty))
        } else if matches!(cc, Sgt | Sge | Ugt | Uge)
            && let Some(bound_ty) = matches_x(x, args[1])
        {
            Some((args[1], args[0], matches!(cc, Sgt | Ugt), bound_ty))
        } else {
            None
        }
    };
    for ((lc, la), (uc, ua)) in [((cc1, a1), (cc2, a2)), ((cc2, a2), (cc1, a1))] {
        if let Some(x) = is_sge_zero(lc, la)
            && let Some((x_cmp, n, strict, bound_ty)) = is_upper_of(x, uc, ua)
            && f.value_type(n) == f.value_type(x_cmp)
            && f.value_type(n).is_int()
        {
            let combined = match (strict, outside) {
                (true, false) => Ult,
                (false, false) => Ule,
                (true, true) => Uge,
                (false, true) => Ugt,
            };
            return Some(NonnegUpperMatch { x: x_cmp, n, combined, bound_ty });
        }
    }
    None
}

fn combine_compares(c: &mut Cx, op: BinaryOp, a: Value, b: Value) -> Option<Act> {
    use IntCC::*;
    let outside = op == BinaryOp::Bor;
    // Signed two-sided range check `(x >= 0) && (x < n)` (or `<=`, `<u`, `<=u`,
    // or `||` dual) with a provably bounded upper bound `n` -> single `x ult n`
    // (or `ule`/`uge`/`ugt`). This is a 1-for-1 replacement of the `band`/`bor`,
    // so it is profitable even when `a` or `b` is shared (e.g. unrolled neighbor
    // rows sharing `nr >= 0`).
    if let (Some(InstData::Icmp { cc: cc1, args: a1 }), Some(InstData::Icmp { cc: cc2, args: a2 })) = (c.def(a), c.def(b))
        && let Some(m) = match_nonneg_upper_check(c.f, cc1, a1, cc2, a2, outside)
        && umax_of(c.f, m.n, 0) <= fold::signed_max_bits(m.bound_ty)
    {
        return Some(Act::Rewrite(InstData::Icmp { cc: m.combined, args: [m.x, m.n] }));
    }
    let cmp = |c: &Cx, v: Value| match c.def(v) {
        Some(InstData::Icmp { cc, args: [x, y] }) => {
            if let Some(k) = c.ic(y) { Some((cc, x, k)) } else { c.ic(x).map(|k| (cc.swap(), y, k)) }
        }
        _ => None,
    };
    let (left, right) = (cmp(c, a)?, cmp(c, b)?);
    if !outside {
        // An equality decides a second comparison of the same value or
        // of an offset from it.
        for ((cc, x, k), keep, other) in [(left, a, b), (right, b, a)] {
            if cc == Eq && let Some(matches) = compare_at(c.f, other, x, k) {
                return Some(if matches { Act::Replace(keep) } else { Act::Replace(c.konst(Type::I8, 0)?) });
            }
        }
    }

    let ((cc1, x, k1), (cc2, y, k2)) = (left, right);
    // Wave 31 Pillar 2b (`wave31_forge_zero_risk.lean` T14–T19, G2b.1–G2b.3):
    // Power-of-2 `Layout::array` / `RawVec` double-shift overflow fold:
    //   `n <u 2^(W-k) && (n << k) <u 2^(W-1)` (or `>=s 0` / `<=u smax`, and `||` dual)
    //   -> `n <u 2^(W-1-k)` (`>=u` for `||`), for `W ∈ {32, 64}` and `1 <= k <= W - 2`.
    if c.single_use(a) && c.single_use(b) {
        let (cc1_eff, cc2_eff) = if outside { (cc1.inverse(), cc2.inverse()) } else { (cc1, cc2) };
        let mut try_double_shift = |ca: IntCC, xa: Value, ka: u128, cb: IntCC, xb: Value, kb: u128| -> Option<Act> {
            let ty = c.ty(xa);
            if !matches!(ty, Type::I32 | Type::I64) || c.ty(xb) != ty {
                return None;
            }
            let w = ty.bits();
            // Match predicate A: `n <u 2^(W-k)` or `n <=u (2^(W-k) - 1)` with `1 <= k <= W - 2`.
            let bound_a = match ca {
                Ult => ka,
                Ule if ka < mask(ty, u128::MAX) => ka + 1,
                _ => return None,
            };
            if !bound_a.is_power_of_two() {
                return None;
            }
            let shift_a = bound_a.trailing_zeros();
            if shift_a < 2 || shift_a >= w {
                return None;
            }
            let k = w - shift_a; // 1 <= k <= W - 2
            // Match predicate B: `(n << k) <u 2^(W-1)` / `<=u (2^(W-1)-1)` / `>=s 0` / `>s -1`.
            let smin = 1u128 << (w - 1);
            let smax = smin - 1;
            let neg1 = mask(ty, u128::MAX);
            let b_nonneg = (cb == Ult && kb == smin)
                || (cb == Ule && kb == smax)
                || (cb == Sge && kb == 0)
                || (cb == Sgt && kb == neg1);
            if !b_nonneg {
                return None;
            }
            let InstData::Binary { op: BinaryOp::Ishl, args: [n_shl, sh_val] } = c.def(xb)? else {
                return None;
            };
            let raw_sh = c.ic(sh_val)?;
            if raw_sh >= u128::from(w) || raw_sh != u128::from(k) || c.f.resolve(n_shl) != c.f.resolve(xa) {
                return None;
            }
            let new_bound = c.konst(ty, 1u128 << (w - 1 - k))?;
            Some(Act::Rewrite(InstData::Icmp { cc: if outside { Uge } else { Ult }, args: [xa, new_bound] }))
        };
        if let Some(act) = try_double_shift(cc1_eff, x, k1, cc2_eff, y, k2)
            .or_else(|| try_double_shift(cc2_eff, y, k2, cc1_eff, x, k1))
        {
            return Some(act);
        }
    }
    if x != y || !c.single_use(a) || !c.single_use(b) {
        return None;
    }
    let ty = c.ty(x);
    let (cc1, cc2) = if outside { (cc1.inverse(), cc2.inverse()) } else { (cc1, cc2) };
    if cc1 == Ne && cc2 == Ne {
        // Two keys differing in one bit share a masked key, for example
        // ASCII upper- and lowercase letters. Adjacent keys share a range.
        let diff = k1 ^ k2;
        if diff == 1 && k1.min(k2) == 0 {
            return range_check(c, x, 0, 1, !outside);
        }
        if diff.is_power_of_two() {
            let k = c.konst(ty, k1 & k2)?;
            let key = c.bin_imm(BinaryOp::Band, x, !diff)?;
            return Some(Act::Rewrite(InstData::Icmp { cc: if outside { Eq } else { Ne }, args: [key, k] }));
        }
        for (lo, hi) in [(k1, k2), (k2, k1)] {
            if mask(ty, lo.wrapping_add(1)) == hi {
                return range_check(c, x, lo, hi, !outside);
            }
        }
        return None;
    }

    let (lo, hi, signed) = fold::inclusive_bounds(ty, (cc1, k1), (cc2, k2))
        .or_else(|| fold::inclusive_bounds(ty, (cc2, k2), (cc1, k1)))?;
    if fold::icmp(if signed { Sgt } else { Ugt }, ty, lo, hi) {
        return Some(Act::Replace(c.konst(Type::I8, outside as u128)?));
    }
    range_check(c, x, lo, hi, outside)
}

/// The modular distance from `lo` is at most the distance to `hi` for
/// exactly the values in the interval. This also works across signed zero.
fn range_check(c: &mut Cx, x: Value, lo: u128, hi: u128, outside: bool) -> Option<Act> {
    use IntCC::*;
    let ty = c.ty(x);
    let span = mask(ty, hi.wrapping_sub(lo));
    if span == mask(ty, u128::MAX) {
        return Some(Act::Replace(c.konst(Type::I8, !outside as u128)?));
    }
    let (value, bound, cc) = if span == 0 {
        (x, lo, if outside { Ne } else { Eq })
    } else {
        let value = if lo == 0 {
            x
        } else if ty == Type::I128 {
            // Legalization expands a wide add and compare into several ops.
            return None;
        } else {
            c.bin_imm(BinaryOp::Iadd, x, lo.wrapping_neg())?
        };
        (value, span, if outside { Ugt } else { Ule })
    };
    let bound = c.konst(ty, bound)?;
    Some(Act::Rewrite(InstData::Icmp { cc, args: [value, bound] }))
}

/// `v` is nonzero exactly when bit `k` of `x` is set: `x & (1 << k)`,
/// `(x >> s) & (1 << j)` (k = s + j), or such a 0/1 value compared with 1
/// (or anything of the kind compared with 0).
fn tested_bit(c: &Cx, v: Value) -> Option<(Value, u32)> {
    let mut t = v;
    if let Some(InstData::Icmp { cc, args: [p, q] }) = c.def(t) {
        let (p, q) = if c.ic(p).is_some() { (q, p) } else { (p, q) };
        let k = c.ic(q)?;
        match cc {
            IntCC::Eq if k == 1 && umax_of(c.f, p, 0) <= 1 => t = p,
            IntCC::Ne if k == 0 => t = p,
            _ => return None,
        }
    }
    let InstData::Binary { op: BinaryOp::Band, args: [u, m] } = c.def(t)? else { return None };
    let (u, m) = if c.ic(u).is_some() { (m, u) } else { (u, m) };
    let m = c.ic(m)?;
    if !m.is_power_of_two() {
        return None;
    }
    let bit = m.trailing_zeros();
    if let Some(InstData::Binary { op: BinaryOp::Ushr, args: [x, s] }) = c.def(u)
        && let Some(s) = c.ic(s)
        && s + (bit as u128) < c.ty(x).bits() as u128
    {
        return Some((c.f.resolve(x), bit + s as u32));
    }
    Some((c.f.resolve(u), bit))
}

/// Returns true if scalar integer value `v` provably evaluates to `0` whenever
/// scalar integer value `x` evaluates to `0` (pure, total ops only; never looks
/// through `NonNull`, divisions, `Clz`/`Ctz`/`Bnot`, or truncations on `x`).
/// Proved in `wave31_forge_zero_risk.lean` T12–T13 (G2a.1, G2a.3).
fn zero_preserves(f: &Function, v: Value, x: Value, depth: u8) -> bool {
    let vr = f.resolve(v);
    let xr = f.resolve(x);
    if vr == xr {
        return true;
    }
    if depth == 0 || !f.value_type(vr).is_int() {
        return false;
    }
    match f.value_inst_data(vr) {
        Some(&InstData::Binary { op, args: [lhs, rhs] }) => match op {
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                zero_preserves(f, lhs, xr, depth - 1)
            }
            BinaryOp::Imul | BinaryOp::Band | BinaryOp::Umin => {
                zero_preserves(f, lhs, xr, depth - 1) || zero_preserves(f, rhs, xr, depth - 1)
            }
            _ => false,
        },
        Some(&InstData::Unary {
            op: UnaryOp::Ineg
                | UnaryOp::Uext
                | UnaryOp::Sext
                | UnaryOp::Trunc
                | UnaryOp::Bswap
                | UnaryOp::Bitrev
                | UnaryOp::Popcnt,
            arg,
            ..
        }) => zero_preserves(f, arg, xr, depth - 1),
        _ => false,
    }
}

fn simplify_select(c: &mut Cx, cond: Value, a: Value, b: Value) -> Act {
    let ty = c.ty(a);
    if let Some(k) = c.ic(cond) {
        return Act::Replace(if k != 0 { a } else { b });
    }
    // A never-null stack address is true (Lean `fold_select_stack_cond_correct`).
    if nonnull_stack_addr(c.f, cond) {
        return Act::Replace(a);
    }
    if a == b {
        return Act::Replace(a);
    }
    if a == cond && c.ic(b) == Some(0) {
        return Act::Replace(a);
    }
    // A scalar select tests the full condition for nonzero, not just its
    // low bit. On the false edge the condition itself is zero, so selecting
    // it is identical to selecting an integer zero constant. Unlike
    // folding two distinct equal pointers, the nonzero edge keeps the
    // exact original SSA value.
    if ty.is_int() && c.ty(cond) == ty {
        let cond = c.f.resolve(cond);
        if cond == c.f.resolve(a) && c.ic(b) == Some(0) {
            return Act::Replace(a);
        }
        if cond == c.f.resolve(b) && c.ic(a) == Some(0) {
            return Act::Replace(a);
        }
    }
    if let Some(x) = flipped_bit(c, cond) {
        return Act::Rewrite(InstData::Select {
            cond: x,
            args: [b, a],
        });
    }
    let cmp = c.def(cond);
    // Wave 31 Pillar 2a (`wave31_forge_zero_risk.lean` T9–T13, G2a.1–G2a.3):
    // `x == 0 ? 0 : f(x)` / `x != 0 ? f(x) : 0` / canonicalized `select(x, f(x), 0)`
    // -> `f(x)` when `f` is a pure total op with `f(0) == 0`. Placed before the
    // `icmp eq/ne x, 0` -> `select(x, ...)` rewrite and also matching its result.
    if ty.is_int() {
        if let Some(InstData::Icmp { cc: ec @ (IntCC::Eq | IntCC::Ne), args: [x, y] }) = cmp {
            let xv = if c.ic(y) == Some(0) {
                Some(x)
            } else if c.ic(x) == Some(0) {
                Some(y)
            } else {
                None
            };
            if let Some(xv) = xv
                && c.ty(xv).is_int()
            {
                let (on_zero, on_nz) = if ec == IntCC::Eq { (a, b) } else { (b, a) };
                if c.ic(on_zero) == Some(0) && zero_preserves(c.f, on_nz, xv, 2) {
                    return Act::Replace(on_nz);
                }
            }
        }
        if c.ty(cond).is_int() && c.ic(b) == Some(0) && zero_preserves(c.f, a, cond, 2) {
            return Act::Replace(a);
        }
    }
    let same = |p, q| p == q || iconst_of(c.f, p).is_some_and(|k| iconst_of(c.f, q) == Some(k));
    // `x != y ? x < y : false` is `x < y`: the arm taken when the operands
    // are equal is what the other arm's compare of them gives then (the
    // last step of `a.cmp(b) == Less` on a key of several fields).
    if let Some(InstData::Icmp { cc: ec @ (IntCC::Ne | IntCC::Eq), args: [x, y] }) = cmp {
        let (on_eq, other) = if ec == IntCC::Eq { (a, b) } else { (b, a) };
        // Equal addresses can have different provenance. Only a null
        // comparison or a type too narrow for a pointer removes that risk.
        if ((same(x, on_eq) && same(y, other)) || (same(y, on_eq) && same(x, other)))
            && (ty.bytes() < 4 || c.ic(on_eq) == Some(0) || c.ic(other) == Some(0))
        {
            return Act::Replace(other);
        }
        if let (Some(k), Some(InstData::Icmp { cc, args: [p, q] })) = (c.ic(on_eq), c.def(other)) {
            let (x, y, p, q) = (c.f.resolve(x), c.f.resolve(y), c.f.resolve(p), c.f.resolve(q));
            let when_equal = matches!(cc, IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge);
            if ((x, y) == (p, q) || (x, y) == (q, p)) && k == when_equal as u128 {
                return Act::Replace(other);
            }
        }
    }
    // Canonicalize clamps with a literal bound. Keep a shared comparison
    // so the select can use the same flags as its peers.
    if matches!(ty, Type::I32 | Type::I64)
        && let Some(InstData::Icmp { mut cc, args: [x, y] }) = cmp
        && c.ic(y).is_some()
        && c.single_use(cond)
    {
        let swapped = same(x, b) && same(y, a);
        if swapped || (same(x, a) && same(y, b)) {
            if swapped {
                cc = cc.swap();
            }
            let op = match cc {
                IntCC::Ult | IntCC::Ule => Some(BinaryOp::Umin),
                IntCC::Ugt | IntCC::Uge => Some(BinaryOp::Umax),
                IntCC::Slt | IntCC::Sle => Some(BinaryOp::Smin),
                IntCC::Sgt | IntCC::Sge => Some(BinaryOp::Smax),
                _ => None,
            };
            if let Some(op) = op {
                return Act::Rewrite(InstData::Binary { op, args: [a, b] });
            }
        }
    }
    // Implied boolean arms: inside the `then` arm `cond` is true (so `!cond`
    // is 0 and a 0/1 `cond` is 1); inside the `else` arm `cond` is false (so
    // `cond` is 0 and `!cond` is 1). For example `select(x > hi, x <= hi, 0)`
    // produced by chained range checks folds straight to `0`.
    if ty == Type::I8 {
        let canonical_icmp = |c: &Cx, v: Value| -> Option<(IntCC, Value, Value)> {
            let vr = c.f.resolve(v);
            match c.def(vr) {
                Some(InstData::Icmp { cc, args: [x, y] }) => Some((cc, c.f.resolve(x), c.f.resolve(y))),
                Some(InstData::Binary { op: BinaryOp::Bxor, args: [u, k] }) => {
                    let base = if c.ic(k) == Some(1) {
                        u
                    } else if c.ic(u) == Some(1) {
                        k
                    } else {
                        return None;
                    };
                    match c.def(c.f.resolve(base)) {
                        Some(InstData::Icmp { cc, args: [x, y] }) => Some((cc.inverse(), c.f.resolve(x), c.f.resolve(y))),
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        let is_same_bool = |c: &Cx, p: Value, q: Value| -> bool {
            let (pr, qr) = (c.f.resolve(p), c.f.resolve(q));
            if pr == qr {
                return true;
            }
            if let (Some((cc1, x1, y1)), Some((cc2, x2, y2))) = (canonical_icmp(c, pr), canonical_icmp(c, qr)) {
                return ((x1, y1) == (x2, y2) && cc2 == cc1) || ((x1, y1) == (y2, x2) && cc2 == cc1.swap());
            }
            false
        };
        let is_negated = |c: &Cx, p: Value, q: Value| -> bool {
            let (pr, qr) = (c.f.resolve(p), c.f.resolve(q));
            if let (Some((cc1, x1, y1)), Some((cc2, x2, y2))) = (canonical_icmp(c, pr), canonical_icmp(c, qr))
                && (((x1, y1) == (x2, y2) && cc2 == cc1.inverse())
                    || ((x1, y1) == (y2, x2) && cc2 == cc1.swap().inverse()))
            {
                return true;
            }
            let is_xor1 = |v: Value, base: Value| {
                is_bool(c.f, base)
                    && matches!(
                        c.def(v),
                        Some(InstData::Binary { op: BinaryOp::Bxor, args: [u, k] })
                            if (c.ic(k) == Some(1) && is_same_bool(c, u, base))
                                || (c.ic(u) == Some(1) && is_same_bool(c, k, base))
                    )
            };
            is_xor1(pr, qr) || is_xor1(qr, pr)
        };
        let cond_r = c.f.resolve(cond);
        let (ar, br) = (c.f.resolve(a), c.f.resolve(b));
        if is_negated(c, cond_r, ar) {
            if c.ic(br) == Some(0) {
                return Act::Replace(br);
            }
            if let Some(z) = c.konst(ty, 0) {
                return Act::Rewrite(InstData::Select { cond, args: [z, b] });
            }
        }
        if is_same_bool(c, cond_r, br) {
            if c.ic(ar) == Some(0) {
                return Act::Replace(ar);
            }
            if let Some(z) = c.konst(ty, 0) {
                return Act::Rewrite(InstData::Select { cond, args: [a, z] });
            }
        }
        if is_bool(c.f, cond_r) {
            if is_same_bool(c, cond_r, ar) {
                if c.ic(br) == Some(1) {
                    return Act::Replace(br);
                }
                if let Some(one) = c.konst(ty, 1) {
                    return Act::Rewrite(InstData::Select { cond, args: [one, b] });
                }
            }
            if is_negated(c, cond_r, br) {
                if c.ic(ar) == Some(1) {
                    return Act::Replace(ar);
                }
                if let Some(one) = c.konst(ty, 1) {
                    return Act::Rewrite(InstData::Select { cond, args: [a, one] });
                }
            }
        }
    }
    // `lo <= x && x <= hi` / `x < lo || x > hi` as if-conversion leaves them.
    if ty == Type::I8 && matches!(cmp, Some(InstData::Icmp { .. })) {
        let (op, other) = if c.ic(b) == Some(0) {
            (Some(BinaryOp::Band), a)
        } else if c.ic(a) == Some(1) {
            (Some(BinaryOp::Bor), b)
        } else {
            (None, a)
        };
        if let Some(op) = op
            && matches!(c.def(other), Some(InstData::Icmp { .. }))
            && let Some(act) = combine_compares(c, op, cond, other)
        {
            return act;
        }
    }
    match cmp {
        Some(InstData::Icmp { cc: cc @ (IntCC::Ne | IntCC::Eq), args: [x, y] }) if c.ic(y) == Some(0) => {
            let (p, q) = if cc == IntCC::Ne { (a, b) } else { (b, a) };
            return Act::Rewrite(InstData::Select { cond: x, args: [p, q] });
        }
        Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => {
            return Act::Rewrite(InstData::Select { cond: arg, args: [a, b] });
        }
        // `select(bxor(x, 1), a, b)` for a 0/1 boolean `x` is `select(x, b, a)`,
        // avoiding boolean materialization + xor + test and letting `x` fuse
        // directly into `cmp` + `cmov`/`csel`.
        Some(InstData::Binary { op: BinaryOp::Bxor, args: [x, y] })
            if (c.ic(y) == Some(1) && is_bool(c.f, x)) || (c.ic(x) == Some(1) && is_bool(c.f, y)) =>
        {
            let inner = if c.ic(y) == Some(1) { x } else { y };
            return Act::Rewrite(InstData::Select { cond: inner, args: [b, a] });
        }
        // Unnest a single-use boolean-combining select used as a select
        // condition: `select(select(sc, x, 0), a, b)` -> `select(sc, select(x, a, b), b)`.
        // Lets both conditions stay directly flag-fused (`cmp` + `cmov`) instead
        // of materializing intermediate `setcc` + `movzbl` + `test`.
        Some(InstData::Select { cond: sc, args: [x, y] }) if !ty.is_vector() && c.single_use(cond) => {
            if c.ic(y) == Some(0) {
                let inner = c.ins(InstData::Select { cond: x, args: [a, b] }, ty);
                return Act::Rewrite(InstData::Select { cond: sc, args: [inner, b] });
            }
            if c.ic(x) == Some(0) {
                let inner = c.ins(InstData::Select { cond: y, args: [a, b] }, ty);
                return Act::Rewrite(InstData::Select { cond: sc, args: [b, inner] });
            }
            if c.ic(x).is_some_and(|k| k != 0) {
                let inner = c.ins(InstData::Select { cond: y, args: [a, b] }, ty);
                return Act::Rewrite(InstData::Select { cond: sc, args: [a, inner] });
            }
            if c.ic(y).is_some_and(|k| k != 0) {
                let inner = c.ins(InstData::Select { cond: x, args: [a, b] }, ty);
                return Act::Rewrite(InstData::Select { cond: sc, args: [inner, a] });
            }
        }
        _ => {}
    }
    // One bit kept in place: `(x >> k & 1) == 1 ? 1 << k : 0` is
    // `x & (1 << k)` (a flag copied from one word of bitfields to another).
    if ty.is_int()
        && c.ic(b) == Some(0)
        && let Some(m) = c.ic(a)
        && m.is_power_of_two()
        && let Some((x, k)) = tested_bit(c, cond)
        && c.ty(x) == ty
        && m == 1u128 << k
    {
        return Act::Rewrite(InstData::Binary { op: BinaryOp::Band, args: [x, a] });
    }
    if ty.is_int() && is_bool(c.f, cond) {
        match (c.ic(a), c.ic(b)) {
            (Some(1), Some(0)) => {
                if ty == Type::I8 {
                    return Act::Replace(cond);
                }
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Uext, ty, arg: cond });
            }
            (Some(0), Some(1)) => {
                if let Some(InstData::Icmp { cc, args }) = c.def(cond) {
                    if ty == Type::I8 {
                        return Act::Rewrite(InstData::Icmp { cc: cc.inverse(), args });
                    }
                    let inv = c.ins(InstData::Icmp { cc: cc.inverse(), args }, Type::I8);
                    return Act::Rewrite(InstData::Unary { op: UnaryOp::Uext, ty, arg: inv });
                }
                let Some(one) = c.konst(Type::I8, 1) else { return Act::Keep };
                let n = c.bin(BinaryOp::Bxor, cond, one);
                if ty == Type::I8 {
                    return Act::Replace(n);
                }
                return Act::Rewrite(InstData::Unary { op: UnaryOp::Uext, ty, arg: n });
            }
            _ => {}
        }
        // A materialized boolean condition already supplies the bit an
        // AND/OR needs. Comparisons can feed a select directly as flags.
        if ty == Type::I8 && !matches!(cmp, Some(InstData::Icmp { .. } | InstData::Fcmp { .. })) {
            use BinaryOp::{Band, Bor, Bxor};
            let rule = match (c.ic(a), c.ic(b)) {
                (Some(1), _) => Some((Bor, b, false)),
                (Some(0), _) => Some((Band, b, true)),
                (_, Some(0)) => Some((Band, a, false)),
                (_, Some(1)) => Some((Bor, a, true)),
                _ => None,
            };
            if let Some((op, arm, invert)) = rule
                && is_bool(c.f, arm)
                // Testing a lone mask can feed the select without
                // materializing a boolean to invert for the OR.
                && !(invert && op == Bor && c.single_use(cond) && matches!(cmp, Some(InstData::Binary { op: Band, .. })))
            {
                let cond = if invert && op == Band {
                    c.ins(InstData::Unary { op: UnaryOp::Bnot, ty, arg: cond }, ty)
                } else if invert {
                    let Some(v) = c.bin_imm(Bxor, cond, 1) else { return Act::Keep };
                    v
                } else {
                    cond
                };
                return Act::Rewrite(InstData::Binary { op, args: [cond, arm] });
            }
        }
        // Counting: `c ? x + 1 : x` is `x + c` (and `c ? x : x + 1` is
        // `x + !c`) for a 0/1 condition.
        let plus_one = |c: &Cx, v: Value, x: Value| match c.def(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) => {
                (c.f.resolve(p) == x && c.ic(q) == Some(1)) || (c.f.resolve(q) == x && c.ic(p) == Some(1))
            }
            _ => false,
        };
        let (ra, rb) = (c.f.resolve(a), c.f.resolve(b));
        if ty != Type::I8 && plus_one(c, ra, rb) {
            let e = c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: cond }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [rb, e] });
        }
        if ty != Type::I8 && plus_one(c, rb, ra) {
            let Some(one) = c.konst(Type::I8, 1) else { return Act::Keep };
            let n = c.bin(BinaryOp::Bxor, cond, one);
            let e = c.ins(InstData::Unary { op: UnaryOp::Uext, ty, arg: n }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [ra, e] });
        }
    }
    // Conditional accumulation: `c ? a + x : a` is `a + (c ? x : 0)`, so the
    // accumulator chain is one add (a reduction the unroller can split).
    if ty.is_int() && ty != Type::I128 {
        let (ra, rb) = (c.f.resolve(a), c.f.resolve(b));
        let other = |c: &Cx, v: Value, acc: Value| match c.def(v) {
            Some(InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) => {
                if c.f.resolve(p) == acc {
                    Some(c.f.resolve(q))
                } else if c.f.resolve(q) == acc {
                    Some(c.f.resolve(p))
                } else {
                    None
                }
            }
            _ => None,
        };
        if c.single_use(ra)
            && let Some(x) = other(c, ra, rb)
            && let Some(z) = c.konst(ty, 0)
        {
            let s2 = c.ins(InstData::Select { cond, args: [x, z] }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [rb, s2] });
        }
        if c.single_use(rb)
            && let Some(x) = other(c, rb, ra)
            && let Some(z) = c.konst(ty, 0)
        {
            let s2 = c.ins(InstData::Select { cond, args: [z, x] }, ty);
            return Act::Rewrite(InstData::Binary { op: BinaryOp::Iadd, args: [ra, s2] });
        }
    }
    Act::Keep
}

// ------------------------------------------------------------------ vectors

/// Same bits, possibly another type of the same width: `x` itself or a
/// `bitcast` (int <-> float lanes).
fn same_bits(c: &mut Cx, x: Value, ty: Type) -> Act {
    if c.ty(x) == ty {
        Act::Replace(x)
    } else {
        Act::Rewrite(InstData::Unary { op: UnaryOp::Bitcast, ty, arg: x })
    }
}

/// Byte range `[lo, hi)` of lane `lane` of `shape`.
fn lane_bytes(shape: VecShape, lane: u8) -> (u32, u32) {
    let w = shape.lane_bits() / 8;
    (lane as u32 * w, (lane as u32 + 1) * w)
}

/// The two 64-bit halves of `v` are known to be equal.
fn halves_equal(f: &Function, v: Value, depth: u32) -> bool {
    let v = f.resolve(v);
    let Some(d) = f.value_inst_data(v) else { return false };
    let rec = |x: Value| depth > 0 && halves_equal(f, x, depth - 1);
    match *d {
        InstData::Vconst { bits } => bits[0] == bits[1],
        InstData::Splat { .. } => true,
        InstData::VUnary { arg, .. } => rec(arg),
        InstData::VBinary { args: [a, b], .. }
        | InstData::VIcmp { args: [a, b], .. }
        | InstData::VFcmp { args: [a, b], .. } => rec(a) && rec(b),
        InstData::VFma { args: [m, a, b], .. } | InstData::VSelect { args: [m, a, b] } => rec(m) && rec(a) && rec(b),
        // The high half selects the same source bytes as the low half.
        InstData::Shuffle { idx, .. } => (0..8).all(|i| idx[i] == idx[i + 8]),
        _ => false,
    }
}

/// Under `insertlane(v, _, lane)`, a chain of `InsertLane`s of the same
/// 128-bit lanes, each read only by the next, that writes every lane leaves
/// nothing of the vector at its bottom: its last insert, `insertlane(b, y,
/// l)`, can be `splat(y)` (`dup` and `ins`, with neither `b` nor the wait for
/// it, as when the vectorizer refills a loop-carried vector every trip).
/// Returns that insert and its splat, unless `b` is a constant, which a
/// single-lane insert may use for free (`movd` zeroes the other lanes).
fn covering_insert(c: &Cx, shape: VecShape, lane: u8, v: Value) -> Option<(Inst, InstData)> {
    let bits = shape.lane_bits();
    let lanes = shape.lanes() as usize;
    if shape.bits() != 128 || lanes > 16 {
        return None;
    }
    let all: u16 = if lanes == 16 { u16::MAX } else { (1u16 << lanes) - 1 };
    let mut filled: u16 = 1u16 << lane;
    let mut cur = c.f.resolve(v);
    // A chain still short of every lane after twice its lanes is left as is.
    for _ in 0..2 * lanes {
        let Some(InstData::InsertLane { shape: s2, lane: l2, args: [b, y] }) = c.def(cur) else { return None };
        if s2.lane_bits() != bits || s2.bits() != 128 || !c.single_use(cur) {
            return None;
        }
        filled |= 1u16 << l2;
        if filled == all {
            let ValueDef::Result(n, _) = c.f.value_def(cur) else { return None };
            return (c.vc(b).is_none()).then_some((n, InstData::Splat { shape: s2, arg: y }));
        }
        cur = c.f.resolve(b);
    }
    None
}

/// Whether every lane holds `x` once it is in `lane` of `v`: a chain of
/// `InsertLane`s that puts it in each of the others, over anything. That is
/// how `_mm_set1_epi8(x)` and the like are written.
fn insert_chain_splats(c: &Cx, shape: VecShape, lane: u8, v: Value, x: Value) -> bool {
    let (bits, lanes) = (shape.lane_bits(), shape.lanes());
    let all = u64::MAX >> (64 - lanes);
    let x = c.f.resolve(x);
    let mut filled = 1u64 << lane;
    let mut cur = c.f.resolve(v);
    // A chain still short of every lane after twice its lanes is left as is.
    for _ in 0..2 * lanes {
        match c.def(cur) {
            Some(InstData::InsertLane { shape: s, lane: l, args: [b, y] }) if s.lane_bits() == bits && s.bits() == shape.bits() => {
                if (filled >> l) & 1 == 0 && c.f.resolve(y) != x {
                    return false;
                }
                filled |= 1 << l;
                if filled == all {
                    return true;
                }
                cur = c.f.resolve(b);
            }
            _ => return false,
        }
    }
    false
}

/// If an `InsertLane` chain (anchored at `src` or a `Splat` for the last
/// remaining lane) writes every lane of `shape` back from the corresponding
/// `ExtractLane` of the same `v128` value `src`, return `Some(src)`.
fn reassembled_vector_source(c: &Cx, shape: VecShape, lane: u8, v: Value, x: Value) -> Option<Value> {
    let bits = shape.lane_bits();
    let extract_src = |val: Value, want_lane: u8| -> Option<Value> {
        let mut cur = c.f.resolve(val);
        if let Some(InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) = c.def(cur) {
            cur = c.f.resolve(arg);
        }
        let Some(InstData::ExtractLane { shape: s2, lane: l2, arg }) = c.def(cur) else {
            return None;
        };
        // A wider extract reads the low lanes of a 256-bit value, so a
        // 128-bit chain rebuilt from them is its low half, not the whole.
        (s2.lane_bits() == bits && l2 == want_lane && s2.bits() == 128).then(|| c.f.resolve(arg))
    };
    let src = extract_src(x, lane)?;
    let lanes = shape.lanes() as usize;
    let all: u16 = if lanes == 16 { u16::MAX } else { (1u16 << lanes) - 1 };
    let mut filled: u16 = 1u16 << lane;
    let mut cur = c.f.resolve(v);
    for _ in 0..=lanes {
        if cur == src || filled == all {
            return Some(src);
        }
        match c.def(cur) {
            Some(InstData::InsertLane { shape: cs, lane: cl, args: [prev, val] }) if cs.lane_bits() == bits => {
                if (filled >> cl) & 1 == 0 {
                    if extract_src(val, cl) != Some(src) {
                        return None;
                    }
                    filled |= 1u16 << cl;
                }
                cur = c.f.resolve(prev);
            }
            Some(InstData::Splat { shape: cs, arg: val }) if cs.lane_bits() == bits => {
                let rem = all & !filled;
                if rem.count_ones() == 1 && extract_src(val, rem.trailing_zeros() as u8) == Some(src) {
                    return Some(src);
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// The value of an integer splat read as the requested lanes. Only
/// all-ones and zero are independent of the original lane width.
fn integer_splat(c: &Cx, shape: VecShape, v: Value) -> Option<u128> {
    if shape.bits() == 128
        && let Some(bits) = c.vc(v)
    {
        return fold::splat_value(shape, bits);
    }
    if let Some(half) = shape.narrower()
        && let Some(InstData::VConcat { args: [lo, hi] }) = c.def(v)
    {
        let k = integer_splat(c, half, lo)?;
        return (lo == hi || integer_splat(c, half, hi) == Some(k)).then_some(k);
    }
    let Some(InstData::Splat { shape: s, arg }) = c.def(v) else { return None };
    let (_, x) = const_of(c.f, arg)?;
    let ones = mask(s.lane_ty(), u128::MAX);
    match x & ones {
        x if s.lane_bits() == shape.lane_bits() => Some(x),
        0 => Some(0),
        x if x == ones => Some(mask(shape.lane_ty(), u128::MAX)),
        _ => None,
    }
}

/// A comparison produces zero or all ones in each lane. Masking that
/// value with K and testing equality with K reproduces the comparison
/// if K is nonzero in every lane. A zero extension followed by a
/// truncation often masks twice.
fn masked_compare(c: &Cx, shape: VecShape, mut v: Value, target: Value) -> Option<Value> {
    let k = integer_splat(c, shape, target)?;
    if k == 0 {
        return None;
    }
    for _ in 0..2 {
        let InstData::VBinary { op: BinaryOp::Band, args: [a, b], .. } = c.def(v)? else { break };
        v = if integer_splat(c, shape, a) == Some(k) {
            b
        } else if integer_splat(c, shape, b) == Some(k) {
            a
        } else {
            return None;
        };
        match c.def(v)? {
            InstData::VIcmp { shape: s, .. } | InstData::VFcmp { shape: s, .. }
                if s.lane_bits() == shape.lane_bits() => return Some(v),
            _ => {}
        }
    }
    None
}

/// Identities and bitwise folds for a 256- or 512-bit integer operation
/// with a uniform constant, including repeated halves: `x + 0`, `x & !0`,
/// `x * 1`, `x | !0`, `x ^ !0`, `x - x`, ..., as for 128 bits.
fn wide_identity(c: &mut Cx, op: BinaryOp, shape: VecShape, a: Value, b: Value) -> Act {
    use BinaryOp::*;
    let (ka, kb) = (integer_splat(c, shape, a), integer_splat(c, shape, b));
    if let (Some(x), Some(y)) = (ka, kb)
        && matches!(op, Band | Bor | Bxor)
        && let Some(bits) = fold::binary(op, shape.lane_ty(), x, y)
        && let Some(arg) = c.konst(shape.lane_ty(), bits)
    {
        return Act::Rewrite(InstData::Splat { shape, arg });
    }
    if op.is_commutative() && ka.is_some() && kb.is_none() {
        return Act::Rewrite(InstData::VBinary { op, shape, args: [b, a] });
    }
    if a == b {
        match op {
            Isub | Bxor => {
                let ty = c.f.value_type(a);
                let Some(zero) = c.konst(shape.lane_ty(), 0) else { return Act::Keep };
                return Act::Replace(c.ins(InstData::Splat { shape, arg: zero }, ty));
            }
            Band | Bor | Smin | Smax | Umin | Umax => return Act::Replace(a),
            _ => {}
        }
    }
    let Some(k) = kb else { return Act::Keep };
    let all = mask(shape.lane_ty(), u128::MAX);
    let lane_amt = k % shape.lane_bits() as u128;
    match op {
        Iadd | Isub | Bor | Bxor if k == 0 => Act::Replace(a),
        Ishl | Ushr | Sshr | Rotl | Rotr if lane_amt == 0 => Act::Replace(a),
        Imul if k == 1 => Act::Replace(a),
        Imul | Band if k == 0 => Act::Replace(b),
        Band if k == all => Act::Replace(a),
        Bor if k == all => Act::Replace(b),
        Bxor if k == all => Act::Rewrite(InstData::VUnary { op: UnaryOp::Bnot, shape, arg: a }),
        _ => Act::Keep,
    }
}

fn is_zero_vector(c: &Cx, v: Value) -> bool {
    match c.def(v) {
        Some(InstData::Vconst { bits }) => bits == [0, 0],
        Some(InstData::VConcat { args: [lo, hi] }) => c.vc(lo) == Some(0) && c.vc(hi) == Some(0),
        Some(InstData::Splat { arg, .. }) => const_of(c.f, arg).is_some_and(|(_, x)| x == 0),
        _ => false,
    }
}

/// `vselect(m, a, b)` with an inverted or compare mask:
/// * `vselect(!m, a, b)` is `vselect(m, b, a)`;
/// * `vselect(a cc b, a, b)`, the compare's operands in either order, is
///   the lane-wise integer min or max of `a` and `b` (`pminsd`, NEON
///   `smin`, ...) for 8- to 32-bit lanes, which every SIMD target has
///   (64-bit lanes stay a compare and a select: SSE4.2 and NEON have no
///   64-bit min/max). Equality folds follow the scalar provenance rule.
fn vselect_of_compare(c: &mut Cx, m: Value, a: Value, b: Value) -> Option<Act> {
    let r = |v: Value| c.f.resolve(v);
    let (m, a, b) = (r(m), r(a), r(b));
    match c.def(m)? {
        InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => Some(Act::Rewrite(InstData::VSelect { args: [r(arg), b, a] })),
        InstData::VIcmp { cc, shape, args: [x, y] } => {
            let (x, y) = (r(x), r(y));
            // As `vselect(a cc b, a, b)`.
            let cc = if (a, b) == (x, y) {
                cc
            } else if (a, b) == (y, x) {
                cc.swap()
            } else {
                return None;
            };
            let op = match cc {
                IntCC::Eq | IntCC::Ne => {
                    if shape.lane_bits() >= 32 && !is_zero_vector(c, a) && !is_zero_vector(c, b) {
                        return None;
                    }
                    return Some(Act::Replace(if cc == IntCC::Eq { b } else { a }));
                }
                _ if shape.lane_bits() > 32 => return None,
                IntCC::Sgt | IntCC::Sge => BinaryOp::Smax,
                IntCC::Slt | IntCC::Sle => BinaryOp::Smin,
                IntCC::Ugt | IntCC::Uge => BinaryOp::Umax,
                IntCC::Ult | IntCC::Ule => BinaryOp::Umin,
            };
            Some(Act::Rewrite(InstData::VBinary { op, shape, args: [a, b] }))
        }
        _ => None,
    }
}

/// `(m & x) | (!m & y)`, in any operand order, is `vselect(m, x, y)` (NEON
/// `bsl`, as `vbslq_*` is written; wasm `v128.bitselect`) when the ANDs
/// have no other use. Returns `(m, x, y)`.
fn or_as_vselect(c: &Cx, a: Value, b: Value) -> Option<(Value, Value, Value)> {
    let r = |v: Value| c.f.resolve(v);
    if !c.single_use(a) || !c.single_use(b) {
        return None;
    }
    let and_args = |v: Value| match c.def(r(v)) {
        Some(InstData::VBinary { op: BinaryOp::Band, args, .. }) => Some(args.map(r)),
        _ => None,
    };
    let not_of = |v: Value| match c.def(v) {
        Some(InstData::VUnary { op: UnaryOp::Bnot, arg, .. }) => Some(r(arg)),
        _ => None,
    };
    let (p, q) = (and_args(a)?, and_args(b)?);
    for (p, q) in [(p, q), (q, p)] {
        for i in 0..2 {
            for j in 0..2 {
                if not_of(q[j]) == Some(p[i]) {
                    return Some((p[i], p[1 - i], q[1 - j]));
                }
            }
        }
    }
    None
}

/// Constant folding and identities of the vector instructions. Float lanes
/// only get bit-exact constant folding (as for scalars).
fn simplify_vector(c: &mut Cx, d: InstData) -> Act {
    use BinaryOp::*;
    // Bitwise selects, at every width.
    match d {
        InstData::VIcmp { cc: IntCC::Eq, shape, args: [a, b] } => {
            if let Some(mask) = masked_compare(c, shape, a, b).or_else(|| masked_compare(c, shape, b, a)) {
                return Act::Replace(mask);
            }
        }
        InstData::VSelect { args: [m, a, b] } => {
            if let Some(act) = vselect_of_compare(c, m, a, b) {
                return act;
            }
        }
        InstData::VBinary { op: op @ (Band | Bor), shape, args: [a, b] } if !shape.is_float() => {
            // (x & y) & x and (x | y) | x. These operate on the whole bit
            // pattern, even when the two instructions use different lane widths.
            for (inner, mask) in [(a, b), (b, a)] {
                if let Some(InstData::VBinary { op: prev, args, .. }) = c.def(inner)
                    && op == prev
                    && args.iter().any(|&v| c.f.resolve(v) == c.f.resolve(mask))
                {
                    return Act::Replace(inner);
                }
            }
            if op == Bor && let Some((m, x, y)) = or_as_vselect(c, a, b) {
                return Act::Rewrite(InstData::VSelect { args: [m, x, y] });
            }
        }
        _ => {}
    }
    match d {
        // A chain covering all lanes needs no materialized vector
        // constant. Match it before the 128-bit constant folder.
        InstData::InsertLane { shape, lane, args: [v, x] }
            if shape.bits() != 128 && insert_chain_splats(c, shape, lane, v, x) =>
        {
            return Act::Rewrite(InstData::Splat { shape, arg: x });
        }
        InstData::VBinary { op, shape, args: [a, b] } if shape.bits() != 128 && !shape.is_float() => {
            return wide_identity(c, op, shape, a, b);
        }
        InstData::Splat { shape, .. }
        | InstData::ExtractLane { shape, .. }
        | InstData::InsertLane { shape, .. }
        | InstData::VUnary { shape, .. }
        | InstData::VBinary { shape, .. }
        | InstData::VFma { shape, .. }
        | InstData::VIcmp { shape, .. }
        | InstData::VFcmp { shape, .. }
        | InstData::VReduce { shape, .. }
            if shape.bits() != 128 =>
        {
            return Act::Keep;
        }
        InstData::VSelect { args: [m, a, b] } if matches!(c.f.value_type(m), Type::V256 | Type::V512) => {
            return if a == b { Act::Replace(a) } else { Act::Keep };
        }
        InstData::VHalf { hi, arg } => {
            if let Some(InstData::VConcat { args }) = c.def(arg) {
                return Act::Replace(args[usize::from(hi)]);
            }
            // A broadcast can start by inserting one lane into a wide
            // constant, then shuffling just one half. Expose that half
            // to the ordinary constant and shuffle folds.
            if let Some(InstData::InsertLane { shape, lane, args: [base, x] }) = c.def(arg)
                && let Some(InstData::VConcat { args }) = c.def(base)
                && let Some(shape) = shape.narrower()
            {
                let half = args[usize::from(hi)];
                let lanes = shape.lanes() as u8;
                if (lane >= lanes) != hi {
                    return Act::Replace(half);
                }
                return Act::Rewrite(InstData::InsertLane { shape, lane: lane % lanes, args: [half, x] });
            }
            return Act::Keep;
        }
        InstData::VConcat { args: [lo, hi] } => {
            if let (
                Some(InstData::VHalf { hi: false, arg: a }),
                Some(InstData::VHalf { hi: true, arg: b }),
            ) = (c.def(lo), c.def(hi))
                && c.f.resolve(a) == c.f.resolve(b)
            {
                return Act::Replace(c.f.resolve(a));
            }
            return Act::Keep;
        }
        _ => {}
    }
    match d {
        InstData::Splat { shape, arg } => {
            if let Some((_, x)) = const_of(c.f, arg) {
                return Act::Replace(c.vkonst(fold::vsplat(shape, x)));
            }
            // splat.64(extractlane.64(v, 0)) is v when v's halves are equal
            // (8-byte vectors are kept duplicated in a v128 between
            // lane-wise operations).
            if shape.lane_bits() == 64
                && let Some(InstData::ExtractLane { shape: s2, lane: 0, arg: v }) = c.def(arg)
                && s2.lane_bits() == 64
                && s2.bits() == 128
                && halves_equal(c.f, v, 6)
            {
                return Act::Replace(v);
            }
            Act::Keep
        }
        InstData::ExtractLane { shape, lane, arg } => {
            let ty = shape.lane_ty();
            if let Some(v) = c.vc(arg) {
                return c.konst(ty, fold::lane(shape, v, lane as u32)).map_or(Act::Keep, Act::Replace);
            }
            match c.def(arg) {
                // Every lane of a splat is its operand.
                Some(InstData::Splat { shape: s2, arg: x }) if s2.lane_bits() == shape.lane_bits() => same_bits(c, x, ty),
                Some(InstData::InsertLane { shape: s2, lane: l2, args: [v, x] }) => {
                    let (a0, a1) = lane_bytes(shape, lane);
                    let (b0, b1) = lane_bytes(s2, l2);
                    if (a0, a1) == (b0, b1) {
                        same_bits(c, x, ty)
                    } else if a1 <= b0 || b1 <= a0 {
                        // The inserted lane does not overlap the extracted one.
                        Act::Rewrite(InstData::ExtractLane { shape, lane, arg: v })
                    } else {
                        Act::Keep
                    }
                }
                Some(InstData::Shuffle { args, idx }) => {
                    // The lane's bytes come in order from one lane of one source.
                    let (a0, a1) = lane_bytes(shape, lane);
                    let k = idx[a0 as usize] as u32;
                    let w = a1 - a0;
                    let contiguous = (a0..a1).all(|i| idx[i as usize] as u32 == k + (i - a0));
                    if contiguous && k.is_multiple_of(w) && (k % 16) + w <= 16 {
                        let src = if k < 16 { args[0] } else { args[1] };
                        return Act::Rewrite(InstData::ExtractLane { shape, lane: ((k % 16) / w) as u8, arg: src });
                    }
                    Act::Keep
                }
                _ => Act::Keep,
            }
        }
        InstData::InsertLane { shape, lane, args: [v, x] } => {
            if let (Some(vb), Some((_, xb))) = (c.vc(v), const_of(c.f, x)) {
                return Act::Replace(c.vkonst(fold::set_lane(shape, vb, lane as u32, xb)));
            }
            // insertlane(v, extractlane(v, l), l) => v
            if let Some(InstData::ExtractLane { shape: s2, lane: l2, arg }) = c.def(x)
                && arg == v
                && l2 == lane
                && s2.lane_bits() == shape.lane_bits()
            {
                return Act::Replace(v);
            }
            // Rebuilding a vector lane-by-lane from extracts of the same source
            // (e.g. SROA splitting a v128 through i64 copies and reassembling it
            // via `insert_lane(splat(extract_lane(src, 0)), 1, extract_lane(src, 1))`)
            // is the identity on `src`.
            if let Some(src) = reassembled_vector_source(c, shape, lane, v, x) {
                return Act::Replace(src);
            }
            // A later insert into the same lane overwrites an earlier one.
            if let Some(InstData::InsertLane { shape: s2, lane: l2, args: [v2, _] }) = c.def(v)
                && lane_bytes(s2, l2) == lane_bytes(shape, lane)
            {
                return Act::Rewrite(InstData::InsertLane { shape, lane, args: [v2, x] });
            }
            // insertlane(splat(x), x, l) => splat(x)
            if let Some(InstData::Splat { shape: s2, arg }) = c.def(v)
                && s2.lane_bits() == shape.lane_bits()
                && c.f.resolve(arg) == c.f.resolve(x)
            {
                return Act::Replace(v);
            }
            // The chain that puts `x` in every lane is splat(x).
            if insert_chain_splats(c, shape, lane, v, x) {
                return Act::Rewrite(InstData::Splat { shape, arg: x });
            }
            // insertlane(v, const, l) => v when lane l of v already holds that
            // constant (e.g. `_mm_cvtsi32_si128` inserting 0 into lanes 1..3
            // of a zero vector).
            if shape.bits() == 128
                && let Some((_, xb)) = const_of(c.f, x)
            {
                let (a0, a1) = lane_bytes(shape, lane);
                let mut cur = v;
                for _ in 0..16 {
                    if let Some(vb) = c.vc(cur) {
                        if fold::lane(shape, vb, lane as u32) == xb {
                            return Act::Replace(v);
                        }
                        break;
                    }
                    match c.def(cur) {
                        Some(InstData::InsertLane { shape: s2, lane: l2, args: [prev, y] }) => {
                            let (b0, b1) = lane_bytes(s2, l2);
                            if (a0, a1) == (b0, b1) {
                                if const_of(c.f, y).is_some_and(|(_, yb)| yb == xb) {
                                    return Act::Replace(v);
                                }
                                break;
                            } else if a1 <= b0 || b1 <= a0 {
                                cur = prev;
                            } else {
                                break;
                            }
                        }
                        Some(InstData::Splat { shape: s2, arg }) if s2.lane_bits() == shape.lane_bits() => {
                            if const_of(c.f, arg).is_some_and(|(_, yb)| yb == xb) {
                                return Act::Replace(v);
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
            if let Some((n, d)) = covering_insert(c, shape, lane, v) {
                return Act::RewriteOperand(n, d);
            }
            Act::Keep
        }
        InstData::VUnary { op, shape, arg } => {
            if let Some(x) = c.vc(arg)
                && let Some(r) = fold::vunary(op, shape, x)
            {
                return Act::Replace(c.vkonst(r));
            }
            match (op, c.def(arg)) {
                (UnaryOp::Ineg | UnaryOp::Bnot | UnaryOp::Fneg, Some(InstData::VUnary { op: op2, shape: s2, arg: y }))
                    if op2 == op && (op == UnaryOp::Bnot || s2 == shape) =>
                {
                    Act::Replace(y)
                }
                _ => Act::Keep,
            }
        }
        InstData::VBinary { op, shape, args: [a, b] } => {
            if shape.bits() == 128
                && matches!(
                    op,
                    BinaryOp::Fadd
                        | BinaryOp::FaddFast
                        | BinaryOp::Fsub
                        | BinaryOp::FsubFast
                        | BinaryOp::Fmul
                        | BinaryOp::FmulFast
                        | BinaryOp::Iadd
                        | BinaryOp::Isub
                        | BinaryOp::Band
                        | BinaryOp::Bor
                        | BinaryOp::Bxor
                )
                && c.single_use(a)
                && c.single_use(b)
                && let (
                    Some(InstData::Shuffle { args: [a0, a1], idx: ia }),
                    Some(InstData::Shuffle { args: [b0, b1], idx: ib }),
                ) = (c.def(a), c.def(b))
                && ia == ib
                && c.f.resolve(a0) == c.f.resolve(a1)
                && c.f.resolve(b0) == c.f.resolve(b1)
            {
                let w = (shape.lane_bits() / 8) as usize;
                let nl = 16 / w;
                let mut seen = 0u32;
                let mut bijective = true;
                for l in 0..nl {
                    let base = usize::from(ia[l * w]);
                    if base >= 16 || !base.is_multiple_of(w) || !(0..w).all(|k| usize::from(ia[l * w + k]) == base + k) {
                        bijective = false;
                        break;
                    }
                    let bit = 1u32 << (base / w);
                    if seen & bit != 0 {
                        bijective = false;
                        break;
                    }
                    seen |= bit;
                }
                if bijective {
                    let v = c.ins(InstData::VBinary { op, shape, args: [a0, b0] }, Type::V128);
                    return Act::Rewrite(InstData::Shuffle { args: [v, v], idx: ia });
                }
            }
            let (ca, cb) = (c.vc(a), c.vc(b));
            if let (Some(x), Some(y)) = (ca, cb) {
                if let Some(r) = fold::vbinary(op, shape, x, y) {
                    return Act::Replace(c.vkonst(r));
                }
                return Act::Keep;
            }
            if shape.is_float() {
                return Act::Keep;
            }
            if op.is_commutative() && ca.is_some() {
                return Act::Rewrite(InstData::VBinary { op, shape, args: [b, a] });
            }
            if a == b {
                match op {
                    Isub | Bxor => return Act::Replace(c.vkonst(0)),
                    Band | Bor | Smin | Smax | Umin | Umax => return Act::Replace(a),
                    _ => {}
                }
            }
            // Shifting all ones exposes every bit a logical lane shift can
            // produce. Use the shift's lanes (including modulo counts), even
            // if the bitwise mask is expressed with a different shape.
            if op == Band
                && let Some(mask) = cb
                && let Some(InstData::VBinary { op: shift @ (Ushr | Ishl), shape: lanes, args: [_, amount] }) = c.def(a)
                && let Some(counts) = c.vc(amount)
                && let Some(possible) = fold::vbinary(shift, lanes, u128::MAX, counts)
            {
                if possible & !mask == 0 {
                    return Act::Replace(a);
                }
                if possible & mask == 0 {
                    return Act::Replace(c.vkonst(0));
                }
            }
            let Some(k) = cb.and_then(|v| fold::splat_value(shape, v)) else { return Act::Keep };
            let all = mask(shape.lane_ty(), u128::MAX);
            let lane_amt = k % shape.lane_bits() as u128;
            match op {
                Iadd | Isub | Bor | Bxor if k == 0 => Act::Replace(a),
                Ishl | Ushr | Sshr | Rotl | Rotr if lane_amt == 0 => Act::Replace(a),
                Imul if k == 1 => Act::Replace(a),
                Imul | Band if k == 0 => Act::Replace(b),
                Band if k == all => Act::Replace(a),
                Bor if k == all => Act::Replace(b),
                Bxor if k == all => Act::Rewrite(InstData::VUnary { op: UnaryOp::Bnot, shape, arg: a }),
                _ => Act::Keep,
            }
        }
        InstData::VFma { shape, args: [a, b, z] } => {
            if let (Some(x), Some(y), Some(w)) = (c.vc(a), c.vc(b), c.vc(z))
                && let Some(r) = fold::vfma(shape, x, y, w)
            {
                return Act::Replace(c.vkonst(r));
            }
            Act::Keep
        }
        InstData::VIcmp { cc, shape, args: [a, b] } => {
            if let (Some(x), Some(y)) = (c.vc(a), c.vc(b)) {
                return Act::Replace(c.vkonst(fold::vicmp(cc, shape, x, y)));
            }
            if a == b {
                let t = matches!(cc, IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge);
                return Act::Replace(c.vkonst(if t { u128::MAX } else { 0 }));
            }
            Act::Keep
        }
        InstData::VFcmp { cc, shape, args: [a, b] } => {
            if let (Some(x), Some(y)) = (c.vc(a), c.vc(b)) {
                return Act::Replace(c.vkonst(fold::vfcmp(cc, shape, x, y)));
            }
            Act::Keep
        }
        InstData::VSelect { args: [m, a, b] } => {
            if a == b {
                return Act::Replace(a);
            }
            match c.vc(m) {
                Some(u128::MAX) => Act::Replace(a),
                Some(0) => Act::Replace(b),
                Some(mb) => match (c.vc(a), c.vc(b)) {
                    (Some(x), Some(y)) => Act::Replace(c.vkonst(fold::vselect(mb, x, y))),
                    _ => Act::Keep,
                },
                None => Act::Keep,
            }
        }
        InstData::Shuffle { args: [a, b], idx } => {
            if let (Some(x), Some(y)) = (c.vc(a), c.vc(b)) {
                return Act::Replace(c.vkonst(fold::shuffle(x, y, &idx)));
            }
            if idx.iter().enumerate().all(|(i, &k)| k as usize == i) {
                return Act::Replace(a);
            }
            if idx.iter().enumerate().all(|(i, &k)| k as usize == i + 16) {
                return Act::Replace(b);
            }
            if a == b && idx.iter().any(|&k| k >= 16) {
                let mut n = idx;
                n.iter_mut().for_each(|k| *k &= 15);
                return Act::Rewrite(InstData::Shuffle { args: [a, b], idx: n });
            }
            if a != b && idx.iter().all(|&k| k < 16) {
                // Only the first operand is used.
                return Act::Rewrite(InstData::Shuffle { args: [a, a], idx });
            }
            if a != b && idx.iter().all(|&k| k >= 16) {
                let mut n = idx;
                n.iter_mut().for_each(|k| *k -= 16);
                return Act::Rewrite(InstData::Shuffle { args: [b, b], idx: n });
            }
            Act::Keep
        }
        InstData::VReduce { op, shape, arg } => {
            let ty = shape.lane_ty();
            if let Some(v) = c.vc(arg)
                && let Some(r) = fold::vreduce(op, shape, v) {
                    return c.konst(ty, r).map_or(Act::Keep, Act::Replace);
                }
            if let Some(InstData::Splat { shape: s2, arg: x }) = c.def(arg)
                && s2 == shape {
                    match op {
                        Smin | Smax | Umin | Umax => return Act::Replace(x),
                        Iadd => {
                            let n = c.konst(ty, shape.lanes() as u128);
                            return n.map_or(Act::Keep, |n| Act::Rewrite(InstData::Binary { op: Imul, args: [x, n] }));
                        }
                        _ => {}
                    }
                }
            Act::Keep
        }
        InstData::VBitmask { shape, arg } => {
            if shape.bits() == 128
                && let Some(v) = c.vc(arg)
            {
                let w = shape.lane_bits();
                let bits = (0..shape.lanes()).fold(0u128, |acc, i| acc | ((v >> (i * w + w - 1)) & 1) << i);
                return c.konst(Type::I32, bits).map_or(Act::Keep, Act::Replace);
            }
            // The sign bits of `x < 0` are those of `x` (`_mm_movemask_epi8` / `_mm256_movemask_epi8`).
            if let Some(InstData::VIcmp { cc, shape: s2, args: [a, b] }) = c.def(arg)
                && s2.bits() == shape.bits()
                && s2.lane_bits() == shape.lane_bits()
                && let Some(x) = match cc {
                    IntCC::Slt if is_zero_vector(c, b) => Some(a),
                    IntCC::Sgt if is_zero_vector(c, a) => Some(b),
                    _ => None,
                }
            {
                return Act::Rewrite(InstData::VBitmask { shape, arg: x });
            }
            Act::Keep
        }
        _ => Act::Keep,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn check<const N: usize>(src: &str, cases: impl IntoIterator<Item = [Val; N]>) -> String {
        check_then(src, &[], cases)
    }

    /// [`check`], with the passes `then` after `instcombine`.
    fn check_then<const N: usize>(src: &str, then: &[&str], cases: impl IntoIterator<Item = [Val; N]>) -> String {
        let before = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap();
        let id = before.decls.func_by_name("f").unwrap();
        let mut after = before.clone();
        let f = after.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("instcombine", f, &cx);
        crate::run_pass("dce", f, &cx);
        assert!(!crate::run_pass("instcombine", f, &cx), "{src}\n{f}");
        crate::run_passes(then, f, &cx);
        let ir = f.to_string();
        verify_module(&after).unwrap();
        for args in cases {
            let original = run_outcome(&before, id, &args, 100).result.unwrap();
            let optimized = run_outcome(&after, id, &args, 100).result.unwrap();
            assert_eq!(original, optimized, "{args:?}\n{src}\n{ir}");
        }
        ir
    }

    #[test]
    fn affine_five_inlined_stages_compose_in_one_pass() {
        let mut src = String::from("func @f(i32) -> i32 export {\nblock0(x: i32):\n");
        let mut x = String::from("x");
        for (i, (a, b)) in [(7, 17), (11, 23), (5, 19), (13, 31), (3, 29)].into_iter().enumerate() {
            src.push_str(&format!(
                "  a{i} = iconst.i32 {a}\n  p{i} = imul a{i}, {x}\n  b{i} = iconst.i32 {b}\n  s{i} = iadd b{i}, p{i}\n"
            ));
            x = format!("s{i}");
        }
        src.push_str("  return s4\n}");
        let ir = check(&src, [0, 1, -1, i32::MIN, i32::MAX].map(|x| [Val::i32(x)]));
        assert_eq!(ir.matches(" = imul ").count(), 1, "{ir}");
        assert_eq!(ir.matches(" = iadd ").count(), 1, "{ir}");
        assert!(ir.contains("iconst.i32 15015") && ir.contains("iconst.i32 41813"), "{ir}");
    }

    #[test]
    fn rotations_written_with_two_shifts() {
        let values = [0u128, 1, 0x8000_0001, 0xdead_beef_0123_4567, u128::MAX];
        let has_rotation = |ir: &str| ir.contains(" = rotl ") || ir.contains(" = rotr ");
        let passes = ["bit_rotate", "dce"];
        for ty in [Type::I32, Type::I64] {
            let w = ty.bits();
            // Constant amounts, in both orders and with every way to join.
            for join in ["bor", "bxor", "iadd"] {
                for (first, second) in [("ishl", "ushr"), ("ushr", "ishl")] {
                    for (n, m, rotates) in [(7, w - 7, true), (1, w - 1, true), (7, w - 8, false), (0, 0, false)] {
                        let src = format!(
                            "func @f({ty}) -> {ty} export {{\nblock0(x: {ty}):\n  n = iconst.{ty} {n}\n  m = iconst.{ty} {m}\n  \
                             a = {first} x, n\n  b = {second} x, m\n  r = {join} a, b\n  return r\n}}"
                        );
                        let ir = check_then(&src, &passes, values.map(|x| [Val::new(ty, x)]));
                        assert_eq!(has_rotation(&ir), rotates, "{src}\n{ir}");
                        assert_eq!(ir.contains(" = ishl ") || ir.contains(" = ushr "), !rotates && n != 0, "{src}\n{ir}");
                        // The vectorizers, which run before, get the shifts.
                        assert!(!has_rotation(&check(&src, values.map(|x| [Val::new(ty, x)]))), "{src}");
                    }
                }
            }
            // Variable ones: `x << n | x >> -n`, the count reduced or not,
            // and computed in another width.
            for (count, rotates) in [
                (format!("  c = ineg.{ty} n\n  d = iadd n, z\n  z = iconst.{ty} 0"), true),
                (format!("  k = iconst.{ty} {w}\n  c = isub k, n\n  d = iadd n, z\n  z = iconst.{ty} 0"), true),
                (format!("  k = iconst.{ty} {}\n  e = ineg.{ty} n\n  c = band e, k\n  d = band n, k", w - 1), true),
                ("  t = trunc.i8 n\n  e = ineg.i8 t\n  c = uext.TY e\n  d = sext.TY t".replace("TY", &ty.to_string()), true),
                (format!("  k = iconst.{ty} {}\n  c = isub k, n\n  d = iadd n, z\n  z = iconst.{ty} 0", w - 1), false),
                (format!("  k = iconst.{ty} 7\n  e = ineg.{ty} n\n  c = band e, k\n  d = band n, k"), false),
            ] {
                // (The definitions are listed in any order above.)
                let mut lines: Vec<&str> = count.lines().collect();
                lines.sort_by_key(|l| !l.contains("iconst"));
                for (op, joined) in [("bor", true), ("bxor", false), ("iadd", false)] {
                    for (first, second) in [("ishl", "ushr"), ("ushr", "ishl")] {
                        let src = format!(
                            "func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, n: {ty}):\n{}\n  \
                             a = {first} x, d\n  b = {second} x, c\n  r = {op} a, b\n  return r\n}}",
                            lines.join("\n")
                        );
                        let cases = values.iter().flat_map(|&x| (0..2 * u128::from(w) + 1).map(move |n| [Val::new(ty, x), Val::new(ty, n)]));
                        let ir = check_then(&src, &passes, cases);
                        assert_eq!(has_rotation(&ir), rotates && joined, "{src}\n{ir}");
                    }
                }
            }
        }
        // Two values are not a rotation.
        let ir = check_then(
            "func @f(i32, i32) -> i32 export {\nblock0(x: i32, y: i32):\n  n = iconst.i32 5\n  m = iconst.i32 27\n  \
             a = ishl x, n\n  b = ushr y, m\n  r = bor a, b\n  return r\n}",
            &passes,
            [[Val::i32(3), Val::i32(-9)]],
        );
        assert!(!has_rotation(&ir), "{ir}");
    }

    /// Runs `bit_rotate` alone on `f`, for what the rules before it would
    /// write otherwise. Returns whether it made a rotation.
    fn rotates_alone(src: &str, cases: impl IntoIterator<Item = Vec<Val>>) -> bool {
        let before = parse_module(src).unwrap();
        let id = before.decls.func_by_name("f").unwrap();
        let mut after = before.clone();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = rotations(after.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&after).unwrap();
        for args in cases {
            let run = |m: &Module| run_outcome(m, id, &args, 100).result.unwrap();
            assert_eq!(run(&before), run(&after), "{args:?}\n{src}");
        }
        changed
    }

    /// `cse` orders the operands of a `band` its own way.
    #[test]
    fn a_rotation_with_the_mask_of_its_amounts_first() {
        for (ty, low, rotates) in [(Type::I32, 31, true), (Type::I64, 63, true), (Type::I32, 15, false), (Type::I64, 31, false)] {
            for (left, right) in [("k, n", "k, e"), ("n, k", "k, e"), ("k, n", "e, k")] {
                let src = format!(
                    "func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, n: {ty}):\n  k = iconst.{ty} {low}\n  e = ineg.{ty} n\n  \
                     c = band {left}\n  d = band {right}\n  a = ishl x, c\n  b = ushr x, d\n  r = bor a, b\n  return r\n}}"
                );
                let cases = (0..130).map(|n| vec![Val::new(ty, 0xdead_beef_0123_4567), Val::new(ty, n)]);
                assert_eq!(rotates_alone(&src, cases), rotates, "{src}");
            }
        }
    }

    /// The outer one of two rotations gets the inner one whole for one of its
    /// shifts, and for the other only the half that is read there.
    #[test]
    fn a_rotation_of_a_rotation_is_two() {
        let values = [0u128, 1, 0x8000_0001, 0xdead_beef_0123_4567, u128::MAX];
        for ty in [Type::I32, Type::I64] {
            let w = ty.bits();
            for (n, m) in [(5, 6), (w - 5, 6), (5, w - 6), (w - 5, w - 6), (7, w - 7), (6, 6), (w / 2, w / 2), (1, w - 1), (w - 1, 1)] {
                for outer in ["a = ishl r, k\n  b = ushr r, l", "b = ushr r, l\n  a = ishl r, k"] {
                    for (first, second) in [("a", "b"), ("b", "a")] {
                        let src = format!(
                            "func @f({ty}) -> {ty} export {{\nblock0(x: {ty}):\n  n = iconst.{ty} {n}\n  m = iconst.{ty} {}\n  \
                             k = iconst.{ty} {m}\n  l = iconst.{ty} {}\n  c = ishl x, n\n  d = ushr x, m\n  r = bor c, d\n  \
                             {outer}\n  s = bor {first}, {second}\n  return s\n}}",
                            w - n,
                            w - m
                        );
                        let ir = check_then(&src, &["bit_rotate", "dce"], values.map(|x| [Val::new(ty, x)]));
                        let count = |op: &str| ir.matches(op).count();
                        assert_eq!(count(" = ishl ") + count(" = ushr ") + count(" = bor "), 0, "{src}\n{ir}");
                        assert!(count(" = rotl ") + count(" = rotr ") <= 2, "{src}\n{ir}");
                    }
                }
            }
        }
        // Not where the half kept lacks a bit that is read, nor for another
        // rotation than the one it is of.
        for (op, inner, kept, by) in [("rotl", 5, "ishl", 5), ("rotl", 5, "ishl", 4), ("rotl", 5, "ushr", 27), ("rotr", 5, "ushr", 5), ("rotr", 5, "ishl", 27)] {
            for n in 1..32 {
                let (whole, part) = if kept == "ishl" { ("ishl", "ushr") } else { ("ushr", "ishl") };
                let src = format!(
                    "func @f(i32) -> i32 export {{\nblock0(x: i32):\n  i = iconst.i32 {inner}\n  j = iconst.i32 {by}\n  \
                     n = iconst.i32 {n}\n  m = iconst.i32 {}\n  r = {op} x, i\n  h = {kept} x, j\n  a = {whole} r, m\n  \
                     b = {part} h, n\n  s = bor a, b\n  return s\n}}",
                    32 - n
                );
                let cases = values.map(|x| vec![Val::new(Type::I32, x)]);
                assert_eq!(rotates_alone(&src, cases), by != 4 && n >= by, "{src}");
            }
        }
    }

    /// The part of a rotation that comes from one of its shifts is that
    /// shift, at every level.
    #[test]
    fn a_rotation_read_in_part_is_one_shift() {
        let values = [0u128, 1, 0x8000_0001, 0xdead_beef_0123_4567, u128::MAX];
        for (ty, n, part, rotates) in [
            (Type::I64, 1, "one = iconst.i64 1\n  p = band r, one", false),
            (Type::I32, 16, "t = trunc.i16 r\n  p = uext.i32 t", false),
            (Type::I32, 24, "t = trunc.i8 r\n  p = uext.i32 t", false),
            (Type::I32, 11, "low = iconst.i32 2047\n  p = band r, low", false),
            (Type::I32, 11, "low = iconst.i32 4095\n  p = band r, low", true),
        ] {
            let src = format!(
                "func @f({ty}) -> {ty} export {{\nblock0(x: {ty}):\n  n = iconst.{ty} {n}\n  m = iconst.{ty} {}\n  \
                 a = ishl x, n\n  b = ushr x, m\n  r = bor a, b\n  {part}\n  return p\n}}",
                ty.bits() - n
            );
            for level in [crate::OptLevel::O1, crate::OptLevel::O2, crate::OptLevel::O3] {
                let before = parse_module(&src).unwrap();
                let id = before.decls.func_by_name("f").unwrap();
                let mut after = before.clone();
                let cx = PassCtx { decls: &after.decls, level, attrs: None };
                crate::run_passes(&crate::pipeline(level), after.bodies[id.index()].as_mut().unwrap(), &cx);
                verify_module(&after).unwrap();
                let ir = after.body(id).unwrap().to_string();
                let count = |op: &str| ir.matches(op).count();
                assert_eq!(count(" = rotl ") + count(" = rotr "), usize::from(rotates), "{level:?}\n{src}\n{ir}");
                assert_eq!(count(" = ishl ") + count(" = ushr "), usize::from(!rotates), "{level:?}\n{src}\n{ir}");
                for x in values {
                    let run = |m: &Module| run_outcome(m, id, &[Val::new(ty, x)], 100).result.unwrap();
                    assert_eq!(run(&before), run(&after), "{x:#x}\n{src}\n{ir}");
                }
            }
        }
    }

    #[test]
    fn affine_wraps_at_the_operand_width() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128] {
            let src = format!(
                "func @f({ty}) -> {ty} export {{
block0(x: {ty}):
  a = iconst.{ty} -103
  b = iconst.{ty} 113
  c = iconst.{ty} -99
  p = imul x, a
  s = isub b, p
  r = imul s, c
  return r
}}"
            );
            let cases = [0, 1, u128::MAX, 1 << (ty.bits() - 1), u128::MAX / 3].into_iter()
                .chain(0..if ty.bits() <= 16 { 1 << ty.bits() } else { 0 });
            let ir = check(&src, cases.map(|x| [Val::new(ty, x)]));
            assert_eq!(ir.matches(" = imul ").count(), 1, "{ir}");
            // The scale -10197 wraps to +43 in i8 and stays negative at every wider width.
            let op = if ty == Type::I8 { " = iadd " } else { " = isub " };
            assert_eq!(ir.matches(op).count(), 1, "{ir}");
        }
    }

    #[test]
    fn wide_shift_count_survives_insertion_into_either_half() {
        let src = r#"func @f(v128, v128) -> v128, v128 export {
block0(a: v128, b: v128):
  x = vconcat a, b
  z = vconst 0, 0
  blank = vconcat z, z
  val = iconst.i8 12
  inserted = insertlane.i8x32 blank, val, 0
  part = vhalf.lo inserted
  bytes = shuffle part, part, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  full = vconcat bytes, bytes
  mask = vconst 0x0707070707070707, 0x0707070707070707
  both = vconcat mask, mask
  count = vband.i8x32 full, both
  shifted = vushr.i8x32 x, count
  lo = vhalf.lo shifted
  hi = vhalf.hi shifted
  return lo, hi
}"#;
        for (lane, part, shifted) in [(0, "lo", true), (16, "hi", true), (16, "lo", false), (0, "hi", false)] {
            let code = src.replace("val, 0", &format!("val, {lane}"))
                .replace("vhalf.lo inserted", &format!("vhalf.{part} inserted"));
            let cases = [0, u128::MAX, 0xff00_ff00_5a02_1201_100f_3e23_88b9_dd48]
                .map(|x| [Val::new(Type::V128, x), Val::new(Type::V128, !x)]);
            let ir = check(&code, cases);
            assert!(!ir.contains("vband.") && !ir.contains("insertlane."), "{ir}");
            assert_eq!(ir.contains("vushr."), shifted, "{ir}");
            if shifted {
                assert!(ir.contains("iconst.i8 4"), "{ir}");
            }
        }
        // A nonuniform mask must not turn into a single shift count.
        let mixed = src.replace("vconcat mask, mask", "vconcat mask, z");
        let ir = check(&mixed, [[Val::new(Type::V128, u128::MAX); 2]]);
        assert!(ir.contains("vband.") && ir.contains("vushr."), "{ir}");
    }

    #[test]
    fn affine_vectors_wrap_each_lane_independently() {
        for (shape, ty) in [("i8x16", "i8"), ("i16x8", "i16"), ("i32x4", "i32"), ("i64x2", "i64")] {
            let src = format!(
                "func @f(v128) -> v128 export {{
block0(x: v128):
  k = iconst.{ty} -13
  a = splat.{shape} k
  b = vconst 0xffffffffffffffff, 0x8000000000000001
  c = vconst 0x7f03fffe05060100, 0x7943520ffe00fe01
  p = vimul.{shape} a, x
  s = visub.{shape} p, b
  t = vimul.{shape} s, c
  r = visub.{shape} b, t
  return r
}}"
            );
            let ir = check(&src, [0, 1, u128::MAX, u128::MAX / 3, 0xffff_ffff_0123_4567_7654_3210_8000_0000].map(|x| [Val::new(Type::V128, x)]));
            assert_eq!(ir.matches(" = vimul.").count(), 1, "{ir}");
            assert_eq!(ir.matches(" = viadd.").count(), 1, "{ir}");
        }
    }

    #[test]
    fn affine_requires_a_saving_and_retains_strength_reductions() {
        let cases = (0..=255).map(|x| [Val::new(Type::I8, x)]);
        let src = "func @f(i8) -> i8 export {
block0(x: i8):
  b = iconst.i8 5
  c = iconst.i8 4
  d = iconst.i8 7
  s = isub b, x
  t = imul s, c
  r = iadd t, d
  return r
}";
        let ir = check(src, cases.clone());
        assert!(ir.contains("ishl") && ir.contains("isub") && ir.contains("iconst.i8 27") && !ir.contains("imul"), "{ir}");
        let ir = check(&src.replace("return r", "return t"), cases.clone());
        assert!(ir.contains("ishl") && ir.contains("iconst.i8 5") && !ir.contains("imul"), "{ir}");

        // The product wraps to zero, one or a power of two respectively.
        for (a, c, expected) in [(16, 16, "iconst.i8 80"), (3, 171, "iadd "), (3, 172, "ishl ")] {
            let src = format!(
                "func @f(i8) -> i8 export {{
block0(x: i8):
  a = iconst.i8 {a}
  b = iconst.i8 5
  c = iconst.i8 {c}
  p = imul x, a
  s = iadd p, b
  r = imul s, c
  return r
}}"
            );
            let ir = check(&src, cases.clone());
            assert!(ir.contains(expected) && !ir.contains("imul"), "{ir}");
        }
    }

    #[test]
    fn affine_does_not_expand_a_wide_immediate() {
        let ir = check(
            "func @f(i128) -> i128 export {
block0(x: i128):
  a = iconst.i128 9223372036854775807
  b = iconst.i128 17
  c = iconst.i128 11
  p = imul x, a
  s = iadd p, b
  r = imul s, c
  return r
}",
            [[Val::i128(i128::MIN)], [Val::i128(i128::MAX)]],
        );
        assert_eq!(ir.matches(" = imul ").count(), 2, "{ir}");
        assert!(!ir.contains("bor ") && !ir.contains("ishl "), "{ir}");
    }

    #[test]
    fn affine_keeps_shared_and_checked_values() {
        for live in ["p", "s"] {
            let src = format!(
                "func @f(i32) -> i32, i32 export {{
block0(x: i32):
  a = iconst.i32 7
  b = iconst.i32 17
  c = iconst.i32 11
  p = imul x, a
  s = iadd p, b
  r = imul s, c
  return {live}, r
}}"
            );
            let ir = check(&src, [[Val::i32(-1)], [Val::i32(i32::MIN)]]);
            assert_eq!(ir.matches(" = imul ").count(), 2, "{ir}");
        }
        let ir = check(
            "func @f(i8) -> i8, i8 export {
block0(x: i8):
  a = iconst.i8 7
  b = iconst.i8 17
  c = iconst.i8 11
  p = imul x, a
  s, ov = uadd_overflow p, b
  r = imul s, c
  return r, ov
}",
            (0..=255).map(|x| [Val::new(Type::I8, x)]),
        );
        assert!(ir.contains("uadd_overflow") && ir.matches(" = imul ").count() == 2, "{ir}");
    }

    #[test]
    fn affine_respects_vector_shape_and_saturating_products() {
        for first in ["vimul.i8x16", "vsqdmulh.i16x8"] {
            let src = format!(
                "func @f(v128) -> v128 export {{
block0(x: v128):
  a = vconst 0x7fff7fff7fff7fff, 0x1234123412341234
  b = vconst 17, 19
  c = vconst 11, 13
  p = {first} x, a
  s = viadd.i16x8 p, b
  r = vimul.i16x8 s, c
  return r
}}"
            );
            let ir = check(&src, [0, u128::MAX, u128::MAX / 3].map(|x| [Val::new(Type::V128, x)]));
            assert!(ir.contains(first) && ir.contains("vimul.i16x8") && ir.contains("viadd.i16x8"), "{ir}");
        }
    }

    #[test]
    fn combines_affine_multiply_chains_with_modular_constants() {
        for (ty, m, d, k) in [
            ("i64", -1065810590584100411i64, 255, -1065810590584100411i64),
            ("i64", i64::MIN + 17, i64::MAX, -31),
            ("i32", 1664525, 1013904223, -1103515245),
            ("i32", -2147483647, -2147483648, 31),
        ] {
            let src = format!(
                "func @f({ty}) -> {ty} export {{\nblock0(x: {ty}):\n m = iconst.{ty} {m}\n a = imul x, m\n d = iconst.{ty} {d}\n b = iadd a, d\n k = iconst.{ty} {k}\n r = imul b, k\n return r\n}}"
            );
            let mut before = parse_module(&src).unwrap();
            before.decls.x86_64 = true;
            verify_module(&before).unwrap();
            let id = before.decls.func_by_name("f").unwrap();
            let mut after = before.clone();
            let cx = PassCtx {
                decls: &after.decls,
                level: crate::OptLevel::O3,
                attrs: None,
            };
            let f = after.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(&["instcombine", "dce"], f, &cx);
            assert_eq!(f.to_string().matches("imul").count(), 1, "{f}");
            verify_module(&after).unwrap();
            let mut seed = 0x9e3779b97f4a7c15u64;
            for x in [0, 1, u64::MAX, 1 << 63, u32::MAX as u64]
                .into_iter()
                .chain((0..256).map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                }))
            {
                let arg = if ty == "i64" {
                    Val::u64(x)
                } else {
                    Val::i32(x as i32)
                };
                assert_eq!(
                    run_outcome(&before, id, &[arg], 100).result.unwrap(),
                    run_outcome(&after, id, &[arg], 100).result.unwrap(),
                    "{src} x={x}"
                );
            }
        }
        // The outer multiply has the shared constant on the left. Compose
        // before canonicalization can inflate the intermediate use count.
        let shared = "func @f(i64) -> i64 export {
block0(x: i64):
 k = iconst.i64 -1065810590584100411
 a = imul x, k
 d = iconst.i64 255
 b = iadd a, d
 r = imul k, b
 return r
}";
        let mut module = parse_module(shared).unwrap();
        module.decls.x86_64 = true;
        let id = module.decls.func_by_name("f").unwrap();
        let cx = PassCtx {
            decls: &module.decls,
            level: crate::OptLevel::O3,
            attrs: None,
        };
        let f = module.bodies[id.index()].as_mut().unwrap();
        crate::run_passes(&["instcombine", "dce"], f, &cx);
        assert_eq!(f.to_string().matches("imul").count(), 1, "{f}");
        verify_module(&module).unwrap();

        // Do not fold when the inner multiply is genuinely shared.
        let src = "func @f(i64) -> i64 export {
block0(x: i64):
 m = iconst.i64 97
 a = imul x, m
 d = iconst.i64 13
 b = iadd a, d
 k = iconst.i64 101
 r = imul b, k
 z = bxor a, r
 return z
}";
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx {
            decls: &m.decls,
            level: crate::OptLevel::O3,
            attrs: None,
        };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::run_passes(&["instcombine", "dce"], f, &cx);
        assert_eq!(f.to_string().matches("imul").count(), 2, "{f}");
    }

    #[test]
    fn addresses_in_one_slot_or_symbol_are_a_constant_apart() {
        // The length of `slice::IterMut` over a local array: `end - start`.
        let ir = check(
            "func @f(i64) -> i64 export {
  ss0 = slot 72 align 8
block0(x: i64):
  a = stack_addr ss0
  b = stack_addr ss0+64
  d = isub b, a
  e = isub a, b
  t = iadd d, d
  u = iadd t, e
  r = imul u, x
  return r
}",
            [[Val::u64(3)], [Val::u64(u64::MAX)]],
        );
        assert!(!ir.contains("isub") && !ir.contains("stack_addr"), "{ir}");
        let ir = check(
            "data @pair local data align 16 zero 16
func @f(i64) -> i64 export {
block0(x: i64):
  a = symbol_addr @pair
  b = symbol_addr @pair+12
  d = isub a, b
  r = imul d, x
  return r
}",
            [[Val::u64(5)]],
        );
        assert!(!ir.contains("isub") && !ir.contains("symbol_addr"), "{ir}");
        // The difference wraps at the width of a pointer.
        let ir = check(
            "ptr32
func @f(i32) -> i32 export {
  ss0 = slot 16 align 4
block0(x: i32):
  a = stack_addr ss0+4
  b = stack_addr ss0+12
  d = isub a, b
  r = imul d, x
  return r
}",
            [[Val::i32(7)]],
        );
        assert!(!ir.contains("isub") && !ir.contains("stack_addr"), "{ir}");
        // Two slots, or two symbols, are wherever they were put.
        let ir = check(
            "data @one local data align 8 zero 8
data @two local data align 8 zero 8
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(x: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  c = symbol_addr @one
  d = symbol_addr @two
  e = isub b, a
  g = isub d, c
  r = bxor e, g
  return r
}",
            [[Val::u64(0)]],
        );
        assert_eq!(ir.matches("isub").count(), 2, "{ir}");
    }

    #[test]
    fn high_mask_accepts_only_a_run_of_the_top_bits_of_an_integer() {
        assert!(high_mask(0x80, Type::I8));
        assert!(high_mask(0xf0, Type::I8));
        assert!(high_mask(0xfe, Type::I8));
        assert!(high_mask(0xffff_0000, Type::I32));
        assert!(high_mask(0xfff8_0000_0000_0000, Type::I64));
        assert!(high_mask(1 << 127, Type::I128));
        assert!(high_mask(u128::MAX << 64, Type::I128));
        // Bits above the type are ignored: `iconst` sign-extends its immediate.
        assert!(high_mask(u128::MAX << 51, Type::I64));
        // An empty mask, or one that covers the whole type.
        assert!(!high_mask(0, Type::I8));
        assert!(!high_mask(0xff, Type::I8));
        assert!(!high_mask(u64::MAX.into(), Type::I64));
        assert!(!high_mask(u128::MAX, Type::I128));
        // Runs that do not start at the top bit, and masks with holes.
        assert!(!high_mask(0x7f, Type::I8));
        assert!(!high_mask(0x70, Type::I8));
        assert!(!high_mask(0xa0, Type::I8));
        assert!(!high_mask(0xff00_ff00_0000_0000, Type::I64));
        assert!(!high_mask(0xc0, Type::I16));
        // Vectors and floats are not integers, whatever their bits.
        for ty in [Type::V128, Type::V256, Type::V512, Type::F16, Type::F32, Type::F64] {
            assert!(!high_mask(u128::MAX << 64, ty), "{ty}");
            assert!(!high_mask(1 << (ty.bits().min(128) - 1), ty), "{ty}");
        }
    }

    #[test]
    fn top_mask_equality_becomes_an_unsigned_compare() {
        // Both predicates, with the mask on either side of the `band` and of
        // the `icmp`.
        let src = "func @f(i64, i8) -> i8 export {
block0(x: i64, w: i8):
  m = iconst.i64 -2251799813685248
  t = band x, m
  eq = icmp eq t, m
  u = band m, x
  ne = icmp ne m, u
  r = select w, eq, ne
  return r
}";
        let vals = [
            0u64,
            0x0007_ffff_ffff_ffff,
            0x7ff8_0000_0000_0000,
            0xfff7_ffff_ffff_ffff,
            0xfff8_0000_0000_0000,
            0xfff8_0000_0000_0001,
            u64::MAX,
        ];
        let cases = vals.into_iter().flat_map(|v| [0, 1].map(|w| [Val::u64(v), Val::new(Type::I8, w)]));
        let ir = check(src, cases);
        // `x` is v0 and `m` v2.
        assert!(ir.contains("= icmp uge v0, v2\n"), "{ir}");
        assert!(ir.contains("= icmp ult v0, v2\n"), "{ir}");
        assert!(!ir.contains("band") && !ir.contains("icmp eq") && !ir.contains("icmp ne"), "{ir}");

        // Every integer width, including pointer-width `i32` under `ptr32`.
        for (header, ty, k, vals) in [
            ("", Type::I8, -64i64, vec![0, 0x3f, 0xbf, 0xc0, 0xc1, 0xff]),
            ("", Type::I32, -65536, vec![0, 0xfffe_ffff, 0xffff_0000, 0xffff_0001, 0xffff_ffff]),
            ("ptr32\n", Type::I32, -2147483648, vec![0, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff]),
            ("", Type::I128, -1152921504606846976, vec![0, (1 << 124) - 1, u128::MAX << 60, u128::MAX]),
        ] {
            let src = format!(
                "{header}func @f({ty}) -> i8 export {{\nblock0(x: {ty}):\n  m = iconst.{ty} {k}\n  \
                 t = band x, m\n  r = icmp eq t, m\n  return r\n}}"
            );
            let ir = check(&src, vals.into_iter().map(|v| [Val::new(ty, v)]));
            assert!(ir.contains("= icmp uge v0, v1\n") && !ir.contains("band"), "{ir}");
        }
    }

    #[test]
    fn mask_equality_without_a_top_bit_mask_is_left_alone() {
        let vals = [0u64, 0x00ff_0000, 0x00ff_00ff, 0xff00_ff00_0000_0000, 0xfff8_0000_0000_0000, u64::MAX];
        let run = |k: i64, rhs: &str| {
            let src = format!(
                "func @f(i64, i64) -> i8 export {{\nblock0(x: i64, y: i64):\n  m = iconst.i64 {k}\n  \
                 n = iconst.i64 9221120237041090560\n  t = band x, m\n  r = icmp eq t, {rhs}\n  return r\n}}"
            );
            let ir = check(&src, vals.into_iter().map(|v| [Val::u64(v), Val::u64(v ^ 1)]));
            assert!(!ir.contains("icmp uge") && !ir.contains("icmp ult"), "{ir}");
            ir
        };
        // `x` is v0, `y` v1, `m` v2, `n` v3 and `t` v4.
        // A run of bits below the top, and top bits with a hole in them.
        for k in [0x00ff_0000, 0xff00_ff00_0000_0000u64 as i64] {
            let ir = run(k, "m");
            assert!(ir.contains("v4 = band v0, v2\n") && ir.contains("= icmp eq v4, v2\n"), "{ir}");
        }
        // A top-bit mask compared with something other than itself.
        for (rhs, v) in [("n", "v3"), ("y", "v1")] {
            let ir = run(-2251799813685248, rhs);
            assert!(ir.contains("v4 = band v0, v2\n") && ir.contains(&format!("= icmp eq v4, {v}\n")), "{ir}");
        }
        // An all-ones mask is no mask at all, and a zero mask a constant.
        let ir = run(-1, "m");
        assert!(!ir.contains("band") && ir.contains("= icmp eq v0, v2\n"), "{ir}");
        let ir = run(0, "m");
        assert!(!ir.contains("band") && !ir.contains("icmp"), "{ir}");
    }

    #[test]
    fn ptr32_keeps_wrapping_address_additions_and_invalid_function_relocs() {
        let mut m = parse_module(r#"
ptr32
decl @target() import
data @ptr local rodata align 4 = "\00\00\00\00" reloc 0 @target+1
func @f(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  k = iconst.i32 8
  q = iadd p, k
  store x, q
  y = load.i32 q
  a = symbol_addr @ptr
  b = load.i32 a
  r = iadd y, b
  return r
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::run_pass("instcombine", f, &cx);
        let mut accesses = 0;
        for (_, i) in f.layout_insts() {
            if let InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } = *f.inst(i) {
                assert_eq!(offset, 0);
                assert!(matches!(f.value_inst_data(addr), Some(InstData::Binary { op: BinaryOp::Iadd, .. }
                    | InstData::SymbolAddr { sym: Symbol::Data(_), .. })));
                accesses += 1;
            }
        }
        assert_eq!(accesses, 3);
    }

    #[test]
    fn wide_reciprocal_keeps_the_carry_at_the_end_of_the_range() {
        for k in [3u64, 7, 14, 19, 21, 37, 127, 1009, 65537, (1 << 56) - 5, (1 << 63) - 1] {
            let src = format!("func @f(i64) -> i64, i64 export {{
block0(x: i64):
  k = iconst.i64 {k}
  q = udiv x, k
  r = urem x, k
  return q, r
}}");
            for (x86, size) in [(true, OptSize::None), (true, OptSize::Size), (false, OptSize::None)] {
                let mut m = parse_module(&src).unwrap();
                m.decls.x86_64 = x86;
                let id = m.decls.func_by_name("f").unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                f.opt_size = size;
                let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
                crate::run_passes(&["instcombine", "cse", "dce"], f, &cx);
                if k == 7 {
                    assert_eq!(f.to_string().contains("uadd_overflow"), x86 && size == OptSize::None, "{f}");
                }
                verify_module(&m).unwrap();
                for base in [0, k, u64::MAX / 2 / k * k, u64::MAX / k * k, u64::MAX] {
                    for x in [base.wrapping_sub(1), base, base.wrapping_add(1)] {
                        let out = run_outcome(&m, id, &[Val::u64(x)], 100).result.unwrap();
                        assert_eq!(out, [Val::u64(x / k), Val::u64(x % k)], "{x} / {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn short_reciprocal_requires_a_bounded_product() {
        for (limit, short) in [(127, true), (65535, false)] {
            let src = format!(r#"
func @f(i32) -> i32 export {{
block0(x: i32):
  k = iconst.i32 {limit}
  masked = band x, k
  n = isub k, masked
  d = iconst.i32 7
  q = udiv n, d
  return q
}}
"#);
            let ir = check(&src, (0..=255).chain([limit - 1, limit]).map(|x| [Val::new(Type::I32, x)]));
            assert_eq!(ir.contains("imul "), short, "{ir}");
            assert_eq!(ir.contains("umulhi "), !short, "{ir}");
        }
    }

    #[test]
    fn unsigned_remainder_bound_survives_strength_reduction() {
        for (op, divisor, predicate, expected) in [
            ("urem", 123, "ult wide, k", Some(1)),
            ("urem", 123, "ule k, wide", Some(0)),
            ("urem", 251, "ult wide, k", None),
            ("srem", 123, "ult wide, k", None),
        ] {
            let src = format!(r#"
func @f(i8) -> i8 export {{
block0(x: i8):
  d = iconst.i8 {divisor}
  r = {op} x, d
  wide = uext.i16 r
  k = iconst.i16 123
  in_range = icmp {predicate}
  return in_range
}}
"#);
            let ir = check(&src, (0..=255).map(|x| [Val::new(Type::I8, x)]));
            if let Some(truth) = expected {
                assert!(!ir.contains("icmp"), "{ir}");
                assert!(ir.contains(&format!("iconst.i8 {truth}")), "{ir}");
            } else {
                assert!(ir.contains("icmp"), "{ir}");
            }
        }
    }

    #[test]
    fn remainder_bound_requires_a_nonzero_divisor() {
        let mut m = parse_module(r#"
func @f(i8) -> i8 export {
block0(x: i8):
  d = iconst.i8 0
  r = urem x, d
  k = iconst.i8 123
  in_range = icmp ult r, k
  return in_range
}
"#).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let uses = f.use_counts();
        assert!(!simplify_remainder_tests(f, &uses));
        assert!(f.to_string().contains("icmp ult"));
    }

    #[test]
    fn merges_intervals_and_two_key_tests() {
        for (lo, hi, a, b, op, expected) in [
            (48, 57, "uge x, lo", "ule x, hi", "band", "icmp ule"),
            (48, 57, "ult x, lo", "ult hi, x", "bor", "icmp ugt"),
            (-5, 9, "sgt x, lo", "sge hi, x", "band", "icmp ule"),
            (-128, -100, "sle x, lo", "sge x, hi", "bor", "icmp ugt"),
            (127, -128, "sge x, lo", "sle x, hi", "band", "iconst.i8 0"),
            (250, 250, "ule x, hi", "uge x, lo", "band", "icmp eq"),
            (0, 250, "ugt x, lo", "ult x, hi", "band", "icmp ule"),
            (0, 1, "eq x, lo", "eq x, hi", "bor", "icmp ule"),
            (0, 255, "eq x, lo", "eq x, hi", "bor", "icmp ule"),
            (97, 65, "eq x, lo", "eq x, hi", "bor", "icmp eq"),
            (97, 65, "ne x, lo", "ne x, hi", "band", "icmp ne"),
            (3, 4, "eq x, lo", "eq x, hi", "bor", "icmp ule"),
            (4, 7, "eq x, lo", "eq x, hi", "bor", "bor"),
            (1, 63, "sge x, lo", "ule x, hi", "band", "band"),
        ] {
            let src = format!(
                "func @f(i8) -> i8 export {{\nblock0(x: i8):\n  lo = iconst.i8 {lo}\n  hi = iconst.i8 {hi}\n  \
                 a = icmp {a}\n  b = icmp {b}\n  r = {op} b, a\n  return r\n}}"
            );
            let ir = check(&src, (0..=255).map(|x| [Val::new(Type::I8, x)]));
            assert!(ir.contains(expected), "{src}\n{ir}");
            let compares = match expected {
                "band" | "bor" => 2,
                "iconst.i8 0" => 0,
                _ => 1,
            };
            assert_eq!(ir.matches("icmp").count(), compares, "{src}\n{ir}");
        }
    }

    #[test]
    fn range_merging_preserves_a_compare_shared_through_a_folded_select() {
        let src = r#"
func @f(i32) -> i8, i8 export {
block0(x: i32):
  lo = iconst.i32 48
  hi = iconst.i32 57
  t = iconst.i8 1
  f = iconst.i8 0
  lower = icmp uge x, lo
  upper = icmp ule x, hi
  shared = select t, lower, f
  inside = band shared, upper
  return shared, inside
}
"#;
        let ir = check(src, [0, 47, 48, 57, 58, u32::MAX as u128].map(|x| [Val::new(Type::I32, x)]));
        assert!(ir.contains("band"), "{ir}");
        assert!(!ir.contains("select"), "{ir}");
    }

    #[test]
    fn compares_constant_select_arms_using_full_condition_truth() {
        for &cc in IntCC::ALL {
            for (k, reverse) in [(-1, false), (0, true), (1, false)] {
                let args = if reverse { "k, s" } else { "s, k" };
                let src = format!(
                    "func @f(i128) -> i8 export {{\nblock0(c: i128):\n  a = iconst.i128 -1\n  b = iconst.i128 0\n  \
                     s = select c, a, b\n  k = iconst.i128 {k}\n  r = icmp {} {args}\n  return r\n}}",
                    cc.name()
                );
                let conds = [0, 1, 2, 1 << 64, 1 << 127, u128::MAX];
                let ir = check(&src, conds.map(|x| [Val::new(Type::I128, x)]));
                assert!(!ir.contains("select"), "{src}\n{ir}");
            }
        }
    }

    #[test]
    fn simplifies_selects_of_compared_values() {
        for (cc, args, expected) in [
            ("ule", "x, k2", "umin"),
            ("ugt", "k2, x", "umin"),
            ("ult", "k2, x", "umax"),
            ("sle", "x, k2", "smin"),
            ("sge", "x, k2", "smax"),
            ("slt", "k2, x", "smax"),
        ] {
            let src = format!(
                "func @f(i64) -> i64 export {{\nblock0(x: i64):\n  k = iconst.i64 47\n  k2 = iconst.i64 47\n  \
                 c = icmp {cc} x, k\n  r = select c, {args}\n  return r\n}}"
            );
            let ir = check(
                &src,
                [0, 1, 46, 47, 48, i64::MAX as u64, 1 << 63, u64::MAX].map(|x| [Val::u64(x)]),
            );
            assert!(ir.contains(expected), "{src}\n{ir}");
            assert!(!ir.contains("select"), "{src}\n{ir}");
        }
    }

    #[test]
    fn scalar_select_of_condition_and_zero_is_identity_or_zero() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128] {
            for arms in ["x, z", "z, x"] {
                let src = format!("func @f({ty}) -> {ty} export {{
block0(x: {ty}):
  z = iconst.{ty} 0
  r = select x, {arms}
  return r
}}");
                let vals = [0, 1, 2, 1u128 << (ty.bits() - 1), if ty == Type::I128 { u128::MAX } else { u128::from(ty.mask()) }];
                let ir = check(&src, vals.map(|x| [Val::new(ty, x)]));
                assert!(!ir.contains("select"), "{src}\n{ir}");
            }
            let src = format!("func @f({ty}, {ty}) -> {ty} export {{
block0(x: {ty}, y: {ty}):
  z = iconst.{ty} 0
  r = select x, y, z
  return r
}}");
            let ir = check(&src, [[Val::new(ty, 0), Val::new(ty, 47)], [Val::new(ty, 1), Val::new(ty, 47)]]);
            assert!(ir.contains("select"), "{src}\n{ir}");
        }
    }

    #[test]
    fn equality_select_preserves_pointer_provenance() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let val = |n| Val::new(ty, n);
            for cc in ["eq", "ne"] {
                for arms in ["x, y", "y, x"] {
                    let src = format!("func @f({ty}, {ty}) -> {ty} export {{
block0(x: {ty}, y: {ty}):
  c = icmp {cc} x, y
  r = select c, {arms}
  return r
}}");
                    let ir = check(&src, [[val(47), val(47)], [val(1), val(47)]]);
                    assert_eq!(ir.contains("select"), ty.bytes() >= 4, "{src}\n{ir}");
                    for k in [0, 47] {
                        let src = format!("func @f({ty}) -> {ty} export {{
block0(x: {ty}):
  k = iconst.{ty} {k}
  y = iconst.{ty} {k}
  c = icmp {cc} x, k
  r = select c, {arms}
  return r
}}");
                        let ir = check(&src, [[val(0)], [val(1)], [val(47)]]);
                        assert_eq!(ir.contains("select"), ty.bytes() >= 4 && k != 0, "{src}\n{ir}");
                    }
                }
            }
        }
    }

    #[test]
    fn equality_select_keeps_a_possible_alias_of_a_fresh_allocation_at_o3() {
        let mut m = parse_module("
decl @__rust_alloc(i64, i64) -> i64 import
func @f(i64) -> i64 export {
block0(old: i64):
  size = iconst.i64 8
  fresh = call @__rust_alloc(size, size)
  same = icmp eq fresh, old
  p = select same, fresh, old
  one = iconst.i64 1
  two = iconst.i64 2
  store one, fresh
  store two, p
  r = load.i64 fresh
  return r
}").unwrap();
        verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        assert!(f.to_string().contains("load.i64"), "{f}");
    }

    #[test]
    fn packed_sum_requires_both_bounds_and_a_fixed_sign() {
        let src = "func @f(i8, i8, i8) -> i8 export {
block0(x: i8, y: i8, p: i8):
  k = iconst.i8 5
  ok = icmp ule y, k
  brif ok, block1, block3
block1:
  left = isub k, y
  fits = icmp ule x, left
  brif fits, block2, block3
block2:
  sum = iadd y, x
  tagbit = iconst.i8 16
  tagged = bor sum, tagbit
  dist = iconst.i8 3
  top = ishl tagged, dist
  mask = iconst.i8 7
  lo = band p, mask
  bits = bor lo, top
  cutoff = iconst.i8 -80
  test = icmp sge bits, cutoff
  return test
block3:
  other = iconst.i8 2
  return other
}";
        for (src, fold) in [
            (src.to_owned(), true),
            (src.replace("icmp ule x, left", "icmp uge left, x"), true),
            (src.replace("icmp ule y, k", "icmp ule x, k"), false),
            (src.replace("icmp ule x, left", "icmp uge x, left"), false),
            (src.replace("iconst.i8 16", "iconst.i8 32").replace("iconst.i8 3\n", "iconst.i8 5\n"), false),
            (src.replace("iconst.i8 -80", "iconst.i8 -81"), false),
            (src.replace("iconst.i8 7", "iconst.i8 31"), false),
        ] {
            let vals = [0, 1, 3, 4, 5, 6, 7, 8, 15, 16, 23, 31, 32, 127, 128, 250, 255];
            let ir = check(&src, vals.into_iter().flat_map(|x| vals.into_iter().flat_map(move |y| {
                [0, 7, 8, 31, 255].map(|p| [x, y, p].map(|v| Val::new(Type::I8, v)))
            })));
            assert_eq!(!ir.contains("icmp sge"), fold, "{src}\n{ir}");
        }
    }

    #[test]
    fn folds_the_sign_test_of_a_bounded_absolute_value() {
        for (limit, folds) in [(127, true), (255, false)] {
            let src = format!(
                "func @f(i8) -> i8 export {{\nblock0(x: i8):\n  k = iconst.i8 {limit}\n  a = band x, k\n  \
                 z = iconst.i8 0\n  c = icmp slt a, z\n  n = ineg.i8 a\n  r = select c, n, a\n  return r\n}}"
            );
            let ir = check(&src, (0..=255).map(|x| [Val::new(Type::I8, x)]));
            assert_eq!(!ir.contains("select"), folds, "{src}\n{ir}");
        }
    }

    #[test]
    fn exact_power_of_two_divisions_become_multiplications() {
        let f64s = [
            0.0f64, -0.0, 1.0, -3.5, 0.1, 1e300, -1e-300, f64::MIN_POSITIVE, 5e-324, 2.2e-308, f64::MAX,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        let divisors = [
            (2.0f64, true), (4.0, true), (0.5, true), (-1024.0, true), (2f64.powi(1022), true), (2f64.powi(-1022), true),
            (2f64.powi(1023), false), (3.0, false), (0.0, false), (f64::INFINITY, false), (f64::MIN_POSITIVE / 2.0, false),
        ];
        for (d, folds) in divisors {
            let src = format!(
                "func @f(f64) -> f64 export {{\nblock0(x: f64):\n  k = fconst.f64 {}\n  r = fdiv x, k\n  return r\n}}",
                d.to_bits()
            );
            let ir = check(&src, f64s.map(|x| [Val::new(Type::F64, x.to_bits() as u128)]));
            assert_eq!(!ir.contains("fdiv"), folds, "{d}\n{ir}");
        }
        let f32s = [0.0f32, -0.0, 1.0, 0.1, 3e38, 1e-45, f32::MIN_POSITIVE, f32::INFINITY, f32::NAN];
        for (d, folds) in [(8.0f32, true), (-0.25, true), (2f32.powi(127), false), (2f32.powi(126), true), (6.0, false)] {
            let src = format!(
                "func @f(f32) -> f32 export {{\nblock0(x: f32):\n  k = fconst.f32 {}\n  r = fdiv x, k\n  return r\n}}",
                d.to_bits()
            );
            let ir = check(&src, f32s.map(|x| [Val::new(Type::F32, x.to_bits() as u128)]));
            assert_eq!(!ir.contains("fdiv"), folds, "{d}\n{ir}");
        }
    }

    #[test]
    fn boolean_selects_require_boolean_operands() {
        for (a, b, op) in [("one", "y", "bor"), ("zero", "y", "band"), ("y", "zero", "band"), ("y", "one", "bor")] {
            for (cond, arm, folds) in [("c", "y", true), ("raw", "y", false), ("c", "other", false)] {
                let src = format!(
                    "func @f(i8, i8) -> i8 export {{\nblock0(raw: i8, other: i8):\n  one = iconst.i8 1\n  zero = iconst.i8 0\n  \
                     shift = iconst.i8 7\n  c = ushr raw, shift\n  y = band other, one\n  r = select {cond}, {}, {}\n  return r\n}}",
                    if a == "y" { arm } else { a }, if b == "y" { arm } else { b }
                );
                let cases = [0, 1, 2, 127, 128, 255];
                let ir = check(&src, cases.into_iter().flat_map(|x| cases.map(move |y| [Val::new(Type::I8, x), Val::new(Type::I8, y)])));
                assert_eq!(!ir.contains("select"), folds, "{src}\n{ir}");
                if folds {
                    assert!(ir.contains(op), "{src}\n{ir}");
                }
            }
        }
    }

    #[test]
    fn overflow_flags_fold_only_for_proven_bounds() {
        let cases = [
            ("uadd", "band", 127, 128, true),
            ("uadd", "band", 128, 128, false),
            ("usub", "bor", 128, 127, true),
            ("usub", "bor", 64, 127, false),
            ("sadd", "band", 63, 64, true),
            ("sadd", "band", 127, 64, false),
            ("ssub", "band", 127, 127, true),
            ("ssub", "band", 255, 127, false),
        ];
        for (op, lhs, a, b, folds) in cases {
            let src = format!(
                "func @f(i8, i8) -> i8, i8 export {{\nblock0(x: i8, y: i8):\n  l = iconst.i8 {a}\n  h = iconst.i8 {b}\n  \
                 p = {lhs} x, l\n  q = band y, h\n  r, o = {op}_overflow p, q\n  return r, o\n}}"
            );
            let inputs = (0..=255).flat_map(|x| (0..=255).map(move |y| [Val::new(Type::I8, x), Val::new(Type::I8, y)]));
            let ir = check(&src, inputs);
            assert_eq!(!ir.contains("_overflow"), folds, "{src}\n{ir}");
        }
    }

    #[test]
    fn overflow_and_extension_folds_at_i128() {
        let values = [0, 1, i64::MAX as u64, 1 << 63, u64::MAX];
        for (ext, op) in [("sext", "sadd"), ("sext", "ssub"), ("uext", "uadd")] {
            let src = format!(
                "func @f(i64, i64) -> i128, i8 export {{\nblock0(x: i64, y: i64):\n  a = {ext}.i128 x\n  b = {ext}.i128 y\n  \
                 r, o = {op}_overflow a, b\n  return r, o\n}}"
            );
            let ir = check(&src, values.into_iter().flat_map(|x| values.map(move |y| [Val::u64(x), Val::u64(y)])));
            assert!(!ir.contains("_overflow"), "{src}\n{ir}");
        }
        for op in ["uadd", "sadd", "usub", "ssub"] {
            let src = format!(
                "func @f(i128) -> i128, i8 export {{\nblock0(x: i128):\n  one = iconst.i128 1\n  \
                 r, o = {op}_overflow x, one\n  return r, o\n}}"
            );
            let wide = [0, 1, i128::MAX as u128, i128::MIN as u128, u128::MAX];
            let ir = check(&src, wide.map(|x| [Val::new(Type::I128, x)]));
            assert!(ir.contains("_overflow"), "{src}\n{ir}");
        }
        for &cc in IntCC::ALL {
            for (a, b) in [("uext", "uext"), ("sext", "sext"), ("sext", "uext")] {
                let src = format!(
                    "func @f(i64, i64) -> i8 export {{\nblock0(x: i64, y: i64):\n  p = {a}.i128 x\n  q = {b}.i128 y\n  \
                     r = icmp {} p, q\n  return r\n}}",
                    cc.name()
                );
                let ir = check(&src, values.into_iter().flat_map(|x| values.map(move |y| [Val::u64(x), Val::u64(y)])));
                assert_eq!(!ir.contains("ext.i128"), a == b, "{src}\n{ir}");
            }
        }
        for op in ["band", "bor", "bxor"] {
            let src = format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = sext.i128 x\n  b = uext.i128 y\n  \
                 w = {op} a, b\n  r = trunc.i64 w\n  return r\n}}"
            );
            let ir = check(&src, values.into_iter().flat_map(|x| values.map(move |y| [Val::u64(x), Val::u64(y)])));
            assert!(!ir.contains("i128") && !ir.contains("trunc"), "{src}\n{ir}");
        }
    }

    /// Runs instcombine and DCE on `f` of `src`; every input must refine
    /// the original (`check_refines`). Returns the optimized IR.
    fn check_ord(src: &str, inputs: &[Vec<Val>]) -> String {
        let before = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let id = before.decls.func_by_name("f").unwrap();
        let mut after = before.clone();
        let f = after.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("instcombine", f, &cx);
        crate::run_pass("dce", f, &cx);
        let ir = f.to_string();
        verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{src}\n{ir}"));
        for args in inputs {
            let original = run_outcome(&before, id, args, 100);
            let optimized = run_outcome(&after, id, args, 100);
            assert!(original.result.is_ok(), "{args:?}\n{src}");
            if let Err(e) = forge_interp::check_refines(&original, &optimized) {
                panic!("{e}\n{args:?}\n{src}\n{ir}");
            }
        }
        ir
    }

    /// Two `Ordering`s of a lexicographic compare (`(a, b)` then `(c, d)`,
    /// the second only when `a == b`, Equal if also `c == d`) merged in a
    /// param `p`, tested twice: `cc p, k` and `p != 2` (the `None` niche of
    /// `Option<Ordering>`).
    fn ord_chain(t: &str, s1: bool, s2: bool, wrap: &str, cc: IntCC, k: i64) -> String {
        let (gt1, lt1) = if s1 { ("sgt", "slt") } else { ("ugt", "ult") };
        let (gt2, lt2) = if s2 { ("sgt", "slt") } else { ("ugt", "ult") };
        // The param's type, the first `Ordering` extended to it (an i8
        // compare difference), the second built at that width.
        let (pt, w1, o2) = match wrap {
            "" => ("i8", String::new(), "  o2 = isub g2, l2\n".to_string()),
            ext => (
                "i32",
                format!("  w1 = {ext}.i32 o1\n"),
                "  gw = uext.i32 g2\n  lw = uext.i32 l2\n  o2 = isub gw, lw\n".to_string(),
            ),
        };
        format!(
            "func @f({t}, {t}, {t}, {t}) -> i8 export {{\n\
             block0(a: {t}, b: {t}, c: {t}, d: {t}):\n\
             \x20 g1 = icmp {gt1} a, b\n  l1 = icmp {lt1} a, b\n  o1 = isub g1, l1\n{w1}\
             \x20 e = icmp ne a, b\n  brif e, block2({w}), block1\n\
             block1:\n  z = icmp eq c, d\n  brif z, block3, block4\n\
             block3:\n  zero = iconst.{pt} 0\n  jump block2(zero)\n\
             block4:\n  l2 = icmp {lt2} d, c\n  g2 = icmp {gt2} d, c\n  r2 = isub g2, l2\n  \
             g3 = icmp {lt2} c, d\n  l3 = icmp {gt2} c, d\n{o2}  jump block2(o2)\n\
             block2(p: {pt}):\n  k = iconst.{pt} {k}\n  r1 = icmp {cc} p, k\n  \
             two = iconst.{pt} 2\n  n = icmp ne p, two\n  one = iconst.i8 1\n  sh = ishl n, one\n  \
             r = bor r1, sh\n  return r\n}}\n",
            cc = cc.name(),
            w = if wrap.is_empty() { "o1" } else { "w1" }
        )
        // (`g2`/`l2` compare `c` with `d` through the swapped compares of
        // `d` with `c`; `r2`, `g3`, `l3` are dead.)
        .replace("  r2 = isub g2, l2\n  g3 = icmp", "  g3 = icmp")
    }

    #[test]
    fn ordering_param_tests_fold_into_compares_exhaustively() {
        let i8s: Vec<u128> = vec![0, 1, 0x7f, 0x80, 0xff];
        let i64s: Vec<u128> = vec![0, 1, i64::MAX as u128, i64::MIN as u64 as u128, u64::MAX as u128];
        let on = crate::options().threeway_fold;
        let mut folded = 0;
        for (t, ty, vals) in [("i8", Type::I8, &i8s), ("i64", Type::I64, &i64s)] {
            let mut inputs = Vec::new();
            for &a in vals {
                for &b in vals {
                    for &c in vals {
                        for &d in vals {
                            inputs.push([a, b, c, d].map(|x| Val::new(ty, x)).to_vec());
                        }
                    }
                }
            }
            for (s1, s2) in [(true, true), (false, false), (true, false)] {
                for wrap in ["", "sext", "uext"] {
                    for &cc in IntCC::ALL {
                        for k in [-1, 0, 1, 255] {
                            let src = ord_chain(t, s1, s2, wrap, cc, k);
                            let ir = check_ord(&src, &inputs);
                            if on {
                                assert!(!ir.contains("isub") && !ir.contains("block2(v"), "{src}\n{ir}");
                                folded += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(!on || folded == 2 * 3 * 3 * IntCC::ALL.len() * 4);
    }

    #[test]
    fn ordering_param_keeps_other_uses_and_float_compares() {
        let vals = [0u128, 1, 0x7f, 0x80, 0xff];
        let inputs: Vec<Vec<Val>> =
            vals.iter().flat_map(|&a| vals.map(|b| vec![Val::new(Type::I8, a), Val::new(Type::I8, b)])).collect();
        let base = |join: &str| {
            format!(
                "func @f(i8, i8) -> i8 export {{\nblock0(a: i8, b: i8):\n  g = icmp sgt a, b\n  l = icmp slt a, b\n  \
                 o = isub g, l\n  e = icmp ne a, b\n  brif e, block2(o), block1\nblock1:\n  g2 = icmp ugt b, a\n  \
                 l2 = icmp ult b, a\n  o2 = isub g2, l2\n  jump block2(o2)\nblock2(p: i8):\n{join}}}\n"
            )
        };
        // Folds: two tests, one constant, and a branch on the param.
        let ir = check_ord(
            &base("  z = iconst.i8 0\n  lt = icmp slt p, z\n  m = iconst.i8 254\n  n = icmp ne p, m\n  \
                   x = band lt, n\n  brif p, block3(x), block4\nblock3(y: i8):\n  return y\nblock4:\n  return z\n"),
            &inputs,
        );
        if crate::options().threeway_fold {
            assert!(!ir.contains("isub"), "{ir}");
        }
        // Not folded: the param itself is returned, added, or compared
        // with a non-constant.
        for join in [
            "  z = iconst.i8 0\n  lt = icmp slt p, z\n  r = bor lt, p\n  return r\n",
            "  return p\n",
            "  lt = icmp slt p, a\n  return lt\n",
        ] {
            let ir = check_ord(&base(join), &inputs);
            assert!(ir.contains("isub"), "{join}\n{ir}");
        }
        // Not an `Ordering`: a difference of float compares (unordered
        // NaN gives 0 although the operands differ).
        let src = "func @f(f64, f64) -> i8 export {\nblock0(a: f64, b: f64):\n  g = fcmp gt a, b\n  l = fcmp lt a, b\n  \
                   o = isub g, l\n  e = fcmp ne a, b\n  brif e, block2(o), block1\nblock1:\n  z0 = iconst.i8 0\n  \
                   jump block2(z0)\nblock2(p: i8):\n  z = iconst.i8 0\n  r = icmp eq p, z\n  return r\n}\n";
        let fs = [0.0f64, 1.0, -1.0, f64::NAN, f64::INFINITY];
        let finputs: Vec<Vec<Val>> = fs
            .iter()
            .flat_map(|&a| fs.map(|b| vec![Val::new(Type::F64, a.to_bits() as u128), Val::new(Type::F64, b.to_bits() as u128)]))
            .collect();
        let ir = check_ord(src, &finputs);
        assert!(ir.contains("fcmp gt") && ir.contains("isub"), "{ir}");
    }

    #[test]
    fn threeway_fold_by_env() {
        // The options are read once per process: again in a child with it set.
        const NAME: &str = "FORGE_NO_THREEWAY_FOLD";
        if std::env::var_os("FORGE_THREEWAY_FOLD_EXPECT").is_none() {
            for (val, on) in [("1", false), ("0", true), ("", true)] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "instcombine::tests::threeway_fold_by_env"])
                    .env_remove("FORGE_OPT_DISABLE")
                    .env(NAME, val)
                    .env("FORGE_THREEWAY_FOLD_EXPECT", if on { "1" } else { "0" })
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{val:?}: {out:?}");
            }
            return;
        }
        let on = std::env::var("FORGE_THREEWAY_FOLD_EXPECT").as_deref() == Ok("1");
        assert_eq!(crate::options().threeway_fold, on);
        let vals = [0u128, 1, 0x7f, 0x80, 0xff];
        let inputs: Vec<Vec<Val>> = vals
            .iter()
            .flat_map(|&a| vals.map(|b| [a, b, b, a].map(|x| Val::new(Type::I8, x)).to_vec()))
            .collect();
        let ir = check_ord(&ord_chain("i8", true, false, "sext", IntCC::Slt, 0), &inputs);
        assert_eq!(!ir.contains("isub"), on, "{ir}");
    }

    #[test]
    fn narrow_demanded_band_does_not_drop_both_zeroing_masks() {
        let src = r#"
func @f(i32, i32) -> i32 export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 65534
  v3 = band v0, v2
  v4 = band v1, v2
  v5 = band v3, v4
  v6 = iconst.i32 255
  v7 = band v5, v6
  return v7
}
"#;
        let inputs: Vec<Vec<Val>> = [0u128, 1, 2, 3, 255, 0x101]
            .into_iter()
            .flat_map(|a| [0u128, 1, 2, 3, 255, 0x101].into_iter().map(move |b| vec![Val::new(Type::I32, a), Val::new(Type::I32, b)]))
            .collect();
        let _ = check_ord(src, &inputs);
    }

    #[test]
    fn sub_and_xor_zero_and_ult_one_fold_unconditionally_but_ult_two_does_not() {
        use forge_interp::{check_refines, run_outcome};
        let vals = [0u128, 1, 2, 3, 127, 128, 254, 255];
        for (op, cc, rhs, should_drop_op) in [
            ("isub", "ult", 1u8, true),
            ("isub", "ule", 0u8, true),
            ("isub", "eq", 0u8, true),
            ("isub", "ne", 0u8, true),
            ("isub", "uge", 1u8, true),
            ("isub", "ugt", 0u8, true),
            ("bxor", "eq", 0u8, true),
            ("bxor", "ne", 0u8, true),
            // Negative soundness check: `(cap - len) < 2` wraps when `len > cap`
            // (e.g. cap = 0, len = 255 -> 0 - 255 = 1 < 2), so `isub` must stay.
            ("isub", "ult", 2u8, false),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(cap: i8, len: i8):
  diff = {op} cap, len
  k = iconst.i8 {rhs}
  r = icmp {cc} diff, k
  return r
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert_eq!(!ir.contains(op), should_drop_op, "{op} {cc} {rhs}:\n{ir}");
            for &a in &vals {
                for &b in &vals {
                    let args = [Val::new(Type::I8, a), Val::new(Type::I8, b)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn combines_signed_zero_to_nonneg_upper_bound_into_single_unsigned_cmp() {
        use forge_interp::{check_refines, run_outcome};
        // Positive: `(x >= 0) && (x < (w as i64))` where `w: u32 -> uext.i64` is non-negative.
        for (op, cc1, cc2, expected_cc) in [
            ("band", "sge", "slt", "ult"),
            ("band", "sge", "sle", "ule"),
            ("bor", "slt", "sge", "uge"),
            ("bor", "slt", "sgt", "ugt"),
        ] {
            let src = format!(r#"
func @f(i64, i32) -> i8 export {{
block0(x: i64, w32: i32):
  w = uext.i64 w32
  z = iconst.i64 0
  c1 = icmp {cc1} x, z
  c2 = icmp {cc2} x, w
  r = {op} c1, c2
  return r
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(ir.contains(&format!("icmp {expected_cc}")), "{ir}");
            assert!(!ir.contains(op), "{ir}");
            for x in [i64::MIN, -1, 0, 1, 5, 10, i64::MAX] {
                for w in [0u32, 1, 5, 10, u32::MAX] {
                    let args = [Val::i64(x), Val::new(Type::I32, w as u128)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }

        // Negative: arbitrary signed `n: i64` may be negative (`n = -1`, `x = 0`),
        // where `(0 >= 0) && (0 < -1)` is false, while `0 ult u64::MAX` is true!
        let neg = r#"
func @f(i64, i64) -> i8 export {
block0(x: i64, n: i64):
  z = iconst.i64 0
  c1 = icmp sge x, z
  c2 = icmp slt x, n
  r = band c1, c2
  return r
}
"#;
        let orig = parse_module(neg).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("band"), "must not fold with possibly negative n:\n{ir}");
        for x in [-1i64, 0, 1] {
            for n in [-1i64, 0, 1] {
                let args = [Val::i64(x), Val::i64(n)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn folds_dead_bit_packing_shift_or_add_and_rejects_overflowing_low_bits() {
        use forge_interp::{check_refines, run_outcome};
        // Positive: `((x << 16) | low) >> 16` and `((x << 16) + low) >> 16` where
        // `low` is zero-extended from i16 (`< 1 << 16`) fold directly to `x & 0xffff`
        // (or `x` when `x` already fits in 16 bits).
        for op in ["bor", "bxor", "iadd"] {
            let src = format!(r#"
func @f(i32, i16) -> i32 export {{
block0(x: i32, lo16: i16):
  lo = uext.i32 lo16
  k16 = iconst.i32 16
  hi = ishl x, k16
  packed = {op} hi, lo
  out = ushr packed, k16
  return out
}}
"#);
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(!ir.contains("ishl") && !ir.contains("ushr") && !ir.contains(op), "{op}:\n{ir}");
            assert!(ir.contains("band"), "{op}:\n{ir}");
            for x in [0u32, 1, 0x1234, 0xffff, 0x1234_5678, u32::MAX] {
                for lo in [0u16, 1, 0x7fff, u16::MAX] {
                    let args = [Val::new(Type::I32, x as u128), Val::new(Type::I16, lo as u128)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }

        // Positive with narrow `x: u16 -> uext.i32`: folds straight to `uext.i32 x` (no mask!).
        let narrow = r#"
func @f(i16, i16) -> i16 export {
block0(x16: i16, lo16: i16):
  x = uext.i32 x16
  lo = uext.i32 lo16
  k16 = iconst.i32 16
  hi = ishl x, k16
  packed = bor hi, lo
  out = ushr packed, k16
  res = trunc.i16 out
  return res
}
"#;
        let orig = parse_module(narrow).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("ishl") && !ir.contains("ushr") && !ir.contains("bor") && !ir.contains("band"), "{ir}");

        // Negative: `low` may have bit 16 set (`low = 0x10000`) -> must NOT fold!
        let neg = r#"
func @f(i32, i32) -> i32 export {
block0(x: i32, lo: i32):
  k16 = iconst.i32 16
  hi = ishl x, k16
  packed = bor hi, lo
  out = ushr packed, k16
  return out
}
"#;
        let orig = parse_module(neg).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("ushr"), "must keep shift when low bits can reach bit 16:\n{ir}");
        for x in [0u32, 1, 0x1234] {
            for lo in [0u32, 0xffff, 0x1_0000, u32::MAX] {
                let args = [Val::new(Type::I32, x as u128), Val::new(Type::I32, lo as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn combines_signed_nonneg_with_unsigned_and_widened_upper_bound_soundly() {
        use forge_interp::check_refines;
        // 1. `(x >=s 0) && (x <u n)` where `n = uext.i64(n32)` -> single `x ult n`,
        //    even when `x >=s 0` is shared by multiple `band` checks (neighbor row).
        let pos_ult = r#"
func @f(i64, i32, i32) -> i8 export {
block0(x: i64, w1_32: i32, w2_32: i32):
  w1 = uext.i64 w1_32
  w2 = uext.i64 w2_32
  z = iconst.i64 0
  ge = icmp sge x, z
  lt1 = icmp ult x, w1
  lt2 = icmp ult x, w2
  b1 = band ge, lt1
  b2 = band ge, lt2
  out = bor b1, b2
  return out
}
"#;
        let orig = parse_module(pos_ult).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("icmp sge"), "shared sge 0 should fold away:\n{ir}");
        for x in [i64::MIN, -1, 0, 1, 10, i64::MAX] {
            for (w1, w2) in [(0u32, 0u32), (1, 5), (u32::MAX, 10)] {
                let args = [Val::i64(x), Val::new(Type::I32, w1 as u128), Val::new(Type::I32, w2 as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // 2. `(x_i32 >=s 0) && (sext.i64(x_i32) <u uext.i64(w_u32))` -> single `ult`.
        let pos_sext = r#"
func @f(i32, i32) -> i8 export {
block0(x: i32, w32: i32):
  z = iconst.i32 0
  ge = icmp sge x, z
  x64 = sext.i64 x
  w64 = uext.i64 w32
  lt = icmp ult x64, w64
  out = band ge, lt
  return out
}
"#;
        let orig = parse_module(pos_sext).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("icmp sge") && ir.contains("icmp ult"), "{ir}");
        for x in [i32::MIN, -1, 0, 1, i32::MAX] {
            for w in [0u32, 1, i32::MAX as u32, (i32::MAX as u32) + 1, u32::MAX] {
                let args = [Val::new(Type::I32, x as u32 as u128), Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // 3. Negative soundness: `(x_i32 >=s 0) && (uext.i64(x_i32) <u uext.i64(w_u32))`
        //    must NOT fold because `w_u32` can exceed `i32::MAX` (e.g. `x = i32::MIN`, `w = 0x8000_0001`).
        let neg_uext = pos_sext.replace("sext.i64 x", "uext.i64 x");
        let orig = parse_module(&neg_uext).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("icmp sge"), "uext with w > i32::MAX must NOT fold:\n{ir}");
        for x in [i32::MIN, -1, 0, i32::MAX] {
            for w in [0u32, i32::MAX as u32, 0x8000_0000, 0x8000_0001, u32::MAX] {
                let args = [Val::new(Type::I32, x as u32 as u128), Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // 4. Negative soundness: arbitrary signed `n: i64` (`n = -1`, `i64::MIN`) must NOT fold!
        let neg_signed = r#"
func @f(i64, i64) -> i8 export {
block0(x: i64, n: i64):
  z = iconst.i64 0
  ge = icmp sge x, z
  lt = icmp ult x, n
  out = band ge, lt
  return out
}
"#;
        let orig = parse_module(neg_signed).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("icmp sge"), "unknown-sign n must NOT fold:\n{ir}");
        for x in [i64::MIN, -2, -1, 0, 1] {
            for n in [i64::MIN, -1, 0, 1] {
                let args = [Val::i64(x), Val::i64(n)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn narrow_float_loads_splits_i64_and_direct_bitcasts() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
func @f(i64, i64) -> f32 export {
block0(src: i64, dst: i64):
  w = load.i64 notrap src
  z = load.i32 notrap src+8
  lo = trunc.i32 w
  f0 = bitcast.f32 lo
  c32 = iconst.i64 32
  sh = ushr w, c32
  hi = trunc.i32 sh
  f1 = bitcast.f32 hi
  f2 = bitcast.f32 z
  s0 = fadd f0, f1
  s1 = fadd s0, f2
  return s1
}
func @drive(f32, f32, f32) -> f32 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(a: f32, b: f32, c: f32):
  p = stack_addr ss0
  q = stack_addr ss1
  store a, p
  store b, p+4
  store c, p+8
  r = call @f(p, q)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("bitcast"), "float bitcasts should disappear:\n{ir}");
        assert!(!ir.contains("load.i64") && !ir.contains("load.i32"), "int loads should become load.f32:\n{ir}");
        assert_eq!(ir.matches("load.f32").count(), 3, "expected 3 f32 loads:\n{ir}");
        let drive = orig.decls.func_by_name("drive").unwrap();
        for [a, b, c] in [[1.5f32, -2.25, 0.5], [0.0, -0.0, f32::INFINITY], [3.25, f32::NAN, 1.0]] {
            let args = [a, b, c].map(|x| Val::new(Type::F32, x.to_bits() as u128));
            check_refines(&run_outcome(&orig, drive, &args, 200), &run_outcome(&m, drive, &args, 200)).unwrap();
        }

        // Also handles load.i64 that still has a store copy (like set_listener slow path).
        let src_copy = r#"
func @f(i64, i64) -> f32 export {
block0(src: i64, dst: i64):
  w = load.i64 notrap src
  lo = trunc.i32 w
  f0 = bitcast.f32 lo
  c32 = iconst.i64 32
  sh = ushr w, c32
  hi = trunc.i32 sh
  f1 = bitcast.f32 hi
  store w, dst
  s = fadd f0, f1
  return s
}
"#;
        let orig_c = parse_module(src_copy).unwrap();
        let mut mc = orig_c.clone();
        let idc = mc.decls.func_by_name("f").unwrap();
        let cxc = PassCtx { decls: &mc.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], mc.bodies[idc.index()].as_mut().unwrap(), &cxc);
        verify_module(&mc).unwrap();
        let irc = forge_ir::print::function_to_string(mc.body(idc).unwrap(), Some(&mc.decls));
        assert!(!irc.contains("bitcast") && irc.contains("load.i64") && irc.matches("load.f32").count() == 2, "{irc}");
    }

    #[test]
    fn splat_reassembly_ignores_a_wider_extract() {
        use forge_interp::{check_refines, run_outcome};
        // A 64-bit lane of a 256-bit integer vector is a scalar; a splat of
        // it is a 128-bit vector. The equally wide 128-bit shape is only the
        // low half of the 256-bit value, so the splat is not that value even
        // when its halves are equal.
        let src = r#"
func @f(i16) -> v128 export {
block0(x: i16):
  w = splat.i16x16 x
  e = extractlane.f64x4 w, 0
  s = splat.f64x2 e
  return s
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("splat.f64x2"), "the splat must stay: a wide extract is not its source\n{ir}");
        for x in [0i16, 1, -1, 0x1234] {
            let args = [Val::new(Type::I16, x as u16 as u128)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn elides_vector_lane_reassembly_from_same_source() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
func @reassemble_i64x2(v128) -> v128 export {
block0(v: v128):
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  s = splat.i64x2 lo
  r = insertlane.i64x2 s, hi, 1
  return r
}
func @reassemble_bitcast_f64x2(v128) -> v128 export {
block0(v: v128):
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  flo = bitcast.f64 lo
  fhi = bitcast.f64 hi
  s = splat.f64x2 flo
  r = insertlane.f64x2 s, fhi, 1
  return r
}
func @reassemble_i32x4(v128) -> v128 export {
block0(v: v128):
  e0 = extractlane.i32x4 v, 0
  e1 = extractlane.i32x4 v, 1
  e2 = extractlane.i32x4 v, 2
  e3 = extractlane.i32x4 v, 3
  s = splat.i32x4 e0
  t1 = insertlane.i32x4 s, e1, 1
  t2 = insertlane.i32x4 t1, e2, 2
  t3 = insertlane.i32x4 t2, e3, 3
  return t3
}
func @swap_i64x2_kept(v128) -> v128 export {
block0(v: v128):
  lo = extractlane.i64x2 v, 0
  hi = extractlane.i64x2 v, 1
  s = splat.i64x2 hi
  r = insertlane.i64x2 s, lo, 1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for name in ["reassemble_i64x2", "reassemble_bitcast_f64x2", "reassemble_i32x4", "swap_i64x2_kept"] {
            let id = m.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        for name in ["reassemble_i64x2", "reassemble_bitcast_f64x2", "reassemble_i32x4"] {
            let id = m.decls.func_by_name(name).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(
                !ir.contains("extractlane") && !ir.contains("insertlane") && !ir.contains("splat"),
                "{name} should simplify to identity:\n{ir}"
            );
        }
        let swap_id = m.decls.func_by_name("swap_i64x2_kept").unwrap();
        let swap_ir = forge_ir::print::function_to_string(m.body(swap_id).unwrap(), Some(&m.decls));
        assert!(swap_ir.contains("insertlane"), "lane swap must NOT simplify to identity:\n{swap_ir}");
        for bits in [0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128, 0u128, u128::MAX] {
            let args = [Val::new(Type::V128, bits)];
            for name in ["reassemble_i64x2", "reassemble_bitcast_f64x2", "reassemble_i32x4", "swap_i64x2_kept"] {
                let id = orig.decls.func_by_name(name).unwrap();
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    /// Lane values at the signed and unsigned boundaries of `bits`-bit lanes.
    fn lane_edges(bits: u32) -> Vec<u128> {
        let m = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
        let smax = m >> 1;
        let mut v = vec![0, 1, 2, smax - 1, smax, smax + 1, smax + 2, m - 1, m, 0x5a5a_5a5a_5a5a_5a5a & m];
        v.dedup();
        v
    }

    /// Every pair of [`lane_edges`] values, equal ones included, packed
    /// into the lanes of `(a, b)` vector pairs.
    fn lane_pairs(bits: u32) -> Vec<[Val; 2]> {
        let edges = lane_edges(bits);
        let pairs: Vec<(u128, u128)> = edges.iter().flat_map(|&x| edges.iter().map(move |&y| (x, y))).collect();
        let lanes = (128 / bits) as usize;
        pairs
            .chunks(lanes)
            .map(|ch| {
                let (mut a, mut b) = (0u128, 0u128);
                for (i, &(x, y)) in ch.iter().enumerate() {
                    a |= x << (i as u32 * bits);
                    b |= y << (i as u32 * bits);
                }
                [Val::new(Type::V128, a), Val::new(Type::V128, b)]
            })
            .collect()
    }

    #[test]
    fn reducing_lane_differences_for_a_zero_test_needs_no_mask() {
        for (shape, bits) in [("i8x16", 8), ("i16x8", 16), ("i32x4", 32), ("i64x2", 64)] {
            let mut cases = lane_pairs(bits);
            let splat = Val::new(Type::V128, 0x55aa55aa55aa55aa55aa55aa55aa55aa);
            cases.push([splat, splat]);
            for bit in 0..128 {
                cases.push([Val::new(Type::V128, 0), Val::new(Type::V128, 1 << bit)]);
            }
            for cmp in ["eq", "ne"] {
                for args in ["r, z", "z, r"] {
                    let src = format!(
                        "func @f(v128, v128) -> i8 export {{
block0(a: v128, b: v128):
  m = vicmp.{shape} ne a, b
  r = vreduce_umax.{shape} m
  z = iconst.i{bits} 0
  t = icmp {cmp} {args}
  return t
}}"
                    );
                    let ir = check(&src, cases.iter().copied());
                    assert!(ir.contains("vbxor.") && !ir.contains("vicmp."), "{src}\n{ir}");
                }
            }
        }
    }

    #[test]
    fn lane_differences_against_zero_reduce_the_operand_directly() {
        for args in ["a, z", "z, a"] {
            let src = format!(
                "func @f(v128) -> i8 export {{
block0(a: v128):
  z = vconst 0, 0
  m = vicmp.i8x16 ne {args}
  r = vreduce_umax.i8x16 m
  k = iconst.i8 0
  t = icmp eq r, k
  return t
}}"
            );
            let ir = check(&src, lane_pairs(8).into_iter().map(|[a, _]| [a]));
            assert!(ir.contains("vreduce_umax.") && !ir.contains("vicmp.") && !ir.contains("vbxor."), "{src}\n{ir}");
        }
    }

    #[test]
    fn lane_differences_preserve_observable_mask_bits() {
        let src = "func @f(v128, v128) -> i8 export {
block0(a: v128, b: v128):
  m = vicmp.i8x16 ne a, b
  r = vreduce_umax.i8x16 m
  z = iconst.i8 0
  t = icmp ne r, z
  return t
}";
        for other in [
            src.replace("icmp.i8x16 ne", "icmp.i8x16 eq"),
            src.replace("iconst.i8 0", "iconst.i8 1"),
            src.replace("vreduce_umax", "vreduce_smax"),
            src.replace("icmp ne r", "icmp slt r"),
            src.replace("return t", "s = iadd r, t\n  return s"),
            src.replace("return t", "p = vreduce_iadd.i8x16 m\n  s = iadd p, t\n  return s"),
        ] {
            let ir = check(&other, lane_pairs(8));
            assert!(ir.contains("vicmp.") && !ir.contains("vbxor."), "{other}\n{ir}");
        }
    }

    #[test]
    fn a_masked_lane_equality_recovers_the_original_compare() {
        let src = "func @f(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  cmp = vicmp.i8x16 ult a, b
  k = vconst 0x0101010101010101, 0x0101010101010101
  t = vband.i8x16 k, cmp
  u = vband.i8x16 t, k
  r = vicmp.i8x16 eq u, k
  return r
}";
        for (src, expected) in [
            (src.to_owned(), 1),
            (src.replace("eq u, k", "eq k, t"), 1),
            (src.replace("eq u, k", "ne u, k"), 2),
            (src.replace("i8x16 eq", "i16x8 eq"), 2),
            (src.replace("0x0101010101010101,", "0,"), 2),
        ] {
            let ir = check(&src, lane_pairs(8));
            assert_eq!(ir.matches("vicmp.").count(), expected, "{src}\n{ir}");
        }
        let wide = "func @f(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  x = vconcat a, b
  y = vconcat b, a
  cmp = vicmp.i16x16 ne x, y
  one = iconst.i16 5
  k = splat.i16x16 one
  t = vband.i16x16 cmp, k
  r = vicmp.i16x16 eq k, t
  lo = vhalf.lo r
  return lo
}";
        let ir = check(wide, lane_pairs(16));
        assert_eq!(ir.matches("vicmp.").count(), 1, "{ir}");
        assert!(!ir.contains("vband."), "{ir}");
    }

    #[test]
    fn vselect_of_compare_is_min_max() {
        // Every predicate, both compare operand orders and both arm orders.
        for (shape, bits) in [("i8x16", 8), ("i16x8", 16), ("i32x4", 32), ("i64x2", 64)] {
            for cc in IntCC::ALL {
                for (x, y) in [("a", "b"), ("b", "a")] {
                    for (p, q) in [("a", "b"), ("b", "a")] {
                        let src = format!(
                            "func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  m = vicmp.{shape} {} {x}, {y}\n  r = vselect m, {p}, {q}\n  return r\n}}\n",
                            cc.name()
                        );
                        let ir = check(&src, lane_pairs(bits));
                        let folds = if matches!(cc, IntCC::Eq | IntCC::Ne) { bits < 32 } else { bits <= 32 };
                        assert_eq!(!ir.contains("vselect"), folds, "{src}\n{ir}");
                        if folds && !matches!(cc, IntCC::Eq | IntCC::Ne) {
                            let op = if (x, y) == (p, q) { *cc } else { cc.swap() };
                            let want = match op {
                                IntCC::Sgt | IntCC::Sge => "vsmax",
                                IntCC::Slt | IntCC::Sle => "vsmin",
                                IntCC::Ugt | IntCC::Uge => "vumax",
                                _ => "vumin",
                            };
                            assert!(ir.contains(&format!("{want}.{shape}")) && !ir.contains("vicmp"), "{src}\n{ir}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn equality_vselect_folds_only_zero_constants_in_pointer_lanes() {
        for shape in ["i32x4", "i64x2"] {
            for cc in ["eq", "ne"] {
                for k in [0, 47] {
                    let src = format!("func @f(v128) -> v128 export {{
block0(x: v128):
  y = vconst {k}, 0
  m = vicmp.{shape} {cc} x, y
  r = vselect m, y, x
  return r
}}");
                    let ir = check(&src, [0, 47, u128::MAX].map(|x| [Val::new(Type::V128, x)]));
                    assert_eq!(ir.contains("vselect"), k != 0, "{src}\n{ir}");
                }
            }
        }
    }

    #[test]
    fn vselect_of_wide_compare_is_min_max() {
        // `_mm256_max_epi32` as `simd_imax` writes it.
        let src = "func @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  w = vconcat a, b\n  z = vconcat b, a\n  m = vicmp.i32x8 sgt w, z\n  s = vselect m, w, z\n  lo = vhalf.lo s\n  hi = vhalf.hi s\n  r = vbxor.i32x4 lo, hi\n  return r\n}\n";
        let ir = check(src, lane_pairs(32));
        assert!(ir.contains("vsmax.i32x8") && !ir.contains("vselect"), "{ir}");
        // 64-bit lanes keep the compare.
        let ir = check(&src.replace("i32x8", "i64x4").replace("i32x4", "i64x2"), lane_pairs(64));
        assert!(ir.contains("vselect"), "{ir}");
    }

    #[test]
    fn vselect_of_inverted_mask_swaps_arms() {
        let src = "func @f(v128, v128, v128) -> v128 export {\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  r = vselect n, a, b\n  return r\n}\n";
        let k = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        let ir = check(src, [[Val::new(Type::V128, 0xaaaa_aaaa_aaaa_aaaa_5555_5555_5555_5555), Val::new(Type::V128, k), Val::new(Type::V128, !k)]]);
        assert!(ir.contains("vselect v0, v2, v1") && !ir.contains("vbnot"), "{ir}");
        // A compare under the inversion still becomes a min/max.
        let src = "func @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  m = vicmp.i16x8 ult a, b\n  n = vbnot.i16x8 m\n  r = vselect n, a, b\n  return r\n}\n";
        let ir = check(src, lane_pairs(16));
        assert!(ir.contains("vumax.i16x8") && !ir.contains("vselect"), "{ir}");
    }

    #[test]
    fn and_or_select_is_vselect() {
        // `vbslq_u8` as stdarch writes it, and the other operand orders.
        let masks = [
            0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaau128,
            0x5555_5555_5555_5555_5555_5555_5555_5555,
            0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f,
            0xf0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0,
            0xff00_ff00_ff00_ff00_00ff_00ff_00ff_00ff,
            0x8000_0000_0000_0001_0000_0000_0000_0000,
            0,
            u128::MAX,
        ];
        let k = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        let cases: Vec<[Val; 3]> = masks
            .iter()
            .flat_map(|&m| [(k, !k), (k, k.rotate_left(13)), (u128::MAX, 0)].map(|(a, b)| [m, a, b].map(|x| Val::new(Type::V128, x))))
            .collect();
        for (t1, t2, or) in [
            ("vband.i8x16 m, a", "vband.i8x16 b, n", "vbor.i8x16 t1, t2"),
            ("vband.i32x4 a, m", "vband.i32x4 n, b", "vbor.i32x4 t2, t1"),
            ("vband.i64x2 m, a", "vband.i16x8 n, b", "vbor.i8x16 t2, t1"),
        ] {
            let src = format!(
                "func @f(v128, v128, v128) -> v128 export {{\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  t1 = {t1}\n  t2 = {t2}\n  r = {or}\n  return r\n}}\n"
            );
            let ir = check(&src, cases.clone());
            assert!(ir.contains("vselect v0, v1, v2") && !ir.contains("vbor"), "{src}\n{ir}");
        }
        // An AND with another use stays.
        let src = "func @f(v128, v128, v128) -> v128 export {\nblock0(m: v128, a: v128, b: v128):\n  n = vbnot.i8x16 m\n  t1 = vband.i8x16 m, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, t1\n  return r\n}\n";
        let ir = check(src, cases.clone());
        assert!(!ir.contains("vselect"), "{ir}");
        // A hand-written blend of a compare is the min/max.
        let src = "func @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  m = vicmp.i32x4 sgt a, b\n  n = vbnot.i32x4 m\n  t1 = vband.i32x4 m, a\n  t2 = vband.i32x4 n, b\n  r = vbor.i32x4 t1, t2\n  return r\n}\n";
        let ir = check(src, lane_pairs(32));
        assert!(ir.contains("vsmax.i32x4") && !ir.contains("vbor"), "{ir}");
    }

    #[test]
    fn lane_reassembly_ignores_a_wider_extract() {
        use forge_interp::{check_refines, run_outcome};
        // extractlane.i64x4 of a 256-bit value reads the same bits as the
        // low v128 half, so a chain rebuilding an i64x2 from two of its
        // lanes rebuilds vhalf.lo(src), not src.
        let src = r#"
func @f(v128, v128) -> v128 export {
block0(v0: v128, v1: v128):
  w = vconcat v0, v1
  lo = extractlane.i64x4 w, 0
  hi = extractlane.i64x4 w, 1
  s = splat.i64x2 lo
  r = insertlane.i64x2 s, hi, 1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("insertlane.i64x2"), "the chain must stay: it is not the v256 source\n{ir}");
        for bits in [0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128, 0u128, u128::MAX] {
            let args = [Val::new(Type::V128, bits), Val::new(Type::V128, !bits)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn utof_narrows_to_stof_when_sign_bit_is_clear() {
        use forge_interp::{check_refines, run_outcome};

        let src = r#"
func @narrow(i64) -> f64 export {
block0(x: i64):
  m = iconst.i64 2147483647
  y = band x, m
  r = utof.f64 y
  return r
}
func @keep(i64) -> f64 export {
block0(x: i64):
  r = utof.f64 x
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        for name in ["narrow", "keep"] {
            let id = m.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        let narrow_id = m.decls.func_by_name("narrow").unwrap();
        let keep_id = m.decls.func_by_name("keep").unwrap();
        let narrow_ir = forge_ir::print::function_to_string(m.body(narrow_id).unwrap(), Some(&m.decls));
        let keep_ir = forge_ir::print::function_to_string(m.body(keep_id).unwrap(), Some(&m.decls));
        assert!(narrow_ir.contains("stof.f64") && !narrow_ir.contains("utof.f64"), "{narrow_ir}");
        assert!(keep_ir.contains("utof.f64"), "{keep_ir}");
        for x in [0u64, 1, 0x7fff_ffff, 0x8000_0000, u64::MAX] {
            let args = [Val::u64(x)];
            check_refines(&run_outcome(&orig, narrow_id, &args, 100), &run_outcome(&m, narrow_id, &args, 100)).unwrap();
            check_refines(&run_outcome(&orig, keep_id, &args, 100), &run_outcome(&m, keep_id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn opposite_scaled_offsets_require_matching_indices_and_shifts() {
        let src = r#"
func @offset(i64, i64, i64) -> i64 export {
block0(p: i64, i: i64, j: i64):
  scale = iconst.i64 3
  other = iconst.i64 2
  off = iconst.i64 -16
  neg = ineg.i64 i
  back = ishl neg, scale
  start = iadd p, back
  base = nonnull.i64 start
  forward = ishl i, scale
  index = iadd forward, off
  result = iadd base, index
  return result
}
"#;
        for (source, cancels) in [
            (src.to_owned(), true),
            (src.replace("ishl i, scale", "ishl j, scale"), false),
            (src.replace("ishl i, scale", "ishl i, other"), false),
        ] {
            let orig = parse_module(&source).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("offset").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(&["instcombine", "dce"], f, &cx);
            let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
            assert_eq!(!ir.contains("ishl"), cancels, "{ir}");
            verify_module(&m).unwrap();
            for i in [0, 1, 7, 1 << 63, u64::MAX] {
                let args = [Val::u64(9), Val::u64(i), Val::u64(13)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn shift_roundtrip_plus_low_mask_sets_bits() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128] {
            let w = ty.bits();
            for k in 1..w {
                let m = (1u128 << k) - 1;
                let mask_ir = if k < 64 {
                    format!("m = iconst.{ty} {m}")
                } else {
                    format!("lo = iconst.i64 -1\n  a = uext.i128 lo\n  hi = iconst.i128 {}\n  n = iconst.i128 64\n  b = ishl hi, n\n  m = bor a, b", m >> 64)
                };
                for args in ["s, m", "m, s"] {
                    let src = format!("func @f({ty}) -> {ty} export {{
block0(x: {ty}):
  k = iconst.{ty} {k}
  h = ushr x, k
  s = ishl h, k
  {mask_ir}
  r = iadd {args}
  return r
}}");
                    let cases = lane_edges(w).into_iter().chain([m - 1, m, m + 1]).map(|x| [Val::new(ty, x)]);
                    let ir = check(&src, cases);
                    assert!(ir.contains("bor") && !ir.contains("ushr") && !ir.contains("iadd"), "{ir}");
                }
                // Exhaust both small domains for every shift. For wider
                // words also exercise bit patterns across the sign bit.
                let mut x = 1u128;
                for i in 0..(1u128 << w.min(16)) {
                    x = if w <= 16 { i } else { mask(ty, x.wrapping_mul(6364136223846793005).wrapping_add(1)) };
                    assert_eq!(((x >> k) << k) + m, x | m);
                }
            }
        }
    }

    #[test]
    fn shift_roundtrip_requires_matching_shifts_and_mask() {
        for (op, k, m) in [("ushr", 2, 7), ("ushr", 3, 5), ("sshr", 2, 7)] {
            let src = format!("func @f(i32) -> i32 export {{
block0(x: i32):
  a = iconst.i32 {k}
  b = iconst.i32 3
  m = iconst.i32 {m}
  h = {op} x, a
  s = ishl h, b
  r = iadd s, m
  return r
}}");
            let ir = check(&src, [[Val::i32(-5)], [Val::i32(17)]]);
            assert!(!ir.contains("bor"), "{ir}");
        }
    }

    #[test]
    fn single_use_add_const_distributes_across_shift_left() {
        use forge_interp::{check_refines, run_outcome};

        let src = r#"
func @dist(i64) -> i64 export {
block0(j: i64):
  c1 = iconst.i64 1
  c3 = iconst.i64 3
  a = ishl j, c1
  b = iadd a, c1
  r = ishl b, c3
  return r
}
func @shared(i64) -> i64 export {
block0(j: i64):
  c1 = iconst.i64 1
  c3 = iconst.i64 3
  b = iadd j, c1
  s = ishl b, c3
  r = bxor s, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        for name in ["dist", "shared"] {
            let id = m.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        let dist_id = m.decls.func_by_name("dist").unwrap();
        let shared_id = m.decls.func_by_name("shared").unwrap();
        let dist_ir = forge_ir::print::function_to_string(m.body(dist_id).unwrap(), Some(&m.decls));
        let shared_ir = forge_ir::print::function_to_string(m.body(shared_id).unwrap(), Some(&m.decls));
        assert!(dist_ir.contains("iconst.i64 4") && dist_ir.contains("iconst.i64 8"), "{dist_ir}");
        assert!(!shared_ir.contains("iconst.i64 8"), "multi-use add must not distribute:\n{shared_ir}");
        for j in [0u64, 1, 7, u64::MAX >> 4, u64::MAX] {
            let args = [Val::u64(j)];
            check_refines(&run_outcome(&orig, dist_id, &args, 100), &run_outcome(&m, dist_id, &args, 100)).unwrap();
            check_refines(&run_outcome(&orig, shared_id, &args, 100), &run_outcome(&m, shared_id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn same_base_const_diff_folds_isub_and_eq_through_nonnull() {
        use forge_interp::{check_refines, run_outcome};

        let src = r#"
func @diff_nonnull(i64) -> i64 export {
block0(p: i64):
  nn0 = nonnull.i64 p
  c8 = iconst.i64 8
  c16 = iconst.i64 16
  a = iadd nn0, c8
  nn1 = nonnull.i64 a
  b = iadd c16, nn0
  r = isub b, nn1
  return r
}
func @eq_nonnull(i64) -> i8 export {
block0(p: i64):
  c8 = iconst.i64 8
  a = iadd p, c8
  nn = nonnull.i64 a
  b = iadd c8, p
  r = icmp eq b, nn
  return r
}
func @wrap32(i32) -> i32 export {
block0(p: i32):
  cm2 = iconst.i32 -2
  c2 = iconst.i32 2
  a = iadd p, cm2
  b = iadd p, c2
  r = isub a, b
  return r
}
func @dyn_cancel(i64, i64) -> i64 export {
block0(p: i64, x: i64):
  a = iadd p, x
  r = isub a, p
  return r
}
func @distinct_bases(i64, i64) -> i64 export {
block0(p: i64, q: i64):
  c8 = iconst.i64 8
  c16 = iconst.i64 16
  a = iadd p, c16
  b = iadd q, c8
  r = isub a, b
  return r
}
func @distinct_slots() -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0:
  a = stack_addr ss0+8
  b = stack_addr ss1+4
  r = isub a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        for name in ["diff_nonnull", "eq_nonnull", "wrap32", "dyn_cancel", "distinct_bases", "distinct_slots"] {
            let id = m.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();

        let ir_of = |name: &str| {
            let id = m.decls.func_by_name(name).unwrap();
            forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls))
        };
        let diff_ir = ir_of("diff_nonnull");
        assert!(diff_ir.contains("iconst.i64 8") && !diff_ir.contains("isub"), "{diff_ir}");
        let eq_ir = ir_of("eq_nonnull");
        assert!(eq_ir.contains("iconst.i8 1") && !eq_ir.contains("icmp"), "{eq_ir}");
        let wrap_ir = ir_of("wrap32");
        assert!(!wrap_ir.contains("isub"), "{wrap_ir}");
        let dyn_ir = ir_of("dyn_cancel");
        assert!(!dyn_ir.contains("isub") && !dyn_ir.contains("iadd"), "dynamic (p + x) - p must still fold to x:\n{dyn_ir}");
        let dist_ir = ir_of("distinct_bases");
        assert!(dist_ir.contains("isub"), "distinct bases must not fold:\n{dist_ir}");
        let slots_ir = ir_of("distinct_slots");
        assert!(slots_ir.contains("isub"), "distinct stack slots must not fold:\n{slots_ir}");

        let diff_id = m.decls.func_by_name("diff_nonnull").unwrap();
        let eq_id = m.decls.func_by_name("eq_nonnull").unwrap();
        let wrap_id = m.decls.func_by_name("wrap32").unwrap();
        let dyn_id = m.decls.func_by_name("dyn_cancel").unwrap();
        for p in [1u64, 8, 0x1000, u64::MAX - 8, u64::MAX] {
            let args = [Val::u64(p)];
            check_refines(&run_outcome(&orig, diff_id, &args, 100), &run_outcome(&m, diff_id, &args, 100)).unwrap();
            check_refines(&run_outcome(&orig, eq_id, &args, 100), &run_outcome(&m, eq_id, &args, 100)).unwrap();
            let dargs = [Val::u64(p), Val::u64(p.wrapping_mul(3))];
            check_refines(&run_outcome(&orig, dyn_id, &dargs, 100), &run_outcome(&m, dyn_id, &dargs, 100)).unwrap();
        }
        for p in [0u32, 1, 2, 0x7fff_ffff, u32::MAX - 1, u32::MAX] {
            let args = [Val::new(Type::I32, u128::from(p))];
            check_refines(&run_outcome(&orig, wrap_id, &args, 100), &run_outcome(&m, wrap_id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn trunc_ushr_peels_packed_high_and_low_fields() {
        use forge_interp::{check_refines, run_outcome};
        let orig = parse_module(
            r#"
func @unpack_field0(i16, i16, i16) -> i16 export {
block0(a: i16, b: i16, c: i16):
  a64 = uext.i64 a
  b64 = uext.i64 b
  c64 = uext.i64 c
  k16 = iconst.i64 16
  k48 = iconst.i64 48
  b_hi = ishl b64, k16
  ab = bor a64, b_hi
  ab_sh = ishl ab, k16
  c_hi = ishl c64, k48
  packed = bor ab_sh, c_hi
  shifted = ushr packed, k16
  out = trunc.i16 shifted
  return out
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("unpack_field0").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("ushr") && !ir.contains("bor") && !ir.contains("ishl"), "expected direct return of a:\n{ir}");
        for (a, b, c) in [(0u16, 0u16, 0u16), (0x1234, 0x5678, 0x9abc), (u16::MAX, 1, u16::MAX)] {
            let args = [Val::i16(a as i16), Val::i16(b as i16), Val::i16(c as i16)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn rejoined_handles_peeled_high_byte_of_shifted_u32() {
        use forge_interp::{check_refines, run_outcome};
        let orig = parse_module(
            r#"
func @rejoin_u32(i32) -> i64 export {
block0(x: i32):
  x64 = uext.i64 x
  k8 = iconst.i64 8
  sh = ishl x64, k8
  lo32 = trunc.i32 sh
  lo = uext.i64 lo32
  k32 = iconst.i64 32
  hi_sh = ushr sh, k32
  hi8 = trunc.i8 hi_sh
  hi64 = uext.i64 hi8
  hi = ishl hi64, k32
  joined = bor lo, hi
  res = ushr joined, k8
  return res
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rejoin_u32").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce", "instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("bor") && !ir.contains("ishl") && !ir.contains("ushr"), "expected collapse to uext.i64(x):\n{ir}");
        for x in [0u32, 1, 0x1234_5678, 0x8000_0001, u32::MAX] {
            let args = [Val::i32(x as i32)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn brif_select_clamped_tag_folds_to_direct_cmp() {
        use forge_interp::{check_refines, run_outcome};
        let orig = parse_module(
            r#"
func @check_tag(i64) -> i64 export {
block0(tag: i64):
  km3 = iconst.i64 -3
  x = iadd tag, km3
  k2 = iconst.i64 2
  gt = icmp ugt x, k2
  k1 = iconst.i64 1
  clamped = select gt, k1, x
  brif clamped, block1, block2
block1:
  r0 = iconst.i64 0
  return r0
block2:
  r1 = iconst.i64 1
  return r1
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("check_tag").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("select") && ir.contains("icmp ne") && ir.contains("iconst.i64 3"), "expected direct `icmp ne tag, 3`:\n{ir}");
        for tag in [0u64, 1, 2, 3, 4, 5, 6, u64::MAX] {
            let args = [Val::u64(tag)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn implied_negated_select_and_nested_select_cond_fold() {
        use forge_interp::{check_refines, run_outcome};
        let orig = parse_module(
            r#"
func @range_step(i32, i32, i32, i64) -> i64 export {
block0(x: i32, lo: i32, hi: i32, half: i64):
  gt1 = icmp ugt x, hi
  one8 = iconst.i8 1
  le = bxor gt1, one8
  gt2 = icmp ugt x, hi
  z8 = iconst.i8 0
  s1 = select gt2, le, z8
  lt = icmp ult x, lo
  s2 = select lt, le, s1
  z64 = iconst.i64 0
  r = select s2, z64, half
  return r
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("range_step").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce", "instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("bxor"), "expected `select(gt2, bxor(gt1, 1), 0) -> 0` and `select(bxor(gt1, 1), ...)` flip:\n{ir}");
        assert_eq!(ir.matches("select ").count(), 2, "expected 2 direct flag-fusable selects:\n{ir}");
        for lo in [0u32, 10] {
            for hi in [lo, lo + 5] {
                for x in [0u32, lo.saturating_sub(1), lo, lo + 2, hi, hi + 1, u32::MAX] {
                    let args = [Val::i32(x as i32), Val::i32(lo as i32), Val::i32(hi as i32), Val::u64(77)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn iadd_select_zero_distributes_and_overflow_band_one_folds() {
        use forge_interp::{check_refines, run_outcome};
        let orig = parse_module(
            r#"
func @step(i64, i64, i32, i32, i32) -> i64, i8 export {
block0(base: i64, half: i64, x: i32, lo: i32, hi: i32):
  z = iconst.i64 0
  lt = icmp ult x, lo
  gt = icmp ugt x, hi
  s1 = select gt, z, half
  s2 = select lt, half, s1
  next = iadd base, s2
  one = iconst.i32 1
  sum, ov = uadd_overflow x, one
  m1 = iconst.i8 1
  ov_masked = band ov, m1
  return next, ov_masked
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("step").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("band "), "expected uadd_overflow flag `band ov, 1` to fold:\n{ir}");
        assert!(!ir.contains("iconst.i64 0"), "expected `base + select(..., 0, half)` to distribute away 0:\n{ir}");
        for (x, lo, hi) in [(0u32, 5u32, 10u32), (5, 5, 10), (7, 5, 10), (10, 5, 10), (11, 5, 10), (u32::MAX, 5, 10)] {
            let args = [Val::u64(100), Val::u64(25), Val::i32(x as i32), Val::i32(lo as i32), Val::i32(hi as i32)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn simplify_dead_param_bitfields_drops_dead_high_bits_and_keeps_live() {
        use forge_interp::{check_refines, run_outcome};
        let dead_ir = parse_module(
            r#"
func @dead_hi(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  jump block1(n, z)
block1(i: i32, st: i32):
  flag = trunc.i8 st
  brif flag, block3, block2
block2:
  k1 = iconst.i32 1
  ni, ov = uadd_overflow i, k1
  ov32 = uext.i32 ov
  hi_mask = iconst.i32 -256
  kept = band st, hi_mask
  nst = bor kept, ov32
  jump block1(ni, nst)
block3:
  return i
}
"#,
        )
        .unwrap();
        verify_module(&dead_ir).unwrap();
        let mut opt = dead_ir.clone();
        let id = opt.decls.func_by_name("dead_hi").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce", "compact"], opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        let ir = forge_ir::print::function_to_string(opt.body(id).unwrap(), Some(&opt.decls));
        assert!(!ir.contains("bor ") && !ir.contains("band "), "expected dead high-bit RMW removed:\n{ir}");
        for n in [u32::MAX - 2, u32::MAX - 1, u32::MAX] {
            let args = [Val::i32(n as i32)];
            check_refines(&run_outcome(&dead_ir, id, &args, 1000), &run_outcome(&opt, id, &args, 1000)).unwrap();
        }

        // Negative: high bits are returned via `st` so `band` + `bor` must stay.
        let live_ir = parse_module(
            r#"
func @live_hi(i32, i32) -> i32 export {
block0(n: i32, init: i32):
  jump block1(n, init)
block1(i: i32, st: i32):
  flag = trunc.i8 st
  brif flag, block3, block2
block2:
  k1 = iconst.i32 1
  ni, ov = uadd_overflow i, k1
  ov32 = uext.i32 ov
  hi_mask = iconst.i32 -256
  kept = band st, hi_mask
  nst = bor kept, ov32
  jump block1(ni, nst)
block3:
  return st
}
"#,
        )
        .unwrap();
        verify_module(&live_ir).unwrap();
        let mut opt_live = live_ir.clone();
        let id_live = opt_live.decls.func_by_name("live_hi").unwrap();
        let cx_live = PassCtx { decls: &opt_live.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce"], opt_live.bodies[id_live.index()].as_mut().unwrap(), &cx_live);
        verify_module(&opt_live).unwrap();
        let ir_live = forge_ir::print::function_to_string(opt_live.body(id_live).unwrap(), Some(&opt_live.decls));
        assert!(ir_live.contains("bor "), "live high bits must keep bor:\n{ir_live}");
        let args = [Val::i32((u32::MAX - 1) as i32), Val::i32(0x1234_5600)];
        check_refines(&run_outcome(&live_ir, id_live, &args, 1000), &run_outcome(&opt_live, id_live, &args, 1000)).unwrap();
    }

    #[test]
    fn select_conditional_add_and_distribute_reach_fixpoint() {
        let cases = [
            // Single-use conditional accumulation: settles in at most 1 round.
            r#"
func @cond_acc(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  s = iadd x, y
  r = select c, x, s
  return r
}
"#,
            // Single-level x + select(c, 0, y) without existing x + y: settles immediately.
            r#"
func @add_sel_zero(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  z = iconst.i64 0
  s = select c, z, y
  r = iadd x, s
  return r
}
"#,
            // Shared midpoint reuse: settles without flipping back to conditional accumulation.
            r#"
func @shared_mid(i8, i64, i64) -> i64, i64 export {
block0(c: i8, base: i64, half: i64):
  mid = iadd base, half
  z = iconst.i64 0
  s = select c, z, half
  next = iadd base, s
  return mid, next
}
"#,
            // Double subtraction rules: a - (a - y) => y and c1 - (c2 - y) => y + (c1 - c2).
            r#"
func @sub_cancel_var(i64, i64) -> i64 export {
block0(a: i64, y: i64):
  d = isub a, y
  r = isub a, d
  return r
}
"#,
            r#"
func @sub_cancel_const(i64) -> i64 export {
block0(y: i64):
  c1 = iconst.i64 8
  c2 = iconst.i64 8
  d = isub c1, y
  r = isub c2, d
  return r
}
"#,
            r#"
func @sub_diff_const(i64) -> i64 export {
block0(y: i64):
  c1 = iconst.i64 16
  c2 = iconst.i64 8
  d = isub c2, y
  r = isub c1, d
  return r
}
"#,
            // Two-level select distribution: sum has 2 uses so settles in 1 round.
            r#"
func @two_level(i8, i8, i64, i64) -> i64 export {
block0(c1: i8, c2: i8, base: i64, half: i64):
  z = iconst.i64 0
  s1 = select c2, z, half
  s2 = select c1, half, s1
  r = iadd base, s2
  return r
}
"#,
        ];
        for src in cases {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.defined_funcs().next().unwrap().0;
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let mut results = [false; 6];
            for slot in &mut results {
                *slot = crate::run_pass("instcombine", m.bodies[id.index()].as_mut().unwrap(), &cx);
            }
            verify_module(&m).unwrap();
            assert!(
                results[2..].iter().all(|&ch| !ch),
                "instcombine failed to settle on:\n{src}\nresults={results:?}\nfinal:\n{}",
                m.body(id).unwrap()
            );
        }
    }

    #[test]
    fn isub_nested_subtraction_simplifies_and_refines() {
        use forge_interp::{Val, check_refines, run_outcome};
        let src = r#"
func @cancel_var(i64, i64) -> i64 export {
block0(a: i64, y: i64):
  d = isub a, y
  r = isub a, d
  return r
}
func @cancel_const(i64) -> i64 export {
block0(y: i64):
  c1 = iconst.i64 8
  c2 = iconst.i64 8
  d = isub c1, y
  r = isub c2, d
  return r
}
func @diff_const(i64) -> i64 export {
block0(y: i64):
  c1 = iconst.i64 16
  c2 = iconst.i64 8
  d = isub c2, y
  r = isub c1, d
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        for id in [
            m.decls.func_by_name("cancel_var").unwrap(),
            m.decls.func_by_name("cancel_const").unwrap(),
            m.decls.func_by_name("diff_const").unwrap(),
        ] {
            crate::run_pass("instcombine", m.bodies[id.index()].as_mut().unwrap(), &cx);
            crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        let cv = m.decls.func_by_name("cancel_var").unwrap();
        let cc = m.decls.func_by_name("cancel_const").unwrap();
        let dc = m.decls.func_by_name("diff_const").unwrap();
        assert!(!forge_ir::print::function_to_string(m.body(cv).unwrap(), None).contains("isub"));
        assert!(!forge_ir::print::function_to_string(m.body(cc).unwrap(), None).contains("isub"));
        let dc_txt = forge_ir::print::function_to_string(m.body(dc).unwrap(), None);
        assert!(dc_txt.contains("iadd") && !dc_txt.contains("isub"), "{dc_txt}");
        for y in [0i64, 1, 7, 8, -3, i64::MAX, i64::MIN] {
            check_refines(&run_outcome(&orig, cv, &[Val::i64(42), Val::i64(y)], 100), &run_outcome(&m, cv, &[Val::i64(42), Val::i64(y)], 100)).unwrap();
            check_refines(&run_outcome(&orig, cc, &[Val::i64(y)], 100), &run_outcome(&m, cc, &[Val::i64(y)], 100)).unwrap();
            check_refines(&run_outcome(&orig, dc, &[Val::i64(y)], 100), &run_outcome(&m, dc, &[Val::i64(y)], 100)).unwrap();
        }
    }

    #[test]
    fn demanded_band_peels_disjoint_mask_for_trunc_and_rejoin() {
        let src = r#"
func @extract_packed(i64, i32) -> i32 export {
block0(old: i64, val: i32):
  v64 = uext.i64 val
  c8 = iconst.i64 8
  sh = ishl v64, c8
  m1 = iconst.i64 -1099511627521
  p = band old, m1
  q = bor p, sh
  m2 = iconst.i64 -256
  r = band q, m2
  lo32 = trunc.i32 r
  lo64 = uext.i64 lo32
  c24 = iconst.i32 24
  hi_sh = ushr val, c24
  hi8 = trunc.i8 hi_sh
  hi64 = uext.i64 hi8
  c32 = iconst.i64 32
  hi_pos = ishl hi64, c32
  joined = bor lo64, hi_pos
  back = ushr joined, c8
  res = trunc.i32 back
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("extract_packed").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        for _ in 0..3 {
            crate::run_pass("instcombine", m.bodies[id.index()].as_mut().unwrap(), &cx);
            crate::run_pass("dce", m.bodies[id.index()].as_mut().unwrap(), &cx);
        }
        verify_module(&m).unwrap();
        let txt = forge_ir::print::function_to_string(m.body(id).unwrap(), None);
        assert!(!txt.contains("band") && !txt.contains("bor") && !txt.contains("ishl"), "expected collapse to val:
{txt}");
        for old in [0i64, -1, 0x1234_5678_9abc_def0] {
            for val in [0i32, 1, -1, 0x1234_5678, i32::MIN, i32::MAX] {
                let args = [Val::i64(old), Val::i32(val)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn brif_multi_use_iadd_keeps_direct_branch_on_result() {
        let src = r#"
func @countdown(i64, i64) -> i64 export {
block0(ptr: i64, x: i64):
  km1 = iconst.i64 -1
  dec = iadd x, km1
  store notrap dec, ptr
  brif dec, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r0 = iconst.i64 0
  return r0
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("countdown").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), None);
        assert!(!ir.contains("icmp ne"), "multi-use decrement should keep direct brif for flag reuse:\n{ir}");
    }

    #[test]
    fn const_powi_expands_small_exponents_matching_compiler_rt() {
        fn ref_powidf2(mut a: f64, mut b: i32) -> f64 {
            let recip = b < 0;
            let mut r = 1.0f64;
            loop {
                if b & 1 != 0 {
                    r *= a;
                }
                b /= 2;
                if b == 0 {
                    break;
                }
                a *= a;
            }
            if recip { 1.0 / r } else { r }
        }
        fn ref_powisf2(mut a: f32, mut b: i32) -> f32 {
            let recip = b < 0;
            let mut r = 1.0f32;
            loop {
                if b & 1 != 0 {
                    r *= a;
                }
                b /= 2;
                if b == 0 {
                    break;
                }
                a *= a;
            }
            if recip { 1.0 / r } else { r }
        }

        let inputs_f64 = [
            0.0f64,
            -0.0,
            1.0,
            -1.0,
            1.5,
            -2.5,
            1e-200,
            1e200,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_1234),
        ];
        for k in [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 16] {
            let src = format!(
                "decl @__powidf2(f64, i32) -> f64 import\nfunc @f(f64) -> f64 export {{\nblock0(x: f64):\n  k = iconst.i32 {k}\n  r = call @__powidf2(x, k)\n  return r\n}}"
            );
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(!ir.contains("__powidf2"), "k={k} should inline:\n{ir}");
            for &x in &inputs_f64 {
                let got = forge_interp::Interpreter::new(&m).call(id, &[Val::f64(x)]).unwrap()[0].as_f64();
                let want = ref_powidf2(x, k);
                if want.is_nan() {
                    assert!(got.is_nan(), "k={k}, x={x}: expected NaN, got {got}");
                    if k == 1 {
                        assert_eq!(got.to_bits(), x.to_bits(), "k=1 should preserve NaN payload bits");
                    }
                } else {
                    assert_eq!(got.to_bits(), want.to_bits(), "k={k}, x={x}: got {got} vs want {want}");
                }
            }
        }

        for k in [-2, 0, 2, 3] {
            let src = format!(
                "decl @__powisf2(f32, i32) -> f32 import\nfunc @f(f32) -> f32 export {{\nblock0(x: f32):\n  k = iconst.i32 {k}\n  r = call @__powisf2(x, k)\n  return r\n}}"
            );
            let mut m = parse_module(&src).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(!ir.contains("__powisf2"), "f32 k={k}:\n{ir}");
            for x in [0.0f32, -0.0, 1.5, -2.5, f32::INFINITY, f32::NAN] {
                let got = forge_interp::Interpreter::new(&m).call(id, &[Val::f32(x)]).unwrap()[0].as_f32();
                let want = ref_powisf2(x, k);
                if want.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), want.to_bits(), "f32 k={k}, x={x}");
                }
            }
        }

        // Exponents exceeding op budget / range stay calls.
        for k in [15, -15, 17, i32::MIN] {
            let src = format!(
                "decl @__powidf2(f64, i32) -> f64 import\nfunc @f(f64) -> f64 export {{\nblock0(x: f64):\n  k = iconst.i32 {k}\n  r = call @__powidf2(x, k)\n  return r\n}}"
            );
            let mut m = parse_module(&src).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert!(ir.contains("__powidf2"), "k={k} should stay a call:\n{ir}");
        }

        // Dynamic exponent stays a call.
        let dyn_src = "decl @__powidf2(f64, i32) -> f64 import\nfunc @f(f64, i32) -> f64 export {\nblock0(x: f64, k: i32):\n  r = call @__powidf2(x, k)\n  return r\n}";
        let mut m = parse_module(dyn_src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("__powidf2"), "dynamic exponent should stay a call:\n{ir}");

        // Invoking call immediately before `invoke` stays a call.
        let inv_src = r#"
decl @__powidf2(f64, i32) -> f64 import
func @f(f64) -> f64 export {
block0(x: f64):
  k = iconst.i32 2
  r = call @__powidf2(x, k)
  invoke block1, unwind block2
block1:
  return r
block2:
  _lp = landingpad
  trap 0
}
"#;
        let mut m = parse_module(inv_src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(ir.contains("__powidf2"), "invoking call should not be rewritten:\n{ir}");
    }

    #[test]
    fn narrow_demanded_drops_dead_prior_value_on_complete_byte_overwrite() {
        // Complete 4-byte overwrite of `old` (as emitted by SROA when packing RGBA bytes).
        let src = r#"
func @pack_rgba(i32, i8, i8, i8, i8) -> i32 export {
block0(old: i32, r: i8, g: i8, b: i8, a: i8):
  r32 = uext.i32 r
  g32 = uext.i32 g
  b32 = uext.i32 b
  a32 = uext.i32 a
  c8 = iconst.i32 8
  c16 = iconst.i32 16
  c24 = iconst.i32 24
  m0 = iconst.i32 0xffffff00
  m1 = iconst.i32 0xffff00ff
  m2 = iconst.i32 0xff00ffff
  m3 = iconst.i32 0x00ffffff
  gs = ishl g32, c8
  blue_shifted = ishl b32, c16
  as_ = ishl a32, c24
  t0 = band old, m0
  v1 = bor t0, r32
  t1 = band v1, m1
  v2 = bor t1, gs
  t2 = band v2, m2
  v3 = bor t2, blue_shifted
  t3 = band v3, m3
  v4 = bor t3, as_
  return v4
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("pack_rgba").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), None);
        assert!(!ir.contains("band"), "complete 4-byte overwrite should drop all masks and `old`:\n{ir}");
        for old in [0i32, -1, 0x1234_5678] {
            let args = [Val::i32(old), Val::new(Type::I8, 0x11), Val::new(Type::I8, 0x22), Val::new(Type::I8, 0x33), Val::new(Type::I8, 0x44)];
            forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }

        // Partial 3-byte overwrite must keep byte 3 of `old`.
        let partial_src = r#"
func @pack_rgb(i32, i8, i8, i8) -> i32 export {
block0(old: i32, r: i8, g: i8, b: i8):
  r32 = uext.i32 r
  g32 = uext.i32 g
  b32 = uext.i32 b
  c8 = iconst.i32 8
  c16 = iconst.i32 16
  m0 = iconst.i32 0xffffff00
  m1 = iconst.i32 0xffff00ff
  m2 = iconst.i32 0xff00ffff
  gs = ishl g32, c8
  blue_shifted = ishl b32, c16
  t0 = band old, m0
  v1 = bor t0, r32
  t1 = band v1, m1
  v2 = bor t1, gs
  t2 = band v2, m2
  v3 = bor t2, blue_shifted
  return v3
}
"#;
        let orig_p = parse_module(partial_src).unwrap();
        let mut mp = orig_p.clone();
        let idp = mp.decls.func_by_name("pack_rgb").unwrap();
        let cxp = PassCtx { decls: &mp.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], mp.bodies[idp.index()].as_mut().unwrap(), &cxp);
        verify_module(&mp).unwrap();
        for old in [0i32, -1, 0x7a00_0000, 0x1234_5678] {
            let args = [Val::i32(old), Val::new(Type::I8, 0xaa), Val::new(Type::I8, 0xbb), Val::new(Type::I8, 0xcc)];
            forge_interp::check_refines(&run_outcome(&orig_p, idp, &args, 100), &run_outcome(&mp, idp, &args, 100)).unwrap();
        }
    }

    #[test]
    fn non_stack_memcpy_preserves_memop_only_on_x86_64_and_memmove_stays_scalar() {
        for len in [16u64, 24, 32, 48, 64] {
            let src = format!(r#"
func @copy(i64, i64) export {{
block0(dst: i64, src: i64):
  n = iconst.i64 {len}
  memcpy dst, src, n
  return
}}
"#);
            // On x86-64, constant-length `memcpy >= 16` stays `MemOp` for SSE2 `movups` lowering.
            let mut mx = parse_module(&src).unwrap();
            mx.decls.x86_64 = true;
            let cxx = PassCtx { decls: &mx.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], mx.bodies[0].as_mut().unwrap(), &cxx);
            verify_module(&mx).unwrap();
            let ir_x86 = forge_ir::print::function_to_string(mx.bodies[0].as_ref().unwrap(), None);
            assert!(ir_x86.contains("memcpy"), "len={len} should stay MemOp on x86-64:\n{ir_x86}");

            // On AArch64, `memcpy` 16..=64 expands to scalar chunks (matching main's lowering).
            let mut ma = parse_module(&src).unwrap();
            ma.decls.aarch64 = true;
            let cxa = PassCtx { decls: &ma.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["instcombine", "dce"], ma.bodies[0].as_mut().unwrap(), &cxa);
            verify_module(&ma).unwrap();
            let ir_a64 = forge_ir::print::function_to_string(ma.bodies[0].as_ref().unwrap(), None);
            assert!(!ir_a64.contains("memcpy"), "len={len} should expand on AArch64:\n{ir_a64}");
            assert!(ir_a64.contains("load.i64"), "len={len} should expand to scalar i64 loads on AArch64:\n{ir_a64}");
            assert!(!ir_a64.contains("v128"), "len={len} must not emit v128 on AArch64:\n{ir_a64}");
        }

        // Non-stack `memmove` of 16..=64 bytes stays on scalar `i64` chunks on both
        // x86-64 and AArch64 so small shift registers remain promotable to GPRs.
        for len in [16u64, 24, 32, 48, 64] {
            let mv_src = format!(r#"
func @mv(i64, i64) export {{
block0(dst: i64, src: i64):
  n = iconst.i64 {len}
  memmove dst, src, n
  return
}}
"#);
            for (is_x86, label) in [(true, "x86-64"), (false, "aarch64")] {
                let mut mv_m = parse_module(&mv_src).unwrap();
                mv_m.decls.x86_64 = is_x86;
                mv_m.decls.aarch64 = !is_x86;
                let cx = PassCtx { decls: &mv_m.decls, level: crate::OptLevel::O2, attrs: None };
                crate::run_passes(&["instcombine", "dce"], mv_m.bodies[0].as_mut().unwrap(), &cx);
                verify_module(&mv_m).unwrap();
                let mv_ir = forge_ir::print::function_to_string(mv_m.bodies[0].as_ref().unwrap(), None);
                assert!(!mv_ir.contains("memmove"), "len={len} on {label} should expand:\n{mv_ir}");
                assert!(mv_ir.contains("load.i64"), "len={len} on {label} should use scalar i64 chunks:\n{mv_ir}");
                assert!(!mv_ir.contains("v128"), "len={len} on {label} must not emit v128 for memmove:\n{mv_ir}");
            }
        }

        // On ptr_32 (e.g. wasm32 without baseline SIMD), neither `memcpy` nor `memmove`
        // keeps `MemOp` or emits `v128`.
        let p32_src = r#"
func @copy32(i32, i32) export {
block0(dst: i32, src: i32):
  n = iconst.i32 32
  memcpy dst, src, n
  memmove dst, src, n
  return
}
"#;
        let mut p32_m = parse_module(p32_src).unwrap();
        p32_m.decls.ptr_32 = true;
        p32_m.bodies[0].as_mut().unwrap().ptr_32 = true;
        let cx32 = PassCtx { decls: &p32_m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], p32_m.bodies[0].as_mut().unwrap(), &cx32);
        verify_module(&p32_m).unwrap();
        let p32_ir = forge_ir::print::function_to_string(p32_m.bodies[0].as_ref().unwrap(), None);
        assert!(!p32_ir.contains("memcpy") && !p32_ir.contains("memmove"), "ptr_32 should expand both:\n{p32_ir}");
        assert!(!p32_ir.contains("v128"), "ptr_32 must not emit v128:\n{p32_ir}");
    }

    #[test]
    fn udiv_urem_bound_propagation_eliminates_redundant_mod_and_narrows_magic() {
        // 1. Dominating `icmp ule year, 9999` proves `year / 100 <= 99`,
        //    so `(year / 100) % 100 == year / 100` and `year / 100` narrows to 32-bit imul+shr.
        let guarded = r#"
func @fmt_guarded(i64) -> i64, i64, i64 export {
block0(year: i64):
  lim = iconst.i64 9999
  ok = icmp ule year, lim
  brif ok, block1, block2
block1:
  k100 = iconst.i64 100
  k10 = iconst.i64 10
  hi = udiv year, k100
  lo = urem year, k100
  hi_mod = urem hi, k100
  hi_tens = udiv hi_mod, k10
  return hi_mod, lo, hi_tens
block2:
  z = iconst.i64 0
  return z, z, z
}
"#;
        let orig = parse_module(guarded).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("fmt_guarded").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "cse", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), None);
        assert!(!ir.contains("umulhi"), "bounded year formatting must not use umulhi:\n{ir}");
        assert!(!ir.contains("urem"), "urem must fold or lower:\n{ir}");
        // Only 3 imuls remain: `year / 100` (i32), `hi * 100` for `lo`, and `hi / 10` (i32).
        let imul_count = m.body(id).unwrap().layout_insts().filter(|&(_, i)| {
            matches!(*m.body(id).unwrap().inst(i), InstData::Binary { op: BinaryOp::Imul, .. })
        }).count();
        assert_eq!(imul_count, 3, "redundant (year/100)%100 should be eliminated:\n{ir}");
        for y in [0u64, 1, 99, 100, 1999, 2026, 9998, 9999, 10000, 12345, u64::MAX] {
            let args = [Val::u64(y)];
            forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }

        // 2. Chained `urem x, 10000` -> `udiv y, 100` -> `urem q, 100`:
        //    bound survives strength-reduction of both `urem` and `udiv`.
        let chained = r#"
func @fmt_urem(i64) -> i64, i64 export {
block0(raw: i64):
  k10000 = iconst.i64 10000
  k100 = iconst.i64 100
  y = urem raw, k10000
  q = udiv y, k100
  q_mod = urem q, k100
  return q, q_mod
}
"#;
        let orig2 = parse_module(chained).unwrap();
        let mut m2 = orig2.clone();
        let id2 = m2.decls.func_by_name("fmt_urem").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "cse", "dce"], m2.bodies[id2.index()].as_mut().unwrap(), &cx2);
        verify_module(&m2).unwrap();
        let f2 = m2.body(id2).unwrap();
        let ir2 = forge_ir::print::function_to_string(f2, None);
        // `q` and `q_mod` must return the exact same SSA value.
        let ret_args: Vec<Value> = f2.layout_insts().find_map(|(_, i)| match *f2.inst(i) {
            InstData::Return { args } => Some(f2.list(args).to_vec()),
            _ => None,
        }).unwrap();
        assert_eq!(ret_args[0], ret_args[1], "q % 100 must fold to q:\n{ir2}");
        for x in [0u64, 99, 100, 9999, 10000, 123456789, u64::MAX] {
            let args = [Val::u64(x)];
            forge_interp::check_refines(&run_outcome(&orig2, id2, &args, 100), &run_outcome(&m2, id2, &args, 100)).unwrap();
        }

        // 3. Modular range check `(year - 1) <= 9998` and signed `0 <= year && year <= 9999`.
        let signed_and_range = r#"
func @fmt_signed(i64) -> i64 export {
block0(year: i64):
  z = iconst.i64 0
  c0 = icmp sge year, z
  brif c0, block1, block3
block1:
  lim = iconst.i64 9999
  c1 = icmp sle year, lim
  brif c1, block2, block3
block2:
  k100 = iconst.i64 100
  q = sdiv year, k100
  r = srem q, k100
  return r
block3:
  return z
}
func @fmt_range(i64) -> i64 export {
block0(year: i64):
  one = iconst.i64 1
  off = isub year, one
  span = iconst.i64 9998
  ok = icmp ule off, span
  brif ok, block1, block2
block1:
  k100 = iconst.i64 100
  q = udiv year, k100
  r = urem q, k100
  return r
block2:
  z = iconst.i64 0
  return z
}
"#;
        let orig3 = parse_module(signed_and_range).unwrap();
        let mut m3 = orig3.clone();
        let cx3 = PassCtx { decls: &m3.decls, level: crate::OptLevel::O2, attrs: None };
        for name in ["fmt_signed", "fmt_range"] {
            let id3 = m3.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "cse", "dce"], m3.bodies[id3.index()].as_mut().unwrap(), &cx3);
            let ir3 = forge_ir::print::function_to_string(m3.body(id3).unwrap(), None);
            assert!(!ir3.contains("umulhi") && !ir3.contains("smulhi"), "{name} must not use wide mulhi:\n{ir3}");
            let imuls = m3.body(id3).unwrap().layout_insts().filter(|&(_, i)| {
                matches!(*m3.body(id3).unwrap().inst(i), InstData::Binary { op: BinaryOp::Imul, .. })
            }).count();
            assert_eq!(imuls, 1, "{name} should eliminate redundant % 100:\n{ir3}");
            for y in [i64::MIN, -100, -1, 0, 1, 99, 100, 2026, 9999, 10000, i64::MAX] {
                let args = [Val::i64(y)];
                forge_interp::check_refines(&run_outcome(&orig3, id3, &args, 100), &run_outcome(&m3, id3, &args, 100)).unwrap();
            }
        }
        verify_module(&m3).unwrap();

        // 4. Dividend bounded by `u32::MAX` (too large for low_product) narrows to 32-bit `umulhi.i32`.
        let narrow32 = r#"
func @div_u32_in_i64(i64) -> i64 export {
block0(x: i64):
  lim = iconst.i64 1000000000
  ok = icmp ule x, lim
  brif ok, block1, block2
block1:
  k100 = iconst.i64 100
  q = udiv x, k100
  return q
block2:
  z = iconst.i64 0
  return z
}
"#;
        let orig4 = parse_module(narrow32).unwrap();
        let mut m4 = orig4.clone();
        let id4 = m4.decls.func_by_name("div_u32_in_i64").unwrap();
        let cx4 = PassCtx { decls: &m4.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "cse", "dce"], m4.bodies[id4.index()].as_mut().unwrap(), &cx4);
        verify_module(&m4).unwrap();
        let f4 = m4.body(id4).unwrap();
        let ir4 = forge_ir::print::function_to_string(f4, None);
        let has_umulhi64 = f4.layout_insts().any(|(_, i)| {
            matches!(*f4.inst(i), InstData::Binary { op: BinaryOp::Umulhi, args: [a, _] } if f4.value_type(a) == Type::I64)
        });
        assert!(!has_umulhi64, "u32-bounded i64 division should narrow to i32 magic:\n{ir4}");
        for x in [0u64, 99, 100, 123_456_789, 1_000_000_000, 1_000_000_001, u64::MAX] {
            let args = [Val::u64(x)];
            forge_interp::check_refines(&run_outcome(&orig4, id4, &args, 100), &run_outcome(&m4, id4, &args, 100)).unwrap();
        }
    }

    #[test]
    fn udiv_urem_bound_edge_cases_and_branch_isolation() {
        // 1. Boundary conditions: max == d - 1 folds; max == d does NOT;
        //    max == 2*d - 1 uses compare/select; max == 2*d does NOT; d == 1; d == 0 traps.
        let edges = r#"
func @max_lt_d(i64) -> i64, i64 export {
block0(x: i64):
  lim = iconst.i64 99
  ok = icmp ule x, lim
  brif ok, block1, block2
block1:
  d = iconst.i64 100
  q = udiv x, d
  r = urem x, d
  return q, r
block2:
  z = iconst.i64 0
  return z, z
}
func @max_eq_d(i64) -> i64, i64 export {
block0(x: i64):
  lim = iconst.i64 100
  ok = icmp ule x, lim
  brif ok, block1, block2
block1:
  d = iconst.i64 100
  q = udiv x, d
  r = urem x, d
  return q, r
block2:
  z = iconst.i64 0
  return z, z
}
func @max_2d_minus_1(i64) -> i64, i64 export {
block0(x: i64):
  lim = iconst.i64 199
  ok = icmp ule x, lim
  brif ok, block1, block2
block1:
  d = iconst.i64 100
  q = udiv x, d
  r = urem x, d
  return q, r
block2:
  z = iconst.i64 0
  return z, z
}
func @max_2d(i64) -> i64, i64 export {
block0(x: i64):
  lim = iconst.i64 200
  ok = icmp ule x, lim
  brif ok, block1, block2
block1:
  d = iconst.i64 100
  q = udiv x, d
  r = urem x, d
  return q, r
block2:
  z = iconst.i64 0
  return z, z
}
func @div_zero_and_one(i64, i8) -> i64, i64 export {
block0(x: i64, c: i8):
  lim = iconst.i64 50
  ok = icmp ule x, lim
  brif ok, block1, block3
block1:
  brif c, block2, block3
block2:
  z = iconst.i64 0
  q0 = udiv x, z
  r0 = urem x, z
  return q0, r0
block3:
  one = iconst.i64 1
  q1 = udiv x, one
  r1 = urem x, one
  return q1, r1
}
func @no_else_leak(i64) -> i64, i64 export {
block0(x: i64):
  lim = iconst.i64 99
  ok = icmp ule x, lim
  brif ok, block1, block2
block1:
  d1 = iconst.i64 100
  q1 = udiv x, d1
  r1 = urem x, d1
  return q1, r1
block2:
  d2 = iconst.i64 100
  q2 = udiv x, d2
  r2 = urem x, d2
  return q2, r2
}
func @sle_without_nonneg(i64) -> i64, i64 export {
block0(x: i64):
  lim = iconst.i64 99
  ok = icmp sle x, lim
  brif ok, block1, block2
block1:
  d = iconst.i64 100
  q = udiv x, d
  r = urem x, d
  return q, r
block2:
  z = iconst.i64 0
  return z, z
}
"#;
        let orig = parse_module(edges).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "cse", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();

        // max == d - 1 must have 0 imuls and 0 udivs.
        let id_lt = m.decls.func_by_name("max_lt_d").unwrap();
        let ir_lt = forge_ir::print::function_to_string(m.body(id_lt).unwrap(), None);
        assert!(!ir_lt.contains("imul") && !ir_lt.contains("udiv") && !ir_lt.contains("urem"), "{ir_lt}");

        // max == 2*d - 1 must have 0 imuls (compare + select only).
        let id_2dm1 = m.decls.func_by_name("max_2d_minus_1").unwrap();
        let ir_2dm1 = forge_ir::print::function_to_string(m.body(id_2dm1).unwrap(), None);
        assert!(!ir_2dm1.contains("imul") && !ir_2dm1.contains("umulhi"), "{ir_2dm1}");

        // Exhaustive boundary verification via interpreter refinement.
        for name in ["max_lt_d", "max_eq_d", "max_2d_minus_1", "max_2d", "no_else_leak", "sle_without_nonneg"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [0u64, 1, 98, 99, 100, 101, 198, 199, 200, 201, 12345, i64::MAX as u64, (i64::MIN as u64), u64::MAX - 1, u64::MAX] {
                let args = [Val::u64(x)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
            }
        }

        // Division by zero must still trap even when dividend is bounded.
        let id_z = m.decls.func_by_name("div_zero_and_one").unwrap();
        assert_eq!(run_outcome(&m, id_z, &[Val::u64(10), Val::i8(1)], 100).result, Err(forge_interp::Trap::DivByZero));
        assert_eq!(run_outcome(&m, id_z, &[Val::u64(10), Val::i8(0)], 100).result, Ok(vec![Val::u64(10), Val::u64(0)]));
        assert_eq!(run_outcome(&m, id_z, &[Val::u64(u64::MAX), Val::i8(0)], 100).result, Ok(vec![Val::u64(u64::MAX), Val::u64(0)]));
    }

    #[test]
    fn shift_right_then_left_folds_to_mask_on_all_widths() {
        for (ty_name, w, amts) in [
            ("i8", 8u32, &[1u32, 3, 7][..]),
            ("i16", 16, &[1, 5, 15]),
            ("i32", 32, &[1, 8, 31]),
            ("i64", 64, &[1, 16, 63]),
            ("i128", 128, &[1, 16, 63]),
        ] {
            for rshift in ["ushr", "sshr"] {
                for &amt in amts {
                    // Also test unreduced shift amount (amt + w) on the right shift.
                    for r_amt in [amt, amt + w] {
                        let src = format!(
                            "func @f({ty_name}) -> {ty_name} export {{
block0(x: {ty_name}):
  k1 = iconst.{ty_name} {r_amt}
  k2 = iconst.{ty_name} {amt}
  r = {rshift} x, k1
  y = ishl r, k2
  return y
}}"
                        );
                        let orig = parse_module(&src).unwrap();
                        let mut m = orig.clone();
                        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
                        crate::run_passes(&["instcombine", "dce"], m.bodies[0].as_mut().unwrap(), &cx);
                        verify_module(&m).unwrap();
                        let ir = forge_ir::print::function_to_string(m.bodies[0].as_ref().unwrap(), None);
                        assert!(ir.contains("band") && !ir.contains("ishl") && !ir.contains(rshift), "{ty_name} {rshift} {r_amt}/{amt}:\n{ir}");
                        let id = m.decls.func_by_name("f").unwrap();
                        let samples: &[u128] = &[0, 1, 0x7f, 0x80, 0xaa, 0xffff, 0x1234_5678_9abc_def0, u128::MAX];
                        for &s in samples {
                            let val = match w {
                                8 => Val::i8(s as i8),
                                16 => Val::i16(s as i16),
                                32 => Val::i32(s as i32),
                                64 => Val::u64(s as u64),
                                128 => Val::new(Type::I128, s),
                                _ => unreachable!(),
                            };
                            forge_interp::check_refines(&run_outcome(&orig, id, &[val], 100), &run_outcome(&m, id, &[val], 100))
                                .unwrap_or_else(|e| panic!("{ty_name} {rshift} {r_amt}/{amt} x={s:#x}: {e}"));
                        }
                    }
                }
            }
        }

        // i128 with amt >= 64 cannot fit in sign-extended imm64: must stay valid without panicking.
        let wide128 = "func @f(i128) -> i128 export {
block0(x: i128):
  k = iconst.i128 127
  r = ushr x, k
  y = ishl r, k
  return y
}";
        let mut m128 = parse_module(wide128).unwrap();
        let cx = PassCtx { decls: &m128.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m128.bodies[0].as_mut().unwrap(), &cx);
        verify_module(&m128).unwrap();
    }

    #[test]
    fn select_of_compares_combines_range_checks() {
        let src = "func @in_upper(i8) -> i8 export {
block0(c: i8):
  lo = iconst.i8 65
  hi = iconst.i8 90
  z = iconst.i8 0
  ge = icmp uge c, lo
  le = icmp ule c, hi
  r = select ge, le, z
  return r
}
func @out_upper(i8) -> i8 export {
block0(c: i8):
  lo = iconst.i8 65
  hi = iconst.i8 90
  one = iconst.i8 1
  lt = icmp ult c, lo
  gt = icmp ugt c, hi
  r = select lt, one, gt
  return r
}";
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        for name in ["in_upper", "out_upper"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let icmps = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Icmp { .. })).count();
            let selects = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Select { .. })).count();
            assert_eq!((icmps, selects), (1, 0), "{name}:\n{f}");
            for c in 0u8..=255 {
                let args = [Val::i8(c as i8)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap_or_else(|e| panic!("{name} c={c}: {e}"));
            }
        }
    }

    #[test]
    fn shared_shift_sum_distributes_and_canonicalizes_address_uses() {
        use forge_interp::check_refines;
        let src = r#"
func @f(i64) -> i64 export {
block0(x: i64):
  ss0 = slot 1024 align 8
  base = stack_addr ss0
  one = iconst.i64 1
  sum = iadd x, one
  three = iconst.i64 3
  five = iconst.i64 5
  s3 = ishl sum, three
  s5 = ishl sum, five
  p0 = iadd base, s3
  p1 = iadd base, s5
  store x, base+8
  v0 = load.i64 notrap p0
  v1 = load.i64 notrap p1
  r = bxor v0, v1
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        let mut load_offsets: Vec<i32> = Vec::new();
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Load { addr, offset, .. } = *f.inst(i) {
                    let a = f.resolve(addr);
                    // The clean form leaves `base + (x << k)` as the address
                    // and folds `c << k` into the load displacement.
                    if f.value_inst(a).is_some_and(|di| matches!(f.inst(di), InstData::Binary { op: BinaryOp::Iadd, .. })) {
                        load_offsets.push(offset);
                    }
                }
            }
        }
        load_offsets.sort();
        assert_eq!(load_offsets, vec![8, 32], "expected distributed constants in load offsets:\n{f}");
        for x in (0u64..=7).chain([u64::MAX]) {
            let args = [Val::u64(x)];
            let before = run_outcome(&orig, id, &args, 20000);
            assert!(before.result.is_ok(), "original trapped x={x}: {before:?}");
            let after = run_outcome(&m, id, &args, 20000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} x={x}\n{f}"));
        }
    }

    #[test]
    fn aliased_dead_sum_is_not_rewritten_as_a_shift_source() {
        use forge_interp::check_refines;
        let src = r#"
func @f(i64) -> i64 export {
block0(x: i64):
  ss0 = slot 1024 align 8
  base = stack_addr ss0
  one = iconst.i64 1
  sum = iadd x, one
  three = iconst.i64 3
  five = iconst.i64 5
  s3 = ishl sum, three
  s5 = ishl sum, five
  p0 = iadd base, s3
  p1 = iadd base, s5
  store x, base+8
  v0 = load.i64 notrap p0
  v1 = load.i64 notrap p1
  r = bxor v0, v1
  return r
}
"#;
        let mut orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        let f0 = orig.bodies[id.index()].as_mut().unwrap();
        let sum_inst = f0
            .layout_insts()
            .find_map(|(_, i)| match *f0.inst(i) {
                InstData::Binary { op: BinaryOp::Iadd, args: [_, b] } if iconst_of(f0, f0.resolve(b)).is_some() => Some(i),
                _ => None,
            })
            .expect("sum iadd");
        let sumv = f0.first_result(sum_inst);
        let xv = f0.block_params(f0.layout[0])[0];
        f0.replace_uses(sumv, xv);
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("iconst.i64 8") && !ir.contains("iconst.i64 32"), "aliased dead sum was rewritten:\n{ir}");
        for x in [0u64, 1, 7] {
            let args = [Val::u64(x)];
            let before = run_outcome(&orig, id, &args, 20000);
            assert!(before.result.is_ok(), "aliased original trapped x={x}: {before:?}");
            let after = run_outcome(&m, id, &args, 20000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} x={x}\n{ir}"));
        }
    }

    #[test]
    fn shared_shift_sum_without_address_users_is_left_unchanged() {
        let src = r#"
func @f(i64) -> i64 export {
block0(x: i64):
  c = iconst.i64 13
  sum = iadd x, c
  three = iconst.i64 3
  five = iconst.i64 5
  s3 = ishl sum, three
  s5 = ishl sum, five
  r = bxor s3, s5
  return r
}
"#;
        let ns = [0u64, 1, 7, 1 << 63, u64::MAX - 1, u64::MAX, 0x1234_5678_9abc_def0];
        let ir = check(src, ns.map(|x| [Val::u64(x)]));
        assert_eq!(ir.matches(" = ishl ").count(), 2, "{ir}");
        assert!(!ir.contains("iconst.i64 104") && !ir.contains("iconst.i64 416"), "non-address uses must stay unexpanded:\n{ir}");
    }

    #[test]
    fn shared_shift_sum_with_non_shift_use_is_left_unchanged() {
        let src = r#"
func @f(i64) -> i64 export {
block0(x: i64):
  ss0 = slot 1024 align 8
  base = stack_addr ss0
  c = iconst.i64 1
  sum = iadd x, c
  three = iconst.i64 3
  five = iconst.i64 5
  s3 = ishl sum, three
  s5 = ishl sum, five
  p0 = iadd base, s3
  p1 = iadd base, s5
  store x, base+8
  v0 = load.i64 notrap p0
  v1 = load.i64 notrap p1
  r = bxor v0, v1
  extra = iadd r, sum
  return extra
}
"#;
        let ir = check(src, [0u64, 1, 7, u64::MAX].map(|x| [Val::u64(x)]));
        assert_eq!(ir.matches(" = ishl ").count(), 2, "{ir}");
        assert!(!ir.contains("iconst.i64 8") && !ir.contains("iconst.i64 32"), "mixed use must stay unexpanded:\n{ir}");
    }

    #[test]
    fn shared_shift_sum_used_as_shift_amount_is_left_unchanged() {
        let src = r#"
func @f(i64) -> i64 export {
block0(x: i64):
  ss0 = slot 1024 align 8
  base = stack_addr ss0
  c = iconst.i64 1
  sum = iadd x, c
  three = iconst.i64 3
  five = iconst.i64 5
  s3 = ishl sum, three
  s5 = ishl sum, five
  p0 = iadd base, s3
  p1 = iadd base, s5
  store x, base+8
  v0 = load.i64 notrap p0
  v1 = load.i64 notrap p1
  r = bxor v0, v1
  q = ishl r, sum
  return q
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_passes(&["instcombine"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(ir.matches(" = ishl ").count(), 3, "{ir}");
        assert!(!ir.contains("iconst.i64 8") && !ir.contains("iconst.i64 32"), "shift-amount use must stay unexpanded:\n{ir}");
    }

    #[test]
    fn repeated_vector_masks_are_idempotent_in_either_order() {
        let args = [
            Val::v256(0, u128::MAX),
            Val::v256(0x0123456789abcdef, 0xabcdef01234567),
            Val::v256(u128::MAX, 1),
        ];
        for op in ["vband", "vbor"] {
            for pair in ["x, y", "y, x"] {
                for (outer, expected) in [("t, x", 1), ("x, t", 1), ("t, z", 2)] {
                    let src = format!("func @f(v256, v256, v256) -> v256 export {{
block0(x: v256, y: v256, z: v256):
  t = {op}.i64x4 {pair}
  r = {op}.i8x32 {outer}
  return r
}}");
                    let ir = check(&src, [args]);
                    assert_eq!(ir.matches(op).count(), expected, "{ir}");
                }
            }
        }
    }

    #[test]
    fn masks_after_logical_vector_shifts_use_the_shift_lane_width() {
        for (shift, counts, mask, keep_mask, keep_shift) in [
            ("vushr.i8x16", 0x0404040404040404u64, 0x0f0f0f0f0f0f0f0fu64, false, true),
            ("vushr.i8x16", 0x0404040404040404, 0xf0f0f0f0f0f0f0f0, false, false),
            ("vushr.i8x16", 0x0404040404040404, 0x0f0f0f0f0f0f0f07, true, true),
            ("vsshr.i8x16", 0x0404040404040404, 0x0f0f0f0f0f0f0f0f, true, true),
            // Counts 20 and 16 shift i16 lanes by 4 and 0 respectively.
            ("vishl.i16x8", 0x0014001000040008, 0xfff0fffffff0ff00, false, true),
            ("vishl.i16x8", 0x0014001000040008, 0xfff0fffefff0ff00, true, true),
        ] {
            let src = format!("func @f(v128) -> v128 export {{
block0(x: v128):
  counts = vconst {counts}, {counts}
  mask = vconst {mask}, {mask}
  shifted = {shift} x, counts
  r = vband.i8x16 mask, shifted
  return r
}}");
            let ir = check(&src, [0, u128::MAX, 0x80ffc349003fa171].map(|bits| [Val::new(Type::V128, bits)]));
            assert_eq!(ir.contains("vband"), keep_mask, "{src}\n{ir}");
            assert_eq!(ir.contains(shift), keep_shift, "{src}\n{ir}");
        }
    }

    #[test]
    fn instcombine_drops_redundant_const_insertlane_and_folds_bijective_shuffle() {
        let src = r#"func @redundant_ins(i32) -> v128 export {
block0(x: i32):
  z = vconst 0, 0
  v0 = insertlane.i32x4 z, x, 0
  c0 = iconst.i32 0
  v1 = insertlane.i32x4 v0, c0, 1
  v2 = insertlane.i32x4 v1, c0, 2
  v3 = insertlane.i32x4 v2, c0, 3
  return v3
}

func @bijective_shuf(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  sa = shuffle a, a, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  sb = shuffle b, b, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  r = viadd.i32x4 sa, sb
  return r
}

func @non_bijective_shuf(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  sa = shuffle a, a, [0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15]
  sb = shuffle b, b, [0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15]
  r = viadd.i32x4 sa, sb
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        let f_ins = m.body(m.decls.func_by_name("redundant_ins").unwrap()).unwrap();
        let ins_cnt = f_ins.layout_insts().filter(|&(_, i)| matches!(*f_ins.inst(i), InstData::InsertLane { .. })).count();
        assert_eq!(ins_cnt, 1, "redundant zero inserts should be eliminated:\n{f_ins}");

        let f_bij = m.body(m.decls.func_by_name("bijective_shuf").unwrap()).unwrap();
        let shuf_bij = f_bij.layout_insts().filter(|&(_, i)| matches!(*f_bij.inst(i), InstData::Shuffle { .. })).count();
        assert_eq!(shuf_bij, 1, "bijective shuffles should pull out of viadd:\n{f_bij}");

        let f_non = m.body(m.decls.func_by_name("non_bijective_shuf").unwrap()).unwrap();
        let shuf_non = f_non.layout_insts().filter(|&(_, i)| matches!(*f_non.inst(i), InstData::Shuffle { .. })).count();
        assert_eq!(shuf_non, 2, "non-bijective shuffle must not be pulled out:\n{f_non}");
    }

    #[test]
    fn instcombine_folds_vbitrev_of_vconst() {
        let bytes = [
            0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x80, 0x7f, 0xff, 0x00, 0x55, 0xaa, 0x37,
        ];
        let x = u128::from_le_bytes(bytes);
        let want = u128::from_le_bytes(std::array::from_fn(|i| bytes[i].reverse_bits()));
        let src = format!(
            "func @f() -> v128 export {{\nblock0:\n  c = vconst {:#x}, {:#x}\n  r = vbitrev.i8x16 c\n  return r\n}}\n",
            x as u64,
            (x >> 64) as u64
        );
        let before = parse_module(&src).unwrap();
        verify_module(&before).unwrap();
        let id = before.decls.func_by_name("f").unwrap();
        let mut after = before.clone();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        let f = after.bodies[id.index()].as_mut().unwrap();
        assert!(crate::run_pass("instcombine", f, &cx), "expected constant vbitrev to fold:\n{f}");
        crate::run_pass("dce", f, &cx);
        assert!(!crate::run_pass("instcombine", f, &cx), "must reach fixpoint:\n{f}");
        verify_module(&after).unwrap();
        let f = after.body(id).unwrap();
        let ir = f.to_string();
        assert!(!ir.contains("vbitrev"), "{ir}");
        assert!(
            f.layout_insts().any(|(_, i)| matches!(
                *f.inst(i),
                InstData::Vconst { bits } if bits == [want as u64, (want >> 64) as u64]
            )),
            "{ir}"
        );
        let got = run_outcome(&after, id, &[], 100).result.unwrap();
        assert_eq!(got, vec![Val::new(Type::V128, want)]);
        assert_eq!(got, run_outcome(&before, id, &[], 100).result.unwrap());
    }

    #[test]
    fn split_i64_load_clears_align16_on_high_half() {
        let src = r#"func @both_f32(i64) -> f32 export {
block0(p: i64):
  w = load.i64 notrap aligned align16 p
  lo_i = trunc.i32 w
  lo_f = bitcast.f32 lo_i
  c32 = iconst.i64 32
  hi_s = ushr w, c32
  hi_i = trunc.i32 hi_s
  hi_f = bitcast.f32 hi_i
  r = fadd lo_f, hi_f
  return r
}

func @lo_f32_hi_i32(i64, i64) -> i32 export {
block0(p: i64, out_f: i64):
  w = load.i64 notrap aligned align16 p
  lo_i = trunc.i32 w
  lo_f = bitcast.f32 lo_i
  store notrap lo_f, out_f
  c32 = iconst.i64 32
  hi_s = ushr w, c32
  hi_i = trunc.i32 hi_s
  return hi_i
}
"#;
        let mut m = parse_module(src).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        for (name, hi_ty) in [("both_f32", Type::F32), ("lo_f32_hi_i32", Type::I32)] {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            let mut saw_lo = false;
            let mut saw_hi = false;
            for (_, i) in f.layout_insts() {
                if let InstData::Load { ty, flags, offset, .. } = *f.inst(i) {
                    if offset == 0 && ty == Type::F32 {
                        assert!(flags.contains(MemFlags::ALIGN16), "{name} low half should keep align16:\n{f}");
                        saw_lo = true;
                    } else if offset == 4 && ty == hi_ty {
                        assert!(!flags.contains(MemFlags::ALIGN16), "{name} high half at +4 must clear align16:\n{f}");
                        assert!(flags.contains(MemFlags::ALIGNED), "{name} high half at +4 should keep aligned:\n{f}");
                        saw_hi = true;
                    }
                }
            }
            assert!(saw_lo && saw_hi, "{name} expected split loads at +0 and +4:\n{f}");
        }
    }

    #[test]
    fn size_modes_keep_expensive_const_div_rem_and_fold_pow2() {
        let src = r#"
func @udiv10_i64(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 10
  r = udiv x, k
  return r
}
func @urem10_i64(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 10
  r = urem x, k
  return r
}
func @sdiv10_i64(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 10
  r = sdiv x, k
  return r
}
func @srem10_i64(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 10
  r = srem x, k
  return r
}
func @udiv3_i32(i32) -> i32 export {
block0(x: i32):
  k = iconst.i32 3
  r = udiv x, k
  return r
}
func @urem3_i32(i32) -> i32 export {
block0(x: i32):
  k = iconst.i32 3
  r = urem x, k
  return r
}
func @sdiv_neg3_i32(i32) -> i32 export {
block0(x: i32):
  k = iconst.i32 -3
  r = sdiv x, k
  return r
}
func @srem_neg3_i32(i32) -> i32 export {
block0(x: i32):
  k = iconst.i32 -3
  r = srem x, k
  return r
}
func @udiv10_i8(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 10
  r = udiv x, k
  return r
}
func @udiv10_i128(i128) -> i128 export {
block0(x: i128):
  k = iconst.i128 10
  r = udiv x, k
  return r
}
func @urem10_i128(i128) -> i128 export {
block0(x: i128):
  k = iconst.i128 10
  r = urem x, k
  return r
}
func @pow2_i128(i128) -> i128, i128 export {
block0(x: i128):
  k = iconst.i128 8
  q = udiv x, k
  r = urem x, k
  return q, r
}
func @pow2_ops(i64, i64) -> i64, i64, i64, i64 export {
block0(u: i64, s: i64):
  k8 = iconst.i64 8
  q_u = udiv u, k8
  r_u = urem u, k8
  q_s = sdiv s, k8
  r_s = srem s, k8
  return q_u, r_u, q_s, r_s
}
func @trivial_ops(i64, i64) -> i64, i64 export {
block0(a: i64, b: i64):
  k1 = iconst.i64 1
  km1 = iconst.i64 -1
  r1 = udiv a, k1
  r2 = sdiv b, km1
  return r1, r2
}
func @bounded_mod_under_minsize(i64) -> i64, i64 export {
block0(year: i64):
  lim = iconst.i64 9999
  ok = icmp ule year, lim
  brif ok, block1, block2
block1:
  k100 = iconst.i64 100
  hi = udiv year, k100
  hi_mod = urem hi, k100
  return hi, hi_mod
block2:
  z = iconst.i64 0
  return z, z
}
"#;
        let non_pow2 = [
            ("udiv10_i64", BinaryOp::Udiv),
            ("urem10_i64", BinaryOp::Urem),
            ("sdiv10_i64", BinaryOp::Sdiv),
            ("srem10_i64", BinaryOp::Srem),
            ("udiv3_i32", BinaryOp::Udiv),
            ("urem3_i32", BinaryOp::Urem),
            ("sdiv_neg3_i32", BinaryOp::Sdiv),
            ("srem_neg3_i32", BinaryOp::Srem),
            ("udiv10_i8", BinaryOp::Udiv),
            ("udiv10_i128", BinaryOp::Udiv),
            ("urem10_i128", BinaryOp::Urem),
        ];

        let has_binop = |f: &Function, target: BinaryOp| -> bool {
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Binary { op, .. } if op == target))
        };
        let has_mul = |f: &Function| -> bool {
            f.layout_insts().any(|(_, i)| {
                matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Imul | BinaryOp::Umulhi | BinaryOp::Smulhi, .. })
            })
        };

        let orig = parse_module(src).unwrap();

        let run = |level, opt_size| {
            let mut m = orig.clone();
            let cx = PassCtx { decls: &m.decls, level, attrs: None };
            for f in m.bodies.iter_mut().flatten() {
                f.opt_size = opt_size;
                crate::run_passes(&["instcombine", "dce"], f, &cx);
            }
            verify_module(&m).unwrap();
            for (name, op) in non_pow2 {
                let id = m.decls.func_by_name(name).unwrap();
                let f = m.body(id).unwrap();
                let keep = match opt_size {
                    OptSize::None => false,
                    OptSize::Size => f.sig.params[0].ty == Type::I128,
                    OptSize::MinSize => true,
                };
                assert_eq!(has_binop(f, op), keep, "{name} at {level:?} {opt_size:?}:\n{f}");
                assert_eq!(has_mul(f), !keep, "{name} at {level:?} {opt_size:?}:\n{f}");
            }
            let f = m.body(m.decls.func_by_name("pow2_i128").unwrap()).unwrap();
            assert!(has_binop(f, BinaryOp::Ushr) && has_binop(f, BinaryOp::Band), "{level:?} {opt_size:?}:\n{f}");
            m
        };
        run(crate::OptLevel::O2, OptSize::None);
        run(crate::OptLevel::O3, OptSize::None);
        run(crate::OptLevel::O2, OptSize::Size);
        let m = run(crate::OptLevel::O2, OptSize::MinSize);

        let pow2_id = m.decls.func_by_name("pow2_ops").unwrap();
        let pow2_f = m.body(pow2_id).unwrap();
        let pow2_ir = forge_ir::print::function_to_string(pow2_f, None);
        assert!(
            !has_binop(pow2_f, BinaryOp::Udiv)
                && !has_binop(pow2_f, BinaryOp::Urem)
                && !has_binop(pow2_f, BinaryOp::Sdiv)
                && !has_binop(pow2_f, BinaryOp::Srem),
            "pow2_ops at MinSize must still fold to shift/mask:\n{pow2_ir}"
        );
        assert!(
            has_binop(pow2_f, BinaryOp::Ushr) && has_binop(pow2_f, BinaryOp::Band) && has_binop(pow2_f, BinaryOp::Sshr),
            "{pow2_ir}"
        );

        let triv_id = m.decls.func_by_name("trivial_ops").unwrap();
        let triv_f = m.body(triv_id).unwrap();
        let triv_ir = forge_ir::print::function_to_string(triv_f, None);
        assert!(
            !has_binop(triv_f, BinaryOp::Udiv) && !has_binop(triv_f, BinaryOp::Sdiv) && triv_ir.contains("ineg"),
            "trivial_ops at MinSize must still fold:\n{triv_ir}"
        );

        let bnd_id = m.decls.func_by_name("bounded_mod_under_minsize").unwrap();
        let bnd_f = m.body(bnd_id).unwrap();
        let bnd_ir = forge_ir::print::function_to_string(bnd_f, None);
        assert!(has_binop(bnd_f, BinaryOp::Udiv), "bounded udiv stays udiv at MinSize:\n{bnd_ir}");
        assert!(!has_binop(bnd_f, BinaryOp::Urem), "redundant urem must still fold via q_max at MinSize:\n{bnd_ir}");

        // Interpreter refinement checks for MinSize output.
        for name in ["udiv10_i64", "urem10_i64", "sdiv10_i64", "srem10_i64", "bounded_mod_under_minsize"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [i64::MIN, -100, -10, -1, 0, 1, 9, 10, 9999, 10000, i64::MAX] {
                let args = [Val::i64(x)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
            }
        }
        for u in [0u64, 7, 8, 9, 1000, u64::MAX] {
            for s in [i64::MIN, -9, -8, -7, -1, 0, 1, 7, 8, 9, i64::MAX] {
                let args = [Val::u64(u), Val::i64(s)];
                forge_interp::check_refines(&run_outcome(&orig, pow2_id, &args, 100), &run_outcome(&m, pow2_id, &args, 100))
                    .unwrap_or_else(|e| panic!("pow2_ops u={u} s={s}: {e}"));
            }
        }
    }

    #[test]
    fn granlund_montgomery_exact_divisibility_folds_even_under_minsize() {
        let src = r#"
func @u_div3(i64) -> i8 export {
block0(x: i64):
  k = iconst.i64 3
  r = urem x, k
  z = iconst.i64 0
  c = icmp eq r, z
  return c
}
func @u_div10_ne(i64) -> i8 export {
block0(x: i64):
  k = iconst.i64 10
  r = urem x, k
  z = iconst.i64 0
  c = icmp ne r, z
  return c
}
func @s_div6_i8(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 6
  r = srem x, k
  z = iconst.i8 0
  c = icmp eq r, z
  return c
}
func @s_div_neg10_i64(i64) -> i8 export {
block0(x: i64):
  k = iconst.i64 -10
  r = srem x, k
  z = iconst.i64 0
  c = icmp eq r, z
  return c
}
func @s_div400_i32(i32) -> i8 export {
block0(x: i32):
  k = iconst.i32 400
  r = srem x, k
  z = iconst.i32 0
  c = icmp ne r, z
  return c
}
func @with_sibling_div(i64) -> i64, i8 export {
block0(x: i64):
  k = iconst.i64 10
  q = udiv x, k
  r = urem x, k
  z = iconst.i64 0
  c = icmp eq r, z
  return q, c
}
"#;
        let orig = parse_module(src).unwrap();
        for opt_size in [OptSize::None, OptSize::MinSize] {
            let mut m = orig.clone();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            for f in m.bodies.iter_mut().flatten() {
                f.opt_size = opt_size;
                crate::run_passes(&["instcombine", "dce"], f, &cx);
            }
            verify_module(&m).unwrap();
            for name in ["u_div3", "u_div10_ne", "s_div6_i8", "s_div_neg10_i64", "s_div400_i32"] {
                let id = m.decls.func_by_name(name).unwrap();
                let f = m.body(id).unwrap();
                let ir = forge_ir::print::function_to_string(f, None);
                assert!(
                    !ir.contains("urem") && !ir.contains("srem") && !ir.contains("umulhi") && !ir.contains("smulhi"),
                    "{name} at {opt_size:?} must fold to GM multiply(+rotr)+ule/ugt:\n{ir}"
                );
                assert!(ir.contains("imul"), "{name} at {opt_size:?}:\n{ir}");
            }
            // Sibling `udiv` at MinSize must skip GM so `udiv`/`urem` stay paired.
            if opt_size == OptSize::MinSize {
                let id = m.decls.func_by_name("with_sibling_div").unwrap();
                let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), None);
                assert!(ir.contains("urem") && !ir.contains("imul"), "sibling div must skip GM:\n{ir}");
            }
            // Exhaustive i8 check for signed even divisor 6 (catches rotr-before-add bug at x = -3!).
            let id8 = m.decls.func_by_name("s_div6_i8").unwrap();
            for x in i8::MIN..=i8::MAX {
                let args = [Val::i8(x)];
                forge_interp::check_refines(&run_outcome(&orig, id8, &args, 100), &run_outcome(&m, id8, &args, 100))
                    .unwrap_or_else(|e| panic!("s_div6_i8 x={x}: {e}"));
            }
            // 64-bit & 32-bit boundary checks including INT_MIN, negatives, and multiples.
            for name in ["u_div3", "u_div10_ne", "s_div_neg10_i64", "with_sibling_div"] {
                let id = m.decls.func_by_name(name).unwrap();
                for x in [i64::MIN, i64::MIN + 1, -400, -10, -6, -3, -1, 0, 1, 3, 6, 10, 30, i64::MAX - 1, i64::MAX] {
                    let args = [Val::i64(x)];
                    forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                        .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
                }
            }
            let id32 = m.decls.func_by_name("s_div400_i32").unwrap();
            for x in [i32::MIN, -800, -400, -200, -1, 0, 1, 200, 400, 800, i32::MAX] {
                let args = [Val::i32(x)];
                forge_interp::check_refines(&run_outcome(&orig, id32, &args, 100), &run_outcome(&m, id32, &args, 100))
                    .unwrap_or_else(|e| panic!("s_div400_i32 x={x}: {e}"));
            }
        }
    }

    #[test]
    fn popcnt_clz_ctz_comparisons_eliminate_bitcount_ops() {
        let src = r#"
func @pop_eq0(i8) -> i8 export {
block0(x: i8):
  p = popcnt.i8 x
  z = iconst.i8 0
  c = icmp eq p, z
  return c
}
func @pop_eqw(i8) -> i8 export {
block0(x: i8):
  p = popcnt.i8 x
  w = iconst.i8 8
  c = icmp eq p, w
  return c
}
func @pop_le1(i8) -> i8 export {
block0(x: i8):
  p = popcnt.i8 x
  o = iconst.i8 1
  c = icmp ule p, o
  return c
}
func @pop_eq1(i8) -> i8 export {
block0(x: i8):
  p = popcnt.i8 x
  o = iconst.i8 1
  c = icmp eq p, o
  return c
}
func @pop_eq1_trunc(i64) -> i8 export {
block0(x: i64):
  p = popcnt.i64 x
  t = trunc.i32 p
  o = iconst.i32 1
  c = icmp eq t, o
  return c
}
func @pop_eq1_nonzero(i8) -> i8 export {
block0(x: i8):
  o = iconst.i8 1
  nz = bor x, o
  p = popcnt.i8 nz
  c = icmp eq p, o
  return c
}
func @clz_eqw(i8) -> i8 export {
block0(x: i8):
  l = clz.i8 x
  w = iconst.i8 8
  c = icmp eq l, w
  return c
}
func @clz_ge3(i8) -> i8 export {
block0(x: i8):
  l = clz.i8 x
  k = iconst.i8 3
  c = icmp uge l, k
  return c
}
func @ctz_eqw(i8) -> i8 export {
block0(x: i8):
  t = ctz.i8 x
  w = iconst.i8 8
  c = icmp eq t, w
  return c
}
func @ctz_ge3(i8) -> i8 export {
block0(x: i8):
  t = ctz.i8 x
  k = iconst.i8 3
  c = icmp uge t, k
  return c
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        for name in [
            "pop_eq0", "pop_eqw", "pop_le1", "pop_eq1", "pop_eq1_trunc",
            "pop_eq1_nonzero", "clz_eqw", "clz_ge3", "ctz_eqw", "ctz_ge3",
        ] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let has_bitcount = f.layout_insts().any(|(_, i)| {
                matches!(f.inst(i), InstData::Unary { op: UnaryOp::Popcnt | UnaryOp::Clz | UnaryOp::Ctz, .. })
            });
            assert!(
                !has_bitcount,
                "{name} must eliminate bitcount op:\n{}",
                forge_ir::print::function_to_string(f, None)
            );
            if name == "pop_eq1_trunc" {
                for x in [0u64, 1, 2, 3, 4, 1 << 63, (1 << 63) | 1, u64::MAX] {
                    let args = [Val::u64(x)];
                    forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                        .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
                }
            } else {
                for x in 0u8..=255 {
                    let args = [Val::i8(x as i8)];
                    forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                        .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
                }
            }
        }
    }

    #[test]
    fn shift_and_invertible_mul_comparisons_fold_exhaustively() {
        let src = r#"
func @ushr_eq0(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 3
  s = ushr x, k
  z = iconst.i8 0
  c = icmp eq s, z
  return c
}
func @ushr_ult(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 3
  s = ushr x, k
  lim = iconst.i8 5
  c = icmp ult s, lim
  return c
}
func @ushr_ule(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 3
  s = ushr x, k
  lim = iconst.i8 5
  c = icmp ule s, lim
  return c
}
func @sshr_eq0(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 3
  s = sshr x, k
  z = iconst.i8 0
  c = icmp eq s, z
  return c
}
func @sshr_eq_neg1(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 3
  s = sshr x, k
  m1 = iconst.i8 -1
  c = icmp eq s, m1
  return c
}
func @sshr_slt0(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 3
  s = sshr x, k
  z = iconst.i8 0
  c = icmp slt s, z
  return c
}
func @sshr_slt_c(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 2
  s = sshr x, k
  lim = iconst.i8 -5
  c = icmp slt s, lim
  return c
}
func @sshr_sle_c(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 2
  s = sshr x, k
  lim = iconst.i8 7
  c = icmp sle s, lim
  return c
}
func @mul_odd_eq(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 5
  p = imul x, k
  t = iconst.i8 35
  c = icmp eq p, t
  return c
}
func @mul_even_misaligned(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 12
  p = imul x, k
  t = iconst.i8 6
  c = icmp eq p, t
  return c
}
func @mul_even_eq0(i8) -> i8 export {
block0(x: i8):
  k = iconst.i8 12
  p = imul x, k
  z = iconst.i8 0
  c = icmp eq p, z
  return c
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        for name in [
            "ushr_eq0", "ushr_ult", "ushr_ule", "sshr_eq0", "sshr_eq_neg1",
            "sshr_slt0", "sshr_slt_c", "sshr_sle_c", "mul_odd_eq",
            "mul_even_misaligned", "mul_even_eq0",
        ] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let has_shift_or_mul = f.layout_insts().any(|(_, i)| {
                matches!(f.inst(i), InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Imul, .. })
            });
            assert!(
                !has_shift_or_mul,
                "{name} must eliminate shift/mul:\n{}",
                forge_ir::print::function_to_string(f, None)
            );
            for x in 0u8..=255 {
                let args = [Val::i8(x as i8)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
            }
        }
    }

    #[test]
    fn minmax_absorption_reassociation_and_threshold_stripping() {
        let src = r#"
func @umin_reassoc(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 40
  k2 = iconst.i8 20
  a = umin x, k1
  b = umin a, k2
  return b
}
func @umin_umax_collapse(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 40
  k2 = iconst.i8 20
  a = umax x, k1
  b = umin a, k2
  return b
}
func @smax_smin_collapse(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 -10
  k2 = iconst.i8 5
  a = smin x, k1
  b = smax a, k2
  return b
}
func @lattice_absorb(i8, i8) -> i8 export {
block0(x: i8, y: i8):
  a = umax x, y
  b = umin x, a
  return b
}
func @idemp_absorb(i8, i8) -> i8 export {
block0(x: i8, y: i8):
  a = umin x, y
  b = umin x, a
  return b
}
func @umin_ult_strip(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 50
  k2 = iconst.i8 30
  a = umin x, k1
  c = icmp ult a, k2
  return c
}
func @umax_uge_const(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 50
  k2 = iconst.i8 30
  a = umax x, k1
  c = icmp uge a, k2
  return c
}
func @smin_slt_strip(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 20
  k2 = iconst.i8 -5
  a = smin x, k1
  c = icmp slt a, k2
  return c
}
func @smax_sgt_strip(i8) -> i8 export {
block0(x: i8):
  k1 = iconst.i8 -10
  k2 = iconst.i8 5
  a = smax x, k1
  c = icmp sgt a, k2
  return c
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        for (name, max_mm) in [
            ("umin_reassoc", 1usize),
            ("umin_umax_collapse", 0),
            ("smax_smin_collapse", 0),
            ("lattice_absorb", 0),
            ("idemp_absorb", 1),
            ("umin_ult_strip", 0),
            ("umax_uge_const", 0),
            ("smin_slt_strip", 0),
            ("smax_sgt_strip", 0),
        ] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let mm_count = f.layout_insts().filter(|(_, i)| {
                matches!(f.inst(*i), InstData::Binary { op: BinaryOp::Umin | BinaryOp::Umax | BinaryOp::Smin | BinaryOp::Smax, .. })
            }).count();
            assert_eq!(mm_count, max_mm, "{name}:\n{}", forge_ir::print::function_to_string(f, None));
            if matches!(name, "lattice_absorb" | "idemp_absorb") {
                for x in [0u8, 1, 50, 127, 128, 255] {
                    for y in [0u8, 1, 50, 127, 128, 255] {
                        let args = [Val::i8(x as i8), Val::i8(y as i8)];
                        forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                    }
                }
            } else {
                for x in 0u8..=255 {
                    let args = [Val::i8(x as i8)];
                    forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                        .unwrap_or_else(|e| panic!("{name} x={x}: {e}"));
                }
            }
        }
    }

    /// Builds `f(x) = x <op> k` on `i128` (or on `sext`/`uext` of an `i64`
    /// argument when `ext` is given), runs instcombine + CSE + DCE at
    /// `opt_size`, and returns the optimized module.
    fn i128_divrem_module(op: &str, k: i64, ext: Option<&str>, opt_size: OptSize) -> (forge_ir::Module, forge_ir::Module) {
        let (param, prologue) = match ext {
            Some(e) => ("i64", format!("  x = {e}.i128 a\n")),
            None => ("i128", "  x = iadd a, z\n".to_string()),
        };
        let src = format!(
            "func @f({param}) -> i128 export {{\nblock0(a: {param}):\n  z = iconst.i128 0\n{prologue}  k = iconst.i128 {k}\n  r = {op} x, k\n  return r\n}}\n"
        );
        let before = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let id = after.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O2, attrs: None };
        let f = after.bodies[id.index()].as_mut().unwrap();
        f.opt_size = opt_size;
        crate::run_passes(&["instcombine", "cse", "dce"], f, &cx);
        verify_module(&after).unwrap_or_else(|e| panic!("{e:?}\n{src}\n{}", after.body(id).unwrap()));
        (before, after)
    }

    fn count_binop(f: &Function, ty: Type, op: BinaryOp) -> usize {
        f.layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Binary { op: o, .. } if o == op) && f.value_type(f.first_result(i)) == ty)
            .count()
    }

    fn i128_edge_values(k: i128) -> Vec<i128> {
        let mut xs = vec![
            0, 1, -1, 2, -2, 3, -3, 7, -7, 10, -10, i128::MIN, i128::MIN + 1, i128::MAX, i128::MAX - 1,
            i128::from(i64::MIN), i128::from(i64::MIN) - 1, i128::from(i64::MAX), i128::from(i64::MAX) + 1,
            i128::from(u64::MAX), i128::from(u64::MAX) + 1, -i128::from(u64::MAX),
            k, k.wrapping_neg(), k.wrapping_add(1), k.wrapping_sub(1),
        ];
        if k != 0 {
            xs.extend([(i128::MAX / k) * k, (i128::MIN / k).wrapping_mul(k), ((i128::MAX / k) * k).wrapping_sub(1)]);
        }
        let mut x = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834u128;
        for _ in 0..48 {
            x = x.wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645).wrapping_add(0x5851_f42d_4c95_7f2d_1405_7b7e_f767_814f);
            xs.push(x as i128);
            if k != 0 {
                xs.push(((x as i128) / k).wrapping_mul(k));
                xs.push((((x as i128) / k).wrapping_mul(k)).wrapping_add(k.signum()));
            }
        }
        xs
    }

    fn native(op: &str, x: i128, k: i128) -> i128 {
        let (ux, uk) = (x as u128, k as u128);
        match op {
            "sdiv" => x.wrapping_div(k),
            "srem" => x.wrapping_rem(k),
            "udiv" => (ux / uk) as i128,
            _ => (ux % uk) as i128,
        }
    }

    const I128_DIVISORS: &[i64] = &[
        2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, 10, -10, 12, 16, -16, 25, 100, -100, 641, 1000, -1000,
        7919, 1_000_000_007, -1_000_000_007, 1_000_000_000_000_000_000, -1_000_000_000_000_000_000,
        1 << 62, -(1 << 62), i64::MAX, -i64::MAX, i64::MIN,
    ];

    #[test]
    fn i128_constant_divrem_expands_and_matches_native() {
        let ops = [("sdiv", BinaryOp::Sdiv), ("srem", BinaryOp::Srem), ("udiv", BinaryOp::Udiv), ("urem", BinaryOp::Urem)];
        for &(name, op) in &ops {
            for &k in I128_DIVISORS {
                let (before, after) = i128_divrem_module(name, k, None, OptSize::None);
                let id = after.decls.func_by_name("f").unwrap();
                let f = after.body(id).unwrap();
                // Unsigned divisors are the sign-extended pattern (`k < 0`
                // reads as `2^128 - |k|`): quotient 0 or 1, a compare.
                assert_eq!(count_binop(f, Type::I128, op), 0, "{name} by {k} must not stay a 128-bit libcall:\n{f}");
                let kk = i128::from(k);
                for x in i128_edge_values(kk) {
                    let want = native(name, x, kk);
                    let got = forge_interp::Interpreter::new(&after).call("f", &[Val::i128(x)]).unwrap()[0].bits as i128;
                    let orig = forge_interp::Interpreter::new(&before).call("f", &[Val::i128(x)]).unwrap()[0].bits as i128;
                    assert_eq!(orig, want, "interpreter reference {name} {x} / {k}");
                    assert_eq!(got, want, "{name} {x} by {k}:\n{f}");
                }
            }
        }
    }

    #[test]
    fn i128_signed_division_by_a_large_odd_constant_uses_one_smulhi() {
        for k in [7i64, -7, 10, 1_000_000_007, -i64::MAX] {
            let (_, after) = i128_divrem_module("sdiv", k, None, OptSize::None);
            let f = after.body(after.decls.func_by_name("f").unwrap()).unwrap();
            assert_eq!(count_binop(f, Type::I128, BinaryOp::Smulhi), 1, "{k}:\n{f}");
            assert_eq!(count_binop(f, Type::I128, BinaryOp::Sdiv), 0, "{k}:\n{f}");
        }
    }

    #[test]
    fn i128_division_of_extended_i64_narrows_to_64_bits() {
        for &(op, ext) in &[("sdiv", "sext"), ("srem", "sext"), ("udiv", "uext"), ("urem", "uext")] {
            for &k in I128_DIVISORS.iter().filter(|&&k| k > 0 || op.starts_with('s')) {
                for opt_size in [OptSize::None, OptSize::MinSize] {
                    let (before, after) = i128_divrem_module(op, k, Some(ext), opt_size);
                    let id = after.decls.func_by_name("f").unwrap();
                    let f = after.body(id).unwrap();
                    for bop in [BinaryOp::Sdiv, BinaryOp::Udiv, BinaryOp::Srem, BinaryOp::Urem, BinaryOp::Smulhi, BinaryOp::Umulhi] {
                        assert_eq!(count_binop(f, Type::I128, bop), 0, "{op} {ext} by {k} at {opt_size:?} kept a 128-bit {bop:?}:\n{f}");
                    }
                    let kk = i128::from(k);
                    let mut xs: Vec<i64> = vec![0, 1, -1, 2, -2, i64::MIN, i64::MIN + 1, i64::MAX, i64::MAX - 1, k, k.wrapping_neg(), 7, -7, 1000, -1000];
                    let mut x = 0x243f_6a88_85a3_08d3u64;
                    for _ in 0..32 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        xs.push(x as i64);
                    }
                    for x in xs {
                        let wide = if ext == "sext" { i128::from(x) } else { i128::from(x as u64) };
                        let want = native(op, wide, kk);
                        let got = forge_interp::Interpreter::new(&after).call("f", &[Val::u64(x as u64)]).unwrap()[0].bits as i128;
                        let orig = forge_interp::Interpreter::new(&before).call("f", &[Val::u64(x as u64)]).unwrap()[0].bits as i128;
                        assert_eq!(orig, want, "reference {op} {ext} {x} / {k}");
                        assert_eq!(got, want, "{op} {ext} {x} by {k} at {opt_size:?}:\n{f}");
                    }
                }
            }
        }
    }

    #[test]
    fn i128_divrem_at_min_size_keeps_the_libcall_for_non_power_of_two() {
        for &(name, op) in &[("sdiv", BinaryOp::Sdiv), ("srem", BinaryOp::Srem), ("udiv", BinaryOp::Udiv), ("urem", BinaryOp::Urem)] {
            for k in [3i64, 7, -7, 10, 1_000_000_007] {
                if k < 0 && name.starts_with('u') {
                    continue;
                }
                let (_, after) = i128_divrem_module(name, k, None, OptSize::MinSize);
                let f = after.body(after.decls.func_by_name("f").unwrap()).unwrap();
                assert_eq!(count_binop(f, Type::I128, op), 1, "{name} by {k} at MinSize:\n{f}");
                assert_eq!(count_binop(f, Type::I128, BinaryOp::Smulhi) + count_binop(f, Type::I128, BinaryOp::Umulhi), 0, "{f}");
            }
            // Powers of two still become shifts / masks.
            for k in [2i64, 8, -8, 1 << 40, i64::MIN] {
                if k < 0 && name.starts_with('u') {
                    continue;
                }
                let (before, after) = i128_divrem_module(name, k, None, OptSize::MinSize);
                let f = after.body(after.decls.func_by_name("f").unwrap()).unwrap();
                assert_eq!(count_binop(f, Type::I128, op), 0, "{name} by {k} at MinSize:\n{f}");
                for x in i128_edge_values(i128::from(k)) {
                    let want = native(name, x, i128::from(k));
                    assert_eq!(forge_interp::Interpreter::new(&before).call("f", &[Val::i128(x)]).unwrap()[0].bits as i128, want);
                    assert_eq!(forge_interp::Interpreter::new(&after).call("f", &[Val::i128(x)]).unwrap()[0].bits as i128, want, "{name} {x} by {k}:\n{f}");
                }
            }
        }
    }

    #[test]
    fn i128_divrem_by_zero_and_min_by_minus_one_are_left_alone() {
        // Zero divisor: the operation (and so the libcall and its trap) stays.
        for name in ["sdiv", "srem", "udiv", "urem"] {
            let (_, after) = i128_divrem_module(name, 0, None, OptSize::None);
            let f = after.body(after.decls.func_by_name("f").unwrap()).unwrap();
            let op = match name { "sdiv" => BinaryOp::Sdiv, "srem" => BinaryOp::Srem, "udiv" => BinaryOp::Udiv, _ => BinaryOp::Urem };
            assert_eq!(count_binop(f, Type::I128, op), 1, "{f}");
            assert_eq!(
                forge_interp::Interpreter::new(&after).call("f", &[Val::i128(5)]),
                Err(forge_interp::Trap::DivByZero),
                "{name} by 0"
            );
        }
        // `x / -1` is a negation, which wraps `MIN` to `MIN` like `__divti3`;
        // `x % -1` is 0.
        let (_, after) = i128_divrem_module("sdiv", -1, None, OptSize::None);
        let r = forge_interp::Interpreter::new(&after).call("f", &[Val::i128(i128::MIN)]).unwrap()[0].bits as i128;
        assert_eq!(r, i128::MIN.wrapping_div(-1));
        let (_, after) = i128_divrem_module("srem", -1, None, OptSize::None);
        let r = forge_interp::Interpreter::new(&after).call("f", &[Val::i128(i128::MIN)]).unwrap()[0].bits as i128;
        assert_eq!(r, 0);
    }

    #[test]
    fn wave31_zero_preserving_select_and_double_shift_overflow() {
        let src = r#"
func @zsel_shl(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  k = iconst.i64 3
  eq = icmp eq x, z
  sh = ishl x, k
  r = select eq, z, sh
  return r
}
func @zsel_mul_ne(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  z = iconst.i64 0
  ne = icmp ne x, z
  p = imul y, x
  r = select ne, p, z
  return r
}
func @zsel_direct_uext(i32) -> i64 export {
block0(x: i32):
  z = iconst.i64 0
  u = uext.i64 x
  r = select x, u, z
  return r
}
func @zsel_nested_sext_bswap(i32) -> i64 export {
block0(x: i32):
  z32 = iconst.i32 0
  z64 = iconst.i64 0
  eq = icmp eq x, z32
  b = bswap.i32 x
  s = sext.i64 b
  r = select eq, z64, s
  return r
}
func @zsel_i128_popcnt(i128) -> i128 export {
block0(x: i128):
  z = iconst.i128 0
  eq = icmp eq x, z
  p = popcnt.i128 x
  r = select eq, z, p
  return r
}
func @zsel_neg_trunc_cond(i32) -> i32 export {
block0(y: i32):
  z8 = iconst.i8 0
  z32 = iconst.i32 0
  t = trunc.i8 y
  eq = icmp eq t, z8
  r = select eq, z32, y
  return r
}
func @zsel_neg_clz(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  eq = icmp eq x, z
  c = clz.i64 x
  r = select eq, z, c
  return r
}
func @zsel_neg_nonnull(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  eq = icmp eq x, z
  nn = nonnull.i64 x
  r = select eq, z, nn
  return r
}
func @dshift_and_i64_k3(i64) -> i8 export {
block0(n: i64):
  s61 = iconst.i64 61
  s3 = iconst.i64 3
  s63 = iconst.i64 63
  z = iconst.i64 0
  hi = ushr n, s61
  a = icmp eq hi, z
  sh = ishl n, s3
  topbit = ushr sh, s63
  b = icmp eq topbit, z
  r = band a, b
  return r
}
func @dshift_and_i64_sge(i64) -> i8 export {
block0(n: i64):
  lim = iconst.i64 4611686018427387904
  s2 = iconst.i64 2
  z = iconst.i64 0
  a = icmp ult n, lim
  sh = ishl n, s2
  b = icmp sge sh, z
  r = band a, b
  return r
}
func @dshift_or_i32_k1(i32) -> i8 export {
block0(n: i32):
  lim = iconst.i32 2147483648
  s1 = iconst.i32 1
  smin = iconst.i32 2147483648
  a = icmp uge n, lim
  sh = ishl n, s1
  b = icmp uge sh, smin
  r = bor a, b
  return r
}
func @dshift_and_i64_ule_sgt(i64) -> i8 export {
block0(n: i64):
  lim = iconst.i64 4611686018427387903
  s2 = iconst.i64 2
  neg1 = iconst.i64 -1
  a = icmp ule n, lim
  sh = ishl n, s2
  b = icmp sgt sh, neg1
  r = band a, b
  return r
}
func @dshift_neg_multi_use(i64) -> i8 export {
block0(n: i64):
  lim = iconst.i64 4611686018427387904
  s2 = iconst.i64 2
  smin = iconst.i64 9223372036854775808
  a = icmp ult n, lim
  sh = ishl n, s2
  b = icmp ult sh, smin
  r = band a, b
  r2 = bor r, a
  return r2
}
func @dshift_neg_i16(i16) -> i8 export {
block0(n: i16):
  lim = iconst.i16 16384
  s2 = iconst.i16 2
  smin = iconst.i16 32768
  a = icmp ult n, lim
  sh = ishl n, s2
  b = icmp ult sh, smin
  r = band a, b
  return r
}
func @dshift_neg_mismatched_k(i64) -> i8 export {
block0(n: i64):
  lim = iconst.i64 4611686018427387904
  s3 = iconst.i64 3
  smin = iconst.i64 9223372036854775808
  a = icmp ult n, lim
  sh = ishl n, s3
  b = icmp ult sh, smin
  r = band a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
        }
        verify_module(&m).unwrap();
        // Positive zero-preserving selects: 0 selects left.
        for name in ["zsel_shl", "zsel_mul_ne", "zsel_direct_uext", "zsel_nested_sext_bswap", "zsel_i128_popcnt"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            assert!(
                !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })),
                "{name} should eliminate select:\n{}",
                forge_ir::print::function_to_string(f, None)
            );
        }
        // Negative zero-preserving selects: must retain select.
        for name in ["zsel_neg_trunc_cond", "zsel_neg_clz", "zsel_neg_nonnull"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            assert!(
                f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })),
                "{name} must keep select:\n{}",
                forge_ir::print::function_to_string(f, None)
            );
        }
        // Positive double-shift overflow folds: 0 `band`/`bor`, 0 `ishl`, 1 `icmp`.
        for name in ["dshift_and_i64_k3", "dshift_and_i64_sge", "dshift_and_i64_ule_sgt", "dshift_or_i32_k1"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let icmps = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::Icmp { .. })).count();
            let shls = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::Binary { op: BinaryOp::Ishl, .. })).count();
            assert_eq!(icmps, 1, "{name} expected 1 icmp:\n{}", forge_ir::print::function_to_string(f, None));
            assert_eq!(shls, 0, "{name} expected 0 ishl:\n{}", forge_ir::print::function_to_string(f, None));
        }
        // Negative mismatched k, multi-use operand, and i16: must keep 2 icmps.
        for name in ["dshift_neg_mismatched_k", "dshift_neg_multi_use", "dshift_neg_i16"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let icmps = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::Icmp { .. })).count();
            assert_eq!(icmps, 2, "{name} must not fold:\n{}", forge_ir::print::function_to_string(f, None));
        }
        // Interpreter refinement across boundary values.
        let i64_vals: [u64; 10] = [
            0, 1, (1u64 << 60) - 1, 1u64 << 60, (1u64 << 61) - 1, 1u64 << 61,
            (1u64 << 62) - 1, 1u64 << 62, 1u64 << 63, u64::MAX,
        ];
        for name in [
            "zsel_shl",
            "zsel_neg_clz",
            "dshift_and_i64_k3",
            "dshift_and_i64_sge",
            "dshift_and_i64_ule_sgt",
            "dshift_neg_mismatched_k",
        ] {
            let id = m.decls.func_by_name(name).unwrap();
            for &x in &i64_vals {
                let args = [Val::i64(x as i64)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap_or_else(|e| panic!("{name} x={x:#x}: {e}"));
            }
        }
        for name in ["zsel_direct_uext", "zsel_nested_sext_bswap", "zsel_neg_trunc_cond", "dshift_or_i32_k1"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [0u32, 1, 256, (1u32 << 30) - 1, 1u32 << 30, (1u32 << 31) - 1, 1u32 << 31, u32::MAX] {
                let args = [Val::i32(x as i32)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap_or_else(|e| panic!("{name} x={x:#x}: {e}"));
            }
        }
        {
            let id = m.decls.func_by_name("zsel_mul_ne").unwrap();
            for x in [0u64, 1, 7, u64::MAX] {
                for y in [0u64, 3, u64::MAX] {
                    let args = [Val::i64(x as i64), Val::i64(y as i64)];
                    forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                        .unwrap();
                }
            }
        }
        {
            let id = m.decls.func_by_name("zsel_i128_popcnt").unwrap();
            for x in [0u128, 1, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, u128::MAX] {
                let args = [Val::i128(x as i128)];
                forge_interp::check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100))
                    .unwrap();
            }
        }
    }

    #[test]
    fn reassociates_same_block_single_use_add_const_outermost() {
        use forge_interp::check_refines;

        let src = r#"
func @left(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k = iconst.i64 -2048
  a = iadd x, k
  r = iadd a, y
  return r
}
func @right(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k = iconst.i64 -2048
  b = iadd y, k
  r = iadd x, b
  return r
}
func @both(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k1 = iconst.i64 100
  k2 = iconst.i64 -36
  a = iadd x, k1
  b = iadd y, k2
  r = iadd a, b
  return r
}
func @both_cancel(i32, i32) -> i32 export {
block0(x: i32, y: i32):
  k1 = iconst.i32 4096
  k2 = iconst.i32 -4096
  a = iadd x, k1
  b = iadd y, k2
  r = iadd a, b
  return r
}
func @chain(i64, i64, i64) -> i64 export {
block0(sym: i64, len: i64, idx: i64):
  c10 = iconst.i64 10
  c2 = iconst.i64 2
  off = iconst.i64 -2048
  row = ishl len, c10
  row_off = iadd row, off
  base = iadd sym, row_off
  scaled = ishl idx, c2
  addr = iadd base, scaled
  return addr
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };

        for name in ["left", "right", "both", "both_cancel", "chain"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(crate::run_pass("instcombine", f, &cx), "{name} should simplify");
            crate::run_pass("dce", f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "{name} must reach fixpoint in one pass:\n{f}");
        }
        verify_module(&m).unwrap();

        let outer_const = |f: &Function| -> Option<i64> {
            let b = f.layout[0];
            let ret = f.terminator(b)?;
            let InstData::Return { args } = *f.inst(ret) else { return None };
            let r = f.resolve(f.list(args)[0]);
            let InstData::Binary { op: BinaryOp::Iadd, args: [_, k] } = *f.value_inst_data(r)? else { return None };
            f.iconst_value(f.resolve(k))
        };
        assert_eq!(outer_const(m.body(m.decls.func_by_name("left").unwrap()).unwrap()), Some(-2048));
        assert_eq!(outer_const(m.body(m.decls.func_by_name("right").unwrap()).unwrap()), Some(-2048));
        assert_eq!(outer_const(m.body(m.decls.func_by_name("both").unwrap()).unwrap()), Some(64));
        assert_eq!(outer_const(m.body(m.decls.func_by_name("chain").unwrap()).unwrap()), Some(-2048));

        let cancel_f = m.body(m.decls.func_by_name("both_cancel").unwrap()).unwrap();
        let cancel_ir = cancel_f.to_string();
        assert!(!cancel_ir.contains("iconst"), "cancelling constants should vanish:\n{cancel_ir}");

        let vals64 = [0u64, 1, 7, 0x800, u64::MAX, i64::MAX as u64, i64::MIN as u64];
        for name in ["left", "right", "both"] {
            let id = m.decls.func_by_name(name).unwrap();
            for &x in &vals64 {
                for &y in &vals64 {
                    let args = [Val::u64(x), Val::u64(y)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
        let cancel_id = m.decls.func_by_name("both_cancel").unwrap();
        for x in [0u32, 1, 4096, u32::MAX, i32::MIN as u32] {
            for y in [0u32, 1, 4096, u32::MAX, i32::MAX as u32] {
                let args = [Val::i32(x as i32), Val::i32(y as i32)];
                check_refines(&run_outcome(&orig, cancel_id, &args, 100), &run_outcome(&m, cancel_id, &args, 100)).unwrap();
            }
        }
        let chain_id = m.decls.func_by_name("chain").unwrap();
        for &sym in &[0u64, 0x10000, u64::MAX - 16] {
            for &len in &[0u64, 1, 16, u64::MAX] {
                for &idx in &[0u64, 5, 255] {
                    let args = [Val::u64(sym), Val::u64(len), Val::u64(idx)];
                    check_refines(&run_outcome(&orig, chain_id, &args, 100), &run_outcome(&m, chain_id, &args, 100)).unwrap();
                }
            }
        }
    }

    /// `((x * m) + d) * k` is folded wherever the walk leaves one: as it was
    /// written, or once it has rewritten or made one of its instructions.
    #[test]
    fn affine_multiply_chains_are_seen_however_they_appear() {
        for (body, folds) in [
            ("a = imul x, m\n  b = iadd a, d\n  c = imul b, k", true),
            ("a = imul m, x\n  b = iadd d, a\n  c = imul k, b", true),
            // `(x * 3) * 7` becomes `x * 21`, a new constant.
            ("three = iconst.i64 3\n  seven = iconst.i64 7\n  a0 = imul x, three\n  a = imul a0, seven\n  b = iadd a, d\n  c = imul b, k", true),
            ("a = imul x, m\n  b = isub a, d\n  c = imul b, k", true),
            // The sum comes first through a value folded in the walk.
            ("zero = iconst.i64 0\n  a0 = imul x, m\n  a = iadd a0, zero\n  b = iadd a, d\n  c0 = imul b, k\n  c = bor c0, zero", true),
            // The walk makes the second multiplication, for the quotient.
            ("low = iconst.i64 255\n  x0 = band x, low\n  a = imul x0, m\n  b = iadd a, d\n  by = iconst.i64 1000\n  c = udiv b, by", true),
            ("a = imul x, m\n  b = iadd a, y\n  c = imul b, k", false),
            // `x * 10` is cheap, which leaves this chain to `affine`: it folds
            // whatever comes out with fewer operations.
            ("ten = iconst.i64 10\n  a = imul x, ten\n  b = iadd a, d\n  c = imul b, k", true),
        ] {
            let src = format!(
                "func @f(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  m = iconst.i64 1000003
  d = iconst.i64 77
  k = iconst.i64 16777619
  {body}
  return c
}}
"
            );
            let before = parse_module(&src).unwrap();
            verify_module(&before).unwrap();
            let mut m = before.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_pass("instcombine", f, &cx);
            crate::run_pass("dce", f, &cx);
            let muls = f.layout_insts().filter(|&(_, i)| is_imul(f.inst(i))).count();
            assert_eq!(muls, if folds { 1 } else { 2 }, "{src}\n{f}");
            verify_module(&m).unwrap();
            for x in [0u64, 1, 12345, u64::MAX, 1 << 63] {
                let args = [Val::u64(x), Val::u64(x ^ 0x55)];
                forge_interp::check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    /// The blocks of sums are only looked up when one asks: each block of a
    /// function gets its own answer, in whatever order they ask.
    #[test]
    fn add_const_reassoc_tells_the_blocks_of_one_function_apart() {
        let src = "func @f(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k = iconst.i64 40
  far1 = iadd x, k
  far2 = iadd x, k
  near0 = iadd y, k
  r0 = iadd near0, x
  c = icmp ult r0, y
  brif c, block1, block2
block1:
  near1 = iadd r0, k
  s1 = imul near1, y
  t1 = iadd far1, s1
  near1b = iadd y, k
  r1 = iadd near1b, t1
  return r1
block2:
  t2 = iadd far2, y
  return t2
}
";
        let before = parse_module(src).unwrap();
        verify_module(&before).unwrap();
        let mut m = before.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::run_pass("instcombine", f, &cx));
        let adds_const = |v: Value| {
            matches!(f.value_inst_data(v), Some(&InstData::Binary { op: BinaryOp::Iadd, args: [_, k] }) if f.iconst_value(f.resolve(k)).is_some())
        };
        let returned = |b: usize| match *f.inst(f.terminator(f.layout[b]).unwrap()) {
            InstData::Return { args } => f.list(args)[0],
            _ => unreachable!(),
        };
        // `(y + 40) + ..` of block1 is a sum of its own block; `far2` is not.
        assert!(adds_const(returned(1)), "{f}");
        assert!(!adds_const(returned(2)), "{f}");
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(f.layout[0]).unwrap()) else { unreachable!() };
        let Some(&InstData::Icmp { args: [r0, _], .. }) = f.value_inst_data(cond) else { unreachable!("{f}") };
        assert!(adds_const(r0), "{f}");
        verify_module(&m).unwrap();
        for (x, y) in [(0u64, 0u64), (7, 1000), (u64::MAX - 20, 9), (1 << 63, u64::MAX)] {
            let args = [Val::u64(x), Val::u64(y)];
            forge_interp::check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn add_const_reassoc_skips_multi_use_and_cross_block() {
        let src = r#"
func @multi_use(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k = iconst.i64 40
  a = iadd x, k
  s = iadd a, y
  r = bxor s, a
  return r
}
func @cross_block(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  k = iconst.i64 40
  a = iadd x, k
  jump block1
block1:
  r = iadd a, y
  return r
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for name in ["multi_use", "cross_block"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(!crate::run_pass("instcombine", f, &cx), "{name} must not rewrite:\n{f}");
        }
    }

    #[test]
    fn add_const_reassoc_does_not_ping_pong_with_licm() {
        use forge_interp::check_refines;

        let src = r#"
func @loop_inv(i64, i64, i64) -> i64 export {
block0(base: i64, n: i64, seed: i64):
  zero = iconst.i64 0
  jump block1(zero, seed)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = iconst.i64 48
  t = iadd i, off
  u = iadd t, base
  acc2 = bxor acc, u
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("loop_inv").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();

        // First round: `licm` regroups `(i + 48) + base` -> `i + (base + 48)`
        // and hoists `base + 48` into the preheader; `instcombine` leaves it there.
        assert!(crate::run_pass("licm", f, &cx), "licm should hoist invariant add:\n{f}");
        let _ = crate::run_pass("instcombine", f, &cx);
        let _ = crate::run_pass("dce", f, &cx);

        // Second round: both passes must report zero changes (no ping-pong).
        assert!(!crate::run_pass("licm", f, &cx), "second licm must not change IR:\n{f}");
        assert!(!crate::run_pass("instcombine", f, &cx), "second instcombine must not change IR:\n{f}");
        verify_module(&m).unwrap();

        for base in [0u64, 17, u64::MAX - 10] {
            for n in [0u64, 1, 5] {
                let args = [Val::u64(base), Val::u64(n), Val::u64(0x1234)];
                check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
            }
        }
    }

    #[test]
    fn uext_trunc_eliminates_redundant_narrow_when_umax_fits() {
        use forge_interp::check_refines;

        let src = r#"
func @u32_to_u8_to_u64_fold(i32) -> i64 export {
block0(x: i32):
  s = iconst.i32 24
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i64 t
  return r
}
func @u32_to_u8_to_u64_keep(i32) -> i64 export {
block0(x: i32):
  s = iconst.i32 23
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i64 t
  return r
}
func @u16_to_u8_to_u32_fold(i16) -> i32 export {
block0(x: i16):
  s = iconst.i16 8
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i32 t
  return r
}
func @u16_to_u8_to_u32_keep(i16) -> i32 export {
block0(x: i16):
  s = iconst.i16 7
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i32 t
  return r
}
func @u64_to_u8_to_u128_fold(i64) -> i128 export {
block0(x: i64):
  s = iconst.i64 56
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i128 t
  return r
}
func @u64_to_u8_to_u128_keep(i64) -> i128 export {
block0(x: i64):
  s = iconst.i64 55
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i128 t
  return r
}
func @u64_to_u8_to_u32_fold(i64) -> i32 export {
block0(x: i64):
  s = iconst.i64 56
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i32 t
  return r
}
func @u64_to_u8_to_u32_keep(i64) -> i32 export {
block0(x: i64):
  s = iconst.i64 55
  y = ushr x, s
  t = trunc.i8 y
  r = uext.i32 t
  return r
}
func @u128_to_u64_to_u128_fold(i128) -> i128 export {
block0(x: i128):
  s = iconst.i128 64
  y = ushr x, s
  t = trunc.i64 y
  r = uext.i128 t
  return r
}
func @u128_to_u64_to_u128_keep(i128) -> i128 export {
block0(x: i128):
  s = iconst.i128 63
  y = ushr x, s
  t = trunc.i64 y
  r = uext.i128 t
  return r
}
func @sext_keep(i32) -> i64 export {
block0(x: i32):
  s = iconst.i32 24
  y = ushr x, s
  t = trunc.i8 y
  r = sext.i64 t
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "must reach fixpoint:\n{f}");
        }
        verify_module(&m).unwrap();

        let ir_of = |name: &str| m.body(m.decls.func_by_name(name).unwrap()).unwrap().to_string();

        // Positive folds: redundant trunc.i8 / trunc.i64 is removed.
        for name in ["u32_to_u8_to_u64_fold", "u16_to_u8_to_u32_fold", "u64_to_u8_to_u128_fold"] {
            let ir = ir_of(name);
            assert!(!ir.contains("trunc"), "{name} should drop trunc:\n{ir}");
            assert!(ir.contains("uext."), "{name} should widen y directly:\n{ir}");
        }
        let fold_narrow = ir_of("u64_to_u8_to_u32_fold");
        assert!(fold_narrow.contains("trunc.i32") && !fold_narrow.contains("trunc.i8") && !fold_narrow.contains("uext"), "{fold_narrow}");
        let fold_same = ir_of("u128_to_u64_to_u128_fold");
        assert!(!fold_same.contains("trunc") && !fold_same.contains("uext"), "{fold_same}");

        // Negative cases: umax exceeds mask(from) or op is sext, so trunc must stay.
        for name in [
            "u32_to_u8_to_u64_keep",
            "u16_to_u8_to_u32_keep",
            "u64_to_u8_to_u128_keep",
            "u64_to_u8_to_u32_keep",
            "u128_to_u64_to_u128_keep",
            "sext_keep",
        ] {
            let ir = ir_of(name);
            assert!(ir.contains("trunc."), "{name} must keep trunc:\n{ir}");
        }

        for name in ["u32_to_u8_to_u64_fold", "u32_to_u8_to_u64_keep", "sext_keep"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [0u32, 0x0080_0000, 0x0100_0000, 0x7f80_0000, 0x8000_0000, 0xff80_0000, u32::MAX] {
                let args = [Val::i32(x as i32)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
        for name in ["u16_to_u8_to_u32_fold", "u16_to_u8_to_u32_keep"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [0u16, 0x0080, 0x0100, 0x8000, 0xff80, u16::MAX] {
                let args = [Val::i16(x as i16)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
        for name in [
            "u64_to_u8_to_u128_fold",
            "u64_to_u8_to_u128_keep",
            "u64_to_u8_to_u32_fold",
            "u64_to_u8_to_u32_keep",
        ] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [0u64, 1u64 << 55, 1u64 << 56, 0x8000_0000_0000_0000, u64::MAX] {
                let args = [Val::u64(x)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
        for name in ["u128_to_u64_to_u128_fold", "u128_to_u64_to_u128_keep"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in [0u128, 1u128 << 63, 1u128 << 64, 1u128 << 127, u128::MAX] {
                let args = [Val::new(Type::I128, x)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn isub_cancels_through_reassociated_outer_add_const() {
        use forge_interp::check_refines;

        let src = r#"
func @end_minus_p(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  c8 = iconst.i64 8
  t = iadd n, c8
  end = iadd p, t
  d = isub end, p
  return d
}
func @end_minus_p_swapped(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  c8 = iconst.i64 8
  t = iadd n, c8
  end = iadd t, p
  d = isub end, p
  return d
}
func @p_minus_end(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  c8 = iconst.i64 8
  t = iadd n, c8
  end = iadd p, t
  d = isub p, end
  return d
}
func @p_minus_end_swapped(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  c8 = iconst.i64 8
  t = iadd n, c8
  end = iadd t, p
  d = isub p, end
  return d
}
func @p_minus_end_i32_min(i32, i32) -> i32 export {
block0(p: i32, n: i32):
  cm = iconst.i32 -2147483648
  t = iadd n, cm
  end = iadd p, t
  d = isub p, end
  return d
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            assert!(crate::run_pass("instcombine", f, &cx), "expected fold:\n{f}");
            crate::run_pass("dce", f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "must reach fixpoint:\n{f}");
        }
        verify_module(&m).unwrap();

        for name in ["end_minus_p", "end_minus_p_swapped"] {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            let ir = f.to_string();
            assert!(!ir.contains("isub") && !ir.contains("v0,"), "{name} should cancel p to n + 8:\n{ir}");
            assert!(ir.contains("iadd v1,") && ir.contains("iconst.i64 8"), "{name}:\n{ir}");
        }
        for name in ["p_minus_end", "p_minus_end_swapped"] {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            let ir = f.to_string();
            assert!(!ir.contains("iadd") && !ir.contains("v0,"), "{name} should cancel p to -8 - n:\n{ir}");
            assert!(ir.contains("isub ") && ir.contains("iconst.i64 -8"), "{name}:\n{ir}");
        }
        let min_ir = m.body(m.decls.func_by_name("p_minus_end_i32_min").unwrap()).unwrap().to_string();
        assert!(!min_ir.contains("iadd") && min_ir.contains("isub "), "{min_ir}");

        let vals64 = [0u64, 1, 8, u64::MAX, i64::MAX as u64, i64::MIN as u64];
        for name in ["end_minus_p", "end_minus_p_swapped", "p_minus_end", "p_minus_end_swapped"] {
            let id = m.decls.func_by_name(name).unwrap();
            for &p in &vals64 {
                for &n in &vals64 {
                    let args = [Val::u64(p), Val::u64(n)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
        let min_id = m.decls.func_by_name("p_minus_end_i32_min").unwrap();
        for p in [0i32, 1, -1, i32::MIN, i32::MAX] {
            for n in [0i32, 1, -1, i32::MIN, i32::MAX] {
                let args = [Val::i32(p), Val::i32(n)];
                check_refines(&run_outcome(&orig, min_id, &args, 100), &run_outcome(&m, min_id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn add_const_reassoc_keeps_loop_carried_reductions_one_step() {
        use forge_interp::check_refines;

        // Reductions: `acc` is computed into the value the back edge passes for
        // it, so `acc + (x + 1)` must not become `(acc + x) + 1`.
        let src = r#"
func @reduce(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  zero = iconst.i64 0
  jump block1(zero, seed)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  c3 = iconst.i64 3
  x = imul i, c3
  one = iconst.i64 1
  t = iadd x, one
  acc2 = iadd acc, t
  inc = iconst.i64 1
  i2 = iadd i, inc
  jump block1(i2, acc2)
block3:
  return acc
}
func @reduce_swapped(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  zero = iconst.i64 0
  jump block1(zero, seed)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  c3 = iconst.i64 3
  x = imul i, c3
  one = iconst.i64 1
  t = iadd one, x
  acc2 = iadd t, acc
  inc = iconst.i64 1
  i2 = iadd i, inc
  jump block1(i2, acc2)
block3:
  return acc
}
func @two_steps(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  zero = iconst.i64 0
  jump block1(zero, seed)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  c3 = iconst.i64 3
  a = imul i, c3
  one = iconst.i64 1
  t1 = iadd a, one
  s1 = iadd acc, t1
  c5 = iconst.i64 5
  b = imul i, c5
  two = iconst.i64 2
  t2 = iadd b, two
  s2 = iadd s1, t2
  inc = iconst.i64 1
  i2 = iadd i, inc
  jump block1(i2, s2)
block3:
  return acc
}
func @through_xor(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  zero = iconst.i64 0
  jump block1(zero, seed)
block1(i: i64, h: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  c3 = iconst.i64 3
  x = imul i, c3
  one = iconst.i64 1
  t = iadd x, one
  s = iadd h, t
  k = iconst.i64 -7046029254386353131
  h2 = bxor s, k
  inc = iconst.i64 1
  i2 = iadd i, inc
  jump block1(i2, h2)
block3:
  return h
}
func @bottom(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  zero = iconst.i64 0
  jump block1(zero, seed)
block1(i: i64, acc: i64):
  c3 = iconst.i64 3
  x = imul i, c3
  one = iconst.i64 1
  t = iadd x, one
  acc2 = iadd acc, t
  i2 = iadd i, one
  go = icmp ult i2, n
  brif go, block1(i2, acc2), block2(acc2)
block2(r: i64):
  return r
}
func @ptr_walk(i64, i64, i64) -> i64 export {
block0(p0: i64, n: i64, end: i64):
  zero = iconst.i64 0
  jump block1(p0, zero)
block1(p: i64, acc: i64):
  go = icmp ult p, end
  brif go, block2, block3
block2:
  c8 = iconst.i64 8
  off = iadd n, c8
  addr = iadd p, off
  acc2 = bxor acc, addr
  c16 = iconst.i64 16
  p2 = iadd p, c16
  jump block1(p2, acc2)
block3:
  return acc
}
func @entry_base(i64, i64) -> i64 export {
block0(base: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  c8 = iconst.i64 8
  off = iadd i, c8
  addr = iadd base, off
  acc2 = bxor acc, addr
  inc = iconst.i64 1
  i2 = iadd i, inc
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            crate::run_passes(&["instcombine", "dce"], f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "must reach fixpoint:\n{f}");
        }
        verify_module(&m).unwrap();

        // Instructions from `v` down to `acc` on the longest path.
        fn steps_from(f: &Function, v: Value, acc: Value) -> Option<usize> {
            let v = f.resolve(v);
            if v == acc {
                return Some(0);
            }
            let InstData::Binary { args, .. } = *f.value_inst_data(v)? else { return None };
            args.iter().filter_map(|&a| steps_from(f, a, acc)).max().map(|d| d + 1)
        }
        // Steps on the recurrence of the second parameter of `block1`.
        let carried_steps = |name: &str| -> usize {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            let h = f.layout[1];
            let acc = f.block_params(h)[1];
            let mut steps = None;
            for &b in &f.layout {
                let Some(t) = f.terminator(b) else { continue };
                for e in 0..num_edges(f, t) {
                    let dest = edge(f, t, e);
                    if dest.block == h && b != f.layout[0] {
                        steps = steps_from(f, f.list(dest.args)[1], acc);
                    }
                }
            }
            steps.unwrap_or_else(|| panic!("{name}: back edge does not carry acc:\n{f}"))
        };
        for (name, want) in [("reduce", 1), ("reduce_swapped", 1), ("two_steps", 2), ("through_xor", 2), ("bottom", 1)] {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!(carried_steps(name), want, "{name}: constant was moved onto the loop-carried chain:\n{f}");
        }

        // Address sums whose base is no reduction still take the constant out.
        for name in ["ptr_walk", "entry_base"] {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            let folded = f.layout_insts().any(|(_, i)| {
                matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, args: [x, k] }
                    if f.iconst_value(f.resolve(k)) == Some(8)
                        && matches!(f.value_inst_data(f.resolve(x)), Some(InstData::Binary { op: BinaryOp::Iadd, .. })))
            });
            assert!(folded, "{name}: `p + (n + 8)` should become `(p + n) + 8`:\n{f}");
        }

        let vals = [0u64, 1, 7, u64::MAX, i64::MIN as u64];
        for name in ["reduce", "reduce_swapped", "two_steps", "through_xor", "bottom"] {
            let id = m.decls.func_by_name(name).unwrap();
            for n in [0u64, 1, 2, 9] {
                for &seed in &vals {
                    let args = [Val::u64(n), Val::u64(seed)];
                    check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
                }
            }
        }
        let walk = m.decls.func_by_name("ptr_walk").unwrap();
        for p0 in [0u64, 3] {
            for &n in &vals {
                for end in [0u64, 40, 160] {
                    let args = [Val::u64(p0), Val::u64(n), Val::u64(end)];
                    check_refines(&run_outcome(&orig, walk, &args, 10_000), &run_outcome(&m, walk, &args, 10_000)).unwrap();
                }
            }
        }
        let entry = m.decls.func_by_name("entry_base").unwrap();
        for &base in &vals {
            for n in [0u64, 1, 9] {
                let args = [Val::u64(base), Val::u64(n)];
                check_refines(&run_outcome(&orig, entry, &args, 10_000), &run_outcome(&m, entry, &args, 10_000)).unwrap();
            }
        }
    }

    #[test]
    fn add_const_reassoc_leaves_sum_reduction_vectorizable() {
        // `sum = sum.wrapping_add(x.wrapping_mul(3).wrapping_add(1))` over a
        // `u32` slice: the update stays `sum + t`, which `loop_vectorize`
        // takes for a reduction.
        let src = r#"
func @kernel(i64, i64) -> i32 export {
block0(xs: i64, n: i64):
  zero = iconst.i64 0
  z32 = iconst.i32 0
  jump block1(zero, z32)
block1(i: i64, sum: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  c2 = iconst.i64 2
  off = ishl i, c2
  addr = iadd xs, off
  x = load.i32 notrap aligned addr
  c3 = iconst.i32 3
  mx = imul x, c3
  one = iconst.i32 1
  t = iadd mx, one
  sum2 = iadd sum, t
  inc = iconst.i64 1
  i2 = iadd i, inc
  jump block1(i2, sum2)
block3:
  return sum
}
"#;
        let mut m = parse_module(src).unwrap();
        m.decls.aarch64 = true;
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[0].as_mut().unwrap();
        crate::run_passes(&["instcombine", "dce"], f, &cx);
        assert!(crate::run_pass("loop_vectorize", f, &cx), "sum reduction must vectorize after instcombine:\n{f}");
        verify_module(&m).unwrap();
    }

    /// `(x + k) + y` and `y + (x + k)` in type `ty`.
    fn add_const_module(ty: &str, k: i128) -> Module {
        let m = parse_module(&format!(
            r#"
func @left({ty}, {ty}) -> {ty} export {{
block0(x: {ty}, y: {ty}):
  k = iconst.{ty} {k}
  a = iadd x, k
  r = iadd a, y
  return r
}}
func @right({ty}, {ty}) -> {ty} export {{
block0(x: {ty}, y: {ty}):
  k = iconst.{ty} {k}
  a = iadd x, k
  r = iadd y, a
  return r
}}
"#
        ))
        .unwrap();
        verify_module(&m).unwrap();
        m
    }

    /// Constant operand of the sum `f` returns, if it has one.
    fn returned_add_const(f: &Function) -> Option<u128> {
        let ret = f.terminator(f.layout[0])?;
        let InstData::Return { args } = *f.inst(ret) else { return None };
        let InstData::Binary { op: BinaryOp::Iadd, args: [_, k] } = *f.value_inst_data(f.list(args)[0])? else { return None };
        iconst_of(f, k).map(|(_, bits)| bits)
    }

    /// Runs `instcombine` on both functions of [`add_const_module`] and checks
    /// that the constant is outermost exactly when `moves`.
    fn check_add_const_moves(ty: Type, k: i128, moves: bool) {
        use forge_interp::check_refines;

        let orig = add_const_module(&ty.to_string(), k);
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for name in ["left", "right"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(crate::run_pass("instcombine", f, &cx), moves, "{name} {ty} {k}:\n{f}");
            crate::run_pass("dce", f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "{name} {ty} {k} must reach fixpoint:\n{f}");
            assert_eq!(returned_add_const(f), moves.then(|| mask(ty, k as u128)), "{name} {ty} {k}:\n{f}");
        }
        verify_module(&m).unwrap();
        let vals = [0, 1, k as u128, (k as u128).wrapping_neg(), u128::MAX, 1 << (ty.bits() - 1)];
        for name in ["left", "right"] {
            let id = m.decls.func_by_name(name).unwrap();
            for x in vals {
                for y in vals {
                    let args = [Val::new(ty, mask(ty, x)), Val::new(ty, mask(ty, y))];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn add_const_reassoc_moves_small_constants_outermost() {
        for ty in [Type::I32, Type::I64, Type::I128] {
            for k in [4, -8, 0x1000, -(1 << 20), (1 << 24) - 1, 1 - (1 << 24)] {
                check_add_const_moves(ty, k, true);
            }
        }
    }

    #[test]
    fn add_const_reassoc_keeps_large_constants_inner() {
        for k in [0x5a82_7999, 0xca62_c1d6_u32 as i32 as i128, -0x0200_0000, 1 << 24, -(1 << 24), i128::from(i32::MIN)] {
            check_add_const_moves(Type::I32, k, false);
        }
        for k in [0x428a_2f98_d728_ae22, 0xb5c0_fbcf_ec4d_3b2f_u64 as i64 as i128, -0x0200_0000, 1 << 24, -(1 << 24), i128::from(i64::MIN)] {
            check_add_const_moves(Type::I64, k, false);
        }
        for k in [1 << 24, -(1 << 24), 1 << 40] {
            check_add_const_moves(Type::I128, k, false);
        }
    }

    /// Every `i8` and `i16` constant is below 2^24, so narrow sums always take
    /// the constant out: it fits two `add` immediates.
    #[test]
    fn add_const_reassoc_moves_every_narrow_constant() {
        for k in [1, -1, 0x55, i128::from(i8::MAX), i128::from(i8::MIN)] {
            check_add_const_moves(Type::I8, k, true);
        }
        for k in [1, -8, 0x1000, 0x5a82, i128::from(i16::MAX), i128::from(i16::MIN)] {
            check_add_const_moves(Type::I16, k, true);
        }
    }

    #[test]
    fn add_const_reassoc_keeps_sha_round_constant_on_first_add() {
        let src = r#"
func @sha1_round(i32, i32, i32, i32) -> i32 export {
block0(e: i32, w: i32, f: i32, a5: i32):
  k = iconst.i32 1518500249
  t1 = iadd e, k
  t2 = iadd t1, w
  t3 = iadd t2, f
  t4 = iadd t3, a5
  return t4
}
func @sha512_round(i64, i64, i64, i64) -> i64 export {
block0(h: i64, w: i64, ch: i64, s1: i64):
  k = iconst.i64 4794697086780616226
  t1 = iadd h, k
  t2 = iadd t1, w
  t3 = iadd t2, ch
  t4 = iadd t3, s1
  return t4
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for f in m.bodies.iter_mut().flatten() {
            assert!(!crate::run_pass("instcombine", f, &cx), "round constant must stay on the first add:\n{f}");
        }
    }

    #[test]
    fn add_const_reassoc_merges_two_constants_of_any_size() {
        use forge_interp::check_refines;

        let src = r#"
func @large_large(i32, i32) -> i32 export {
block0(x: i32, y: i32):
  k1 = iconst.i32 1518500249
  k2 = iconst.i32 1859775393
  a = iadd x, k1
  b = iadd y, k2
  r = iadd a, b
  return r
}
func @small_large(i32, i32) -> i32 export {
block0(x: i32, y: i32):
  k1 = iconst.i32 4
  k2 = iconst.i32 1518500249
  a = iadd x, k1
  b = iadd y, k2
  r = iadd a, b
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for (name, want) in [("large_large", 0x5a82_7999_u32.wrapping_add(0x6ed9_eba1)), ("small_large", 0x5a82_799d)] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(crate::run_pass("instcombine", f, &cx), "{name} should merge:\n{f}");
            crate::run_pass("dce", f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "{name} must reach fixpoint:\n{f}");
            assert_eq!(returned_add_const(f), Some(u128::from(want)), "{name}:\n{f}");
            assert_eq!(f.to_string().matches("iadd").count(), 2, "{name}:\n{f}");
            for x in [0i32, 1, -1, i32::MIN, i32::MAX] {
                for y in [0i32, 1, -1, i32::MIN, i32::MAX] {
                    let args = [Val::i32(x), Val::i32(y)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
        verify_module(&m).unwrap();
    }

    /// A field offset stays out of a wide constant on 64-bit targets:
    /// `(o + W) + 8`, with `W` beyond a signed 32-bit displacement (a
    /// fixed-address arena base), keeps `o + W` (the object's address) and
    /// the 8 moves into the displacement of the access through it. As
    /// `o + (W + 8)` the field would need its own 64-bit constant and the
    /// object's address would no longer be shared with its other fields.
    #[test]
    fn add_const_keeps_wide_base_apart_from_field_offsets() {
        let src = r#"
func @plain(i32) -> i64 export {
block0(h: i32):
  w = iconst.i64 70373039144960
  x = uext.i64 h
  s = iconst.i64 3
  o = ishl x, s
  p = iadd o, w
  e = iconst.i64 8
  q = iadd p, e
  a = load.i64 notrap p
  b = load.i64 notrap q
  r = iadd a, b
  return r
}
func @nonnull(i32) -> i64 export {
block0(h: i32):
  w = iconst.i64 70373039144960
  x = uext.i64 h
  s = iconst.i64 3
  o = ishl x, s
  p = iadd o, w
  n = nonnull.i64 p
  e = iconst.i64 24
  q = iadd n, e
  a = load.i64 notrap n
  b = load.i32 notrap q
  c = uext.i64 b
  r = iadd a, c
  return r
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for (name, off) in [("plain", 8), ("nonnull", 24)] {
            let id = m.decls.func_by_name(name).unwrap();
            crate::run_passes(&["instcombine", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            assert_eq!(ir.matches("iconst.i64 70373039144960").count(), 1, "{name}: one wide constant:\n{ir}");
            assert!(!ir.contains(&format!("iconst.i64 {}", 70373039144960_i64 + off)), "{name}: no W + {off}:\n{ir}");
            assert!(ir.contains(&format!("+{off}\n")), "{name}: {off} in the access's displacement:\n{ir}");
        }
        verify_module(&m).unwrap();
    }

    /// Where `(x + k1) + k` still becomes `x + (k1 + k)`: `k1` fits a
    /// signed 32-bit displacement, `k` does not, nothing else reads `x + k1`
    /// (a recurrence `x' = (x + W) + 8` keeps one addition per trip), or
    /// pointers are 32 bits. Kept apart or merged, the sum wraps to the same
    /// value.
    #[test]
    fn add_const_wide_base_boundaries() {
        use forge_interp::check_refines;

        for (head, k1, k, shared, kept) in [
            ("", 0x8000_0000_i64, 8_i64, true, true),
            ("", -0x8000_0001, -8, true, true),
            ("", i64::MAX - 3, 8, true, true),
            ("", i64::MIN, -1, true, true),
            ("", 0x8000_0000, i64::from(i32::MIN), true, true),
            ("", 0x8000_0000, 8, false, false),
            ("", 0x7fff_ffff, 8, true, false),
            ("", i64::from(i32::MIN), -1, true, false),
            ("", 0x8000_0000, 0x8000_0000, true, false),
            ("ptr32\n", 0x8000_0000, 8, true, false),
        ] {
            let ret = if shared { "r = bxor q, p\n  return r" } else { "return q" };
            let src = format!(
                "{head}func @f(i64) -> i64 export {{\nblock0(o: i64):\n  w = iconst.i64 {k1}\n  p = iadd o, w\n  e = iconst.i64 {k}\n  q = iadd p, e\n  {ret}\n}}\n"
            );
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(&["instcombine", "dce"], f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "{src}: must reach fixpoint:\n{f}");
            let has = |v: i64| f.layout_insts().any(|(_, i)| f.inst_results(i).any(|r| f.iconst_value(r) == Some(v)));
            let adds = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })).count();
            if kept {
                assert!(adds == 2 && has(k1) && has(k) && !has(k1.wrapping_add(k)), "{src}: o + k1 kept:\n{f}");
            } else {
                assert!(has(k1.wrapping_add(k)), "{src}: merged:\n{f}");
            }
            for o in [0u64, 8, 0x7fff_ffff, u64::MAX, i64::MIN as u64, (k1 as u64).wrapping_neg()] {
                let args = [Val::u64(o)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
            verify_module(&m).unwrap();
        }
    }

    /// `isub` still cancels `p` around a large constant that stays inner:
    /// `(p + (n + C)) - p -> n + C` and `p - (p + (n + C)) -> (-C) - n`.
    #[test]
    fn isub_cancels_around_large_inner_add_const() {
        use forge_interp::check_refines;

        let mut src = String::new();
        for (name, end, d) in [
            ("end_minus_p", "p, t", "end, p"),
            ("end_minus_p_swapped", "t, p", "end, p"),
            ("p_minus_end", "p, t", "p, end"),
            ("p_minus_end_swapped", "t, p", "p, end"),
        ] {
            src.push_str(&format!(
                r#"
func @{name}(i64, i64) -> i64 export {{
block0(p: i64, n: i64):
  k = iconst.i64 4794697086780616226
  t = iadd n, k
  end = iadd {end}
  d = isub {d}
  return d
}}
"#
            ));
        }
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        for (name, op, k) in [
            ("end_minus_p", "iadd", 4794697086780616226i64),
            ("end_minus_p_swapped", "iadd", 4794697086780616226),
            ("p_minus_end", "isub", -4794697086780616226),
            ("p_minus_end_swapped", "isub", -4794697086780616226),
        ] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(crate::run_pass("instcombine", f, &cx), "{name} should fold:\n{f}");
            crate::run_pass("dce", f, &cx);
            assert!(!crate::run_pass("instcombine", f, &cx), "{name} must reach fixpoint:\n{f}");
            let insts: Vec<InstData> = f.layout_insts().map(|(_, i)| *f.inst(i)).collect();
            assert_eq!(insts.len(), 3, "{name} should be one constant, one {op} and the return:\n{f}");
            assert!(f.to_string().contains(op), "{name}:\n{f}");
            assert!(f.layout_insts().any(|(_, i)| f.inst_results(i).any(|v| f.iconst_value(v) == Some(k))), "{name}:\n{f}");
            for p in [0u64, 1, u64::MAX, i64::MIN as u64] {
                for n in [0u64, 1, u64::MAX, k as u64, (k as u64).wrapping_neg()] {
                    let args = [Val::u64(p), Val::u64(n)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
        verify_module(&m).unwrap();
    }
}
