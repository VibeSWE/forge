//! Lower dense constant-producing `switch`es and `brif` equality chains to
//! linear range checks or compact read-only lookup tables.
//!
//! Large enum-to-int and enum-to-`&'static str` `match` expressions (error
//! codes, AST/CSS property names, feature flags) otherwise compile to jump
//! tables with hundreds of code arms or long compare chains in `.text`.
//! Replacing them with a range check (when outputs are linear in the input)
//! or minimal-width `DataKind::ReadOnly` lookup tables shrinks `.text` by
//! 50-100x, reduces total binary size, speeds up downstream codegen, and
//! replaces indirect branches with O(1) loads or `select`s.

use std::sync::atomic::{AtomicU32, Ordering};

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::util::{make1, make_const, remove_unreachable_blocks};

/// Maximum lookup-table span (`max - min + 1`).
const MAX_SPAN: u64 = 1024;
/// Minimum case count for integer lookup tables or linear range folds.
const MIN_INT_CASES: usize = 4;
/// Minimum case count for 64-bit pointer (`SymbolAddr`) lookup tables, so
/// `.text` + `.data.rel.ro` total binary size shrinks too.
const MIN_SYM_CASES: usize = 6;
/// Maximum output columns per switch (covers scalars and `(ptr, len)` slices).
const MAX_COLS: usize = 2;
/// Maximum alignment accepted for pooled read-only data entries.
const MAX_POOL_ALIGN: u32 = 64;
/// Maximum total size of a single pooled read-only byte blob.
const MAX_POOL_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ConstVal {
    Int(Type, u64),
    Sym(Symbol, i32),
}

impl ConstVal {
    fn ty(self, ptr_ty: Type) -> Type {
        match self {
            Self::Int(ty, _) => ty,
            Self::Sym(_, _) => ptr_ty,
        }
    }
}

type ArmVals = SmallVec<[ConstVal; MAX_COLS]>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmDest {
    Return,
    Jump(Block),
}

/// Inspect a case target `bc` (following empty forwarding jumps) and check if
/// it unconditionally either returns constants or jumps to a single join block
/// with constant arguments. Also appends every traversed arm block to `visited`.
fn inspect_arm(
    f: &Function,
    bc: BlockCall,
    decls: &ModuleDecls,
    visited: &mut SmallVec<[Block; 4]>,
) -> Option<(ArmDest, ArmVals)> {
    let mut cur_block = bc.block;
    let mut cur_args: SmallVec<[Value; 4]> = f.list(bc.args).iter().copied().collect();
    let mut bindings: FxHashMap<Value, Value> = FxHashMap::default();

    for _ in 0..4 {
        visited.push(cur_block);
        let params = f.block_params(cur_block);
        if params.len() != cur_args.len() {
            return None;
        }
        for (&p, &a) in params.iter().zip(&cur_args) {
            let resolved = bindings.get(&a).copied().unwrap_or(a);
            bindings.insert(p, resolved);
        }
        let insts = f.block_insts(cur_block);
        let (&term, body) = insts.split_last()?;
        for &i in body {
            match *f.inst(i) {
                InstData::Iconst { .. } | InstData::SymbolAddr { .. } => {}
                InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. } => {}
                _ => return None,
            }
        }
        let eval = |v: Value| -> Option<ConstVal> {
            let v = bindings.get(&v).copied().unwrap_or(v);
            eval_const(f, v, decls, 0)
        };
        match *f.inst(term) {
            InstData::Return { args } => {
                let list = f.list(args);
                if list.is_empty() || list.len() > MAX_COLS {
                    return None;
                }
                let mut vals = ArmVals::new();
                for &v in list {
                    vals.push(eval(v)?);
                }
                return Some((ArmDest::Return, vals));
            }
            InstData::Jump { dest } => {
                let dargs = f.list(dest.args);
                if !dargs.is_empty() && dargs.len() <= MAX_COLS {
                    let mut vals = ArmVals::new();
                    let mut all_const = true;
                    for &v in dargs {
                        if let Some(c) = eval(v) {
                            vals.push(c);
                        } else {
                            all_const = false;
                            break;
                        }
                    }
                    if all_const {
                        // Also check if `dest.block` itself is just a `return params`
                        // trampoline so mixed direct-return and jump-to-return arms unify.
                        if let Some(ret_vals) = trivial_return_block(f, dest.block, &vals) {
                            visited.push(dest.block);
                            return Some((ArmDest::Return, ret_vals));
                        }
                        return Some((ArmDest::Jump(dest.block), vals));
                    }
                }
                cur_block = dest.block;
                cur_args = dargs.iter().map(|&v| bindings.get(&v).copied().unwrap_or(v)).collect();
            }
            _ => return None,
        }
    }
    None
}

fn trivial_return_block(f: &Function, b: Block, incoming: &ArmVals) -> Option<ArmVals> {
    let insts = f.block_insts(b);
    if insts.len() != 1 {
        return None;
    }
    let InstData::Return { args } = *f.inst(insts[0]) else {
        return None;
    };
    let params = f.block_params(b);
    let rargs = f.list(args);
    if rargs.len() != params.len() || rargs.len() != incoming.len() {
        return None;
    }
    let mut out = ArmVals::new();
    for &ra in rargs {
        let pos = params.iter().position(|&p| f.resolve(ra) == p)?;
        out.push(incoming[pos]);
    }
    Some(out)
}

fn eval_const(f: &Function, v: Value, decls: &ModuleDecls, depth: u8) -> Option<ConstVal> {
    if depth > 4 {
        return None;
    }
    let v = f.resolve(v);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Iconst { ty, imm } if ty.is_int() && ty.bits() <= 64 => {
            Some(ConstVal::Int(ty, (imm as u64) & ty.mask()))
        }
        InstData::SymbolAddr { sym: Symbol::Data(did), offset } => {
            if decls.ptr_32 || decls.datas.get(did.index()).is_none() {
                return None;
            }
            Some(ConstVal::Sym(Symbol::Data(did), offset))
        }
        InstData::Unary { op: UnaryOp::NonNull, arg, .. } => eval_const(f, arg, decls, depth + 1),
        InstData::Unary { op: UnaryOp::Uext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let ConstVal::Int(src_ty, imm) = eval_const(f, arg, decls, depth + 1)? else {
                return None;
            };
            Some(ConstVal::Int(ty, (imm & src_ty.mask()) & ty.mask()))
        }
        InstData::Unary { op: UnaryOp::Trunc, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let ConstVal::Int(_, imm) = eval_const(f, arg, decls, depth + 1)? else {
                return None;
            };
            Some(ConstVal::Int(ty, imm & ty.mask()))
        }
        InstData::Unary { op: UnaryOp::Sext, ty, arg } if ty.is_int() && ty.bits() <= 64 => {
            let ConstVal::Int(src_ty, imm) = eval_const(f, arg, decls, depth + 1)? else {
                return None;
            };
            let bits = src_ty.bits();
            let shift = 64 - bits;
            let signed = (((imm << shift) as i64) >> shift) as u64;
            Some(ConstVal::Int(ty, signed & ty.mask()))
        }
        _ => None,
    }
}

fn is_unreachable_trap(f: &Function, bc: BlockCall) -> bool {
    if !f.list(bc.args).is_empty() {
        return false;
    }
    let insts = f.block_insts(bc.block);
    insts.len() == 1 && matches!(*f.inst(insts[0]), InstData::Trap { code } if code.0 == 1)
}

/// Recognized branch equality test on an integer value `x`: `x == k` jumps to
/// `hit`, otherwise `miss`.
fn match_eq_brif(f: &Function, b: Block, expected_arg: Option<Value>) -> Option<(Value, u64, BlockCall, BlockCall)> {
    let insts = f.block_insts(b);
    let &term = insts.last()?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else {
        return None;
    };
    let cond = f.resolve(cond);
    // Pattern 1: `brif x, nonzero_dest, zero_dest` (tests `x == 0`).
    let ty = f.value_type(cond);
    if ty.is_int()
        && ty.bits() <= 64
        && expected_arg.is_none_or(|a| a == cond)
        && !matches!(f.value_inst_data(cond), Some(InstData::Icmp { .. }))
    {
        return Some((cond, 0, else_dest, then_dest));
    }
    // Pattern 2: `c = icmp eq/ne x, k; brif c, ...`.
    let InstData::Icmp { cc, args: [lhs, rhs] } = *f.value_inst_data(cond)? else {
        return None;
    };
    if !matches!(cc, IntCC::Eq | IntCC::Ne) {
        return None;
    }
    let (lhs, rhs) = (f.resolve(lhs), f.resolve(rhs));
    let (x, k) = if let Some(k) = f.iconst_value(rhs) {
        (lhs, k as u64)
    } else {
        let k = f.iconst_value(lhs)?;
        (rhs, k as u64)
    };
    let xty = f.value_type(x);
    if !xty.is_int() || xty.bits() > 64 || expected_arg.is_some_and(|a| a != x) {
        return None;
    }
    let k = k & xty.mask();
    let (hit, miss) = if cc == IntCC::Eq {
        (then_dest, else_dest)
    } else {
        (else_dest, then_dest)
    };
    Some((x, k, hit, miss))
}

type BrifChain = (Value, Vec<(u64, BlockCall)>, BlockCall, Vec<Block>);

/// Walk a linear `brif(icmp eq x, k)` chain starting at `start` and extract
/// `(arg, cases, default, intermediate_blocks)` if it has >= `MIN_INT_CASES`
/// cases and every intermediate block is side-effect-free with a single pred.
fn match_brif_chain(f: &Function, start: Block, preds: &[u32]) -> Option<BrifChain> {
    let (arg, k0, hit0, mut cur_miss) = match_eq_brif(f, start, None)?;
    let mut cases = vec![(k0, hit0)];
    let mut seen_keys = rustc_hash::FxHashSet::default();
    seen_keys.insert(k0);
    let mut visited = rustc_hash::FxHashSet::default();
    visited.insert(start);
    let mut intermediates = Vec::new();

    while cur_miss.args.is_empty() && f.block_params(cur_miss.block).is_empty() {
        let nb = cur_miss.block;
        if preds[nb.index()] != 1 || !visited.insert(nb) {
            break;
        }
        let insts = f.block_insts(nb);
        let Some((&_term, body)) = insts.split_last() else {
            break;
        };
        if !body.iter().all(|&i| matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. })) {
            break;
        }
        let Some((_, k, hit, next_miss)) = match_eq_brif(f, nb, Some(arg)) else {
            break;
        };
        intermediates.push(nb);
        if seen_keys.insert(k) {
            cases.push((k, hit));
        }
        cur_miss = next_miss;
        if cases.len() >= MAX_SPAN as usize {
            break;
        }
    }
    if cases.len() < MIN_INT_CASES {
        return None;
    }
    Some((arg, cases, cur_miss, intermediates))
}

#[derive(Clone, Copy)]
enum ColPlan {
    /// Every entry has the same constant.
    Const(ConstVal),
    /// Linear integer function of `idx = arg - min`: `base + step * idx`
    /// (in `res_ty`, wrapping).
    Linear { res_ty: Type, base: u64, step: u64 },
    /// 1-bit register-packed 2-value LUT (`span <= 64`, outputs in `{v0, v1}`):
    /// bit `i` of `mask` is `1` when entry `i` equals `v1`, `0` when `v0`.
    Bitmask { res_ty: Type, v0: u64, v1: u64, mask: u64 },
    /// Narrow register-packed biased LUT (`width ∈ {2, 4, 8}`, `span * width <= 64`):
    /// `res = base + ((packed >> (idx << log2(width))) & ((1 << width) - 1))`
    /// (wrapping in `res_ty`).
    PackedBits { res_ty: Type, base: u64, width: u8, packed: u64 },
    /// Compact read-only integer table (`store_ty` widened via `signed` to `res_ty`,
    /// optionally biased by `base` when `base != 0`, in which case `signed == false`).
    IntTable { res_ty: Type, store_ty: Type, signed: bool, base: u64 },
    /// 64-bit read-only pointer table (`SymbolAddr`).
    SymTable,
    /// Relocation-free `u16`/`u32` offset table indexing into a single
    /// deduplicated read-only byte pool (`SymbolAddr(pool) + uext(offset)`).
    PoolTable { offset_ty: Type },
}

#[derive(Clone, Copy)]
enum ColData {
    None,
    Table(DataId),
    Pool { offset_table: DataId, pool: DataId },
}

struct PoolLayout {
    offset_ty: Type,
    pool_align: u32,
    pool_bytes: Vec<u8>,
    entry_offsets: Vec<u32>,
    pooled_ids: Vec<DataId>,
}

/// True for local anonymous read-only byte constants (`__forge_alloc.*`) with
/// no relocations, custom section, or linker retention flags. Matches Forge's
/// `unnamed_addr` invariant used by `merge_identical_consts`, `dedup_anon_data`,
/// and object folding: their addresses have no guaranteed identity.
fn is_poolable_anon_data(d: &DataDecl) -> bool {
    d.linkage == Linkage::Local
        && d.kind == DataKind::ReadOnly
        && !d.used
        && !d.compiler_used
        && d.section.is_none()
        && d.relocs.is_empty()
        && !d.bytes.is_empty()
        && d.name.starts_with("__forge_alloc.")
}

fn inst_data_ref(d: &InstData) -> Option<DataId> {
    match *d {
        InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => Some(id),
        _ => None,
    }
}

/// Module-wide `DataId` reference counts and alias set, built lazily on the
/// first poolable `SymTable` candidate to enforce moves-only pooling and prune
/// moved single-use originals.
struct DataRefInfo {
    ref_counts: Vec<u32>,
    aliased: BitSet,
    pooled_candidates: Vec<DataId>,
}

impl DataRefInfo {
    fn build(decls: &ModuleDecls, other_bodies: &[Option<Box<Function>>], cur_func: &Function) -> Self {
        let nd = decls.datas.len();
        let mut ref_counts = vec![0u32; nd];
        let mut aliased = BitSet::new(nd);
        for a in &decls.data_aliases {
            if a.target.index() < nd {
                aliased.insert(a.target.index());
            }
        }
        for d in &decls.datas {
            for r in &d.relocs {
                if let Symbol::Data(id) = r.target
                    && id.index() < nd
                {
                    ref_counts[id.index()] = ref_counts[id.index()].saturating_add(1);
                }
            }
        }
        // (Counted by several threads: a sum does not depend on the order.)
        let counts: Vec<AtomicU32> = ref_counts.into_iter().map(AtomicU32::new).collect();
        let count = |id: DataId| {
            if let Some(c) = counts.get(id.index()) {
                c.fetch_add(1, Ordering::Relaxed);
            }
        };
        let scan_func = |f: &Function| {
            for &blk in &f.layout {
                for &inst in f.block_insts(blk) {
                    if let Some(id) = inst_data_ref(f.inst(inst)) {
                        count(id);
                    }
                }
            }
            // A catch type is a reference too.
            f.eh.iter().flat_map(|eh| &eh.types).for_each(|&id| count(id));
        };
        forge_ir::threads::par_map(other_bodies.len(), 64, |i| {
            if let Some(f) = &other_bodies[i] {
                scan_func(f);
            }
        });
        scan_func(cur_func);
        let ref_counts = counts.into_iter().map(AtomicU32::into_inner).collect();
        Self { ref_counts, aliased, pooled_candidates: Vec::new() }
    }

    fn ref_count(&self, id: DataId) -> u32 {
        self.ref_counts.get(id.index()).copied().unwrap_or(0)
    }

    fn is_aliased(&self, id: DataId) -> bool {
        self.aliased.contains(id.index())
    }

    fn ensure_len(&mut self, nd: usize) {
        if self.ref_counts.len() < nd {
            self.ref_counts.resize(nd, 0);
        }
    }

    fn inc(&mut self, id: DataId) {
        self.ensure_len(id.index() + 1);
        self.ref_counts[id.index()] = self.ref_counts[id.index()].saturating_add(1);
    }

    fn dec_by(&mut self, id: DataId, n: u32) {
        if let Some(c) = self.ref_counts.get_mut(id.index())
            && *c != u32::MAX
        {
            *c = c.saturating_sub(n);
        }
    }
}

/// Cheap local pre-check for whether every entry in `col_vals` is a valid
/// poolable anonymous read-only byte constant, before building `DataRefInfo`.
fn col_may_pool(col_vals: &[ConstVal], decls: &ModuleDecls) -> bool {
    col_vals.iter().all(|&v| {
        let ConstVal::Sym(Symbol::Data(did), addend) = v else {
            return false;
        };
        if addend < 0 {
            return false;
        }
        let Some(d) = decls.datas.get(did.index()) else {
            return false;
        };
        if !is_poolable_anon_data(d) {
            return false;
        }
        let align = d.align.max(1);
        align.is_power_of_two() && align <= MAX_POOL_ALIGN && (addend as usize) <= d.bytes.len()
    })
}

/// Try to replace a `SymTable` column with a relocation-free `u16`/`u32`
/// offset table into one deduplicated read-only byte pool (moves only, never
/// copies).
///
/// Returns `None` (falling back to `SymTable`) whenever any entry is null,
/// out-of-bounds, non-anonymous, writable, reloc-bearing, aliased, over-aligned,
/// exceeds `MAX_POOL_BYTES`/`u32::MAX`, or still has a surviving reference
/// outside this column (including default arms, other columns, or other
/// functions, preserving pointer equality everywhere).
fn plan_pool_layout(
    col_vals: &[ConstVal],
    decls: &ModuleDecls,
    data_refs: &DataRefInfo,
    dead_data_refs: &FxHashMap<DataId, u32>,
    claimed_ids: &FxHashSet<DataId>,
) -> Option<PoolLayout> {
    let mut unique_ids: Vec<DataId> = Vec::new();
    let mut seen_ids: FxHashMap<DataId, usize> = FxHashMap::default();
    let mut entries: Vec<(DataId, usize)> = Vec::with_capacity(col_vals.len());

    for &v in col_vals {
        let ConstVal::Sym(Symbol::Data(did), addend) = v else {
            return None;
        };
        if addend < 0 {
            return None;
        }
        let addend_u = addend as usize;
        let d = decls.datas.get(did.index())?;
        if !is_poolable_anon_data(d) || data_refs.is_aliased(did) {
            return None;
        }
        let align = d.align.max(1);
        if !align.is_power_of_two() || align > MAX_POOL_ALIGN || addend_u > d.bytes.len() {
            return None;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = seen_ids.entry(did) {
            // Moves only: never copy a DataId that still has a surviving
            // reference elsewhere (e.g. from instcombine folding a static load
            // to `symbol_addr`, a surviving default arm, or another column).
            if claimed_ids.contains(&did) {
                return None;
            }
            let total_refs = data_refs.ref_count(did);
            let dead_refs = dead_data_refs.get(&did).copied().unwrap_or(0);
            if total_refs > dead_refs {
                return None;
            }
            e.insert(unique_ids.len());
            unique_ids.push(did);
        }
        entries.push((did, addend_u));
    }

    // Deduplicate identical byte blobs (taking the max required alignment).
    let mut slice_map: FxHashMap<&[u8], (usize, u32)> = FxHashMap::default();
    let mut unique_slices: Vec<(&[u8], u32)> = Vec::new();
    let mut id_to_slice: Vec<usize> = Vec::with_capacity(unique_ids.len());

    for &did in &unique_ids {
        let d = &decls.datas[did.index()];
        let align = d.align.max(1);
        let sidx = match slice_map.entry(d.bytes.as_slice()) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let (idx, cur_align) = e.get_mut();
                if align > *cur_align {
                    *cur_align = align;
                    unique_slices[*idx].1 = align;
                }
                *idx
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let idx = unique_slices.len();
                e.insert((idx, align));
                unique_slices.push((d.bytes.as_slice(), align));
                idx
            }
        };
        id_to_slice.push(sidx);
    }

    // Place higher-alignment entries first to minimize padding, and sort each
    // alignment group in descending lexicographic order so prefix slices reuse
    // the start of a longer slice in O(n log n) with deterministic layout.
    let mut order: Vec<usize> = (0..unique_slices.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let (ba, aa) = unique_slices[a];
        let (bb, ab) = unique_slices[b];
        ab.cmp(&aa).then_with(|| bb.cmp(ba))
    });

    let pool_align = unique_slices.iter().map(|s| s.1).max().unwrap_or(1);
    let mut pool_bytes: Vec<u8> = Vec::new();
    let mut slice_offsets = vec![0usize; unique_slices.len()];
    let mut prev_placed: Option<(&[u8], usize)> = None;

    for sidx in order {
        let (bytes, align) = unique_slices[sidx];
        let align_u = align as usize;
        if let Some((prev_b, prev_off)) = prev_placed
            && prev_off.is_multiple_of(align_u)
            && prev_b.starts_with(bytes)
        {
            slice_offsets[sidx] = prev_off;
            continue;
        }
        let rem = pool_bytes.len() % align_u;
        if rem != 0 {
            pool_bytes.resize(pool_bytes.len() + (align_u - rem), 0);
        }
        let off = pool_bytes.len();
        if off.saturating_add(bytes.len()) > MAX_POOL_BYTES {
            return None;
        }
        pool_bytes.extend_from_slice(bytes);
        slice_offsets[sidx] = off;
        prev_placed = Some((bytes, off));
    }

    let mut entry_offsets = Vec::with_capacity(entries.len());
    let mut max_offset: usize = 0;
    for &(did, addend_u) in &entries {
        let sidx = id_to_slice[seen_ids[&did]];
        let off = slice_offsets[sidx].checked_add(addend_u)?;
        max_offset = max_offset.max(off);
        entry_offsets.push(u32::try_from(off).ok()?);
    }

    let offset_ty = if max_offset <= u16::MAX as usize {
        Type::I16
    } else if max_offset <= u32::MAX as usize {
        Type::I32
    } else {
        return None;
    };

    Some(PoolLayout {
        offset_ty,
        pool_align,
        pool_bytes,
        entry_offsets,
        pooled_ids: unique_ids,
    })
}

/// Minimal modular span `(base, spread)` over `Z / 2^W Z` such that every
/// element `x` satisfies `((x - base) & mask) <= spread`.
fn min_modular_span(vals: &[ConstVal], mask: u64) -> (u64, u64) {
    let mut uniq: SmallVec<[u64; 32]> = vals
        .iter()
        .map(|&v| match v {
            ConstVal::Int(_, x) => x & mask,
            _ => unreachable!(),
        })
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    let mut best_base = uniq[0];
    let mut best_spread = uniq[uniq.len() - 1] - uniq[0];
    for i in 1..uniq.len() {
        let base = uniq[i];
        let spread = uniq[i - 1].wrapping_sub(base) & mask;
        if spread < best_spread {
            best_spread = spread;
            best_base = base;
        }
    }
    (best_base, best_spread)
}

fn plan_column(vals: &[ConstVal], ptr_ty: Type, cases_len: usize, default_val: Option<ConstVal>) -> Option<ColPlan> {
    let first = vals[0];
    if vals.iter().all(|&v| v == first) {
        return Some(ColPlan::Const(first));
    }
    match first {
        ConstVal::Int(res_ty, b0) => {
            if !vals.iter().all(|v| matches!(v, ConstVal::Int(t, _) if *t == res_ty)) {
                return None;
            }
            let mask = res_ty.mask();
            // Check general affine formula: `v[i] == (b0 + step * i) & mask` for any modular stride.
            if vals.len() >= 2 {
                let ConstVal::Int(_, b1) = vals[1] else { unreachable!() };
                let step = b1.wrapping_sub(b0) & mask;
                if step != 0
                    && vals.iter().enumerate().all(|(i, &v)| {
                        let ConstVal::Int(_, x) = v else { return false };
                        b0.wrapping_add(step.wrapping_mul(i as u64)) & mask == x
                    })
                {
                    return Some(ColPlan::Linear { res_ty, base: b0, step });
                }
            }
            // Check 1-bit register-packed 2-value LUT (`span <= 64`, 2 distinct values).
            if vals.len() <= 64 {
                let mut distinct: SmallVec<[u64; 3]> = SmallVec::new();
                for &v in vals {
                    let ConstVal::Int(_, x) = v else { unreachable!() };
                    if !distinct.contains(&x) {
                        distinct.push(x);
                        if distinct.len() > 2 {
                            break;
                        }
                    }
                }
                if distinct.len() == 2 {
                    let (a, b) = (distinct[0], distinct[1]);
                    // Prefer `v0 == default_val` so branchless lowering uses 0 or 1 select;
                    // otherwise prefer `v0 == 0` when one of the two values is zero.
                    let (v0, v1) = match default_val {
                        Some(ConstVal::Int(dt, d)) if dt == res_ty && d == a => (a, b),
                        Some(ConstVal::Int(dt, d)) if dt == res_ty && d == b => (b, a),
                        _ if a == 0 => (a, b),
                        _ if b == 0 => (b, a),
                        _ => (a, b),
                    };
                    let mut bitmask = 0u64;
                    for (i, &v) in vals.iter().enumerate() {
                        let ConstVal::Int(_, x) = v else { unreachable!() };
                        if x == v1 {
                            bitmask |= 1u64 << i;
                        }
                    }
                    return Some(ColPlan::Bitmask { res_ty, v0, v1, mask: bitmask });
                }
            }
            // Compute unsigned/signed ranges and minimal modular spread.
            let mut max_u = 0u64;
            let mut min_s = i64::MAX;
            let mut max_s = i64::MIN;
            let shift = 64 - res_ty.bits();
            for &v in vals {
                let ConstVal::Int(_, x) = v else { unreachable!() };
                max_u = max_u.max(x);
                let sx = ((x << shift) as i64) >> shift;
                min_s = min_s.min(sx);
                max_s = max_s.max(sx);
            }
            let (best_base, best_spread) = min_modular_span(vals, mask);
            // Check 2/4/8-bit register-packed biased `u64` LUT (`span * width <= 64`).
            for width in [2u8, 4, 8] {
                let limit = 1u64 << width;
                if vals.len() * (width as usize) <= 64 && best_spread < limit {
                    let base = if max_u < limit { 0 } else { best_base };
                    let mut packed = 0u64;
                    for (i, &v) in vals.iter().enumerate() {
                        let ConstVal::Int(_, x) = v else { unreachable!() };
                        let d = x.wrapping_sub(base) & mask;
                        debug_assert!(d < limit);
                        packed |= d << (i * (width as usize));
                    }
                    return Some(ColPlan::PackedBits { res_ty, base, width, packed });
                }
            }
            // Pick narrowest integer storage type (unbiased u8/i8 -> biased u8 ->
            // unbiased u16/i16 -> biased u16 -> unbiased u32/i32 -> u64).
            let (store_ty, signed, base) = if res_ty == Type::I8 || max_u <= u8::MAX as u64 {
                (Type::I8, false, 0)
            } else if min_s >= i8::MIN as i64 && max_s <= i8::MAX as i64 {
                (Type::I8, true, 0)
            } else if best_spread <= u8::MAX as u64 {
                (Type::I8, false, best_base)
            } else if res_ty == Type::I16 || max_u <= u16::MAX as u64 {
                (Type::I16, false, 0)
            } else if min_s >= i16::MIN as i64 && max_s <= i16::MAX as i64 {
                (Type::I16, true, 0)
            } else if best_spread <= u16::MAX as u64 {
                (Type::I16, false, best_base)
            } else if res_ty == Type::I32 || max_u <= u32::MAX as u64 {
                (Type::I32, false, 0)
            } else if min_s >= i32::MIN as i64 && max_s <= i32::MAX as i64 {
                (Type::I32, true, 0)
            } else {
                (Type::I64, false, 0)
            };
            Some(ColPlan::IntTable { res_ty, store_ty, signed, base })
        }
        ConstVal::Sym(_, _) => {
            if ptr_ty != Type::I64
                || cases_len < MIN_SYM_CASES
                || cases_len * 4 < vals.len() * 3
                || !vals.iter().all(|v| matches!(v, ConstVal::Sym(Symbol::Data(_), _) | ConstVal::Int(Type::I64, 0)))
            {
                return None;
            }
            Some(ColPlan::SymTable)
        }
    }
}

fn plan_column_nullable_sym(vals: &[ConstVal], ptr_ty: Type, cases_len: usize) -> Option<ColPlan> {
    if ptr_ty != Type::I64 || cases_len < MIN_SYM_CASES || cases_len * 4 < vals.len() * 3 {
        return None;
    }
    let mut has_sym = false;
    for &v in vals {
        match v {
            ConstVal::Sym(Symbol::Data(_), _) => has_sym = true,
            ConstVal::Int(Type::I64, 0) => {}
            _ => return None,
        }
    }
    has_sym.then_some(ColPlan::SymTable)
}

fn emit_const(f: &mut Function, seq: &mut Vec<Inst>, c: ConstVal, ptr_ty: Type) -> Value {
    match c {
        ConstVal::Int(ty, imm) => {
            let (i, v) = make_const(f, ty, imm as u128).unwrap();
            seq.push(i);
            v
        }
        ConstVal::Sym(sym, offset) => {
            let (i, v) = make1(f, InstData::SymbolAddr { sym, offset }, ptr_ty);
            seq.push(i);
            v
        }
    }
}

pub(crate) fn define_lut_data(decls: &mut ModuleDecls, align: u32, bytes: Vec<u8>, relocs: Vec<DataReloc>) -> DataId {
    // Use `__forge_alloc.` prefix so `dedup_anon_data` and object folding
    // deduplicate identical lookup tables and omit local symbols.
    let mut name = format!("__forge_alloc.lut.{}", decls.datas.len());
    while decls.data_by_name(&name).is_some() || decls.func_by_name(&name).is_some() {
        name.push('_');
    }
    let id = decls.declare_data(&name, Linkage::Local, DataKind::ReadOnly);
    decls.define_data(id, align, bytes, relocs);
    id
}

fn build_lut_data(
    decls: &mut ModuleDecls,
    plan: ColPlan,
    col_vals: &[ConstVal],
    pool_layout: Option<PoolLayout>,
    data_refs: Option<&mut DataRefInfo>,
) -> ColData {
    match plan {
        ColPlan::Const(_)
        | ColPlan::Linear { .. }
        | ColPlan::Bitmask { .. }
        | ColPlan::PackedBits { .. } => ColData::None,
        ColPlan::IntTable { res_ty, store_ty, base, .. } => {
            let mask = res_ty.mask();
            let stride = store_ty.bytes() as usize;
            let mut bytes = Vec::with_capacity(col_vals.len() * stride);
            for &v in col_vals {
                let ConstVal::Int(_, x) = v else { unreachable!() };
                let stored = if base == 0 { x } else { x.wrapping_sub(base) & mask };
                match store_ty {
                    Type::I8 => bytes.push(stored as u8),
                    Type::I16 => bytes.extend_from_slice(&(stored as u16).to_le_bytes()),
                    Type::I32 => bytes.extend_from_slice(&(stored as u32).to_le_bytes()),
                    Type::I64 => bytes.extend_from_slice(&stored.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let id = define_lut_data(decls, stride as u32, bytes, Vec::new());
            if let Some(dr) = data_refs {
                dr.ensure_len(decls.datas.len());
            }
            ColData::Table(id)
        }
        ColPlan::SymTable => {
            let bytes = vec![0u8; col_vals.len() * 8];
            let mut relocs = Vec::with_capacity(col_vals.len());
            for (i, &v) in col_vals.iter().enumerate() {
                match v {
                    ConstVal::Sym(target, addend) => {
                        relocs.push(DataReloc {
                            offset: (i * 8) as u32,
                            target,
                            addend: i64::from(addend),
                            rel32: false,
                        });
                    }
                    ConstVal::Int(Type::I64, 0) => {
                        // Null pointer entry: bytes remain zero with no relocation.
                    }
                    _ => unreachable!(),
                }
            }
            if let Some(dr) = data_refs {
                for r in &relocs {
                    if let Symbol::Data(did) = r.target {
                        dr.inc(did);
                    }
                }
                let id = define_lut_data(decls, 8, bytes, relocs);
                dr.ensure_len(decls.datas.len());
                ColData::Table(id)
            } else {
                ColData::Table(define_lut_data(decls, 8, bytes, relocs))
            }
        }
        ColPlan::PoolTable { offset_ty } => {
            let layout = pool_layout.expect("PoolTable plan requires PoolLayout");
            let stride = offset_ty.bytes() as usize;
            let mut off_bytes = Vec::with_capacity(layout.entry_offsets.len() * stride);
            for off in layout.entry_offsets {
                match offset_ty {
                    Type::I16 => off_bytes.extend_from_slice(&(off as u16).to_le_bytes()),
                    Type::I32 => off_bytes.extend_from_slice(&off.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let offset_table = define_lut_data(decls, stride as u32, off_bytes, Vec::new());
            let pool = define_lut_data(decls, layout.pool_align, layout.pool_bytes, Vec::new());
            if let Some(dr) = data_refs {
                dr.ensure_len(decls.datas.len());
                dr.pooled_candidates.extend(layout.pooled_ids);
            }
            ColData::Pool { offset_table, pool }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_lower_switch_like(
    f: &mut Function,
    b: Block,
    arg: Value,
    mut cases: Vec<(u64, BlockCall)>,
    default: BlockCall,
    intermediates: &[Block],
    decls: &mut ModuleDecls,
    other_bodies: &[Option<Box<Function>>],
    data_refs: &mut Option<DataRefInfo>,
) -> bool {
    let ty = f.value_type(arg);
    if !ty.is_int() || ty.bits() > 64 || cases.len() < MIN_INT_CASES {
        return false;
    }
    cases.sort_by_key(|c| c.0);
    cases.dedup_by_key(|c| c.0);
    if cases.len() < MIN_INT_CASES {
        return false;
    }
    let min = cases[0].0;
    let max = cases[cases.len() - 1].0;
    if max > ty.mask() {
        return false;
    }
    let Some(span) = (max - min).checked_add(1) else {
        return false;
    };
    if span < MIN_INT_CASES as u64 || span > MAX_SPAN {
        return false;
    }
    if cases.len() * 2 < span as usize {
        return false;
    }

    let ptr_ty = f.ptr_ty();
    let default_trap = decls.unreachable_traps && is_unreachable_trap(f, default);

    let mut dest: Option<ArmDest> = None;
    let mut arity = 0usize;
    let mut case_vals: Vec<(u64, ArmVals)> = Vec::with_capacity(cases.len());
    let mut arm_blocks: Vec<Block> = Vec::new();
    for &(k, bc) in &cases {
        let mut vis = SmallVec::new();
        let Some((d, vals)) = inspect_arm(f, bc, decls, &mut vis) else {
            return false;
        };
        if let Some(prev) = dest {
            if prev != d || vals.len() != arity {
                return false;
            }
        } else {
            dest = Some(d);
            arity = vals.len();
        }
        arm_blocks.extend(vis);
        case_vals.push((k, vals));
    }
    let dest = dest.unwrap();

    let contiguous = cases.len() as u64 == span;
    let mut def_vis = SmallVec::new();
    let default_arm = if default_trap {
        None
    } else {
        inspect_arm(f, default, decls, &mut def_vis).filter(|(d, vals)| *d == dest && vals.len() == arity)
    };
    // If there are holes in `min..=max`, we need a constant fill value for
    // them (either from `default_arm` or from case 0 when default is trap).
    if !contiguous && !default_trap && default_arm.is_none() {
        return false;
    }

    let fill_vals: &ArmVals = if let Some((_, ref dv)) = default_arm {
        dv
    } else {
        &case_vals[0].1
    };

    // Build per-column value arrays over `0..span`.
    let mut cols: SmallVec<[Vec<ConstVal>; MAX_COLS]> = (0..arity)
        .map(|c| vec![fill_vals[c]; span as usize])
        .collect();
    for (k, vals) in &case_vals {
        let idx = (k - min) as usize;
        for c in 0..arity {
            cols[c][idx] = vals[c];
        }
    }

    let mut plans: SmallVec<[ColPlan; MAX_COLS]> = SmallVec::new();
    for c in 0..arity {
        let def_c = default_arm.as_ref().map(|(_, dv)| dv[c]);
        let Some(p) = plan_column(&cols[c], ptr_ty, cases.len(), def_c)
            .or_else(|| plan_column_nullable_sym(&cols[c], ptr_ty, cases.len()))
        else {
            return false;
        };
        plans.push(p);
    }

    // Check if the entire switch can be lowered branchlessly with `select`s
    // (when every column is register-computed — Const, Linear, Bitmask, or
    // PackedBits — and `default_arm` is known, and either contiguous or
    // `default_arm` already matches the holes).
    let all_cheap = plans.iter().all(|p| {
        matches!(
            p,
            ColPlan::Const(_) | ColPlan::Linear { .. } | ColPlan::Bitmask { .. } | ColPlan::PackedBits { .. }
        )
    });
    let branchless_default = default_trap || (all_cheap && default_arm.is_some());

    // Verify SSA dominance on the exact post-rewrite CFG: compute every block
    // that stays reachable from `entry` once `b`'s terminator is replaced, and
    // reject if any surviving block (including arm blocks still reachable from
    // `default` or outside the chain) uses an SSA value defined in a block
    // that becomes unreachable.
    let Some(entry) = f.entry_block() else {
        return false;
    };
    let mut surviving = BitSet::new(f.blocks.len());
    let mut worklist: Vec<Block> = Vec::with_capacity(f.layout.len());
    surviving.insert(entry.index());
    worklist.push(entry);
    while let Some(cur) = worklist.pop() {
        if cur == b {
            if !branchless_default && surviving.insert(default.block.index()) {
                worklist.push(default.block);
            }
            if let ArmDest::Jump(jb) = dest
                && surviving.insert(jb.index())
            {
                worklist.push(jb);
            }
        } else {
            for s in f.successors(cur) {
                if surviving.insert(s.index()) {
                    worklist.push(s);
                }
            }
        }
    }
    if !surviving.contains(b.index()) {
        return false;
    }
    // A surviving block `U` can lose a dominating definition from block `D`
    // in two ways:
    // 1. `D` becomes unreachable (`!surviving`): no surviving block may use a
    //    value defined in `D`.
    // 2. `D` is a surviving bypassed intermediate or arm block (`D != b`): the
    //    new direct edges `b -> jb` / `b -> default.block` bypass `D`, so `D`
    //    may no longer dominate other surviving blocks `U != D` (intra-block
    //    uses inside `D` itself remain valid).
    let mut risky = BitSet::new(f.blocks.len());
    for &blk in intermediates
        .iter()
        .chain(&arm_blocks)
        .chain(if branchless_default { def_vis.as_slice() } else { &[] })
    {
        if blk != b && surviving.contains(blk.index()) {
            risky.insert(blk.index());
        }
    }
    let mut restricted_def_block: Vec<u32> = Vec::new();
    for &blk in &f.layout {
        let dead = !surviving.contains(blk.index());
        if !dead && !risky.contains(blk.index()) {
            continue;
        }
        let tag = blk.index() as u32;
        for &p in f.block_params(blk) {
            if restricted_def_block.is_empty() {
                restricted_def_block.resize(f.values.len(), u32::MAX);
            }
            restricted_def_block[p.index()] = tag;
        }
        for &inst in f.block_insts(blk) {
            for r in f.inst_results(inst) {
                if restricted_def_block.is_empty() {
                    restricted_def_block.resize(f.values.len(), u32::MAX);
                }
                restricted_def_block[r.index()] = tag;
            }
        }
    }
    if !restricted_def_block.is_empty() {
        let is_leaked = |v: Value, use_blk: Block| -> bool {
            let def_blk = restricted_def_block[f.resolve(v).index()];
            def_blk != u32::MAX && def_blk != use_blk.index() as u32
        };
        if is_leaked(arg, b)
            || (!branchless_default
                && f.list(default.args).iter().any(|&v| is_leaked(v, b)))
        {
            return false;
        }
        for &blk in &f.layout {
            if !surviving.contains(blk.index()) {
                continue;
            }
            let insts = f.block_insts(blk);
            // `b`'s old terminator is about to be replaced; `arg` and
            // `default.args` were checked above.
            let check_insts = if blk == b { &insts[..insts.len().saturating_sub(1)] } else { insts };
            for &inst in check_insts {
                let mut leaked = false;
                f.for_each_arg(inst, |v| {
                    if is_leaked(v, blk) {
                        leaked = true;
                    }
                });
                if leaked {
                    return false;
                }
            }
        }
    }

    // Lazily build module-wide `DataRefInfo` only when this switch actually has
    // a poolable `SymTable` candidate, avoiding full-module scans otherwise.
    let has_pool_candidate = !decls.ptr_32
        && (0..arity).any(|c| matches!(plans[c], ColPlan::SymTable) && col_may_pool(&cols[c], decls));
    if has_pool_candidate && data_refs.is_none() {
        *data_refs = Some(DataRefInfo::build(decls, other_bodies, f));
    }

    // Count data references inside blocks that will become unreachable so we
    // can both check whether pooled objects have zero surviving refs and keep
    // `data_refs` exact after rewriting.
    let mut dead_data_refs: FxHashMap<DataId, u32> = FxHashMap::default();
    if data_refs.is_some() {
        for &blk in &f.layout {
            if surviving.contains(blk.index()) {
                continue;
            }
            for &inst in f.block_insts(blk) {
                if let Some(did) = inst_data_ref(f.inst(inst)) {
                    *dead_data_refs.entry(did).or_insert(0) += 1;
                }
            }
        }
    }

    // Try upgrading eligible `SymTable` columns to relocation-free `PoolTable`s
    // (moves only: every moved DataId must have zero surviving references).
    let mut pool_layouts: SmallVec<[Option<PoolLayout>; MAX_COLS]> =
        (0..arity).map(|_| None).collect();
    if has_pool_candidate
        && let Some(dr) = data_refs.as_ref()
    {
        let mut kept_ids: FxHashSet<DataId> = FxHashSet::default();
        for p in &plans {
            if let ColPlan::Const(ConstVal::Sym(Symbol::Data(did), _)) = *p {
                kept_ids.insert(did);
            }
        }
        let mut claimed_ids = kept_ids.clone();
        let mut any_fallback = false;
        for c in 0..arity {
            if matches!(plans[c], ColPlan::SymTable) {
                if let Some(layout) = plan_pool_layout(&cols[c], decls, dr, &dead_data_refs, &claimed_ids) {
                    claimed_ids.extend(layout.pooled_ids.iter().copied());
                    plans[c] = ColPlan::PoolTable { offset_ty: layout.offset_ty };
                    pool_layouts[c] = Some(layout);
                } else {
                    any_fallback = true;
                    for &v in &cols[c] {
                        if let ConstVal::Sym(Symbol::Data(did), _) = v {
                            kept_ids.insert(did);
                            claimed_ids.insert(did);
                        }
                    }
                }
            }
        }
        // If another `SymTable` column fell back and kept a `DataId` alive,
        // cancel pooling on any earlier column that tried to move that `DataId`.
        if any_fallback {
            for c in 0..arity {
                if let Some(ref layout) = pool_layouts[c]
                    && layout.pooled_ids.iter().any(|id| kept_ids.contains(id))
                {
                    plans[c] = ColPlan::SymTable;
                    pool_layouts[c] = None;
                }
            }
        }
    }

    // Emit any needed ReadOnly lookup tables into `decls`.
    let mut tables: SmallVec<[ColData; MAX_COLS]> = SmallVec::new();
    for c in 0..arity {
        tables.push(build_lut_data(decls, plans[c], &cols[c], pool_layouts[c].take(), data_refs.as_mut()));
    }

    let emit_idx64 = |f: &mut Function,
                      seq: &mut Vec<Inst>,
                      idx_val: Value,
                      idx_ptr: &mut Option<Value>,
                      idx64_cache: &mut Option<Value>|
     -> Value {
        if ptr_ty == Type::I64
            && let Some(p) = *idx_ptr
        {
            *idx64_cache = Some(p);
            return p;
        }
        let v = *idx64_cache.get_or_insert_with(|| {
            if ty == Type::I64 {
                idx_val
            } else {
                let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: idx_val }, Type::I64);
                seq.push(i);
                v
            }
        });
        if ptr_ty == Type::I64 && idx_ptr.is_none() {
            *idx_ptr = Some(v);
        }
        v
    };

    let emit_col_load = |f: &mut Function,
                         seq: &mut Vec<Inst>,
                         idx_val: Value,
                         idx_ptr: &mut Option<Value>,
                         idx64_cache: &mut Option<Value>,
                         plan: ColPlan,
                         col_data: ColData|
     -> Value {
        match plan {
            ColPlan::Const(cv) => emit_const(f, seq, cv, ptr_ty),
            ColPlan::Linear { res_ty, base, step } => {
                let res_mask = res_ty.mask();
                if step == 1 && base == (min & res_mask) && ty == res_ty {
                    return arg;
                }
                let idx_res = if ty == res_ty {
                    idx_val
                } else if ty.bits() < res_ty.bits() {
                    let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: res_ty, arg: idx_val }, res_ty);
                    seq.push(i);
                    v
                } else {
                    let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: res_ty, arg: idx_val }, res_ty);
                    seq.push(i);
                    v
                };
                if step == res_mask {
                    // `step == -1` (mod 2^W): emit `base - idx_res`.
                    let (bi, bv) = make_const(f, res_ty, base as u128).unwrap();
                    seq.push(bi);
                    let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [bv, idx_res] }, res_ty);
                    seq.push(si);
                    return sv;
                }
                let scaled = if step == 1 {
                    idx_res
                } else if step.is_power_of_two() {
                    let sh = step.trailing_zeros() as u128;
                    let (ki, kv) = make_const(f, res_ty, sh).unwrap();
                    seq.push(ki);
                    let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [idx_res, kv] }, res_ty);
                    seq.push(si);
                    sv
                } else {
                    let (ki, kv) = make_const(f, res_ty, step as u128).unwrap();
                    seq.push(ki);
                    let (mi, mv) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [idx_res, kv] }, res_ty);
                    seq.push(mi);
                    mv
                };
                if base == 0 {
                    scaled
                } else {
                    let (bi, bv) = make_const(f, res_ty, base as u128).unwrap();
                    seq.push(bi);
                    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [bv, scaled] }, res_ty);
                    seq.push(ai);
                    av
                }
            }
            ColPlan::Bitmask { res_ty, v0, v1, mask } => {
                let idx64 = emit_idx64(f, seq, idx_val, idx_ptr, idx64_cache);
                let (mi, mv) = make_const(f, Type::I64, mask as u128).unwrap();
                seq.push(mi);
                let (si, shifted) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [mv, idx64] }, Type::I64);
                seq.push(si);
                let (oi, one) = make_const(f, Type::I64, 1).unwrap();
                seq.push(oi);
                let (bi, bit64) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [shifted, one] }, Type::I64);
                seq.push(bi);
                if v0 == 0 && v1 == 1 {
                    if res_ty == Type::I64 {
                        bit64
                    } else {
                        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: res_ty, arg: bit64 }, res_ty);
                        seq.push(ti);
                        tv
                    }
                } else {
                    let (i1, c1) = make_const(f, res_ty, v1 as u128).unwrap();
                    seq.push(i1);
                    let (i0, c0) = make_const(f, res_ty, v0 as u128).unwrap();
                    seq.push(i0);
                    let (sel_i, sel_v) = make1(f, InstData::Select { cond: bit64, args: [c1, c0] }, res_ty);
                    seq.push(sel_i);
                    sel_v
                }
            }
            ColPlan::PackedBits { res_ty, base, width, packed } => {
                let idx64 = emit_idx64(f, seq, idx_val, idx_ptr, idx64_cache);
                let shift_log2 = width.trailing_zeros() as u128;
                let (ki, kv) = make_const(f, Type::I64, shift_log2).unwrap();
                seq.push(ki);
                let (li, sh) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [idx64, kv] }, Type::I64);
                seq.push(li);
                let (pi, pv) = make_const(f, Type::I64, packed as u128).unwrap();
                seq.push(pi);
                let (ri, shifted) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [pv, sh] }, Type::I64);
                seq.push(ri);
                let delta = if width == 8 && res_ty == Type::I8 {
                    let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8, arg: shifted }, Type::I8);
                    seq.push(ti);
                    tv
                } else {
                    let lane_mask = ((1u64 << width) - 1) as u128;
                    let (mi, mv) = make_const(f, Type::I64, lane_mask).unwrap();
                    seq.push(mi);
                    let (bi, d64) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [shifted, mv] }, Type::I64);
                    seq.push(bi);
                    if res_ty == Type::I64 {
                        d64
                    } else {
                        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: res_ty, arg: d64 }, res_ty);
                        seq.push(ti);
                        tv
                    }
                };
                if base == 0 {
                    delta
                } else {
                    let (bi, bv) = make_const(f, res_ty, base as u128).unwrap();
                    seq.push(bi);
                    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [delta, bv] }, res_ty);
                    seq.push(ai);
                    av
                }
            }
            ColPlan::IntTable { res_ty, store_ty, signed, base } => {
                let ColData::Table(table) = col_data else { unreachable!() };
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, table, ip, store_ty.bytes(), ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, lv) = make1(f, InstData::Load { ty: store_ty, addr, offset: 0, flags }, store_ty);
                seq.push(li);
                let widened = if store_ty == res_ty {
                    lv
                } else {
                    let op = if signed { UnaryOp::Sext } else { UnaryOp::Uext };
                    let (wi, wv) = make1(f, InstData::Unary { op, ty: res_ty, arg: lv }, res_ty);
                    seq.push(wi);
                    wv
                };
                if base == 0 {
                    widened
                } else {
                    let (bi, bv) = make_const(f, res_ty, base as u128).unwrap();
                    seq.push(bi);
                    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [widened, bv] }, res_ty);
                    seq.push(ai);
                    av
                }
            }
            ColPlan::SymTable => {
                let ColData::Table(table) = col_data else { unreachable!() };
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, table, ip, 8, ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, lv) = make1(f, InstData::Load { ty: ptr_ty, addr, offset: 0, flags }, ptr_ty);
                seq.push(li);
                lv
            }
            ColPlan::PoolTable { offset_ty } => {
                // `plan_column` restricts symbol tables to 64-bit pointers, so `offset_ty`
                // (`I16` or `I32`) is always strictly narrower than `ptr_ty` for `Uext`.
                debug_assert!(ptr_ty == Type::I64);
                let ColData::Pool { offset_table, pool } = col_data else { unreachable!() };
                let ip = *idx_ptr.get_or_insert_with(|| widen_to_ptr(f, seq, idx_val, ty, ptr_ty));
                let addr = emit_table_addr(f, seq, offset_table, ip, offset_ty.bytes(), ptr_ty);
                let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
                let (li, off_raw) = make1(f, InstData::Load { ty: offset_ty, addr, offset: 0, flags }, offset_ty);
                seq.push(li);
                let (wi, off_ptr) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: ptr_ty, arg: off_raw }, ptr_ty);
                seq.push(wi);
                let (pi, pool_base) = make1(f, InstData::SymbolAddr { sym: Symbol::Data(pool), offset: 0 }, ptr_ty);
                seq.push(pi);
                let (ai, res) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [pool_base, off_ptr] }, ptr_ty);
                seq.push(ai);
                res
            }
        }
    };

    let finish_dest = |f: &mut Function, seq: &mut Vec<Inst>, results: &[Value]| {
        let term = match dest {
            ArmDest::Return => {
                let args = f.make_list(results);
                f.make_inst(InstData::Return { args }, &[])
            }
            ArmDest::Jump(jb) => {
                let dest_call = f.block_call(jb, results);
                f.make_inst(InstData::Jump { dest: dest_call }, &[])
            }
        };
        seq.push(term);
    };

    let old_term = *f.block_insts(b).last().unwrap();
    let mut head_seq: Vec<Inst> = Vec::new();
    let idx_val = if min == 0 {
        arg
    } else {
        let (mi, mv) = make_const(f, ty, min as u128).unwrap();
        head_seq.push(mi);
        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, mv] }, ty);
        head_seq.push(si);
        sv
    };

    if branchless_default {
        let mut idx_ptr = None;
        let mut idx64_cache = None;
        let mut results: SmallVec<[Value; MAX_COLS]> = SmallVec::new();
        if let Some((_, ref dv)) = default_arm {
            // Range check `idx <= max - min` once (mandatory guard for mod-64 `ushr`
            // and out-of-range defaults).
            let (li, lv) = make_const(f, ty, (max - min) as u128).unwrap();
            head_seq.push(li);
            let (ci, in_range) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [idx_val, lv] }, Type::I8);
            head_seq.push(ci);
            for c in 0..arity {
                if let ColPlan::Bitmask { res_ty, v0, v1, mask } = plans[c] {
                    let idx64 = emit_idx64(f, &mut head_seq, idx_val, &mut idx_ptr, &mut idx64_cache);
                    let (mi, mv) = make_const(f, Type::I64, mask as u128).unwrap();
                    head_seq.push(mi);
                    let (si, shifted) =
                        make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [mv, idx64] }, Type::I64);
                    head_seq.push(si);
                    let val = if v0 == 0 && v1 == 1 && dv[c] == ConstVal::Int(res_ty, 0) {
                        // Branchless, zero-select `{0, 1}` bitmask with `default == 0`:
                        // `in_range & ((mask >> zext64(idx)) & 1)` (since `in_range ∈ {0, 1}`,
                        // ANDing with `in_range` simultaneously masks bit 0 and guards range).
                        let in_range_res = if res_ty == Type::I8 {
                            in_range
                        } else {
                            let (ui, uv) =
                                make1(f, InstData::Unary { op: UnaryOp::Uext, ty: res_ty, arg: in_range }, res_ty);
                            head_seq.push(ui);
                            uv
                        };
                        let shifted_res = if res_ty == Type::I64 {
                            shifted
                        } else {
                            let (ti, tv) =
                                make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: res_ty, arg: shifted }, res_ty);
                            head_seq.push(ti);
                            tv
                        };
                        let (ai, av) = make1(
                            f,
                            InstData::Binary { op: BinaryOp::Band, args: [in_range_res, shifted_res] },
                            res_ty,
                        );
                        head_seq.push(ai);
                        av
                    } else if dv[c] == ConstVal::Int(res_ty, v0) {
                        // Single `select`: `select(in_range & (mask >> idx), v1, v0)`.
                        let (ti, shifted_i8) =
                            make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8, arg: shifted }, Type::I8);
                        head_seq.push(ti);
                        let (ai, take_v1) = make1(
                            f,
                            InstData::Binary { op: BinaryOp::Band, args: [in_range, shifted_i8] },
                            Type::I8,
                        );
                        head_seq.push(ai);
                        let (i1, c1) = make_const(f, res_ty, v1 as u128).unwrap();
                        head_seq.push(i1);
                        let (i0, c0) = make_const(f, res_ty, v0 as u128).unwrap();
                        head_seq.push(i0);
                        let (seli, selv) = make1(f, InstData::Select { cond: take_v1, args: [c1, c0] }, res_ty);
                        head_seq.push(seli);
                        selv
                    } else {
                        // Nested `select`: `select(in_range, select(bit, v1, v0), def)`.
                        let (oi, one) = make_const(f, Type::I64, 1).unwrap();
                        head_seq.push(oi);
                        let (bi, bit64) =
                            make1(f, InstData::Binary { op: BinaryOp::Band, args: [shifted, one] }, Type::I64);
                        head_seq.push(bi);
                        let (i1, c1) = make_const(f, res_ty, v1 as u128).unwrap();
                        head_seq.push(i1);
                        let (i0, c0) = make_const(f, res_ty, v0 as u128).unwrap();
                        head_seq.push(i0);
                        let (seli, in_val) = make1(f, InstData::Select { cond: bit64, args: [c1, c0] }, res_ty);
                        head_seq.push(seli);
                        let def_v = emit_const(f, &mut head_seq, dv[c], ptr_ty);
                        let (seli2, selv2) =
                            make1(f, InstData::Select { cond: in_range, args: [in_val, def_v] }, res_ty);
                        head_seq.push(seli2);
                        selv2
                    };
                    results.push(val);
                } else {
                    let computed =
                        emit_col_load(f, &mut head_seq, idx_val, &mut idx_ptr, &mut idx64_cache, plans[c], tables[c]);
                    if matches!(plans[c], ColPlan::Const(cv) if cv == dv[c]) {
                        results.push(computed);
                    } else {
                        let def_v = emit_const(f, &mut head_seq, dv[c], ptr_ty);
                        let rty = dv[c].ty(ptr_ty);
                        let (si, sv) =
                            make1(f, InstData::Select { cond: in_range, args: [computed, def_v] }, rty);
                        head_seq.push(si);
                        results.push(sv);
                    }
                }
            }
        } else {
            for c in 0..arity {
                results.push(emit_col_load(
                    f,
                    &mut head_seq,
                    idx_val,
                    &mut idx_ptr,
                    &mut idx64_cache,
                    plans[c],
                    tables[c],
                ));
            }
        }
        finish_dest(f, &mut head_seq, &results);
        if let Some(dr) = data_refs.as_mut() {
            for (did, count) in dead_data_refs {
                dr.dec_by(did, count);
            }
            for &inst in &head_seq {
                if let Some(did) = inst_data_ref(f.inst(inst)) {
                    dr.inc(did);
                }
            }
        }
        for &inst in &head_seq {
            f.copy_loc(old_term, inst);
        }
        let pos = f.block_insts(b).len() - 1;
        f.blocks[b.index()].insts.splice(pos..pos + 1, head_seq);
    } else {
        // Bounds-check `idx <= max - min`, branch to `lut_blk` or `default`.
        let lut_blk = f.create_block();
        f.blocks[lut_blk.index()].cold = f.blocks[b.index()].cold;
        let (li, lv) = make_const(f, ty, (max - min) as u128).unwrap();
        head_seq.push(li);
        let (ci, in_range) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [idx_val, lv] }, Type::I8);
        head_seq.push(ci);
        let dargs: SmallVec<[Value; 4]> = f.list(default.args).iter().copied().collect();
        let def_call = f.block_call(default.block, &dargs);
        let lut_call = f.block_call(lut_blk, &[]);
        let br = f.make_inst(
            InstData::Brif { cond: in_range, then_dest: lut_call, else_dest: def_call },
            &[],
        );
        head_seq.push(br);

        let mut lut_seq: Vec<Inst> = Vec::new();
        let mut idx_ptr = None;
        let mut idx64_cache = None;
        let mut results: SmallVec<[Value; MAX_COLS]> = SmallVec::new();
        for c in 0..arity {
            results.push(emit_col_load(
                f,
                &mut lut_seq,
                idx_val,
                &mut idx_ptr,
                &mut idx64_cache,
                plans[c],
                tables[c],
            ));
        }
        finish_dest(f, &mut lut_seq, &results);
        if let Some(dr) = data_refs.as_mut() {
            for (did, count) in dead_data_refs {
                dr.dec_by(did, count);
            }
            for &inst in head_seq.iter().chain(&lut_seq) {
                if let Some(did) = inst_data_ref(f.inst(inst)) {
                    dr.inc(did);
                }
            }
        }
        for &inst in &head_seq {
            f.copy_loc(old_term, inst);
        }
        let pos = f.block_insts(b).len() - 1;
        f.blocks[b.index()].insts.splice(pos..pos + 1, head_seq);
        for inst in lut_seq {
            f.copy_loc(old_term, inst);
            f.append_inst(lut_blk, inst);
        }
        let at = f.layout.iter().position(|&x| x == b).unwrap();
        f.layout.insert(at + 1, lut_blk);
    }

    true
}

fn widen_to_ptr(f: &mut Function, seq: &mut Vec<Inst>, idx: Value, ty: Type, ptr_ty: Type) -> Value {
    if ty == ptr_ty {
        idx
    } else if ty.bits() < ptr_ty.bits() {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: ptr_ty, arg: idx }, ptr_ty);
        seq.push(i);
        v
    } else {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: ptr_ty, arg: idx }, ptr_ty);
        seq.push(i);
        v
    }
}

fn emit_table_addr(f: &mut Function, seq: &mut Vec<Inst>, table: DataId, idx_ptr: Value, stride: u32, ptr_ty: Type) -> Value {
    let (bi, base) = make1(f, InstData::SymbolAddr { sym: Symbol::Data(table), offset: 0 }, ptr_ty);
    seq.push(bi);
    let offset = if stride == 1 {
        idx_ptr
    } else {
        let shift = stride.trailing_zeros() as u128;
        let (si, sv) = make_const(f, ptr_ty, shift).unwrap();
        seq.push(si);
        let (li, lv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [idx_ptr, sv] }, ptr_ty);
        seq.push(li);
        lv
    };
    let (ai, addr) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, offset] }, ptr_ty);
    seq.push(ai);
    addr
}

/// A single field read and direct return (or return-only join). No address
/// arithmetic, effects, or speculative memory access is allowed in an arm.
#[derive(Clone, Copy)]
struct FieldArm {
    base: Value,
    offset: u16,
    ty: Type,
    flags: MemFlags,
    nonnull: bool,
}

fn inspect_field_arm(f: &Function, bc: BlockCall) -> Option<FieldArm> {
    if !f.list(bc.args).is_empty() || !f.block_params(bc.block).is_empty() {
        return None;
    }
    let insts = f.block_insts(bc.block);
    let (&term, body) = insts.split_last()?;
    let (&load, rest) = body.split_first()?;
    let InstData::Load { ty, addr, offset, flags } = *f.inst(load) else { return None };
    if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::STACK)
        || !ty.is_int() || ty.bits() > 64 || f.value_type(addr) != f.ptr_ty()
    {
        return None;
    }
    let result = f.inst_results(load).next()?;
    let (result, nonnull) = match rest {
        [] => (result, false),
        &[i] if matches!(*f.inst(i), InstData::Unary { op: UnaryOp::NonNull, arg, .. } if f.resolve(arg) == result) => {
            (f.inst_results(i).next()?, true)
        }
        _ => return None,
    };
    let returns_one = |args: ValueList| f.list(args).len() == 1 && f.resolve(f.list(args)[0]) == result;
    match *f.inst(term) {
        InstData::Return { args } if returns_one(args) => {}
        InstData::Jump { dest } if returns_one(dest.args) => {
            let params = f.block_params(dest.block);
            let body = f.block_insts(dest.block);
            if params.len() != 1 || body.len() != 1 {
                return None;
            }
            let InstData::Return { args } = *f.inst(body[0]) else { return None };
            if f.list(args).len() != 1 || f.resolve(f.list(args)[0]) != params[0] {
                return None;
            }
        }
        _ => return None,
    }
    Some(FieldArm { base: f.resolve(addr), offset: u16::try_from(offset).ok()?, ty, flags, nonnull })
}

/// Generated sum-type accessors often have many tags selecting one of a few
/// fields of the same object. Encode the displacement instead of an indirect
/// branch target. The table's sentinel only reaches the original fallback;
/// the selected field is read only after the tag is known to match an arm.
fn try_lower_field_switch(
    f: &mut Function, b: Block, arg: Value, sw: &SwitchData,
    decls: &mut ModuleDecls, data_refs: &mut Option<DataRefInfo>,
) -> bool {
    const MIN_FIELDS: usize = 8;
    if !decls.x86_64 || decls.ptr_32 || f.has_invoke() || sw.cases.len() < MIN_FIELDS {
        return false;
    }
    let tag_ty = f.value_type(arg);
    if !tag_ty.is_int() || tag_ty.bits() > 64 {
        return false;
    }
    let mut arms = Vec::new();
    let mut fallback = Vec::new();
    let mut common: Option<FieldArm> = None;
    let mut groups = FxHashSet::default();
    let mut offsets = FxHashSet::default();
    for &(key, bc) in &sw.cases {
        if key > tag_ty.mask() { return false; }
        let Some(a) = inspect_field_arm(f, bc) else {
            fallback.push((key, bc));
            continue;
        };
        if let Some(c) = common
            && (a.base, a.ty, a.flags) != (c.base, c.ty, c.flags)
        {
            // Select exactly one uniform load family. A different
            // family stays on the original dispatch.
            fallback.push((key, bc));
            continue;
        }
        common = Some(FieldArm { nonnull: common.is_none_or(|c| c.nonnull) && a.nonnull, ..a });
        arms.push((key, a.offset));
        groups.insert(bc.block);
        offsets.insert(a.offset);
    }
    let Some(c) = common else { return false; };
    if arms.len() < MIN_FIELDS || groups.len() < 3 || offsets.len() < 2 || arms.len() * 4 < sw.cases.len() * 3 || fallback.len() > 4 {
        return false;
    }
    // Restrict the common address to a definition available before the
    // switch. This also excludes arm-local values without building a CFG
    // analysis for each rejected switch. The arms contain no effects other
    // than the load; their only successor is a return-only block, so removing
    // the old dispatch edges cannot destroy a definition used by fallback.
    let Some(entry) = f.entry_block() else { return false; };
    let base_available = match f.value_def(c.base) {
        ValueDef::Param(bb, _) => bb == b || bb == entry,
        ValueDef::Result(i, _) => f.block_insts(b).contains(&i) || f.block_insts(entry).contains(&i),
        ValueDef::Alias(_) => false,
    };
    if !base_available { return false; }
    let min = arms.iter().map(|&(k, _)| k).min().unwrap();
    let max = arms.iter().map(|&(k, _)| k).max().unwrap();
    let Some(span) = (max - min).checked_add(1) else { return false; };
    if span > MAX_SPAN || span > arms.len() as u64 * 8 { return false; }
    // An 8-bit tag can use a complete table without a range branch, when
    // its density justifies the extra bytes.
    let (first, count, full) = if tag_ty == Type::I8 && arms.len() * 8 >= 256 {
        (0, 256usize, true)
    } else { (min, span as usize, false) };
    let max_off = *offsets.iter().max().unwrap();
    let (store_ty, sentinel) = if max_off < 256 && !offsets.contains(&0) {
        (Type::I8, 0u16)
    } else if max_off < 255 {
        (Type::I8, 255u16)
    } else if !offsets.contains(&0) {
        (Type::I16, 0u16)
    } else if !offsets.contains(&u16::MAX) {
        (Type::I16, u16::MAX)
    } else { return false; };
    let mut values = vec![sentinel; count];
    for &(k, off) in &arms {
        values[(k-first) as usize] = off;
    }
    let bytes = if store_ty == Type::I8 {
        values.into_iter().map(|x| x as u8).collect()
    } else {
        values.into_iter().flat_map(u16::to_le_bytes).collect()
    };
    if std::env::var_os("FORGE_FIELD_LUT_STATS").is_some() {
        eprintln!("field-lut {}: {} of {} keys, {} load blocks, {} offsets, {} entries x {} bytes, {} fallback keys",
            f.name, arms.len(), sw.cases.len(), groups.len(), offsets.len(), count, store_ty.bytes(), fallback.len());
    }
    let data = define_lut_data(decls, store_ty.bytes(), bytes, Vec::new());
    if let Some(dr) = data_refs.as_mut() { dr.inc(data); }
    let ptr_ty = f.ptr_ty();
    let old_term = f.terminator(b).unwrap();
    let mut head_seq = Vec::new();
    let mut table_seq = Vec::new();
    let cold = f.blocks[b.index()].cold;
    let table_blk = if full { b } else { f.create_block() };
    let field_blk = f.create_block();
    let fallback_blk = f.create_block();
    for nb in [table_blk, field_blk, fallback_blk] { f.blocks[nb.index()].cold = cold; }
    let idx = if first == 0 { arg } else {
        let k = emit_const(f, &mut head_seq, ConstVal::Int(tag_ty, first), ptr_ty);
        let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, k] }, tag_ty);
        head_seq.push(i);
        v
    };
    let slow = f.block_call(fallback_blk, &[]);
    if !full {
        let lim = emit_const(f, &mut head_seq, ConstVal::Int(tag_ty, count as u64 - 1), ptr_ty);
        let (i, cond) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [idx, lim] }, Type::I8);
        head_seq.push(i);
        let hit = f.block_call(table_blk, &[]);
        head_seq.push(f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: slow }, &[]));
    }
    let ip = widen_to_ptr(f, &mut table_seq, idx, tag_ty, ptr_ty);
    let addr = emit_table_addr(f, &mut table_seq, data, ip, store_ty.bytes(), ptr_ty);
    let flags = MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::READONLY.0);
    let (i, off) = make1(f, InstData::Load { ty: store_ty, addr, offset: 0, flags }, store_ty);
    table_seq.push(i);
    let invalid = emit_const(f, &mut table_seq, ConstVal::Int(store_ty, u64::from(sentinel)), ptr_ty);
    let (i, valid) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [off, invalid] }, Type::I8);
    table_seq.push(i);
    let hit = f.block_call(field_blk, &[]);
    table_seq.push(f.make_inst(InstData::Brif { cond: valid, then_dest: hit, else_dest: slow }, &[]));
    if full { head_seq.append(&mut table_seq); }
    let mut field_seq = Vec::new();
    let optr = widen_to_ptr(f, &mut field_seq, off, store_ty, ptr_ty);
    let (i, addr) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [c.base, optr] }, ptr_ty);
    field_seq.push(i);
    let (i, val) = make1(f, InstData::Load { ty: c.ty, addr, offset: 0, flags: c.flags }, c.ty);
    field_seq.push(i);
    // NonNull is a value assertion, not a transformation. Preserve it
    // when all matched cases have it; otherwise omit the extra assumption.
    let val = if c.nonnull {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::NonNull, ty: c.ty, arg: val }, c.ty);
        field_seq.push(i);
        v
    } else { val };
    let args = f.make_list(&[val]);
    field_seq.push(f.make_inst(InstData::Return { args }, &[]));
    let fallback_term = if fallback.is_empty() {
        f.make_inst(InstData::Jump { dest: sw.default }, &[])
    } else {
        let table = f.create_switch(SwitchData { cases: fallback, default: sw.default });
        f.make_inst(InstData::Switch { arg, table }, &[])
    };
    for &i in &head_seq { f.copy_loc(old_term, i); }
    let pos = f.block_insts(b).len()-1;
    f.blocks[b.index()].insts.splice(pos..pos+1, head_seq);
    let mut layout = Vec::new();
    if !full { layout.push(table_blk); }
    layout.extend([field_blk, fallback_blk]);
    for (blk, seq) in [(table_blk, table_seq), (field_blk, field_seq), (fallback_blk, vec![fallback_term])] {
        for i in seq {
            f.copy_loc(old_term, i);
            f.append_inst(blk, i);
        }
    }
    let at = f.layout.iter().position(|&x| x==b).unwrap();
    f.layout.splice(at+1..at+1, layout);
    true
}

fn layout_set(f: &Function) -> BitSet {
    let mut set = BitSet::new(f.blocks.len());
    for &blk in &f.layout {
        set.insert(blk.index());
    }
    set
}

fn run_on_func(
    f: &mut Function,
    decls: &mut ModuleDecls,
    other_bodies: &[Option<Box<Function>>],
    data_refs: &mut Option<DataRefInfo>,
) -> bool {
    if f.layout.len() < 4 {
        return false;
    }
    // Fast skip: only inspect functions containing a >=4-case switch or >=4 brifs.
    let mut has_switch = false;
    let mut brifs = 0usize;
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= MIN_INT_CASES => {
                has_switch = true;
                break;
            }
            InstData::Brif { .. } => {
                brifs += 1;
            }
            _ => {}
        }
    }
    if !has_switch && brifs < MIN_INT_CASES {
        return false;
    }

    let mut changed = false;
    let mut preds: Option<Vec<u32>> = None;
    let mut in_layout = layout_set(f);
    let blocks = f.layout.clone();
    for b in blocks {
        if !in_layout.contains(b.index()) {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Switch { arg, table } => {
                let sw = f.switches[table.index()].clone();
                if sw.cases.len() >= MIN_INT_CASES
                    && (try_lower_field_switch(f, b, f.resolve(arg), &sw, decls, data_refs)
                    || try_lower_switch_like(
                        f,
                        b,
                        f.resolve(arg),
                        sw.cases,
                        sw.default,
                        &[],
                        decls,
                        other_bodies,
                        data_refs,
                    ))
                {
                    remove_unreachable_blocks(f);
                    in_layout = layout_set(f);
                    changed = true;
                    preds = None;
                }
            }
            InstData::Brif { .. } if brifs >= MIN_INT_CASES => {
                let p = preds.get_or_insert_with(|| {
                    let mut counts = vec![0u32; f.blocks.len()];
                    for &blk in &f.layout {
                        for s in f.successors(blk) {
                            counts[s.index()] += 1;
                        }
                    }
                    counts
                });
                if let Some((arg, cases, default, intermediates)) = match_brif_chain(f, b, p)
                    && try_lower_switch_like(
                        f,
                        b,
                        arg,
                        cases,
                        default,
                        &intermediates,
                        decls,
                        other_bodies,
                        data_refs,
                    )
                {
                    remove_unreachable_blocks(f);
                    in_layout = layout_set(f);
                    changed = true;
                    preds = None;
                }
            }
            _ => {}
        }
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Cheap read-only check for whether `f` contains any switch or brif equality
/// chain that `run_on_func` might lower.
fn may_lower_func(f: &Function) -> bool {
    let mut has_switch = false;
    let mut brifs = 0usize;
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= MIN_INT_CASES => {
                has_switch = true;
                break;
            }
            InstData::Brif { .. } => {
                brifs += 1;
            }
            _ => {}
        }
    }
    if has_switch {
        return true;
    }
    if brifs < MIN_INT_CASES {
        return false;
    }
    let mut preds = vec![0u32; f.blocks.len()];
    for &blk in &f.layout {
        for s in f.successors(blk) {
            preds[s.index()] += 1;
        }
    }
    for &b in &f.layout {
        if matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Brif { .. }))
            && match_brif_chain(f, b, &preds).is_some()
        {
            return true;
        }
    }
    false
}

/// Run switch-to-lookup-table lowering across all defined functions in `m`.
pub fn run(m: &mut Module) -> bool {
    let nf = m.bodies.len();
    let threads = forge_ir::threads::limit().min(nf / 64 + 1);
    let candidates: Vec<usize> = if threads <= 1 {
        (0..nf)
            .filter(|&idx| m.bodies[idx].as_deref().is_some_and(may_lower_func))
            .collect()
    } else {
        let chunk = nf.div_ceil(threads);
        let slots: Vec<std::sync::Mutex<Vec<usize>>> =
            (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let bodies = &m.bodies;
        forge_ir::threads::run(threads, || {
            loop {
                let cid = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cid >= threads {
                    break;
                }
                let start = (cid * chunk).min(nf);
                let end = (start + chunk).min(nf);
                let mut hit = Vec::new();
                for (off, body) in bodies[start..end].iter().enumerate() {
                    if body.as_deref().is_some_and(may_lower_func) {
                        hit.push(start + off);
                    }
                }
                *slots[cid].lock().unwrap() = hit;
            }
        });
        let mut out = Vec::new();
        for slot in slots {
            out.extend(slot.into_inner().unwrap());
        }
        out
    };
    let mut data_refs: Option<DataRefInfo> = None;
    let mut any = false;
    for idx in candidates {
        if let Some(mut f) = m.bodies[idx].take() {
            let changed = run_on_func(&mut f, &mut m.decls, &m.bodies, &mut data_refs);
            m.bodies[idx] = Some(f);
            any |= changed;
        }
    }
    if let Some(dr) = data_refs
        && !dr.pooled_candidates.is_empty()
    {
        let nd = m.decls.datas.len();
        let mut dead = BitSet::new(nd);
        let mut any_dead = false;
        for &did in &dr.pooled_candidates {
            if did.index() < nd
                && dr.ref_count(did) == 0
                && !dr.is_aliased(did)
                && !m.decls.datas[did.index()].is_root()
                && m.decls.datas[did.index()].comdat.is_none()
                && dead.insert(did.index())
            {
                any_dead = true;
            }
        }
        if any_dead {
            forge_ir::remove_datas(m, &dead);
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    #[test]
    fn field_switch_full_byte_table_preserves_guard_and_default_without_speculative_load() {
        let cases = (0..34).map(|k| format!("{k}: block{}", if k == 11 {4} else { k % 3 + 1 })).collect::<Vec<_>>().join(", ");
        let src = format!(r#"
decl @note(i8) import
func @get(i64, i8, i8) -> i32 export {{
block0(p: i64, tag: i8, guard: i8):
  switch tag, block6 [{cases}]
block1:
  a = load.i32 aligned p+4
  na = nonnull.i32 a
  jump block7(na)
block2:
  b = load.i32 aligned p+8
  jump block7(b)
block3:
  c = load.i32 aligned p+12
  return c
block4:
  brif guard, block5, block6
block5:
  call @note(guard)
  d = load.i32 aligned p+16
  return d
block6:
  trap 2
block7(r: i32):
  return r
}}
"#);
        let mut orig = forge_ir::parse::parse_module(&src).unwrap();
        orig.decls.x86_64 = true;
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        assert_eq!(opt.decls.datas.len(), 1);
        assert_eq!(opt.decls.datas[0].bytes.len(), 256);
        assert_eq!(opt.decls.datas[0].bytes[11], 0);
        assert_eq!(opt.decls.datas[0].bytes[255], 0);
        assert!(!run(&mut opt), "must not repeatedly lower fallback: {opt}");
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&opt);
        let pa = a.mem.malloc(20).unwrap();
        let pb = b.mem.malloc(20).unwrap();
        for (i, val) in [123, 0, 999, 77].into_iter().enumerate() {
            let off = (i as u64 + 1) * 4;
            a.mem.write_uint(pa + off, 4, val).unwrap();
            b.mem.write_uint(pb + off, 4, val).unwrap();
        }
        for tag in 0..=255 {
            for guard in 0..=1 {
                let valid = tag < 34 && (tag != 11 || guard != 0);
                for live_base in [true, false] {
                    if valid && !live_base { continue; }
                    let args = |p| [Val::u64(if live_base {p} else {0}), Val::new(Type::I8, tag), Val::new(Type::I8, guard)];
                    assert_eq!(a.call("get", &args(pa)), b.call("get", &args(pb)), "tag={tag} guard={guard} live_base={live_base}");
                    assert_eq!(a.log.len(), b.log.len(), "guard side effect must occur on the same path");
                }
            }
        }
    }

    #[test]
    fn field_switch_wide_tags_and_offsets_keep_out_of_range_fallback() {
        let cases = (100..116).map(|k| format!("{k}: block{}", k % 3 + 1)).collect::<Vec<_>>().join(", ");
        let src = format!(r#"
func @get(i64, i16) -> i32 export {{
block0(p: i64, tag: i16):
  switch tag, block4 [{cases}]
block1:
  a = load.i32 aligned p
  return a
block2:
  b = load.i32 aligned p+300
  return b
block3:
  c = load.i32 aligned p+400
  return c
block4:
  z = iconst.i32 876
  return z
}}
"#);
        let mut orig = forge_ir::parse::parse_module(&src).unwrap();
        orig.decls.x86_64 = true;
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        assert_eq!(opt.decls.datas[0].bytes.len(), 32);
        let mut a = Interpreter::new(&orig);
        let mut b = Interpreter::new(&opt);
        let pa = a.mem.malloc(404).unwrap();
        let pb = b.mem.malloc(404).unwrap();
        for (off, val) in [(0, 123), (300, 999), (400, 77)] {
            a.mem.write_uint(pa+off, 4, val).unwrap();
            b.mem.write_uint(pb+off, 4, val).unwrap();
        }
        for tag in (98..=117).chain([0, 255, 256, 65535]) {
            let args = |p| [Val::u64(if (100..116).contains(&tag) {p} else {0}), Val::new(Type::I16, tag)];
            assert_eq!(a.call("get", &args(pa)), b.call("get", &args(pb)), "tag={tag}");
        }
    }

    #[test]
    fn field_switch_rejects_volatile_and_unrelated_load_families() {
        let cases = (0..12).map(|k| format!("{k}: block{}", k%3+1)).collect::<Vec<_>>().join(", ");
        let src = format!(r#"
func @get(i64, i64, i8) -> i32 export {{
block0(p: i64, q: i64, tag: i8):
  switch tag, block4 [{cases}]
block1:
  a = load.i32 volatile p+4
  return a
block2:
  b = load.i32 aligned p+8
  return b
block3:
  c = load.i32 aligned q+12
  return c
block4:
  trap 2
}}
"#);
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.x86_64 = true;
        assert!(!run(&mut m));
        assert!(m.decls.datas.is_empty());
        // Even the same common base cannot merge different guarantee sets.
        let src = src.replace("volatile p+4", "readonly p+4").replace("aligned q+12", "notrap aligned p+12");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.x86_64 = true;
        assert!(!run(&mut m));
        assert!(m.decls.datas.is_empty());
    }

    #[test]
    fn field_switch_rejects_excessive_fallback_keys() {
        let cases = (0..20).map(|k| format!("{k}: block{}", if k < 15 {k%3+1} else {4})).collect::<Vec<_>>().join(", ");
        let src = format!(r#"
func @get(i64, i8) -> i32 export {{
block0(p: i64, tag: i8):
  switch tag, block5 [{cases}]
block1:
  a = load.i32 aligned p+4
  return a
block2:
  b = load.i32 aligned p+8
  return b
block3:
  c = load.i32 aligned p+12
  return c
block4:
  d = load.i32 volatile p+16
  return d
block5:
  trap 2
}}
"#);
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.x86_64 = true;
        assert!(!run(&mut m));
        assert!(m.decls.datas.is_empty());
    }

    #[test]
    fn folds_brif_equality_chain_to_linear_range_check() {
        // Mirrors `SystemErrno::from_repr`: `0 -> 0, 1 -> 1, ..., 8 -> 8, _ -> 0`.
        let mut src = String::from("func @from_repr(i16) -> i16 export {\nblock0(v0: i16):\n  brif v0, block2, block1\nblock1:\n  z = iconst.i16 0\n  return z\n");
        for k in 1..=8 {
            let cur = 2 * k;
            let hit = cur + 1;
            let nxt = cur + 2;
            src += &format!(
                "block{cur}:\n  k{k} = iconst.i16 {k}\n  c{k} = icmp eq v0, k{k}\n  brif c{k}, block{hit}, block{nxt}\nblock{hit}:\n  return k{k}\n"
            );
        }
        src += "block18:\n  z2 = iconst.i16 0\n  return z2\n}\n";
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let f = opt.body(opt.decls.func_by_name("from_repr").unwrap()).unwrap();
        assert_eq!(f.layout.len(), 1, "expected single branchless block:\n{opt}");
        assert!(opt.decls.datas.is_empty(), "linear fold should not emit a table:\n{opt}");
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [0u64, 1, 2, 5, 8, 9, 100, 0xffff] {
            let r0 = orig_interp.call("from_repr", &[Val::i16(x as i16)]).unwrap();
            let r1 = opt_interp.call("from_repr", &[Val::i16(x as i16)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn lowers_dense_int_switch_to_compact_u8_table() {
        // 9 cases (span 9 > 8) with 8-bit spread so PackedBits (max 8x8=64) does
        // not apply and the pass emits a compact 9-byte u8 `.rodata` table.
        let src = r#"
func @score(i32) -> i64 export {
block0(x: i32):
  switch x, block_def [10: block1, 11: block2, 12: block3, 13: block4, 14: block5, 15: block6, 16: block7, 17: block8, 18: block9]
block1:
  v1 = iconst.i64 42
  return v1
block2:
  v2 = iconst.i64 7
  return v2
block3:
  v3 = iconst.i64 199
  return v3
block4:
  v4 = iconst.i64 3
  return v4
block5:
  v5 = iconst.i64 88
  return v5
block6:
  v6 = iconst.i64 12
  return v6
block7:
  v7 = iconst.i64 240
  return v7
block8:
  v8 = iconst.i64 1
  return v8
block9:
  v9 = iconst.i64 55
  return v9
block_def:
  vd = iconst.i64 999
  return vd
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        // Table must use compact u8 storage (9 bytes) since all in-range outputs <= 255.
        assert_eq!(opt.decls.datas.len(), 1);
        assert_eq!(opt.decls.datas[0].bytes, vec![42, 7, 199, 3, 88, 12, 240, 1, 55]);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [0u32, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, u32::MAX] {
            let r0 = orig_interp.call("score", &[Val::i32(x as i32)]).unwrap();
            let r1 = opt_interp.call("score", &[Val::i32(x as i32)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn lowers_str_pair_switch_to_ptr_and_u8_len_tables() {
        let mut src = String::new();
        for k in 0..6 {
            src += &format!("data @s{k} local rodata align 1 = \"name_{k}\"\n");
        }
        src += "func @name(i8) -> i64, i64 export {\nblock0(x: i8):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 {
            let len = 6 + (k % 3);
            src += &format!("block{}:\n  p{k} = symbol_addr @s{k}\n  l{k} = iconst.i64 {len}\n  return p{k}, l{k}\n", k + 1);
        }
        src += "block_def:\n  trap 1\n}\n";
        let mut orig = forge_ir::parse::parse_module(&src).unwrap();
        orig.decls.unreachable_traps = true;
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let f = opt.body(opt.decls.func_by_name("name").unwrap()).unwrap();
        assert_eq!(f.layout.len(), 1, "unreachable default switch should be a single block:\n{opt}");
        // Should create 1 pointer table (48 bytes, 6 relocs); lengths [6,7,8,6,7,8]
        // pack into a 2-bit register immediate with zero `.rodata` length table.
        let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_datas.len(), 1);
        assert_eq!(lut_datas[0].bytes.len(), 48);
        assert_eq!(lut_datas[0].relocs.len(), 6);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for k in 0..6i8 {
            assert_eq!(
                orig_interp.call("name", &[Val::i8(k)]).unwrap(),
                opt_interp.call("name", &[Val::i8(k)]).unwrap(),
                "k={k}"
            );
        }
    }

    #[test]
    fn lowers_nullable_symbol_switch_with_null_holes() {
        let mut src = String::new();
        for k in [0, 1, 2, 4, 5, 6] {
            src += &format!("data @f{k} local rodata align 1 = \"feat_{k}\"\n");
        }
        src += "func @feat(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block7 [0: block1, 1: block2, 2: block3, 4: block4, 5: block5, 6: block6]\n";
        for (idx, k) in [0, 1, 2, 4, 5, 6].into_iter().enumerate() {
            src += &format!("block{}:\n  p{k} = symbol_addr @f{k}\n  return p{k}\n", idx + 1);
        }
        src += "block7:\n  z = iconst.i64 0\n  return z\n}\n";
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_datas.len(), 1);
        // Span 0..=6 -> 7 entries * 8 bytes = 56 bytes, 6 relocs (entry 3 is null).
        assert_eq!(lut_datas[0].bytes.len(), 56);
        assert_eq!(lut_datas[0].relocs.len(), 6);
        assert_eq!(&lut_datas[0].bytes[24..32], &[0u8; 8]);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 99] {
            let r0 = orig_interp.call("feat", &[Val::i32(x)]).unwrap();
            let r1 = opt_interp.call("feat", &[Val::i32(x)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn lowers_switch_jumping_to_shared_join_block() {
        let src = r#"
func @join_score(i32) -> i32 export {
block0(x: i32):
  switch x, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  v0 = iconst.i32 10
  jump block7(v0)
block2:
  v1 = iconst.i32 25
  jump block7(v1)
block3:
  v2 = iconst.i32 5
  jump block7(v2)
block4:
  v3 = iconst.i32 99
  jump block7(v3)
block5:
  v4 = iconst.i32 1
  jump block7(v4)
block6:
  vd = iconst.i32 0
  jump block7(vd)
block7(res: i32):
  one = iconst.i32 1
  out = iadd res, one
  return out
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 42] {
            let r0 = orig_interp.call("join_score", &[Val::i32(x)]).unwrap();
            let r1 = opt_interp.call("join_score", &[Val::i32(x)]).unwrap();
            assert_eq!(r0, r1, "x={x}");
        }
    }

    #[test]
    fn bails_out_when_default_block_uses_value_from_bypassed_intermediate() {
        // Case 2 and the final default both jump to `block7`, while `block7`
        // directly uses `k2` defined inside intermediate block `block4`.
        // Values have spread > 255 (requiring an `IntTable` with surviving
        // `block7`); bypassing `block4` would violate SSA dominance, so
        // `switch_lut` must bail.
        let src = r#"
func @dom_leak(i32) -> i32 export {
block0(x: i32):
  k0 = iconst.i32 0
  c0 = icmp eq x, k0
  brif c0, block1, block2
block1:
  r0 = iconst.i32 1000
  return r0
block2:
  k1 = iconst.i32 1
  c1 = icmp eq x, k1
  brif c1, block3, block4
block3:
  r1 = iconst.i32 2000
  return r1
block4:
  k2 = iconst.i32 2
  c2 = icmp eq x, k2
  brif c2, block7, block5
block5:
  k3 = iconst.i32 3
  c3 = icmp eq x, k3
  brif c3, block6, block7
block6:
  r3 = iconst.i32 3000
  return r3
block7:
  return k2
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must not break SSA dominance by bypassing block4");
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn trap_2_abort_default_is_not_treated_as_unreachable() {
        let src = r#"
func @abort_default(i32) -> i32 export {
block0(x: i32):
  switch x, block7 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]
block1:
  r0 = iconst.i32 10
  return r0
block2:
  r1 = iconst.i32 23
  return r1
block3:
  r2 = iconst.i32 7
  return r2
block4:
  r3 = iconst.i32 99
  return r3
block5:
  r4 = iconst.i32 42
  return r4
block6:
  r5 = iconst.i32 5
  return r5
block7:
  trap 2
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in 0..6i32 {
            assert_eq!(orig_interp.call("abort_default", &[Val::i32(x)]).unwrap(), opt_interp.call("abort_default", &[Val::i32(x)]).unwrap());
        }
        assert!(opt_interp.call("abort_default", &[Val::i32(6)]).is_err(), "out-of-range input must still abort with trap 2");
        assert!(opt_interp.call("abort_default", &[Val::i32(4096)]).is_err(), "large out-of-range input must still abort with trap 2");
    }

    #[test]
    fn bails_out_when_arm_reachable_from_default_uses_intermediate_value() {
        let src = r#"
decl @side() import nounwind
func @arm_via_default(i32) -> i32 export {
block0(x: i32):
  k0 = iconst.i32 0
  c0 = icmp eq x, k0
  brif c0, block1, block2
block1:
  r0 = iconst.i32 10
  return r0
block2:
  k1 = iconst.i32 1
  c1 = icmp eq x, k1
  brif c1, block3, block4
block3:
  r1 = iconst.i32 20
  return r1
block4:
  k2 = iconst.i32 2
  c2 = icmp eq x, k2
  brif c2, block5, block6
block5:
  r2 = iconst.i32 30
  return r2
block6:
  k3 = iconst.i32 3
  c3 = icmp eq x, k3
  brif c3, block7, block8
block7:
  return k3
block8:
  call @side()
  jump block7
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must bail when surviving arm block7 reached from default block8 uses k3 from bypassed block6");
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn bails_out_when_surviving_arm_loses_dominance_over_join() {
        // Arms 0..3 all forward through `block6` to `block7(5)` (join), and
        // `block6` is also reachable from `block9` so it stays surviving after
        // the rewrite. `block7` uses `w` defined in `block6`; adding
        // `block1 -> lut_blk -> block7` would break dominance of `block6` over
        // `block7`, so `switch_lut` must bail out.
        let src = r#"
func @arm_dom_join(i32, i8) -> i64 export {
block0(x: i32, y: i8):
  brif y, block9, block1
block9:
  jump block6
block1:
  switch x, block8 [0: block2, 1: block3, 2: block4, 3: block5]
block2:
  jump block6
block3:
  jump block6
block4:
  jump block6
block5:
  jump block6
block6:
  w = uext.i64 x
  c = iconst.i64 5
  jump block7(c)
block7(res: i64):
  out = iadd res, w
  return out
block8:
  z = iconst.i64 0
  return z
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must bail when surviving arm block6 loses dominance over join block7");
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn bails_out_when_join_loops_back_into_arm_tail_using_surviving_arm_def() {
        // `block2` defines `w` and forwards to `block3`, which uses `w` and
        // jumps to join `block4(5)`. `block4` loops back to `block3`, and the
        // default path keeps `block2` surviving. Bypassing `block2` via
        // `block0 -> lut_blk -> block4 -> block3` breaks dominance of `block2`
        // over `block3`, so `switch_lut` must bail out.
        let src = r#"
decl @side() import nounwind
func @join_loop_to_arm_tail(i32, i8) -> i64 export {
block0(x: i32, y: i8):
  switch x, block6 [0: block7, 1: block8, 2: block9, 3: block10]
block7:
  jump block2
block8:
  jump block2
block9:
  jump block2
block10:
  jump block2
block6:
  call @side()
  jump block2
block2:
  w = uext.i64 x
  jump block3
block3:
  _t = trunc.i32 w
  c = iconst.i64 5
  jump block4(c)
block4(res: i64):
  brif y, block3, block5
block5:
  return res
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(!run(&mut m), "must bail when join block4 loops back into arm tail block3 using w from surviving block2");
        forge_ir::verify::verify_module(&m).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn lowers_when_case_and_default_share_self_contained_arm_block() {
        // Case 0 and the default arm share `block5`, which stays surviving and
        // jumps to `block6`, but its constant `v0` is only used inside `block5`
        // itself - so lowering to a LUT is safe and must still trigger.
        let src = r#"
func @shared_default_arm(i32) -> i32 export {
block0(x: i32):
  switch x, block5 [0: block5, 1: block1, 2: block2, 3: block3, 4: block4]
block1:
  v1 = iconst.i32 10
  jump block6(v1)
block2:
  v2 = iconst.i32 25
  jump block6(v2)
block3:
  v3 = iconst.i32 7
  jump block6(v3)
block4:
  v4 = iconst.i32 42
  jump block6(v4)
block5:
  v0 = iconst.i32 0
  jump block6(v0)
block6(res: i32):
  one = iconst.i32 1
  out = iadd res, one
  return out
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 99] {
            assert_eq!(
                orig_interp.call("shared_default_arm", &[Val::i32(x)]).unwrap(),
                opt_interp.call("shared_default_arm", &[Val::i32(x)]).unwrap(),
                "x={x}"
            );
        }
    }

    #[test]
    fn parallel_switch_lut_matches_single_threaded() {
        use std::fmt::Write;
        const CHILD: &str = "FORGE_TEST_PARALLEL_SWITCH_LUT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "switch_lut::tests::parallel_switch_lut_matches_single_threaded", "--nocapture"])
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

        let mut src = String::new();
        // 130 functions (>= 128) mixing switch LUT candidates and non-candidates.
        for i in 0..130 {
            if i % 3 == 0 {
                let b = i * 3;
                writeln!(
                    src,
                    "func @sw_{i}(i32) -> i32 export {{\nblock0(x: i32):\n  switch x, block5 [0: block1, 1: block2, 2: block3, 3: block4]\nblock1:\n  v1 = iconst.i32 {}\n  return v1\nblock2:\n  v2 = iconst.i32 {}\n  return v2\nblock3:\n  v3 = iconst.i32 {}\n  return v3\nblock4:\n  v4 = iconst.i32 {}\n  return v4\nblock5:\n  v5 = iconst.i32 0\n  return v5\n}}",
                    b + 7, b + 19, b + 3, b + 41
                ).unwrap();
            } else {
                writeln!(
                    src,
                    "func @plain_{i}(i32) -> i32 export {{\nblock0(x: i32):\n  c = iconst.i32 {i}\n  y = iadd x, c\n  return y\n}}"
                ).unwrap();
            }
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        println!("===BEGIN===\n{m}\n===END===");
    }

    #[test]
    fn pools_anon_str_pair_switch_to_u16_offset_table_and_pool() {
        // 9 arms returning anonymous `&'static str` slices including exact
        // duplicates ("http"), two arms referencing the exact same DataId
        // (@__forge_alloc.4), prefix overlap ("http" / "https" / "http2"),
        // and a non-zero addend into a larger anonymous literal.
        let src = r#"
data @__forge_alloc.0 local rodata align 1 = "http"
data @__forge_alloc.1 local rodata align 1 = "https"
data @__forge_alloc.2 local rodata align 1 = "http2"
data @__forge_alloc.3 local rodata align 1 = "http"
data @__forge_alloc.4 local rodata align 1 = "grpc"
data @__forge_alloc.5 local rodata align 1 = "prefix_tail"
data @__forge_alloc.6 local rodata align 1 = "ws"
data @__forge_alloc.7 local rodata align 1 = "wss"
data @__forge_alloc.8 local rodata align 1 = "unknown"
func @proto_name(i32) -> i64, i64 export {
block0(x: i32):
  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8, 8: block9]
block1:
  p0 = symbol_addr @__forge_alloc.0
  l0 = iconst.i64 4
  return p0, l0
block2:
  p1 = symbol_addr @__forge_alloc.1
  l1 = iconst.i64 5
  return p1, l1
block3:
  p2 = symbol_addr @__forge_alloc.2
  l2 = iconst.i64 5
  return p2, l2
block4:
  p3 = symbol_addr @__forge_alloc.3
  l3 = iconst.i64 4
  return p3, l3
block5:
  p4 = symbol_addr @__forge_alloc.4
  l4 = iconst.i64 4
  return p4, l4
block6:
  p5 = symbol_addr @__forge_alloc.5+7
  l5 = iconst.i64 4
  return p5, l5
block7:
  p6 = symbol_addr @__forge_alloc.6
  l6 = iconst.i64 2
  return p6, l6
block8:
  p7 = symbol_addr @__forge_alloc.7
  l7 = iconst.i64 3
  return p7, l7
block9:
  p8 = symbol_addr @__forge_alloc.4
  l8 = iconst.i64 4
  return p8, l8
block_def:
  pd = symbol_addr @__forge_alloc.8
  ld = iconst.i64 7
  return pd, ld
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();

        // Zero relocations in the entire module, all data stays ReadOnly.
        assert!(opt.decls.datas.iter().all(|d| d.relocs.is_empty()), "expected zero relocs:\n{opt}");
        assert!(opt.decls.datas.iter().all(|d| d.kind == DataKind::ReadOnly));

        // Single-use pooled originals (__forge_alloc.0..=7) should be reclaimed;
        // only __forge_alloc.8 (default arm) plus offset table, pool, and u8 len table stay.
        assert!(opt.decls.data_by_name("__forge_alloc.8").is_some());
        for i in 0..8 {
            assert!(opt.decls.data_by_name(&format!("__forge_alloc.{i}")).is_none(), "expected __forge_alloc.{i} to be pruned");
        }
        let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_datas.len(), 2, "expected u16 offset table + pool (len column packed in register):\n{opt}");
        // Offset table: 9 entries * 2 bytes (u16), align 2, 0 relocs.
        assert_eq!(lut_datas[0].bytes.len(), 18);
        assert_eq!(lut_datas[0].align, 2);
        assert!(lut_datas[0].relocs.is_empty());
        // Pool: "https"(5) + "http2"(5) + "grpc"(4) + "prefix_tail"(11) + "wss"(3) = 28 bytes
        // ("http" reuses prefix of "http2"/"https", duplicate "http" deduplicated, "ws" reuses prefix of "wss").
        assert_eq!(lut_datas[1].bytes.len(), 28);
        assert_eq!(lut_datas[1].align, 1);
        assert!(lut_datas[1].relocs.is_empty());

        // Verify runtime byte contents via IR interpreter for all cases and out-of-range inputs.
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99] {
            let r0 = orig_interp.call("proto_name", &[Val::i32(x)]).unwrap();
            let r1 = opt_interp.call("proto_name", &[Val::i32(x)]).unwrap();
            let (p0, l0) = (r0[0].as_u64(), r0[1].as_u64());
            let (p1, l1) = (r1[0].as_u64(), r1[1].as_u64());
            assert_eq!(l0, l1, "len mismatch for x={x}");
            let b0 = orig_interp.mem.slice(p0, l0).unwrap().to_vec();
            let b1 = opt_interp.mem.slice(p1, l1).unwrap().to_vec();
            assert_eq!(b0, b1, "bytes mismatch for x={x}");
            if x == 5 {
                // Verify bytes before the +7 addend are also intact ("prefix_").
                let pre0 = orig_interp.mem.slice(p0 - 7, 11).unwrap().to_vec();
                let pre1 = opt_interp.mem.slice(p1 - 7, 11).unwrap().to_vec();
                assert_eq!(pre0, b"prefix_tail");
                assert_eq!(pre1, b"prefix_tail");
            }
        }
        // Two arms referencing the same DataId (@__forge_alloc.4) must return the exact same pointer.
        let p_arm4 = opt_interp.call("proto_name", &[Val::i32(4)]).unwrap()[0].as_u64();
        let p_arm8 = opt_interp.call("proto_name", &[Val::i32(8)]).unwrap()[0].as_u64();
        assert_eq!(p_arm4, p_arm8, "same DataId across two arms must map to identical pool offset");

        // Also ensure the full O2 pipeline verifies cleanly on the pooled IR.
        let mut full = orig.clone();
        crate::optimize_module(&mut full, crate::OptLevel::O2);
        forge_ir::verify::verify_module(&full).unwrap();
        assert!(full.decls.datas.iter().all(|d| d.relocs.is_empty()));
    }

    #[test]
    fn pools_large_single_use_anon_data_to_u32_offset_table() {
        // 6 single-use 16 KiB anonymous blobs (96 KiB total > u16::MAX) must
        // use a zero-reloc u32 offset table and prune the original blobs.
        let mut src = String::new();
        for k in 0..6 {
            src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"x\"\n");
        }
        src += "func @get_buf(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 {
            src += &format!("block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}\n", k + 1);
        }
        src += "block_def:\n  trap 1\n}\n";
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        for k in 0u8..6 {
            let mut bytes = vec![0x10 + k; 16384];
            bytes[0] = k;
            bytes[16383] = 0xa0 + k;
            m.decls.datas[k as usize].bytes = bytes;
        }
        m.decls.unreachable_traps = true;
        forge_ir::verify::verify_module(&m).unwrap();

        let orig = m.clone();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(m.decls.datas.iter().all(|d| d.relocs.is_empty()));
        // Only the u32 offset table (24 bytes, align 4) and the 96 KiB pool should remain.
        assert_eq!(m.decls.datas.len(), 2);
        assert_eq!(m.decls.datas[0].bytes.len(), 24);
        assert_eq!(m.decls.datas[0].align, 4);
        assert_eq!(m.decls.datas[1].bytes.len(), 6 * 16384);

        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&m);
        for k in 0..6i32 {
            let p0 = orig_interp.call("get_buf", &[Val::i32(k)]).unwrap()[0].as_u64();
            let p1 = opt_interp.call("get_buf", &[Val::i32(k)]).unwrap()[0].as_u64();
            assert_eq!(
                orig_interp.mem.slice(p0, 16384).unwrap(),
                opt_interp.mem.slice(p1, 16384).unwrap(),
                "k={k}"
            );
        }
    }

    #[test]
    fn pools_aligned_anon_data_preserving_alignment() {
        let src = r#"
data @__forge_alloc.0 local rodata align 1 = "a"
data @__forge_alloc.1 local rodata align 4 = "bbbb"
data @__forge_alloc.2 local rodata align 8 = "cccccccc"
data @__forge_alloc.3 local rodata align 16 = "dddddddddddddddd"
data @__forge_alloc.4 local rodata align 4 = "eeee"
data @__forge_alloc.5 local rodata align 1 = "fff"
func @aligned_pick(i32) -> i64 export {
block0(x: i32):
  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]
block1:
  p0 = symbol_addr @__forge_alloc.0
  return p0
block2:
  p1 = symbol_addr @__forge_alloc.1
  return p1
block3:
  p2 = symbol_addr @__forge_alloc.2
  return p2
block4:
  p3 = symbol_addr @__forge_alloc.3
  return p3
block5:
  p4 = symbol_addr @__forge_alloc.4
  return p4
block6:
  p5 = symbol_addr @__forge_alloc.5
  return p5
block_def:
  trap 1
}
"#;
        let mut orig = forge_ir::parse::parse_module(src).unwrap();
        orig.decls.unreachable_traps = true;
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        assert!(opt.decls.datas.iter().all(|d| d.relocs.is_empty()));
        assert_eq!(opt.decls.datas.len(), 2);
        assert_eq!(opt.decls.datas[1].align, 16);

        let expected: &[(&[u8], u64)] = &[
            (b"a", 1),
            (b"bbbb", 4),
            (b"cccccccc", 8),
            (b"dddddddddddddddd", 16),
            (b"eeee", 4),
            (b"fff", 1),
        ];
        let mut opt_interp = Interpreter::new(&opt);
        for (k, &(bytes, align)) in expected.iter().enumerate() {
            let ptr = opt_interp.call("aligned_pick", &[Val::i32(k as i32)]).unwrap()[0].as_u64();
            assert_eq!(ptr % align, 0, "misaligned ptr {ptr:#x} for align {align} at k={k}");
            assert_eq!(opt_interp.mem.slice(ptr, bytes.len() as u64).unwrap(), bytes, "k={k}");
        }
    }

    #[test]
    fn falls_back_to_symtable_for_non_poolable_targets() {
        // 1. Exported data (observable address identity).
        let mut exported_src = String::new();
        for k in 0..6 {
            let linkage = if k == 2 { "export" } else { "local" };
            exported_src += &format!("data @__forge_alloc.{k} {linkage} rodata align 1 = \"exp_{k}\"\n");
        }
        // 2. Mutable writable data.
        let mut writable_src = String::new();
        for k in 0..6 {
            let kind = if k == 3 { "data" } else { "rodata" };
            writable_src += &format!("data @__forge_alloc.{k} local {kind} align 1 = \"mut_{k}\"\n");
        }
        // 3. Reloc-bearing read-only data.
        let mut reloc_src = String::from("data @target local rodata align 1 = \"tgt\"\n");
        for k in 0..6 {
            if k == 4 {
                reloc_src += "data @__forge_alloc.4 local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @target\n";
            } else {
                reloc_src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"rel_{k}\"\n");
            }
        }
        // 4. Null-mixed anonymous switch (case 3 is null).
        let mut null_src = String::new();
        for k in [0, 1, 2, 4, 5, 6] {
            null_src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"nul_{k}\"\n");
        }

        let make_switch = |prefix: &str| {
            let mut s = prefix.to_string();
            s += "func @pick(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
            for k in 0..6 {
                s += &format!("block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}\n", k + 1);
            }
            s += "block_def:\n  z = iconst.i64 0\n  return z\n}\n";
            s
        };

        for (label, src) in [
            ("exported", make_switch(&exported_src)),
            ("writable", make_switch(&writable_src)),
            ("reloc_bearing", make_switch(&reloc_src)),
        ] {
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            let mut opt = orig.clone();
            assert!(run(&mut opt), "{label}: expected SymTable lowering");
            forge_ir::verify::verify_module(&opt).unwrap();
            let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
            assert_eq!(lut_datas.len(), 1, "{label}: expected single SymTable fallback");
            assert_eq!(lut_datas[0].bytes.len(), 48, "{label}: expected 8-byte pointer entries");
            assert_eq!(lut_datas[0].relocs.len(), 6, "{label}: expected 6 relocs");
            let mut orig_interp = Interpreter::new(&orig);
            let mut opt_interp = Interpreter::new(&opt);
            for x in [-1i32, 0, 1, 2, 3, 4, 5, 6] {
                assert_eq!(
                    orig_interp.call("pick", &[Val::i32(x)]).unwrap(),
                    opt_interp.call("pick", &[Val::i32(x)]).unwrap(),
                    "{label}: x={x}"
                );
            }
        }

        // Check null-mixed anonymous switch falls back cleanly without pointing into a pool.
        let mut null_full = null_src;
        null_full += "func @pick_null(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 4: block4, 5: block5, 6: block6]\n";
        for (i, k) in [0, 1, 2, 4, 5, 6].into_iter().enumerate() {
            null_full += &format!("block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}\n", i + 1);
        }
        null_full += "block_def:\n  z = iconst.i64 0\n  return z\n}\n";
        let orig = forge_ir::parse::parse_module(&null_full).unwrap();
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        let lut_datas: Vec<_> = opt.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_datas.len(), 1);
        assert_eq!(lut_datas[0].bytes.len(), 56);
        assert_eq!(lut_datas[0].relocs.len(), 6);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7] {
            assert_eq!(
                orig_interp.call("pick_null", &[Val::i32(x)]).unwrap(),
                opt_interp.call("pick_null", &[Val::i32(x)]).unwrap(),
                "null_mixed: x={x}"
            );
        }
    }

    #[test]
    fn moves_only_falls_back_when_any_ref_survives() {
        // 1. Small shared string also referenced by another function (`@get_shared_0`):
        // must fall back to `SymTable` (never copy) so `ptr::eq(pick_small(0), get_shared_0())`
        // remains true even after `instcombine::fold_const_load`.
        let mut small_src = String::new();
        for k in 0..6 {
            small_src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"str_{k}!\"\n");
        }
        small_src += "func @get_shared_0() -> i64 export {\nblock0:\n  p0 = symbol_addr @__forge_alloc.0\n  return p0\n}\n";
        small_src += "func @pick_small(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 {
            small_src += &format!("block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}\n", k + 1);
        }
        small_src += "block_def:\n  z = iconst.i64 0\n  return z\n}\n";

        let orig_small = forge_ir::parse::parse_module(&small_src).unwrap();
        let mut opt_small = orig_small.clone();
        assert!(run(&mut opt_small));
        forge_ir::verify::verify_module(&opt_small).unwrap();
        let lut_small: Vec<_> = opt_small.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_small.len(), 1, "shared DataId must fall back to SymTable:\n{opt_small}");
        assert_eq!(lut_small[0].bytes.len(), 48);
        assert_eq!(lut_small[0].relocs.len(), 6);
        let mut opt_interp = Interpreter::new(&opt_small);
        assert_eq!(
            opt_interp.call("pick_small", &[Val::i32(0)]).unwrap(),
            opt_interp.call("get_shared_0", &[]).unwrap(),
            "pointer identity with external ref must be preserved"
        );

        // 2. Gap case filled by a surviving default arm (`match x { 0..=6 except 3 => s_k, _ => s_def }`):
        // `@__forge_alloc.99` survives in `block_def`, so filling hole 3 must fall
        // back to `SymTable` so `ptr::eq(pick_gap(3), pick_gap(99))` stays true.
        let mut gap_src = String::new();
        for k in [0, 1, 2, 4, 5, 6] {
            gap_src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"gap_{k}\"\n");
        }
        gap_src += "data @__forge_alloc.99 local rodata align 1 = \"unknown\"\n";
        gap_src += "func @pick_gap(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 4: block4, 5: block5, 6: block6]\n";
        for (i, k) in [0, 1, 2, 4, 5, 6].into_iter().enumerate() {
            gap_src += &format!("block{}:\n  p{k} = symbol_addr @__forge_alloc.{k}\n  return p{k}\n", i + 1);
        }
        gap_src += "block_def:\n  pd = symbol_addr @__forge_alloc.99\n  return pd\n}\n";

        let orig_gap = forge_ir::parse::parse_module(&gap_src).unwrap();
        let mut opt_gap = orig_gap.clone();
        assert!(run(&mut opt_gap));
        forge_ir::verify::verify_module(&opt_gap).unwrap();
        let lut_gap: Vec<_> = opt_gap.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_gap.len(), 1, "gap filled by surviving default arm must fall back to SymTable:\n{opt_gap}");
        assert_eq!(lut_gap[0].bytes.len(), 56);
        assert_eq!(lut_gap[0].relocs.len(), 7);
        let mut orig_interp = Interpreter::new(&orig_gap);
        let mut opt_interp = Interpreter::new(&opt_gap);
        for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 99] {
            assert_eq!(
                orig_interp.call("pick_gap", &[Val::i32(x)]).unwrap(),
                opt_interp.call("pick_gap", &[Val::i32(x)]).unwrap(),
                "gap x={x}"
            );
        }
        assert_eq!(
            opt_interp.call("pick_gap", &[Val::i32(3)]).unwrap(),
            opt_interp.call("pick_gap", &[Val::i32(99)]).unwrap(),
            "gap case and out-of-range default must return identical pointer"
        );

        // 3. Two `SymTable` columns sharing `@__forge_alloc.0` with no external refs:
        // neither column may move `@__forge_alloc.0` into a separate pool; both must
        // fall back to `SymTable` so `ptr::eq(r[0], r[1])` stays true for arm 0.
        let mut two_col_src = String::new();
        for k in 0..11 {
            two_col_src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"c_{k:02}\"\n");
        }
        two_col_src += "func @pick_pair(i32) -> i64, i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 {
            let b_id = if k == 0 { 0 } else { 5 + k };
            two_col_src += &format!(
                "block{}:\n  a{k} = symbol_addr @__forge_alloc.{k}\n  b{k} = symbol_addr @__forge_alloc.{b_id}\n  return a{k}, b{k}\n",
                k + 1
            );
        }
        two_col_src += "block_def:\n  trap 1\n}\n";

        let mut orig_pair = forge_ir::parse::parse_module(&two_col_src).unwrap();
        orig_pair.decls.unreachable_traps = true;
        let mut opt_pair = orig_pair.clone();
        assert!(run(&mut opt_pair));
        forge_ir::verify::verify_module(&opt_pair).unwrap();
        let lut_pair: Vec<_> = opt_pair.decls.datas.iter().filter(|d| d.name.starts_with("__forge_alloc.lut.")).collect();
        assert_eq!(lut_pair.len(), 2, "two columns sharing a DataId must both fall back to SymTable:\n{opt_pair}");
        assert_eq!(lut_pair[0].relocs.len(), 6);
        assert_eq!(lut_pair[1].relocs.len(), 6);
        let mut opt_interp = Interpreter::new(&opt_pair);
        let r0 = opt_interp.call("pick_pair", &[Val::i32(0)]).unwrap();
        assert_eq!(r0[0], r0[1], "shared DataId across two columns must preserve pointer equality");
    }

    #[test]
    fn pools_two_disjoint_sym_columns_independently() {
        let mut src = String::new();
        for k in 0..12 {
            src += &format!("data @__forge_alloc.{k} local rodata align 1 = \"val_{k:02}\"\n");
        }
        src += "func @pick_disjoint(i32) -> i64, i64 export {\nblock0(x: i32):\n  switch x, block_def [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]\n";
        for k in 0..6 {
            let b = k + 6;
            src += &format!(
                "block{}:\n  a{k} = symbol_addr @__forge_alloc.{k}\n  b{k} = symbol_addr @__forge_alloc.{b}\n  return a{k}, b{k}\n",
                k + 1
            );
        }
        src += "block_def:\n  trap 1\n}\n";

        let mut orig = forge_ir::parse::parse_module(&src).unwrap();
        orig.decls.unreachable_traps = true;
        let mut opt = orig.clone();
        assert!(run(&mut opt));
        forge_ir::verify::verify_module(&opt).unwrap();
        assert!(opt.decls.datas.iter().all(|d| d.relocs.is_empty()), "expected zero relocs:\n{opt}");
        // All 12 single-use originals pruned; 2 offset tables + 2 pools remain.
        assert_eq!(opt.decls.datas.len(), 4);
        let mut orig_interp = Interpreter::new(&orig);
        let mut opt_interp = Interpreter::new(&opt);
        for x in 0..6i32 {
            let r0 = orig_interp.call("pick_disjoint", &[Val::i32(x)]).unwrap();
            let r1 = opt_interp.call("pick_disjoint", &[Val::i32(x)]).unwrap();
            assert_eq!(
                orig_interp.mem.slice(r0[0].as_u64(), 6).unwrap(),
                opt_interp.mem.slice(r1[0].as_u64(), 6).unwrap(),
                "col0 x={x}"
            );
            assert_eq!(
                orig_interp.mem.slice(r0[1].as_u64(), 6).unwrap(),
                opt_interp.mem.slice(r1[1].as_u64(), 6).unwrap(),
                "col1 x={x}"
            );
        }
    }

    #[test]
    fn lowers_bitmask_two_value_switches_with_range_guard() {
        // 1. Boolean `{0, 1}` with `default == 0`: zero selects, zero `.rodata`, single block.
        let src_bool = r#"
func @is_special(i64) -> i8 export {
block0(x: i64):
  switch x, block_def [10: block_t, 11: block_f, 12: block_t, 13: block_f, 14: block_t, 15: block_t]
block_t:
  t = iconst.i8 1
  return t
block_f:
  f = iconst.i8 0
  return f
block_def:
  d = iconst.i8 0
  return d
}
"#;
        // 2. Arbitrary two values `{77, 99}` with `default == 77`: single select, zero `.rodata`.
        let src_def_v0 = r#"
func @pick_two(i32) -> i64 export {
block0(x: i32):
  switch x, block_def [10: block_a, 11: block_b, 12: block_a, 13: block_b, 14: block_b]
block_a:
  a = iconst.i64 77
  return a
block_b:
  b = iconst.i64 99
  return b
block_def:
  d = iconst.i64 77
  return d
}
"#;
        // 3. Arbitrary two values `{77, 99}` with third `default == 55`: nested select, zero `.rodata`.
        let src_def_third = r#"
func @pick_third(i32) -> i64 export {
block0(x: i32):
  switch x, block_def [10: block_a, 11: block_b, 12: block_a, 13: block_b, 14: block_b]
block_a:
  a = iconst.i64 77
  return a
block_b:
  b = iconst.i64 99
  return b
block_def:
  d = iconst.i64 55
  return d
}
"#;
        for (name, src, max_selects, is_i64) in [
            ("is_special", src_bool, 0usize, true),
            ("pick_two", src_def_v0, 1, false),
            ("pick_third", src_def_third, 2, false),
        ] {
            let orig = forge_ir::parse::parse_module(src).unwrap();
            let mut opt = orig.clone();
            assert!(run(&mut opt), "{name}");
            forge_ir::verify::verify_module(&opt).unwrap();
            assert!(opt.decls.datas.is_empty(), "{name}: expected zero rodata:\n{opt}");
            let f = opt.body(opt.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!(f.layout.len(), 1, "{name}: expected single branchless block:\n{opt}");
            let selects = f.layout_insts().filter(|(_, i)| matches!(f.inst(*i), InstData::Select { .. })).count();
            assert_eq!(selects, max_selects, "{name}: unexpected select count:\n{opt}");
            let mut orig_interp = Interpreter::new(&orig);
            let mut opt_interp = Interpreter::new(&opt);
            // Critically include `min + 64` (74) and `min + 128` (138) to verify the
            // `in_range` guard prevents mod-64 wrapping `ushr` misfires!
            for x in [-1i64, 0, 9, 10, 11, 12, 13, 14, 15, 16, 74, 75, 138, i64::MAX, i64::MIN] {
                let arg = if is_i64 { Val::i64(x) } else { Val::i32(x as i32) };
                assert_eq!(
                    orig_interp.call(name, &[arg]).unwrap(),
                    opt_interp.call(name, &[arg]).unwrap(),
                    "{name} x={x}"
                );
            }
        }
    }

    #[test]
    fn lowers_packed_bits_2_4_8_and_signed_ordering_branchlessly() {
        // 2-bit signed Ordering `{-1, 0, 1}` with modular bias `base = -1`.
        let src_ord = r#"
func @ord_lut(i32) -> i64 export {
block0(x: i32):
  switch x, block_d [5: block1, 6: block2, 7: block3, 8: block4, 9: block5, 10: block6]
block1:
  v0 = iconst.i64 -1
  return v0
block2:
  v1 = iconst.i64 0
  return v1
block3:
  v2 = iconst.i64 1
  return v2
block4:
  v3 = iconst.i64 -1
  return v3
block5:
  v4 = iconst.i64 1
  return v4
block6:
  v5 = iconst.i64 0
  return v5
block_d:
  vd = iconst.i64 99
  return vd
}
"#;
        // 4-bit nibble table (10 entries, spread 12, base 1000).
        let mut src_nib = String::from("func @nib_lut(i32) -> i32 export {\nblock0(x: i32):\n  switch x, block_d [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8, 8: block9, 9: block10]\n");
        let nib_vals = [1000, 1005, 1012, 1001, 1009, 1000, 1011, 1003, 1007, 1002];
        for (i, v) in nib_vals.iter().enumerate() {
            src_nib += &format!("block{}:\n  v{i} = iconst.i32 {v}\n  return v{i}\n", i + 1);
        }
        src_nib += "block_d:\n  vd = iconst.i32 -1\n  return vd\n}\n";

        // 8-bit packed table (6 entries, spread 200, base 5000).
        let mut src_byte = String::from("func @byte_lut(i8) -> i64 export {\nblock0(x: i8):\n  switch x, block_d [2: block1, 3: block2, 4: block3, 5: block4, 6: block5, 7: block6]\n");
        let byte_vals = [5000, 5199, 5042, 5120, 5003, 5200];
        for (i, v) in byte_vals.iter().enumerate() {
            src_byte += &format!("block{}:\n  v{i} = iconst.i64 {v}\n  return v{i}\n", i + 1);
        }
        src_byte += "block_d:\n  vd = iconst.i64 0\n  return vd\n}\n";

        for (name, src, ty) in [
            ("ord_lut", src_ord, Type::I32),
            ("nib_lut", src_nib.as_str(), Type::I32),
            ("byte_lut", src_byte.as_str(), Type::I8),
        ] {
            let orig = forge_ir::parse::parse_module(src).unwrap();
            let mut opt = orig.clone();
            assert!(run(&mut opt), "{name}");
            forge_ir::verify::verify_module(&opt).unwrap();
            assert!(opt.decls.datas.is_empty(), "{name}: expected zero rodata:\n{opt}");
            let f = opt.body(opt.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!(f.layout.len(), 1, "{name}: expected branchless single block:\n{opt}");
            let mut orig_interp = Interpreter::new(&orig);
            let mut opt_interp = Interpreter::new(&opt);
            for x in [-1i64, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 37, 69, 100] {
                let arg = Val::new(ty, (x as u64 as u128) & ty.mask() as u128);
                assert_eq!(
                    orig_interp.call(name, &[arg]).unwrap(),
                    opt_interp.call(name, &[arg]).unwrap(),
                    "{name} x={x}"
                );
            }
        }
    }

    #[test]
    fn lowers_biased_u8_and_u16_int_tables() {
        // 10 cases with values in `[10000..=10200]` (spread 200 < 256, span 10 > 8) -> biased u8 table (10 bytes!).
        let mut src8 = String::from("func @biased8(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_d [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8, 8: block9, 9: block10]\n");
        let vals8 = [10010u64, 10200, 10000, 10150, 10075, 10199, 10001, 10088, 10123, 10042];
        for (i, v) in vals8.iter().enumerate() {
            src8 += &format!("block{}:\n  v{i} = iconst.i64 {v}\n  return v{i}\n", i + 1);
        }
        src8 += "block_d:\n  vd = iconst.i64 0\n  return vd\n}\n";
        let orig8 = forge_ir::parse::parse_module(&src8).unwrap();
        let mut opt8 = orig8.clone();
        assert!(run(&mut opt8));
        forge_ir::verify::verify_module(&opt8).unwrap();
        assert_eq!(opt8.decls.datas.len(), 1);
        assert_eq!(opt8.decls.datas[0].bytes.len(), 10, "expected 1 byte/entry biased u8 table:\n{opt8}");
        let mut o8 = Interpreter::new(&orig8);
        let mut n8 = Interpreter::new(&opt8);
        for x in [-1i32, 0, 1, 2, 5, 9, 10, 99] {
            assert_eq!(o8.call("biased8", &[Val::i32(x)]).unwrap(), n8.call("biased8", &[Val::i32(x)]).unwrap());
        }

        // 10 cases with values in `[1_000_000..=1_050_000]` (spread 50000 < 65536) -> biased u16 table (20 bytes!).
        let mut src16 = String::from("func @biased16(i32) -> i64 export {\nblock0(x: i32):\n  switch x, block_d [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7, 7: block8, 8: block9, 9: block10]\n");
        let vals16 = [1_000_000u64, 1_050_000, 1_012_345, 1_000_500, 1_049_999, 1_020_000, 1_001_000, 1_033_333, 1_009_000, 1_040_000];
        for (i, v) in vals16.iter().enumerate() {
            src16 += &format!("block{}:\n  v{i} = iconst.i64 {v}\n  return v{i}\n", i + 1);
        }
        src16 += "block_d:\n  vd = iconst.i64 0\n  return vd\n}\n";
        let orig16 = forge_ir::parse::parse_module(&src16).unwrap();
        let mut opt16 = orig16.clone();
        assert!(run(&mut opt16));
        forge_ir::verify::verify_module(&opt16).unwrap();
        assert_eq!(opt16.decls.datas.len(), 1);
        assert_eq!(opt16.decls.datas[0].bytes.len(), 20, "expected 2 bytes/entry biased u16 table:\n{opt16}");
        let mut o16 = Interpreter::new(&orig16);
        let mut n16 = Interpreter::new(&opt16);
        for x in [-1i32, 0, 1, 4, 9, 10, 99] {
            assert_eq!(o16.call("biased16", &[Val::i32(x)]).unwrap(), n16.call("biased16", &[Val::i32(x)]).unwrap());
        }
    }

    #[test]
    fn lowers_general_affine_linear_and_pow2_shift() {
        // Non-pow2 arbitrary stride 13: `100 + 13 * (x - 5)` -> branchless `imul`, zero rodata.
        let src_mul = r#"
func @affine_mul(i32) -> i64 export {
block0(x: i32):
  switch x, block_d [5: block1, 6: block2, 7: block3, 8: block4, 9: block5]
block1:
  v0 = iconst.i64 100
  return v0
block2:
  v1 = iconst.i64 113
  return v1
block3:
  v2 = iconst.i64 126
  return v2
block4:
  v3 = iconst.i64 139
  return v3
block5:
  v4 = iconst.i64 152
  return v4
block_d:
  vd = iconst.i64 0
  return vd
}
"#;
        // Pow2 stride 16: `3 + ((x - 2) << 4)` -> emits `ishl`, no `imul`, zero rodata.
        let src_shl = r#"
func @affine_shl(i32) -> i64 export {
block0(x: i32):
  switch x, block_d [2: block1, 3: block2, 4: block3, 5: block4, 6: block5]
block1:
  v0 = iconst.i64 3
  return v0
block2:
  v1 = iconst.i64 19
  return v1
block3:
  v2 = iconst.i64 35
  return v2
block4:
  v3 = iconst.i64 51
  return v3
block5:
  v4 = iconst.i64 67
  return v4
block_d:
  vd = iconst.i64 0
  return vd
}
"#;
        for (name, src, expect_shl) in [("affine_mul", src_mul, false), ("affine_shl", src_shl, true)] {
            let orig = forge_ir::parse::parse_module(src).unwrap();
            let mut opt = orig.clone();
            assert!(run(&mut opt), "{name}");
            forge_ir::verify::verify_module(&opt).unwrap();
            assert!(opt.decls.datas.is_empty(), "{name}: expected zero rodata:\n{opt}");
            let f = opt.body(opt.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!(f.layout.len(), 1, "{name}: expected branchless single block:\n{opt}");
            let has_shl = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. }));
            let has_mul = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Imul, .. }));
            assert_eq!(has_shl, expect_shl, "{name}:\n{opt}");
            assert_eq!(has_mul, !expect_shl, "{name}:\n{opt}");
            let mut o = Interpreter::new(&orig);
            let mut n = Interpreter::new(&opt);
            for x in [-1i32, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100] {
                assert_eq!(o.call(name, &[Val::i32(x)]).unwrap(), n.call(name, &[Val::i32(x)]).unwrap(), "{name} x={x}");
            }
        }
    }
}
