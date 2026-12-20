//! Cross-architecture early-exit search-loop auto-vectorization (Wave 26.1).
//!
//! Transforms scalar early-exit search/scan loops (`position`, `find`,
//! `contains`, `any`, `all`, JSON/UTF-8 delimiter scans, ASCII checks) into
//! SIMD chunk loops that scan 16 bytes (SSE/x86-64-v2, Apple Silicon AArch64
//! NEON, Wasm32 SIMD128) or 32 bytes (x86-64 AVX2) per iteration, falling back
//! to the original untouched scalar loop for the incomplete `< VL` tail:
//!
//! - **x86-64**: `VIcmp` -> `VBitmask` (`vpmovmskb`/`vmovmskps`/`vmovmskpd`)
//!   `!= 0` in the hot loop, `Ctz` once on match.
//! - **AArch64 (Apple Silicon NEON)**: `VIcmp` -> `VReduce::Umax` viewed as
//!   `VecShape::I8x16` (`umaxv` + `fmov`) `!= 0` in the hot loop, and
//!   `VBitmask` + `Ctz` only once on the cold hit path (omitted entirely when
//!   the found exit does not need the lane index, e.g. `any`/`all`/`contains`).
//! - **Wasm32 SIMD128**: `VIcmp` -> `VBitmask` (`i8x16/i16x8/i32x4/i64x2.bitmask`)
//!   `!= 0` + `Ctz` on match (rejecting unsigned `I64x2` order predicates).
//!
//! Speculative SIMD reads are ONLY emitted when the entire `[0 .. n * elem)`
//! footprint is statically certified readable, initialized, and immutable via
//! [`Function::ro_slices`] or a local `ReadOnly` relocation-free [`DataDecl`]
//! (Lean 4 Wave 26 `T1–T12`, core axioms only).

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::{self, edge, iconst_of, incoming_edges, make_const, make1, num_edges};

#[derive(Copy, Clone, Debug)]
struct SearchTarget {
    vec_bytes: u32,
    use_umax_i8x16: bool,
    wasm_simd: bool,
}

impl SearchTarget {
    fn for_func(f: &Function, cx: &PassCtx, avx2: bool) -> Option<Self> {
        if cx.level != crate::OptLevel::O3 || f.opt_size != OptSize::None {
            return None;
        }
        if f.ptr_32 {
            if cx.decls.wasm_simd() {
                return Some(Self { vec_bytes: 16, use_umax_i8x16: false, wasm_simd: true });
            }
            return None;
        }
        let x86_64 = cx.decls.x86_64 || avx2;
        if x86_64 {
            return Some(Self {
                vec_bytes: if avx2 { 32 } else { 16 },
                use_umax_i8x16: false,
                wasm_simd: false,
            });
        }
        if cx.decls.aarch64 {
            return Some(Self { vec_bytes: 16, use_umax_i8x16: true, wasm_simd: false });
        }
        None
    }

    fn shape_for(self, elem_ty: Type) -> Option<VecShape> {
        match (self.vec_bytes, elem_ty) {
            (16, Type::I8) => Some(VecShape::I8x16),
            (16, Type::I16) => Some(VecShape::I16x8),
            (16, Type::I32) => Some(VecShape::I32x4),
            (16, Type::I64) => Some(VecShape::I64x2),
            (32, Type::I8) => Some(VecShape::I8x32),
            (32, Type::I16) => Some(VecShape::I16x16),
            (32, Type::I32) => Some(VecShape::I32x8),
            (32, Type::I64) => Some(VecShape::I64x4),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum ValExpr {
    Load,
    Bin { op: BinaryOp, lhs: Box<ValExpr>, rhs: Value, swapped: bool },
}

#[derive(Clone, Debug)]
enum PredExpr {
    Cmp { cc: IntCC, lhs: ValExpr, rhs: Value },
    And(Box<PredExpr>, Box<PredExpr>),
    Or(Box<PredExpr>, Box<PredExpr>),
    Xor(Box<PredExpr>, Box<PredExpr>),
    Not(Box<PredExpr>),
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum LoopShape {
    /// `header` checks bound -> `body` checks pred -> `header(next)`.
    HeaderBody,
    /// `header` checks bound -> `body` checks pred -> `latch` jumps `header(next)`.
    HeaderBodyLatch,
    /// Bottom-tested: `header` (= body) checks pred -> `latch` increments & checks bound -> `header(next)`.
    BodyLatch,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum IvKind {
    /// Index IV `0..len` (or `start..len`) stepping by `1`; load at `base + iv * elem_bytes`.
    Index { base: Value },
    /// Pointer IV `ptr..end` stepping by `elem_bytes`; load at `iv`.
    Pointer,
}

#[derive(Clone, Debug)]
struct CompanionIv {
    param_idx: usize,
    param_val: Value,
    next_val: Value,
    step: u64,
}

struct SearchPlan {
    shape_kind: LoopShape,
    header: Block,
    body: Block,
    loop_blocks: SmallVec<[Block; 8]>,
    found_exit: Block,
    found_edge_idx: usize,
    found_edge_args: SmallVec<[Value; 8]>,
    not_found_exit: Block,
    not_found_edge_idx: usize,
    iv_param_idx: usize,
    iv_val: Value,
    iv_next: Value,
    iv_kind: IvKind,
    iv_step: u64,
    end_val: Value,
    /// True when every external entry passes literal `0` for an index IV or
    /// the certified base pointer for a pointer IV (no runtime `iv <= end` guard needed).
    known_start_le_end: bool,
    /// True when certified by an immutable local `ReadOnly` static (`DataDecl`)
    /// rather than a call-local `ro_slices` argument (controls `SCOPED` + `NOTRAP` flags).
    from_static_rodata: bool,
    comp: Option<CompanionIv>,
    load_inst: Inst,
    load_val: Value,
    load_ty: Type,
    load_flags: MemFlags,
    vec_shape: VecShape,
    pred: PredExpr,
    /// True if `pred == true` branches to `found_exit`; false if `pred == false` does (`all`).
    found_on_true: bool,
    /// Loop-defined values that have direct (non-edge-arg) external uses dominated by `found_exit`.
    promote_to_found: SmallVec<[Value; 3]>,
    /// Values in `not_found_exit` edge args (only needed for `BodyLatch` tail check).
    not_found_args: SmallVec<[Value; 4]>,
}

fn strip_nonnull(f: &Function, mut v: Value) -> Value {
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

fn is_const_zero(f: &Function, v: Value) -> bool {
    iconst_of(f, v).is_some_and(|(_, k)| k == 0)
}

fn invert_cc(cc: IntCC) -> IntCC {
    match cc {
        IntCC::Eq => IntCC::Ne,
        IntCC::Ne => IntCC::Eq,
        IntCC::Slt => IntCC::Sge,
        IntCC::Sle => IntCC::Sgt,
        IntCC::Sgt => IntCC::Sle,
        IntCC::Sge => IntCC::Slt,
        IntCC::Ult => IntCC::Uge,
        IntCC::Ule => IntCC::Ugt,
        IntCC::Ugt => IntCC::Ule,
        IntCC::Uge => IntCC::Ult,
    }
}

fn swap_cc(cc: IntCC) -> IntCC {
    match cc {
        IntCC::Eq => IntCC::Eq,
        IntCC::Ne => IntCC::Ne,
        IntCC::Slt => IntCC::Sgt,
        IntCC::Sle => IntCC::Sge,
        IntCC::Sgt => IntCC::Slt,
        IntCC::Sge => IntCC::Sle,
        IntCC::Ult => IntCC::Ugt,
        IntCC::Ule => IntCC::Uge,
        IntCC::Ugt => IntCC::Ult,
        IntCC::Uge => IntCC::Ule,
    }
}

/// Checks whether value `v` is defined strictly outside `loop_blocks`.
fn is_loop_invariant(f: &Function, iblock: &[Block], loop_blocks: &[Block], v: Value) -> bool {
    let v = f.resolve(v);
    match f.values[v.index()].def {
        ValueDef::Param(b, _) => !loop_blocks.contains(&b),
        ValueDef::Result(i, _) => {
            let b = iblock[i.index()];
            b != Block::INVALID && !loop_blocks.contains(&b)
        }
        ValueDef::Alias(_) => false,
    }
}

/// Checks whether value `v` is defined strictly outside `loop_blocks`, or is
/// a pure integer constant that can be cloned into the vector preheader.
fn is_invariant_or_const(f: &Function, iblock: &[Block], loop_blocks: &[Block], v: Value) -> bool {
    is_loop_invariant(f, iblock, loop_blocks, v) || iconst_of(f, v).is_some()
}

/// Matches a pure arithmetic/bitwise expression over the single loaded element.
fn match_val_expr(
    f: &Function,
    iblock: &[Block],
    loop_blocks: &[Block],
    load_val: Value,
    elem_ty: Type,
    v: Value,
    depth: u8,
) -> Option<ValExpr> {
    let v = f.resolve(v);
    if v == load_val {
        return Some(ValExpr::Load);
    }
    if depth >= 4 || f.value_type(v) != elem_ty {
        return None;
    }
    let inst = f.value_inst(v)?;
    if !loop_blocks.contains(&iblock[inst.index()]) {
        return None;
    }
    let InstData::Binary { op, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    if !matches!(op, BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd | BinaryOp::Isub) {
        return None;
    }
    let (a, b) = (f.resolve(a), f.resolve(b));
    if is_invariant_or_const(f, iblock, loop_blocks, b)
        && let Some(lhs) = match_val_expr(f, iblock, loop_blocks, load_val, elem_ty, a, depth + 1)
    {
        return Some(ValExpr::Bin { op, lhs: Box::new(lhs), rhs: b, swapped: false });
    }
    if is_invariant_or_const(f, iblock, loop_blocks, a)
        && let Some(rhs) = match_val_expr(f, iblock, loop_blocks, load_val, elem_ty, b, depth + 1)
    {
        return Some(ValExpr::Bin { op, lhs: Box::new(rhs), rhs: a, swapped: true });
    }
    None
}

#[derive(Copy, Clone)]
struct PredMatchCtx<'a> {
    f: &'a Function,
    iblock: &'a [Block],
    loop_blocks: &'a [Block],
    load_val: Value,
    elem_ty: Type,
    target: SearchTarget,
}

/// Matches a pure boolean predicate tree over the single loaded element (Lean T8).
fn match_pred_expr(mc: PredMatchCtx<'_>, v: Value, depth: u8) -> Option<PredExpr> {
    let PredMatchCtx { f, iblock, loop_blocks, load_val, elem_ty, target } = mc;
    if depth >= 8 {
        return None;
    }
    let v = f.resolve(v);
    let inst = f.value_inst(v)?;
    if !loop_blocks.contains(&iblock[inst.index()]) {
        return None;
    }
    match *f.inst(inst) {
        InstData::Icmp { cc, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            // Boolean normalization: `icmp ne p, 0` / `icmp eq p, 1` -> `p`;
            // `icmp eq p, 0` / `icmp ne p, 1` -> `!p`.
            if (f.value_type(a) == Type::I8 && elem_ty != Type::I8 || is_bool_pred_val(f, a))
                && let Some((_, k)) = iconst_of(f, b)
                && (k == 0 || k == 1)
                && matches!(cc, IntCC::Eq | IntCC::Ne)
                && let Some(inner) = match_pred_expr(mc, a, depth + 1)
            {
                let keep = (cc == IntCC::Ne && k == 0) || (cc == IntCC::Eq && k == 1);
                return Some(if keep { inner } else { PredExpr::Not(Box::new(inner)) });
            }
            if f.value_type(a) != elem_ty {
                return None;
            }
            let (cc, lhs, rhs) = if is_invariant_or_const(f, iblock, loop_blocks, b)
                && let Some(e) = match_val_expr(f, iblock, loop_blocks, load_val, elem_ty, a, 0)
            {
                (cc, e, b)
            } else if is_invariant_or_const(f, iblock, loop_blocks, a)
                && let Some(e) = match_val_expr(f, iblock, loop_blocks, load_val, elem_ty, b, 0)
            {
                (swap_cc(cc), e, a)
            } else {
                return None;
            };
            // Wasm32 SIMD128 `I64x2` rejects unsigned ordering (Lean T12).
            if target.wasm_simd
                && elem_ty == Type::I64
                && matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge)
            {
                return None;
            }
            Some(PredExpr::Cmp { cc, lhs, rhs })
        }
        InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor), args: [a, b] }
            if f.value_type(v) == Type::I8 =>
        {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if op == BinaryOp::Bxor {
                if iconst_of(f, b).is_some_and(|(_, k)| k == 1)
                    && let Some(pa) = match_pred_expr(mc, a, depth + 1)
                {
                    return Some(PredExpr::Not(Box::new(pa)));
                }
                if iconst_of(f, a).is_some_and(|(_, k)| k == 1)
                    && let Some(pb) = match_pred_expr(mc, b, depth + 1)
                {
                    return Some(PredExpr::Not(Box::new(pb)));
                }
            }
            let pa = match_pred_expr(mc, a, depth + 1)?;
            let pb = match_pred_expr(mc, b, depth + 1)?;
            Some(match op {
                BinaryOp::Band => PredExpr::And(Box::new(pa), Box::new(pb)),
                BinaryOp::Bor => PredExpr::Or(Box::new(pa), Box::new(pb)),
                BinaryOp::Bxor => PredExpr::Xor(Box::new(pa), Box::new(pb)),
                _ => unreachable!(),
            })
        }
        _ => None,
    }
}

fn is_bool_pred_val(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(InstData::Icmp { .. } | InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, .. })
    ) && f.value_type(v) == Type::I8
}

/// Checks if `addr` computes `base + iv * elem_bytes` (with `base` loop-invariant).
fn match_index_addr(f: &Function, iblock: &[Block], loop_blocks: &[Block], iv: Value, elem_bytes: u32, addr: Value) -> Option<Value> {
    let addr = strip_nonnull(f, addr);
    let inst = f.value_inst(addr)?;
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let match_scaled = |v: Value| -> bool {
        let v = f.resolve(v);
        if elem_bytes == 1 {
            return v == iv;
        }
        let Some(si) = f.value_inst(v) else { return false };
        match *f.inst(si) {
            InstData::Binary { op: BinaryOp::Ishl, args: [x, sh] } => {
                f.resolve(x) == iv && iconst_of(f, sh).is_some_and(|(_, k)| k == elem_bytes.trailing_zeros() as u128)
            }
            InstData::Binary { op: BinaryOp::Imul, args: [x, y] } => {
                (f.resolve(x) == iv && iconst_of(f, y).is_some_and(|(_, k)| k == elem_bytes as u128))
                    || (f.resolve(y) == iv && iconst_of(f, x).is_some_and(|(_, k)| k == elem_bytes as u128))
            }
            _ => false,
        }
    };
    if match_scaled(b) && is_loop_invariant(f, iblock, loop_blocks, a) {
        Some(strip_nonnull(f, a))
    } else if match_scaled(a) && is_loop_invariant(f, iblock, loop_blocks, b) {
        Some(strip_nonnull(f, b))
    } else {
        None
    }
}

/// Checks if `end_val` equals `ptr_base + len_val * elem_bytes` (for pointer IVs).
fn match_ptr_end(f: &Function, ptr_base: Value, len_val: Value, elem_bytes: u32, end_val: Value) -> bool {
    let end_val = strip_nonnull(f, end_val);
    let Some(ei) = f.value_inst(end_val) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(ei) else {
        return false;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let is_len_bytes = |v: Value| -> bool {
        let v = f.resolve(v);
        if elem_bytes == 1 {
            return v == len_val;
        }
        let Some(si) = f.value_inst(v) else { return false };
        match *f.inst(si) {
            InstData::Binary { op: BinaryOp::Ishl, args: [x, sh] } => {
                f.resolve(x) == len_val && iconst_of(f, sh).is_some_and(|(_, k)| k == elem_bytes.trailing_zeros() as u128)
            }
            InstData::Binary { op: BinaryOp::Imul, args: [x, y] } => {
                (f.resolve(x) == len_val && iconst_of(f, y).is_some_and(|(_, k)| k == elem_bytes as u128))
                    || (f.resolve(y) == len_val && iconst_of(f, x).is_some_and(|(_, k)| k == elem_bytes as u128))
            }
            _ => false,
        }
    };
    (strip_nonnull(f, a) == ptr_base && is_len_bytes(b)) || (strip_nonnull(f, b) == ptr_base && is_len_bytes(a))
}

/// Certifies that speculative reads over `[0 .. end)` (for index IV) or
/// `[ptr_init .. end)` (for pointer IV) stay strictly within an immutable,
/// initialized, non-trapping object (Lean T1–T4).
///
/// Returns `Some((known_start_le_end, from_static_rodata))` on certification.
fn certify_footprint(
    f: &Function,
    decls: &ModuleDecls,
    iv_kind: IvKind,
    ext_inits: &[Value],
    end_val: Value,
    elem_bytes: u32,
) -> Option<(bool, bool)> {
    let entry = f.entry_block()?;
    let entry_params = f.block_params(entry);
    let end_val = f.resolve(end_val);
    let max_bytes: u128 = if f.ptr_32 { i32::MAX as u128 } else { i64::MAX as u128 };

    match iv_kind {
        IvKind::Index { base } => {
            // Certificate A: `Function::ro_slices` `(ptr_p, len_p, slice_elem)`.
            for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                if slice_elem != elem_bytes {
                    continue;
                }
                let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                if base == ptr_v && end_val == len_v {
                    let all_zero = ext_inits.iter().all(|&v| is_const_zero(f, v));
                    return Some((all_zero, false));
                }
            }
            // Certificate B: local non-interposable `ReadOnly` `DataDecl` (zero relocs) + constant bound.
            if let Some(&InstData::SymbolAddr { sym: Symbol::Data(did), offset }) = f.value_inst_data(base) {
                let d = decls.data(did);
                if offset >= 0
                    && d.linkage == Linkage::Local
                    && d.kind == DataKind::ReadOnly
                    && d.relocs.is_empty()
                    && let Some((_, n)) = iconst_of(f, end_val)
                {
                    let total = n.checked_mul(elem_bytes as u128)?;
                    let end_off = (offset as u128).checked_add(total)?;
                    if end_off <= d.bytes.len() as u128 && total <= max_bytes {
                        let all_zero = ext_inits.iter().all(|&v| is_const_zero(f, v));
                        return Some((all_zero, true));
                    }
                }
            }
            None
        }
        IvKind::Pointer => {
            // Certificate A: `Function::ro_slices` with every external init == `ptr_v`
            // and `end_val == ptr_v + len_v * elem_bytes`.
            for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                if slice_elem != elem_bytes {
                    continue;
                }
                let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                if ext_inits.iter().all(|&v| strip_nonnull(f, v) == ptr_v)
                    && match_ptr_end(f, ptr_v, len_v, elem_bytes, end_val)
                {
                    return Some((true, false));
                }
            }
            // Certificate B: local `ReadOnly` `DataDecl` with `ptr_init == sym` and `end == sym + N * elem`.
            if let Some(&first_init) = ext_inits.first() {
                let base = strip_nonnull(f, first_init);
                if ext_inits.iter().all(|&v| strip_nonnull(f, v) == base)
                    && let Some(&InstData::SymbolAddr { sym: Symbol::Data(did), offset }) = f.value_inst_data(base)
                {
                    let d = decls.data(did);
                    if offset >= 0 && d.linkage == Linkage::Local && d.kind == DataKind::ReadOnly && d.relocs.is_empty() {
                        let end_clean = strip_nonnull(f, end_val);
                        if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(end_clean) {
                            let (a, b) = (f.resolve(a), f.resolve(b));
                            let bytes = if strip_nonnull(f, a) == base {
                                iconst_of(f, b).map(|(_, k)| k)
                            } else if strip_nonnull(f, b) == base {
                                iconst_of(f, a).map(|(_, k)| k)
                            } else {
                                None
                            };
                            if let Some(total) = bytes
                                && total % (elem_bytes as u128) == 0
                                && let Some(end_off) = (offset as u128).checked_add(total)
                                && end_off <= d.bytes.len() as u128
                                && total <= max_bytes
                            {
                                return Some((true, true));
                            }
                        }
                    }
                }
            }
            None
        }
    }
}

/// Checks if `inst` is `v + step_const` (either operand order, unwrapping `NonNull`).
fn match_add_const(f: &Function, val: Value, expected_base: Value, ptr_ty: Type) -> Option<u64> {
    let val = strip_nonnull(f, val);
    let inst = f.value_inst(val)?;
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a, b) = (strip_nonnull(f, a), strip_nonnull(f, b));
    if a == expected_base
        && let Some((ty, k)) = iconst_of(f, b)
        && ty == ptr_ty
        && k > 0
        && k <= 64
    {
        return Some(k as u64);
    }
    if b == expected_base
        && let Some((ty, k)) = iconst_of(f, a)
        && ty == ptr_ty
        && k > 0
        && k <= 64
    {
        return Some(k as u64);
    }
    None
}

/// Parses a bound condition `continue when cmp_val < end` or `cmp_val != end`
/// (unwrapping `NonNull` around pointer IVs). Returns `(end_val, continue_on_true)`.
fn match_bound_cond(
    f: &Function,
    iblock: &[Block],
    loop_blocks: &[Block],
    cond: Value,
    cmp_val: Value,
) -> Option<(Value, bool)> {
    let cond = f.resolve(cond);
    let inst = f.value_inst(cond)?;
    let InstData::Icmp { cc, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a_raw, b_raw) = (f.resolve(a), f.resolve(b));
    let (a, b) = (strip_nonnull(f, a_raw), strip_nonnull(f, b_raw));
    let (cc, end_val) = if a == cmp_val && is_loop_invariant(f, iblock, loop_blocks, b_raw) {
        (cc, b_raw)
    } else if b == cmp_val && is_loop_invariant(f, iblock, loop_blocks, a_raw) {
        (swap_cc(cc), a_raw)
    } else {
        return None;
    };
    match cc {
        IntCC::Ult | IntCC::Ne => Some((end_val, true)),
        IntCC::Uge | IntCC::Eq => Some((end_val, false)),
        _ => None,
    }
}

/// Collects all direct (non-terminator-edge) uses of `val` outside `loop_blocks`.
fn external_direct_uses(f: &Function, loop_blocks: &[Block], val: Value) -> SmallVec<[Block; 4]> {
    let mut blocks = SmallVec::new();
    for &b in &f.layout {
        if loop_blocks.contains(&b) {
            continue;
        }
        let mut used = false;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |a| {
                if f.resolve(a) == val {
                    used = true;
                }
            });
            f.for_each_dest(i, |bc| {
                if f.list(bc.args).iter().any(|&a| f.resolve(a) == val) {
                    used = true;
                }
            });
            if used {
                break;
            }
        }
        if used {
            blocks.push(b);
        }
    }
    blocks
}

fn find_one_search_plan(f: &Function, cx: &PassCtx, target: SearchTarget, skip_headers: &[Block]) -> Option<SearchPlan> {
    let ptr_ty = f.ptr_ty();
    let ana = util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    if li.loops.is_empty() {
        return None;
    }

    let num_loops = li.loops.len();
    let mut has_child = vec![false; num_loops];
    for lp in &li.loops {
        if let Some(p) = lp.parent {
            has_child[p as usize] = true;
        }
    }

    let mut iblock = vec![Block::INVALID; f.insts.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            iblock[i.index()] = b;
        }
    }
    let inc = incoming_edges(f);

    for (l_idx, lp) in li.loops.iter().enumerate() {
        if has_child[l_idx] || lp.blocks.is_empty() || lp.blocks.len() > 8 {
            continue;
        }
        let header = lp.header;
        if skip_headers.contains(&header) {
            continue;
        }
        let header_params = f.block_params(header);
        if header_params.is_empty() || header_params.len() > 2 {
            continue;
        }
        if !header_params.iter().all(|&v| f.value_type(v) == ptr_ty) {
            continue;
        }

        // Partition incoming edges of `header` into backedges vs external entries.
        let mut back_edges: SmallVec<[(Inst, usize, Block); 2]> = SmallVec::new();
        let mut ext_edges: SmallVec<[(Inst, usize); 4]> = SmallVec::new();
        for &(t, e_idx) in &inc[header.index()] {
            let src_b = iblock[t.index()];
            if lp.blocks.contains(&src_b) {
                back_edges.push((t, e_idx as usize, src_b));
            } else {
                ext_edges.push((t, e_idx as usize));
            }
        }
        if back_edges.len() != 1 || ext_edges.is_empty() {
            continue;
        }
        // Reject Invoke / Switch incoming edges into `header` so rewriting preheader
        // entry edges is a simple BlockCall redirect without EH complications.
        if ext_edges.iter().any(|&(t, _)| matches!(f.inst(t), InstData::Invoke { .. })) {
            continue;
        }
        let (back_term, back_edge_idx, latch) = back_edges[0];
        let back_args: SmallVec<[Value; 2]> =
            f.list(edge(f, back_term, back_edge_idx).args).iter().map(|&v| f.resolve(v)).collect();
        if back_args.len() != header_params.len() {
            continue;
        }

        // Positive whitelist of pure, side-effect-free loop instructions
        // (rejects `Lifetime`, `Store`, `Call*`, `MemOp`, `Atomic*`, `Fence`,
        // `Trap`, `Invoke`, `Switch`, `LandingPad`, division/rem, and vector ops).
        let mut loads: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut impure = false;
        for &b in &lp.blocks {
            if b != header && !f.block_params(b).is_empty() {
                impure = true;
                break;
            }
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { flags, ty, offset, .. } => {
                        if flags.contains(MemFlags::VOLATILE) || offset != 0 || target.shape_for(ty).is_none() {
                            impure = true;
                            break;
                        }
                        loads.push((b, i));
                    }
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Unary { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. }
                    | InstData::Select { .. }
                    | InstData::Jump { .. }
                    | InstData::Brif { .. } => {}
                    InstData::Binary { op, .. }
                        if !matches!(op, BinaryOp::Udiv | BinaryOp::Sdiv | BinaryOp::Urem | BinaryOp::Srem) => {}
                    _ => {
                        impure = true;
                        break;
                    }
                }
            }
            if impure {
                break;
            }
        }
        if impure || loads.len() != 1 {
            continue;
        }
        let (load_blk, load_inst) = loads[0];
        let InstData::Load { ty: load_ty, flags: load_flags, addr: load_addr, .. } = *f.inst(load_inst) else {
            continue;
        };
        let load_val = f.first_result(load_inst);
        let elem_bytes = load_ty.bytes();
        let Some(vec_shape) = target.shape_for(load_ty) else { continue };

        // Classify loop CFG into Shape 1A (`HeaderBody` / short-circuit chain),
        // Shape 1B (`HeaderBodyLatch` / short-circuit chain + latch),
        // or Shape 2 (`BodyLatch`).
        let Some(h_term) = f.terminator(header) else { continue };
        let InstData::Brif { cond: h_cond, then_dest: h_then, else_dest: h_else } = *f.inst(h_term) else {
            continue;
        };

        // Chain of `(pred_cond, exit_on_true)` across short-circuit predicate blocks.
        let mut pred_chain: SmallVec<[(Value, bool); 6]> = SmallVec::new();
        let (
            shape_kind,
            body,
            bound_cond,
            bound_continue_on_true,
            found_exit,
            found_edge_idx,
            found_edge_args,
            not_found_exit,
            not_found_edge_idx,
            not_found_args,
            chain_len,
        ) = if load_blk != header {
            // Shape 1A or 1B: `header` tests bound and branches to `body` vs `not_found_exit`.
            let (body_blk, nf_bc, nf_idx, cont_on_true) = if h_then.block == load_blk && !lp.blocks.contains(&h_else.block) {
                (h_then.block, h_else, 1usize, true)
            } else if h_else.block == load_blk && !lp.blocks.contains(&h_then.block) {
                (h_else.block, h_then, 0usize, false)
            } else {
                continue;
            };
            if cfg.preds(body_blk) != [header] {
                continue;
            }
            // Walk a pure short-circuit predicate chain `body_blk -> ... -> tail_blk`
            // where every block exits to the SAME `found_exit` with identical edge args.
            let mut cur_blk = body_blk;
            let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
            visited.push(header);
            let mut common_found: Option<(Block, usize, SmallVec<[Value; 8]>)> = None;
            let mut end_target = Block::INVALID;
            let mut chain_ok = false;
            for _ in 0..6 {
                if visited.contains(&cur_blk) {
                    break;
                }
                visited.push(cur_blk);
                let Some(ct) = f.terminator(cur_blk) else { break };
                let InstData::Brif { cond: b_cond, then_dest: b_then, else_dest: b_else } = *f.inst(ct) else {
                    break;
                };
                let (f_bc, f_idx, f_on_true, next_blk) = if !lp.blocks.contains(&b_then.block) && lp.blocks.contains(&b_else.block) {
                    (b_then, 0usize, true, b_else.block)
                } else if !lp.blocks.contains(&b_else.block) && lp.blocks.contains(&b_then.block) {
                    (b_else, 1usize, false, b_then.block)
                } else {
                    break;
                };
                let f_args: SmallVec<[Value; 8]> = f.list(f_bc.args).iter().map(|&v| f.resolve(v)).collect();
                match &common_found {
                    None => common_found = Some((f_bc.block, f_idx, f_args)),
                    Some((fb, _, fa)) if *fb == f_bc.block && *fa == f_args => {}
                    Some(_) => break,
                }
                pred_chain.push((b_cond, f_on_true));
                if next_blk == header {
                    end_target = header;
                    chain_ok = cur_blk == latch && visited.len() == lp.blocks.len();
                    break;
                }
                if next_blk == latch && matches!(f.inst(back_term), InstData::Jump { .. }) && cfg.preds(latch) == [cur_blk] {
                    visited.push(latch);
                    end_target = latch;
                    chain_ok = visited.len() == lp.blocks.len();
                    break;
                }
                if cfg.preds(next_blk) != [cur_blk] {
                    break;
                }
                cur_blk = next_blk;
            }
            if !chain_ok {
                continue;
            }
            let (f_exit, f_idx, f_args) = common_found.unwrap();
            let sk = if end_target == header { LoopShape::HeaderBody } else { LoopShape::HeaderBodyLatch };
            (
                sk,
                body_blk,
                h_cond,
                cont_on_true,
                f_exit,
                f_idx,
                f_args,
                nf_bc.block,
                nf_idx,
                f.list(nf_bc.args).iter().map(|&v| f.resolve(v)).collect::<SmallVec<[Value; 4]>>(),
                pred_chain.len(),
            )
        } else if lp.blocks.len() == 2 && latch != header {
            // Shape 2: rotated bottom-tested loop (`header` = body, `latch` checks bound).
            if cfg.preds(latch) != [header] {
                continue;
            }
            let (f_bc, f_idx, f_on_true) = if h_else.block == latch && !lp.blocks.contains(&h_then.block) {
                (h_then, 0usize, true)
            } else if h_then.block == latch && !lp.blocks.contains(&h_else.block) {
                (h_else, 1usize, false)
            } else {
                continue;
            };
            let InstData::Brif { cond: l_cond, then_dest: l_then, else_dest: l_else } = *f.inst(back_term) else {
                continue;
            };
            let (nf_bc, nf_idx, cont_on_true) = if l_then.block == header && !lp.blocks.contains(&l_else.block) {
                (l_else, 1usize, true)
            } else if l_else.block == header && !lp.blocks.contains(&l_then.block) {
                (l_then, 0usize, false)
            } else {
                continue;
            };
            pred_chain.push((h_cond, f_on_true));
            (
                LoopShape::BodyLatch,
                header,
                l_cond,
                cont_on_true,
                f_bc.block,
                f_idx,
                f.list(f_bc.args).iter().map(|&v| f.resolve(v)).collect::<SmallVec<[Value; 8]>>(),
                nf_bc.block,
                nf_idx,
                f.list(nf_bc.args).iter().map(|&v| f.resolve(v)).collect::<SmallVec<[Value; 4]>>(),
                1usize,
            )
        } else {
            continue;
        };

        // Match primary IV (and optional companion IV) stepping by constant increment.
        let mut steps: SmallVec<[u64; 2]> = SmallVec::new();
        let mut all_affine = true;
        for (idx, &pv) in header_params.iter().enumerate() {
            if let Some(st) = match_add_const(f, back_args[idx], pv, ptr_ty) {
                steps.push(st);
            } else {
                all_affine = false;
                break;
            }
        }
        if !all_affine {
            continue;
        }

        // Identify which header param is the primary bound-tested IV.
        let mut primary: Option<(usize, IvKind, Value)> = None;
        for (idx, &pv) in header_params.iter().enumerate() {
            let cmp_val = if shape_kind == LoopShape::BodyLatch { back_args[idx] } else { pv };
            let Some((end_val, cond_cont_on_true)) = match_bound_cond(f, &iblock, &lp.blocks, bound_cond, cmp_val) else {
                continue;
            };
            if cond_cont_on_true != bound_continue_on_true {
                continue;
            }
            if steps[idx] == 1
                && let Some(base) = match_index_addr(f, &iblock, &lp.blocks, pv, elem_bytes, load_addr)
            {
                primary = Some((idx, IvKind::Index { base }, end_val));
                break;
            }
            if steps[idx] == u64::from(elem_bytes) && strip_nonnull(f, load_addr) == pv {
                primary = Some((idx, IvKind::Pointer, end_val));
                break;
            }
        }
        let Some((iv_param_idx, iv_kind, end_val)) = primary else { continue };
        let iv_val = header_params[iv_param_idx];
        let iv_next = back_args[iv_param_idx];
        let iv_step = steps[iv_param_idx];

        let comp = if header_params.len() == 2 {
            let c_idx = 1 - iv_param_idx;
            if steps[c_idx] != 1 && steps[c_idx] != u64::from(elem_bytes) {
                continue;
            }
            Some(CompanionIv {
                param_idx: c_idx,
                param_val: header_params[c_idx],
                next_val: back_args[c_idx],
                step: steps[c_idx],
            })
        } else {
            None
        };

        // Certify speculative read footprint (Lean T1–T4).
        let ext_inits: SmallVec<[Value; 4]> = ext_edges
            .iter()
            .map(|&(t, e_idx)| f.resolve(f.list(edge(f, t, e_idx).args)[iv_param_idx]))
            .collect();
        let Some((known_start_le_end, from_static_rodata)) =
            certify_footprint(f, cx.decls, iv_kind, &ext_inits, end_val, elem_bytes)
        else {
            continue;
        };

        // Match pure vectorizable predicate tree (single block or short-circuit `||` chain, Lean T8, T12).
        let mc = PredMatchCtx { f, iblock: &iblock, loop_blocks: &lp.blocks, load_val, elem_ty: load_ty, target };
        let (pred, found_on_true) = if pred_chain.len() == 1 {
            let (pc, fot) = pred_chain[0];
            let Some(p) = match_pred_expr(mc, pc, 0) else { continue };
            (p, fot)
        } else {
            // Short-circuit chain: exit to `found_exit` iff ANY step triggers its exit polarity!
            let mut acc: Option<PredExpr> = None;
            let mut ok = true;
            for &(pc, fot) in &pred_chain {
                let Some(mut p) = match_pred_expr(mc, pc, 0) else {
                    ok = false;
                    break;
                };
                if !fot {
                    p = PredExpr::Not(Box::new(p));
                }
                acc = Some(match acc {
                    None => p,
                    Some(prev) => PredExpr::Or(Box::new(prev), Box::new(p)),
                });
            }
            if !ok {
                continue;
            }
            (acc.unwrap(), true)
        };

        // Check ALL loop-defined values for external uses & exact exit reconstruction (Lean T11).
        let reconstructible = |v: Value| -> bool {
            let v = f.resolve(v);
            v == iv_val
                || v == iv_next
                || v == load_val
                || comp.as_ref().is_some_and(|c| v == c.param_val || v == c.next_val)
                || iconst_of(f, v).is_some()
                || is_loop_invariant(f, &iblock, &lp.blocks, v)
        };
        if !found_edge_args.iter().all(|&v| reconstructible(v)) {
            continue;
        }
        // For `BodyLatch`, `VecTailCheck` can jump directly to `not_found_exit` when `rem == 0`:
        // require every `not_found_args` entry to be invariant, constant, `iv_next` (= `end`), or `comp_next` (= `v_comp`).
        if shape_kind == LoopShape::BodyLatch {
            let nf_ok = not_found_args.iter().all(|&v| {
                v == iv_next
                    || v == end_val
                    || comp.as_ref().is_some_and(|c| v == c.next_val)
                    || iconst_of(f, v).is_some()
                    || is_loop_invariant(f, &iblock, &lp.blocks, v)
            });
            if !nf_ok {
                continue;
            }
        }

        // Check every value defined inside `lp.blocks` for direct external uses.
        let mut loop_defs: SmallVec<[Value; 16]> = SmallVec::new();
        for &pv in header_params {
            loop_defs.push(pv);
        }
        for &b in &lp.blocks {
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    loop_defs.push(r);
                }
            }
        }

        let mut promote_to_found: SmallVec<[Value; 3]> = SmallVec::new();
        let mut ext_ok = true;
        let found_unique_pred = chain_len == 1 && cfg.preds(found_exit) == [body];
        let nf_pred_blk = if shape_kind == LoopShape::BodyLatch { latch } else { header };
        let nf_unique_pred = cfg.preds(not_found_exit) == [nf_pred_blk];
        for &dv in &loop_defs {
            let ext_blks = external_direct_uses(f, &lp.blocks, dv);
            if ext_blks.is_empty() {
                continue;
            }
            // Direct uses dominated solely by `not_found_exit` stay valid in `HeaderBody`/`HeaderBodyLatch`
            // (where `ScalarHeader` still uniquely dominates `not_found_exit`).
            if shape_kind != LoopShape::BodyLatch
                && nf_unique_pred
                && ext_blks.iter().all(|&ub| dt.dominates(not_found_exit, ub))
            {
                continue;
            }
            // Direct uses dominated solely by `found_exit` can be promoted to a `found_exit` block param
            // when `dv` is reconstructible and `body` is the sole predecessor of `found_exit`.
            if found_unique_pred
                && reconstructible(dv)
                && ext_blks.iter().all(|&ub| dt.dominates(found_exit, ub))
            {
                if !promote_to_found.contains(&dv) {
                    promote_to_found.push(dv);
                }
                continue;
            }
            ext_ok = false;
            break;
        }
        if !ext_ok {
            continue;
        }

        return Some(SearchPlan {
            shape_kind,
            header,
            body,
            loop_blocks: lp.blocks.iter().copied().collect(),
            found_exit,
            found_edge_idx,
            found_edge_args,
            not_found_exit,
            not_found_edge_idx,
            iv_param_idx,
            iv_val,
            iv_next,
            iv_kind,
            iv_step,
            end_val,
            known_start_le_end,
            from_static_rodata,
            comp,
            load_inst,
            load_val,
            load_ty,
            load_flags,
            vec_shape,
            pred,
            found_on_true,
            promote_to_found,
            not_found_args,
        });
    }
    None
}

fn emit_splat_val(f: &mut Function, pre_blk: Block, shape: VecShape, scalar: Value, loc_from: Inst) -> Value {
    let arg = if let Some((ty, k)) = iconst_of(f, scalar) {
        let (ci, cv) = make_const(f, ty, k).unwrap();
        f.copy_loc(loc_from, ci);
        f.append_inst(pre_blk, ci);
        cv
    } else {
        scalar
    };
    let (si, sv) = make1(f, InstData::Splat { shape, arg }, shape.vec_type());
    f.copy_loc(loc_from, si);
    f.append_inst(pre_blk, si);
    sv
}

fn emit_val_expr(
    f: &mut Function,
    pre_blk: Block,
    body_blk: Block,
    shape: VecShape,
    vec_load: Value,
    expr: &ValExpr,
    loc_from: Inst,
) -> Value {
    match expr {
        ValExpr::Load => vec_load,
        ValExpr::Bin { op, lhs, rhs, swapped } => {
            let lv = emit_val_expr(f, pre_blk, body_blk, shape, vec_load, lhs, loc_from);
            let rv = emit_splat_val(f, pre_blk, shape, *rhs, loc_from);
            let args = if *swapped { [rv, lv] } else { [lv, rv] };
            let (bi, bv) = make1(f, InstData::VBinary { op: *op, shape, args }, shape.vec_type());
            f.copy_loc(loc_from, bi);
            f.append_inst(body_blk, bi);
            bv
        }
    }
}

fn emit_all_ones(f: &mut Function, pre_blk: Block, shape: VecShape, loc_from: Inst) -> Value {
    let lane_ty = shape.lane_ty();
    let mask_bits: u128 = match lane_ty {
        Type::I8 => 0xFF,
        Type::I16 => 0xFFFF,
        Type::I32 => 0xFFFF_FFFF,
        Type::I64 => u64::MAX as u128,
        _ => unreachable!(),
    };
    let (ci, cv) = make_const(f, lane_ty, mask_bits).unwrap();
    f.copy_loc(loc_from, ci);
    f.append_inst(pre_blk, ci);
    emit_splat_val(f, pre_blk, shape, cv, loc_from)
}

#[derive(Copy, Clone)]
struct PredEmitCtx {
    pre_blk: Block,
    body_blk: Block,
    shape: VecShape,
    vec_load: Value,
    loc_from: Inst,
}

fn emit_pred_expr(f: &mut Function, ec: PredEmitCtx, pred: &PredExpr, invert: bool) -> Value {
    let PredEmitCtx { pre_blk, body_blk, shape, vec_load, loc_from } = ec;
    match pred {
        PredExpr::Cmp { cc, lhs, rhs } => {
            let eff_cc = if invert { invert_cc(*cc) } else { *cc };
            let lv = emit_val_expr(f, pre_blk, body_blk, shape, vec_load, lhs, loc_from);
            let rv = emit_splat_val(f, pre_blk, shape, *rhs, loc_from);
            let (ci, cv) = make1(f, InstData::VIcmp { cc: eff_cc, shape, args: [lv, rv] }, shape.vec_type());
            f.copy_loc(loc_from, ci);
            f.append_inst(body_blk, ci);
            cv
        }
        PredExpr::Not(inner) => emit_pred_expr(f, ec, inner, !invert),
        PredExpr::And(a, b) => {
            let av = emit_pred_expr(f, ec, a, false);
            let bv = emit_pred_expr(f, ec, b, false);
            let (mi, mv) = make1(f, InstData::VBinary { op: BinaryOp::Band, shape, args: [av, bv] }, shape.vec_type());
            f.copy_loc(loc_from, mi);
            f.append_inst(body_blk, mi);
            if invert {
                let ones = emit_all_ones(f, pre_blk, shape, loc_from);
                let (ni, nv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape, args: [mv, ones] }, shape.vec_type());
                f.copy_loc(loc_from, ni);
                f.append_inst(body_blk, ni);
                nv
            } else {
                mv
            }
        }
        PredExpr::Or(a, b) => {
            let av = emit_pred_expr(f, ec, a, false);
            let bv = emit_pred_expr(f, ec, b, false);
            let (mi, mv) = make1(f, InstData::VBinary { op: BinaryOp::Bor, shape, args: [av, bv] }, shape.vec_type());
            f.copy_loc(loc_from, mi);
            f.append_inst(body_blk, mi);
            if invert {
                let ones = emit_all_ones(f, pre_blk, shape, loc_from);
                let (ni, nv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape, args: [mv, ones] }, shape.vec_type());
                f.copy_loc(loc_from, ni);
                f.append_inst(body_blk, ni);
                nv
            } else {
                mv
            }
        }
        PredExpr::Xor(a, b) => {
            let av = emit_pred_expr(f, ec, a, false);
            let bv = emit_pred_expr(f, ec, b, false);
            let (mi, mv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape, args: [av, bv] }, shape.vec_type());
            f.copy_loc(loc_from, mi);
            f.append_inst(body_blk, mi);
            if invert {
                let ones = emit_all_ones(f, pre_blk, shape, loc_from);
                let (ni, nv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape, args: [mv, ones] }, shape.vec_type());
                f.copy_loc(loc_from, ni);
                f.append_inst(body_blk, ni);
                nv
            } else {
                mv
            }
        }
    }
}

fn replace_external_uses_of(f: &mut Function, loop_blocks: &[Block], old: Value, new: Value) {
    let blocks: Vec<Block> = f.layout.clone();
    for b in blocks {
        if loop_blocks.contains(&b) {
            continue;
        }
        let insts: SmallVec<[Inst; 16]> = f.block_insts(b).iter().copied().collect();
        for i in insts {
            f.map_args(i, |v| if v == old { new } else { v });
        }
    }
}

fn apply_search_plan(f: &mut Function, target: SearchTarget, plan: SearchPlan) {
    let ptr_ty = f.ptr_ty();
    let loc_from = plan.load_inst;
    let vl = plan.vec_shape.lanes() as u64;
    let elem_bytes = plan.load_ty.bytes() as u64;
    let chunk_step = vl * plan.iv_step;

    // 0. If any loop-defined values had direct SSA uses in `found_exit`-dominated
    //    blocks, promote them to block parameters of `found_exit` first.
    if !plan.promote_to_found.is_empty() {
        let mut new_params: SmallVec<[(Value, Value); 3]> = SmallVec::new();
        for &dv in &plan.promote_to_found {
            let ty = f.value_type(dv);
            let pv = f.append_block_param(plan.found_exit, ty);
            new_params.push((dv, pv));
        }
        let body_term = f.terminator(plan.body).unwrap();
        let mut cur_args: SmallVec<[Value; 8]> =
            f.list(edge(f, body_term, plan.found_edge_idx).args).iter().copied().collect();
        for &(dv, _) in &new_params {
            cur_args.push(dv);
        }
        let new_list = f.make_list(&cur_args);
        match f.inst_mut(body_term) {
            InstData::Brif { then_dest, else_dest, .. } => {
                if plan.found_edge_idx == 0 {
                    then_dest.args = new_list;
                } else {
                    else_dest.args = new_list;
                }
            }
            _ => unreachable!(),
        }
        for &(dv, pv) in &new_params {
            replace_external_uses_of(f, &plan.loop_blocks, dv, pv);
        }
    }

    // Snapshot final `found_exit` edge arguments after promotion.
    let mut found_edge_args = plan.found_edge_args;
    found_edge_args.extend_from_slice(&plan.promote_to_found);

    let n_header_params = f.block_params(plan.header).len();
    let vec_pre = f.create_block();
    let vec_hdr = f.create_block();
    let vec_body = f.create_block();
    let vec_adv = f.create_block();
    let vec_hit = f.create_block();
    let vec_tail_chk = (plan.shape_kind == LoopShape::BodyLatch).then(|| f.create_block());

    // Mirror header block parameters on `vec_pre` and `vec_hdr`.
    let mut pre_params: SmallVec<[Value; 2]> = SmallVec::new();
    let mut hdr_params: SmallVec<[Value; 2]> = SmallVec::new();
    for _ in 0..n_header_params {
        pre_params.push(f.append_block_param(vec_pre, ptr_ty));
        hdr_params.push(f.append_block_param(vec_hdr, ptr_ty));
    }
    let pre_iv = pre_params[plan.iv_param_idx];
    let v_iv = hdr_params[plan.iv_param_idx];
    let v_comp = plan.comp.as_ref().map(|c| hdr_params[c.param_idx]);

    // Redirect all external incoming edges targeting `plan.header` to `vec_pre`.
    let orig_layout: Vec<Block> = f.layout.clone();
    for &b in &orig_layout {
        if plan.loop_blocks.contains(&b) {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        let ne = num_edges(f, t);
        let mut touches = false;
        for e in 0..ne {
            if edge(f, t, e).block == plan.header {
                touches = true;
                break;
            }
        }
        if !touches {
            continue;
        }
        if let InstData::Switch { table, .. } = *f.inst(t) {
            let sw = &mut f.switches[table.index()];
            for (_, bc) in &mut sw.cases {
                if bc.block == plan.header {
                    bc.block = vec_pre;
                }
            }
            if sw.default.block == plan.header {
                sw.default.block = vec_pre;
            }
        } else {
            match f.inst_mut(t) {
                InstData::Jump { dest } if dest.block == plan.header => dest.block = vec_pre,
                InstData::Brif { then_dest, else_dest, .. } => {
                    if then_dest.block == plan.header {
                        then_dest.block = vec_pre;
                    }
                    if else_dest.block == plan.header {
                        else_dest.block = vec_pre;
                    }
                }
                _ => {}
            }
        }
    }

    // Build `vec_body`: wide load, vector predicate evaluation, match test.
    let load_addr = match plan.iv_kind {
        IvKind::Pointer => v_iv,
        IvKind::Index { base } => {
            let off_val = if elem_bytes == 1 {
                v_iv
            } else {
                let (shi, shv) = make_const(f, ptr_ty, elem_bytes.trailing_zeros() as u128).unwrap();
                f.copy_loc(loc_from, shi);
                f.append_inst(vec_pre, shi);
                let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [v_iv, shv] }, ptr_ty);
                f.copy_loc(loc_from, si);
                f.append_inst(vec_body, si);
                sv
            };
            let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, off_val] }, ptr_ty);
            f.copy_loc(loc_from, ai);
            f.append_inst(vec_body, ai);
            av
        }
    };
    // Preserve call-local vs global readonly scope (P1-1):
    // - Local immutable static `DataDecl`: globally `READONLY | NOTRAP`.
    // - Call-local `ro_slices`: `READONLY | SCOPED` (stripped by `inline.rs:6908`
    //   if ever inlined, and no unconditional `NOTRAP` above the `rem >= VL` guard).
    let wide_flags = if plan.from_static_rodata {
        plan.load_flags.widened().with(MemFlags::READONLY).with(MemFlags::NOTRAP)
    } else {
        plan.load_flags.widened().without(MemFlags::NOTRAP).with(MemFlags::READONLY).with(MemFlags::SCOPED)
    };
    let (vload_i, vload_v) = make1(
        f,
        InstData::Load { ty: plan.vec_shape.vec_type(), flags: wide_flags, addr: load_addr, offset: 0 },
        plan.vec_shape.vec_type(),
    );
    f.copy_loc(loc_from, vload_i);
    f.append_inst(vec_body, vload_i);

    let invert_pred = !plan.found_on_true;
    let ec = PredEmitCtx { pre_blk: vec_pre, body_blk: vec_body, shape: plan.vec_shape, vec_load: vload_v, loc_from };
    let mask_v = emit_pred_expr(f, ec, &plan.pred, invert_pred);

    let (bm_in_body, hit_cond) = if target.use_umax_i8x16 {
        // Apple Silicon / AArch64 NEON fast path (Lean T7): single `umaxv` + `fmov`
        // over the canonical full-lane mask viewed as 16 bytes!
        let (ui, uv) = make1(
            f,
            InstData::VReduce { op: BinaryOp::Umax, shape: VecShape::I8x16, arg: mask_v },
            Type::I8,
        );
        let (zi, zv) = make_const(f, Type::I8, 0).unwrap();
        let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [uv, zv] }, Type::I8);
        f.copy_loc(loc_from, ui);
        f.copy_loc(loc_from, zi);
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_pre, zi);
        f.append_inst(vec_body, ui);
        f.append_inst(vec_body, ci);
        (None, cv)
    } else {
        let bm_ty = plan.vec_shape.bitmask_ty();
        let (bi, bv) = make1(f, InstData::VBitmask { shape: plan.vec_shape, arg: mask_v }, bm_ty);
        let (zi, zv) = make_const(f, bm_ty, 0).unwrap();
        let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [bv, zv] }, Type::I8);
        f.copy_loc(loc_from, bi);
        f.copy_loc(loc_from, zi);
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_pre, zi);
        f.append_inst(vec_body, bi);
        f.append_inst(vec_body, ci);
        (Some(bv), cv)
    };

    let br_body = f.make_inst(
        InstData::Brif {
            cond: hit_cond,
            then_dest: BlockCall { block: vec_hit, args: ValueList::EMPTY },
            else_dest: BlockCall { block: vec_adv, args: ValueList::EMPTY },
        },
        &[],
    );
    f.copy_loc(loc_from, br_body);
    f.append_inst(vec_body, br_body);

    // Build `vec_hdr`: `rem = end - v_iv`, `has_chunk = rem >=u chunk_step` (Lean T2, T4).
    let (step_ci, step_cv) = make_const(f, ptr_ty, chunk_step as u128).unwrap();
    f.copy_loc(loc_from, step_ci);
    f.append_inst(vec_pre, step_ci);

    let (remi, remv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [plan.end_val, v_iv] }, ptr_ty);
    let (hasi, hasv) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [remv, step_cv] }, Type::I8);
    f.copy_loc(loc_from, remi);
    f.copy_loc(loc_from, hasi);
    f.append_inst(vec_hdr, remi);
    f.append_inst(vec_hdr, hasi);

    let hdr_to_scalar_args = f.make_list(&hdr_params);
    let fall_dest = match vec_tail_chk {
        Some(tc) => BlockCall { block: tc, args: ValueList::EMPTY },
        None => BlockCall { block: plan.header, args: hdr_to_scalar_args },
    };
    let br_hdr = f.make_inst(
        InstData::Brif {
            cond: hasv,
            then_dest: BlockCall { block: vec_body, args: ValueList::EMPTY },
            else_dest: fall_dest,
        },
        &[],
    );
    f.copy_loc(loc_from, br_hdr);
    f.append_inst(vec_hdr, br_hdr);

    // For `BodyLatch` (bottom-tested loops), build `vec_tail_chk`:
    // if `rem == 0`, exit directly to `not_found_exit` without executing an OOB scalar load!
    if let Some(tc) = vec_tail_chk {
        let (zi, zv) = make_const(f, ptr_ty, 0).unwrap();
        let (eqi, eqv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [remv, zv] }, Type::I8);
        f.copy_loc(loc_from, zi);
        f.copy_loc(loc_from, eqi);
        f.append_inst(tc, zi);
        f.append_inst(tc, eqi);
        let mut nf_rebuilt: SmallVec<[Value; 4]> = SmallVec::new();
        for &a in &plan.not_found_args {
            if a == plan.iv_next {
                nf_rebuilt.push(v_iv);
            } else if plan.comp.as_ref().is_some_and(|c| a == c.next_val) {
                nf_rebuilt.push(v_comp.unwrap());
            } else if let Some((ty, k)) = iconst_of(f, a) {
                let (ci, cv) = make_const(f, ty, k).unwrap();
                f.copy_loc(loc_from, ci);
                f.append_inst(tc, ci);
                nf_rebuilt.push(cv);
            } else {
                nf_rebuilt.push(a);
            }
        }
        let nf_list = f.make_list(&nf_rebuilt);
        let br_tc = f.make_inst(
            InstData::Brif {
                cond: eqv,
                then_dest: BlockCall { block: plan.not_found_exit, args: nf_list },
                else_dest: BlockCall { block: plan.header, args: hdr_to_scalar_args },
            },
            &[],
        );
        f.copy_loc(loc_from, br_tc);
        f.append_inst(tc, br_tc);
    }

    // Build `vec_adv`: advance `v_iv` (and optional `v_comp`) by `VL * step`.
    let mut adv_args: SmallVec<[Value; 2]> = SmallVec::new();
    let (next_ivi, next_ivv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_iv, step_cv] }, ptr_ty);
    f.copy_loc(loc_from, next_ivi);
    f.append_inst(vec_adv, next_ivi);
    let next_comp_v = plan.comp.as_ref().map(|c| {
        let (csi, csv) = make_const(f, ptr_ty, (vl * c.step) as u128).unwrap();
        let (ci, cv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_comp.unwrap(), csv] }, ptr_ty);
        f.copy_loc(loc_from, csi);
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_pre, csi);
        f.append_inst(vec_adv, ci);
        cv
    });
    for p_idx in 0..n_header_params {
        if p_idx == plan.iv_param_idx {
            adv_args.push(next_ivv);
        } else {
            adv_args.push(next_comp_v.unwrap());
        }
    }
    let adv_list = f.make_list(&adv_args);
    let jmp_adv = f.make_inst(InstData::Jump { dest: BlockCall { block: vec_hdr, args: adv_list } }, &[]);
    f.copy_loc(loc_from, jmp_adv);
    f.append_inst(vec_adv, jmp_adv);

    // Build `vec_hit`: reconstruct exact first matching lane (`ctz(bm)`, Lean T6, T11)
    // ONLY when at least one `found_exit` argument depends on the matched lane!
    let needs_lane = found_edge_args.iter().any(|&a| {
        a == plan.iv_val
            || a == plan.iv_next
            || a == plan.load_val
            || plan.comp.as_ref().is_some_and(|c| a == c.param_val || a == c.next_val)
    });
    let lane_ptr = if needs_lane {
        let bm_val = match bm_in_body {
            Some(bv) => bv,
            None => {
                let (bi, bv) = make1(
                    f,
                    InstData::VBitmask { shape: plan.vec_shape, arg: mask_v },
                    plan.vec_shape.bitmask_ty(),
                );
                f.copy_loc(loc_from, bi);
                f.append_inst(vec_hit, bi);
                bv
            }
        };
        let bm_ty = plan.vec_shape.bitmask_ty();
        let (ctzi, ctzv) = make1(f, InstData::Unary { op: UnaryOp::Ctz, arg: bm_val, ty: bm_ty }, bm_ty);
        f.copy_loc(loc_from, ctzi);
        f.append_inst(vec_hit, ctzi);
        if ptr_ty == bm_ty {
            Some(ctzv)
        } else {
            let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, arg: ctzv, ty: ptr_ty }, ptr_ty);
            f.copy_loc(loc_from, ei);
            f.append_inst(vec_hit, ei);
            Some(ev)
        }
    } else {
        None
    };

    let scale_lane = |f: &mut Function, lane: Value, step: u64| -> Value {
        if step == 1 {
            lane
        } else {
            let (shi, shv) = make_const(f, ptr_ty, step.trailing_zeros() as u128).unwrap();
            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [lane, shv] }, ptr_ty);
            f.copy_loc(loc_from, shi);
            f.copy_loc(loc_from, si);
            f.append_inst(vec_hit, shi);
            f.append_inst(vec_hit, si);
            sv
        }
    };

    let mut hit_iv_cache: Option<Value> = None;
    let mut hit_comp_cache: Option<Value> = None;
    let mut hit_load_cache: Option<Value> = None;
    let mut get_hit_iv = |f: &mut Function| -> Value {
        if let Some(v) = hit_iv_cache {
            return v;
        }
        let off = scale_lane(f, lane_ptr.unwrap(), plan.iv_step);
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_iv, off] }, ptr_ty);
        f.copy_loc(loc_from, ai);
        f.append_inst(vec_hit, ai);
        hit_iv_cache = Some(av);
        av
    };

    let mut rebuilt_found_args: SmallVec<[Value; 8]> = SmallVec::new();
    for &a in &found_edge_args {
        if a == plan.iv_val {
            rebuilt_found_args.push(get_hit_iv(f));
        } else if a == plan.iv_next {
            let hiv = get_hit_iv(f);
            let (ci, cv) = make_const(f, ptr_ty, plan.iv_step as u128).unwrap();
            let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [hiv, cv] }, ptr_ty);
            f.copy_loc(loc_from, ci);
            f.copy_loc(loc_from, ai);
            f.append_inst(vec_hit, ci);
            f.append_inst(vec_hit, ai);
            rebuilt_found_args.push(av);
        } else if let Some(ref c) = plan.comp
            && (a == c.param_val || a == c.next_val)
        {
            let hcomp = if let Some(v) = hit_comp_cache {
                v
            } else {
                let off = scale_lane(f, lane_ptr.unwrap(), c.step);
                let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_comp.unwrap(), off] }, ptr_ty);
                f.copy_loc(loc_from, ai);
                f.append_inst(vec_hit, ai);
                hit_comp_cache = Some(av);
                av
            };
            if a == c.param_val {
                rebuilt_found_args.push(hcomp);
            } else {
                let (ci, cv) = make_const(f, ptr_ty, c.step as u128).unwrap();
                let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [hcomp, cv] }, ptr_ty);
                f.copy_loc(loc_from, ci);
                f.copy_loc(loc_from, ai);
                f.append_inst(vec_hit, ci);
                f.append_inst(vec_hit, ai);
                rebuilt_found_args.push(av);
            }
        } else if a == plan.load_val {
            let hload = if let Some(v) = hit_load_cache {
                v
            } else {
                let hiv = get_hit_iv(f);
                let haddr = match plan.iv_kind {
                    IvKind::Pointer => hiv,
                    IvKind::Index { base } => {
                        let off = if elem_bytes == 1 {
                            hiv
                        } else {
                            let (shi, shv) = make_const(f, ptr_ty, elem_bytes.trailing_zeros() as u128).unwrap();
                            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [hiv, shv] }, ptr_ty);
                            f.copy_loc(loc_from, shi);
                            f.copy_loc(loc_from, si);
                            f.append_inst(vec_hit, shi);
                            f.append_inst(vec_hit, si);
                            sv
                        };
                        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, off] }, ptr_ty);
                        f.copy_loc(loc_from, ai);
                        f.append_inst(vec_hit, ai);
                        av
                    }
                };
                let hit_flags = if plan.from_static_rodata {
                    plan.load_flags.with(MemFlags::READONLY).with(MemFlags::NOTRAP)
                } else {
                    plan.load_flags.without(MemFlags::NOTRAP).with(MemFlags::READONLY).with(MemFlags::SCOPED)
                };
                let (li, lv) = make1(
                    f,
                    InstData::Load {
                        ty: plan.load_ty,
                        flags: hit_flags,
                        addr: haddr,
                        offset: 0,
                    },
                    plan.load_ty,
                );
                f.copy_loc(loc_from, li);
                f.append_inst(vec_hit, li);
                hit_load_cache = Some(lv);
                lv
            };
            rebuilt_found_args.push(hload);
        } else if let Some((ty, k)) = iconst_of(f, a) {
            let (ci, cv) = make_const(f, ty, k).unwrap();
            f.copy_loc(loc_from, ci);
            f.append_inst(vec_hit, ci);
            rebuilt_found_args.push(cv);
        } else {
            rebuilt_found_args.push(a);
        }
    }
    let hit_list = f.make_list(&rebuilt_found_args);
    let jmp_hit = f.make_inst(InstData::Jump { dest: BlockCall { block: plan.found_exit, args: hit_list } }, &[]);
    f.copy_loc(loc_from, jmp_hit);
    f.append_inst(vec_hit, jmp_hit);

    // Finish `vec_pre` terminator: if `known_start_le_end` is false (or `BodyLatch`
    // where entry needs `iv <u end`), guard before entering `vec_hdr`.
    let pre_list = f.make_list(&pre_params);
    if plan.known_start_le_end && plan.shape_kind != LoopShape::BodyLatch {
        let jmp_pre = f.make_inst(InstData::Jump { dest: BlockCall { block: vec_hdr, args: pre_list } }, &[]);
        f.copy_loc(loc_from, jmp_pre);
        f.append_inst(vec_pre, jmp_pre);
    } else {
        let cc = if plan.shape_kind == LoopShape::BodyLatch { IntCC::Ult } else { IntCC::Ule };
        let (gi, gv) = make1(f, InstData::Icmp { cc, args: [pre_iv, plan.end_val] }, Type::I8);
        f.copy_loc(loc_from, gi);
        f.append_inst(vec_pre, gi);
        let br_pre = f.make_inst(
            InstData::Brif {
                cond: gv,
                then_dest: BlockCall { block: vec_hdr, args: pre_list },
                else_dest: BlockCall { block: plan.header, args: pre_list },
            },
            &[],
        );
        f.copy_loc(loc_from, br_pre);
        f.append_inst(vec_pre, br_pre);
    }

    // Splice new blocks into `f.layout` right before `plan.header` (keeping the
    // entry block at index 0 untouched).
    let insert_pos = f.layout.iter().position(|&b| b == plan.header).unwrap();
    let mut new_blks: SmallVec<[Block; 6]> = SmallVec::new();
    new_blks.push(vec_pre);
    new_blks.push(vec_hdr);
    new_blks.push(vec_body);
    new_blks.push(vec_adv);
    new_blks.push(vec_hit);
    if let Some(tc) = vec_tail_chk {
        new_blks.push(tc);
    }
    f.layout.splice(insert_pos..insert_pos, new_blks);
    let _ = plan.not_found_edge_idx;
}

/// Runs Wave 26.1 cross-architecture early-exit SIMD search vectorization.
///
/// Rewrites one loop per iteration and re-analyzes before handling subsequent
/// loops so SSA promotions from loop A are always visible to loop B (P0-1).
pub(crate) fn run(f: &mut Function, cx: &PassCtx, avx2: bool) -> bool {
    let Some(target) = SearchTarget::for_func(f, cx, avx2) else {
        return false;
    };
    if f.layout.len() < 2 {
        return false;
    }
    let mut skip_headers: SmallVec<[Block; 8]> = SmallVec::new();
    let mut changed = false;
    for _ in 0..16 {
        let Some(plan) = find_one_search_plan(f, cx, target, &skip_headers) else {
            break;
        };
        skip_headers.push(plan.header);
        apply_search_plan(f, target, plan);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    fn run_target(src: &str, x86_64: bool, aarch64: bool, avx2: bool, wasm: bool) -> (Module, bool) {
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = x86_64;
        m.decls.aarch64 = aarch64;
        if wasm {
            m.decls.ptr_32 = true;
            m.decls.wasm_features = WasmFeatures::SIMD128;
        }
        let id = m.decls.func_by_name("f").unwrap();
        let changed = {
            let f = m.bodies[id.index()].as_mut().unwrap();
            if wasm {
                f.ptr_32 = true;
            }
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            run(f, &cx, avx2)
        };
        verify_module(&m).unwrap();
        (m, changed)
    }

    fn dump(m: &Module) -> String {
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let mut s = String::new();
        forge_ir::print::write_function(&mut s, f, Some(&m.decls), Some(id)).unwrap();
        s
    }

    fn eval_slice_u64(m: &Module, fid: FuncId, buf: &[u8], extra: &[forge_interp::Val]) -> u64 {
        let mut interp = forge_interp::Interpreter::new(m);
        let ptr = interp.mem.malloc(buf.len().max(1) as u64).unwrap();
        if !buf.is_empty() {
            interp.mem.slice_mut(ptr, buf.len() as u64).unwrap().copy_from_slice(buf);
        }
        let mut args = Vec::with_capacity(2 + extra.len());
        args.push(forge_interp::Val::u64(ptr));
        args.push(forge_interp::Val::u64(buf.len() as u64));
        args.extend_from_slice(extra);
        interp.call(fid, &args).unwrap()[0].as_u64()
    }

    #[test]
    fn wave26_byte_position_vectorizes_across_x86_avx2_aarch64_and_wasm() {
        let src = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3:
  return v1
block4:
  return v4
}
"#;
        // 1. x86-64 SSE (16B): `vbitmask.i8x16` + `ctz`.
        let (m_sse, ch_sse) = run_target(src, true, false, false, false);
        assert!(ch_sse);
        let t_sse = dump(&m_sse);
        assert!(t_sse.contains("vicmp.i8x16 eq"), "expected i8x16 vicmp:\n{t_sse}");
        assert!(t_sse.contains("vbitmask.i8x16"), "expected i8x16 vbitmask:\n{t_sse}");
        assert!(t_sse.contains("ctz"), "expected ctz:\n{t_sse}");

        // 2. x86-64 AVX2 (32B): `vbitmask.i8x32` + `ctz`.
        let (m_avx2, ch_avx2) = run_target(src, true, false, true, false);
        assert!(ch_avx2);
        let t_avx2 = dump(&m_avx2);
        assert!(t_avx2.contains("vicmp.i8x32 eq"), "expected i8x32 vicmp:\n{t_avx2}");
        assert!(t_avx2.contains("vbitmask.i8x32"), "expected i8x32 vbitmask:\n{t_avx2}");

        // 3. Apple Silicon AArch64 (NEON): `vreduce_umax.i8x16` in hot loop, `vbitmask.i8x16` only on hit.
        let (m_a64, ch_a64) = run_target(src, false, true, false, false);
        assert!(ch_a64);
        let t_a64 = dump(&m_a64);
        assert!(t_a64.contains("vreduce_umax.i8x16"), "expected NEON umaxv in hot loop:\n{t_a64}");
        assert!(t_a64.contains("vbitmask.i8x16"), "expected vbitmask on hit:\n{t_a64}");

        // 4. Semantic equivalence via `forge_interp` across lengths 0..65 and match positions.
        let orig = parse_module(src).unwrap();
        let fid = orig.decls.func_by_name("f").unwrap();
        let needle = [forge_interp::Val::i8(b'Z' as i8)];
        for (label, opt) in [("sse", &m_sse), ("avx2", &m_avx2), ("aarch64", &m_a64)] {
            for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65] {
                for hit_pos in [None, Some(0), Some(len.saturating_sub(1)), Some(len / 2)] {
                    let mut buf = vec![b'a'; len];
                    if let Some(pos) = hit_pos
                        && pos < len
                    {
                        buf[pos] = b'Z';
                    }
                    let exp = eval_slice_u64(&orig, fid, &buf, &needle);
                    let got = eval_slice_u64(opt, fid, &buf, &needle);
                    assert_eq!(got, exp, "{label} mismatch at len={len}, hit_pos={hit_pos:?}");
                }
            }
        }
    }

    #[test]
    fn wave26_aarch64_contains_omits_vbitmask_completely() {
        let src = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3:
  v11 = iconst.i64 0
  return v11
block4:
  v12 = iconst.i64 1
  return v12
}
"#;
        let (m, changed) = run_target(src, false, true, false, false);
        assert!(changed);
        let t = dump(&m);
        assert!(t.contains("vreduce_umax.i8x16"), "expected umaxv:\n{t}");
        assert!(!t.contains("vbitmask"), "boolean contains/any on AArch64 needs zero vbitmask:\n{t}");
    }

    #[test]
    fn wave26_shared_exit_and_in_loop_constant_pred_work() {
        // Both found and not-found branch to shared `block3(res)`, and needle const is inside `block2`.
        let src = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp ult v3, v1
  brif v4, block2, block3(v1)
block2:
  v5 = iadd v0, v3
  v6 = load.i8 v5
  v7 = iconst.i8 10
  v8 = icmp eq v6, v7
  v9 = iconst.i64 1
  v10 = iadd v3, v9
  brif v8, block3(v3), block1(v10)
block3(v11: i64):
  return v11
}
"#;
        let orig = parse_module(src).unwrap();
        let (opt, changed) = run_target(src, true, false, true, false);
        assert!(changed);
        let fid = orig.decls.func_by_name("f").unwrap();
        for pos in [None, Some(0usize), Some(31), Some(32), Some(63)] {
            let mut buf = vec![b'a'; 64];
            if let Some(p) = pos {
                buf[p] = b'\n';
            }
            assert_eq!(eval_slice_u64(&opt, fid, &buf, &[]), eval_slice_u64(&orig, fid, &buf, &[]));
        }
    }

    #[test]
    fn wave26_compound_json_scan_and_all_polarity_match_interpreter() {
        // Compound JSON delimiter scan: `b == '"' || b == '\\' || b < 0x20`.
        let json_src = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i8 34
  v4 = iconst.i8 92
  v5 = iconst.i8 32
  jump block1(v2)
block1(v6: i64):
  v7 = icmp ult v6, v1
  brif v7, block2, block3
block2:
  v8 = iadd v0, v6
  v9 = load.i8 v8
  v10 = icmp eq v9, v3
  v11 = icmp eq v9, v4
  v12 = icmp ult v9, v5
  v13 = bor v10, v11
  v14 = bor v13, v12
  v15 = iconst.i64 1
  v16 = iadd v6, v15
  brif v14, block4(v6), block1(v16)
block3:
  return v1
block4(v17: i64):
  return v17
}
"#;
        let orig = parse_module(json_src).unwrap();
        let (opt, changed) = run_target(json_src, true, false, true, false);
        assert!(changed);
        let fid = orig.decls.func_by_name("f").unwrap();
        for &(pos, ch) in &[(0usize, b'"'), (15, b'\\'), (31, 0x0A), (32, b'"'), (47, 0x00)] {
            let mut buf = vec![b'x'; 50];
            buf[pos] = ch;
            assert_eq!(eval_slice_u64(&opt, fid, &buf, &[]), eval_slice_u64(&orig, fid, &buf, &[]));
            assert_eq!(eval_slice_u64(&opt, fid, &buf, &[]), pos as u64);
        }

        // `all` polarity: `is_ascii` (continue while `b < 128`, return 0 on first `b >= 128`).
        let all_src = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i8 128
  jump block1(v2)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp ult v7, v3
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block1(v10), block4
block3:
  v11 = iconst.i64 1
  return v11
block4:
  v12 = iconst.i64 0
  return v12
}
"#;
        let orig_all = parse_module(all_src).unwrap();
        let (opt_all, changed_all) = run_target(all_src, false, true, false, false);
        assert!(changed_all);
        let fid_all = orig_all.decls.func_by_name("f").unwrap();
        for non_ascii in [None, Some(0), Some(15), Some(16), Some(33)] {
            let mut buf = vec![b'A'; 40];
            if let Some(p) = non_ascii {
                buf[p] = 0xC3;
            }
            assert_eq!(eval_slice_u64(&opt_all, fid_all, &buf, &[]), eval_slice_u64(&orig_all, fid_all, &buf, &[]));
        }
    }

    #[test]
    fn wave26_pointer_iv_and_rotated_exact_multiple_zero_oob() {
        // Rotated bottom-tested pointer-IV u32 search (Shape 2, exact multiple len=32 -> 0 OOB!).
        let src = r#"
func @f(i64, i64, i32) -> i64 export {
  ro_slices 0 1 4
block0(v0: i64, v1: i64, v2: i32):
  v3 = iconst.i64 0
  v4 = icmp ne v1, v3
  v5 = iconst.i64 2
  v6 = ishl v1, v5
  v7 = iadd v0, v6
  brif v4, block1(v0), block4
block1(v8: i64):
  v9 = load.i32 v8
  v10 = icmp eq v9, v2
  brif v10, block3, block2
block2:
  v11 = iconst.i64 4
  v12 = iadd v8, v11
  v13 = icmp ne v12, v7
  brif v13, block1(v12), block4
block3:
  v14 = isub v8, v0
  v15 = ushr v14, v5
  return v15
block4:
  return v1
}
"#;
        let orig = parse_module(src).unwrap();
        let (opt, changed) = run_target(src, true, false, false, false);
        assert!(changed);
        let fid = orig.decls.func_by_name("f").unwrap();
        for len in [0usize, 1, 3, 4, 5, 8, 9, 16, 32] {
            for hit in [None, Some(0), Some(len.saturating_sub(1))] {
                let mut bytes = Vec::with_capacity(len * 4);
                for k in 0..len {
                    let val: u32 = if hit == Some(k) { 0xCAFE_BABE } else { k as u32 };
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
                let eval = |m: &Module| {
                    let mut i = forge_interp::Interpreter::new(m);
                    let p = i.mem.malloc(bytes.len().max(1) as u64).unwrap();
                    if !bytes.is_empty() {
                        i.mem.slice_mut(p, bytes.len() as u64).unwrap().copy_from_slice(&bytes);
                    }
                    i.call(
                        fid,
                        &[
                            forge_interp::Val::u64(p),
                            forge_interp::Val::u64(len as u64),
                            forge_interp::Val::i32(0xCAFE_BABEu32 as i32),
                        ],
                    )
                    .unwrap()[0]
                    .as_u64()
                };
                assert_eq!(eval(&opt), eval(&orig), "len={len} hit={hit:?}");
            }
        }
    }

    #[test]
    fn wave26_rejects_uncertified_pointer_and_wasm_unsigned_i64x2() {
        // Negative 1: no `ro_slices` -> speculative SIMD load MUST be rejected!
        let uncert = r#"
func @f(i64, i64, i8) -> i64 export {
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3:
  return v1
block4:
  return v4
}
"#;
        assert!(!run_target(uncert, true, false, true, false).1);

        // Negative 2: Wasm32 SIMD128 rejects unsigned `i64` order (Lean T12), accepts `i8` eq.
        let wasm_u64 = r#"
func @f(i32, i32, i64) -> i32 export {
  ro_slices 0 1 8
block0(v0: i32, v1: i32, v2: i64):
  v3 = iconst.i32 0
  jump block1(v3)
block1(v4: i32):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = iconst.i32 3
  v7 = ishl v4, v6
  v8 = iadd v0, v7
  v9 = load.i64 v8
  v10 = icmp ult v9, v2
  v11 = iconst.i32 1
  v12 = iadd v4, v11
  brif v10, block4, block1(v12)
block3:
  return v1
block4:
  return v4
}
"#;
        assert!(!run_target(wasm_u64, false, false, false, true).1);

        let wasm_u8 = r#"
func @f(i32, i32, i8) -> i32 export {
  ro_slices 0 1 1
block0(v0: i32, v1: i32, v2: i8):
  v3 = iconst.i32 0
  jump block1(v3)
block1(v4: i32):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i32 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3:
  return v1
block4:
  return v4
}
"#;
        let (m_w, ch_w) = run_target(wasm_u8, false, false, false, true);
        assert!(ch_w);
        assert!(dump(&m_w).contains("vbitmask.i8x16"));
    }

    #[test]
    fn wave26_nonnull_slice_iter_and_shortcircuit_or_chain_vectorize() {
        // Real rustc `s.iter().position(|&b| b == needle)` shape (NonNull pointer IV + companion index IV).
        let iter_src = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = nonnull.i64 v0
  v4 = iadd v1, v3
  v5 = iconst.i64 0
  jump block1(v5, v3)
block1(v6: i64, v7: i64):
  v8 = nonnull.i64 v7
  v9 = icmp eq v4, v8
  brif v9, block4(v1), block3
block2:
  v10 = iadd v6, v11
  jump block1(v10, v12)
block3:
  v11 = iconst.i64 1
  v12 = iadd v8, v11
  v13 = load.i8 notrap v7
  v14 = icmp eq v2, v13
  brif v14, block4(v6), block2
block4(v15: i64):
  return v15
}
"#;
        let orig_iter = parse_module(iter_src).unwrap();
        let (opt_iter, ch_iter) = run_target(iter_src, true, false, true, false);
        assert!(ch_iter, "NonNull slice::Iter::position must vectorize");
        let fid = orig_iter.decls.func_by_name("f").unwrap();
        let needle = [forge_interp::Val::i8(b'Q' as i8)];
        for pos in [None, Some(0usize), Some(15), Some(31), Some(32), Some(49)] {
            let mut buf = vec![b'x'; 50];
            if let Some(p) = pos {
                buf[p] = b'Q';
            }
            assert_eq!(eval_slice_u64(&opt_iter, fid, &buf, &needle), eval_slice_u64(&orig_iter, fid, &buf, &needle));
        }

        // Real rustc short-circuit `b == '"' || b == '\\' || b < 0x20` chain.
        let sc_src = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  v2 = nonnull.i64 v0
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ugt v1, v4
  brif v5, block5, block4(v1)
block2:
  v6 = iconst.i8 92
  v7 = icmp eq v14, v6
  brif v7, block4(v4), block3
block3:
  v8 = iconst.i8 32
  v9 = icmp ult v14, v8
  brif v9, block4(v4), block1(v12)
block4(v10: i64):
  return v10
block5:
  v11 = iconst.i64 1
  v12 = iadd v4, v11
  v13 = iadd v2, v4
  v14 = load.i8 notrap v13
  v15 = iconst.i8 34
  v16 = icmp eq v14, v15
  brif v16, block4(v4), block2
}
"#;
        let orig_sc = parse_module(sc_src).unwrap();
        let (opt_sc, ch_sc) = run_target(sc_src, true, false, true, false);
        assert!(ch_sc, "short-circuit || JSON scan chain must vectorize");
        let fid_sc = orig_sc.decls.func_by_name("f").unwrap();
        for &(pos, ch) in &[(0usize, b'"'), (14, b'\\'), (31, 0x09), (32, b'"'), (45, 0x1F)] {
            let mut buf = vec![b'a'; 50];
            buf[pos] = ch;
            assert_eq!(eval_slice_u64(&opt_sc, fid_sc, &buf, &[]), eval_slice_u64(&orig_sc, fid_sc, &buf, &[]));
            assert_eq!(eval_slice_u64(&opt_sc, fid_sc, &buf, &[]), pos as u64);
        }
    }

    #[test]
    fn wave26_sequential_searches_preserve_ssa_dominance_and_reject_lifetime() {
        // P0-1 regression: Search B uses Search A's matched loaded byte (`v7`) as its needle!
        let two_loops = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i8 65
  jump block1(v2)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block6
block2:
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp uge v7, v3
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block3, block1(v10)
block3:
  jump block4(v2)
block4(v11: i64):
  v12 = icmp ult v11, v1
  brif v12, block5, block6
block5:
  v13 = iadd v0, v11
  v14 = load.i8 v13
  v15 = icmp eq v14, v7
  v16 = iconst.i64 1
  v17 = iadd v11, v16
  brif v15, block7, block4(v17)
block6:
  return v1
block7:
  return v11
}
"#;
        let orig = parse_module(two_loops).unwrap();
        let (opt, ch) = run_target(two_loops, true, false, true, false);
        assert!(ch);
        let fid = orig.decls.func_by_name("f").unwrap();
        let mut buf = vec![b'0'; 48];
        buf[20] = b'M';
        assert_eq!(eval_slice_u64(&opt, fid, &buf, &[]), eval_slice_u64(&orig, fid, &buf, &[]));
        assert_eq!(eval_slice_u64(&opt, fid, &buf, &[]), 20);
        // Verify BOTH sequential searches vectorized AND slice-derived wide loads
        // carry `readonly scoped` without unconditional `notrap`.
        let txt = dump(&opt);
        assert_eq!(txt.matches("vbitmask.i8x32").count(), 2, "both sequential searches must vectorize:\n{txt}");
        assert!(txt.contains("load.v256 readonly scoped"), "slice-derived wide load must carry `readonly scoped`:\n{txt}");
        assert!(!txt.contains("load.v256 notrap"), "slice-derived wide load must NOT carry unconditional `notrap`:\n{txt}");

        // P1-2 regression: loop containing a stack `lifetime_start` marker must be rejected.
        let with_lifetime = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
  ss0 = slot 8 align 8
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3)
block1(v4: i64):
  v5 = icmp ult v4, v1
  brif v5, block2, block3
block2:
  lifetime_start ss0
  v6 = iadd v0, v4
  v7 = load.i8 v6
  v8 = icmp eq v7, v2
  v9 = iconst.i64 1
  v10 = iadd v4, v9
  brif v8, block4, block1(v10)
block3:
  return v1
block4:
  return v4
}
"#;
        assert!(!run_target(with_lifetime, true, false, true, false).1, "loop with Lifetime marker must be rejected");
    }
}
