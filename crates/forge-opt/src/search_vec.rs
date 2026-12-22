//! Cross-architecture early-exit search & predicate-count auto-vectorization
//! (Wave 26.1 forward search + Wave 27.2a reverse search + Wave 27.2b predicate count).
//!
//! Transforms:
//! 1. Scalar forward & reverse early-exit search/scan loops (`position`, `find`,
//!    `rposition`, `rfind`, `contains`, `any`, `all`, JSON/UTF-8 delimiter scans)
//!    into SIMD chunk loops scanning 16 B (SSE, Apple Silicon AArch64 NEON,
//!    Wasm32 SIMD128) or 32 B (x86-64 AVX2) per iteration, with exact scalar tail:
//!    - **x86-64**: `VIcmp` -> `VBitmask` `!= 0`, `Ctz` (forward) or `(W-1) - Clz`
//!      (reverse -> `BSR`) once on match.
//!    - **AArch64 (Apple Silicon NEON)**: `VIcmp` -> `VReduce::Umax(I8x16)` `!= 0`
//!      in the hot loop, cold `VBitmask` + `Ctz`/`Clz` only when lane is needed.
//!    - **Wasm32 SIMD128**: `VIcmp` -> `VBitmask` `!= 0` + `Ctz`/`Clz` on match
//!      (rejecting unsigned `I64x2` order predicates).
//!
//!    Speculative SIMD reads are ONLY emitted when the entire `[0 .. n * elem)`
//!    footprint is statically certified via [`Function::ro_slices`] or a local
//!    `ReadOnly` relocation-free [`DataDecl`] (Lean 4 Wave 26 `T1–T12`, Wave 27 `T1–T8`).
//!
//! 2. Scalar full-traversal predicate-count loops (`filter().count()`, `bytecount`,
//!    UTF-8 non-continuation `(b & 0xC0) != 0x80` count) into:
//!    - **x86-64 / Wasm32 SIMD128**: `VIcmp` -> `VBitmask` -> `Popcnt` -> `acc += c`
//!      (32 B/iter on AVX2, 16 B/iter on SSE / Wasm32).
//!    - **AArch64 (Apple Silicon NEON)**: `VIcmp` -> `Band(mask, splat(1))` ->
//!      `VReduce::Iadd` (`addv`/`addp`) -> `acc += c` (16 B/iter, zero `I8` overflow).
//!
//!    Full-traversal count loops perform zero speculative reads (Lean 4 Wave 27 `T17–T23`).

use forge_ir::*;
use forge_ir::analysis::Cfg;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::{self, edge, edge_mut, iconst_of, incoming_edges, make_const, make1, num_edges};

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
            (16, Type::F32) => Some(VecShape::F32x4),
            (16, Type::F64) => Some(VecShape::F64x2),
            (32, Type::I8) => Some(VecShape::I8x32),
            (32, Type::I16) => Some(VecShape::I16x16),
            (32, Type::I32) => Some(VecShape::I32x8),
            (32, Type::I64) => Some(VecShape::I64x4),
            (32, Type::F32) => Some(VecShape::F32x8),
            (32, Type::F64) => Some(VecShape::F64x4),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum ValExpr {
    LoadA,
    LoadB,
    Inv(Value),
    /// Synthesized element-typed zero constant for top-level truthy `brif`/`select` predicates (Wave 29.1).
    Zero,
    Bin { op: BinaryOp, lhs: Box<ValExpr>, rhs: Box<ValExpr> },
}

fn val_expr_uses_load(e: &ValExpr) -> bool {
    match e {
        ValExpr::LoadA | ValExpr::LoadB => true,
        ValExpr::Inv(_) | ValExpr::Zero => false,
        ValExpr::Bin { lhs, rhs, .. } => val_expr_uses_load(lhs) || val_expr_uses_load(rhs),
    }
}

#[derive(Clone, Debug)]
enum PredExpr {
    Cmp { cc: IntCC, lhs: ValExpr, rhs: ValExpr },
    FCmp { cc: FloatCC, lhs: ValExpr, rhs: ValExpr },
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
enum Direction {
    Forward,
    Reverse,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum IvKind {
    /// Index IV `0..len` (or `len..0` reverse) stepping by `±1`; load at `base + idx * elem_bytes`.
    Index { base: Value },
    /// Pointer IV `ptr..end` (or `end..ptr` reverse) stepping by `±elem_bytes`; load at ptr.
    Pointer,
}

#[derive(Clone, Debug)]
struct CompanionIv {
    param_idx: usize,
    param_val: Value,
    next_val: Value,
    /// Signed scalar step per iteration (`±1` or `±elem_bytes`).
    step: i64,
}

/// Proof provenance for a vectorized slice/rodata load, determining which
/// [`MemFlags`] are sound on emitted wide and scalar-hit loads.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum CertKind {
    /// Local immutable static `DataDecl`: globally `READONLY | NOTRAP`.
    StaticRodata,
    /// Function-entry `&[T]`/`&str` (`ro_slices`): call-local `READONLY | SCOPED`
    /// (no `NOTRAP`; stripped on inline).
    CallRoSlice,
    /// Path-certified `&[T]`/`&str` load (`ro_slice_loads`): valid from the load
    /// site through the loop only — must NOT claim `READONLY`, `SCOPED`, or `NOTRAP`.
    LoadRoSlice,
}

impl CertKind {
    fn wide_flags(self, orig: MemFlags) -> MemFlags {
        match self {
            CertKind::StaticRodata => orig.widened().with(MemFlags::READONLY).with(MemFlags::NOTRAP),
            CertKind::CallRoSlice => orig.widened().without(MemFlags::NOTRAP).with(MemFlags::READONLY).with(MemFlags::SCOPED),
            CertKind::LoadRoSlice => orig.widened().without(MemFlags::NOTRAP).without(MemFlags::READONLY).without(MemFlags::SCOPED),
        }
    }

    fn hit_flags(self, orig: MemFlags) -> MemFlags {
        match self {
            CertKind::StaticRodata => orig.with(MemFlags::READONLY).with(MemFlags::NOTRAP),
            CertKind::CallRoSlice => orig.without(MemFlags::NOTRAP).with(MemFlags::READONLY).with(MemFlags::SCOPED),
            CertKind::LoadRoSlice => orig.without(MemFlags::NOTRAP).without(MemFlags::READONLY).without(MemFlags::SCOPED),
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SecondLoad {
    inst: Inst,
    val: Value,
    flags: MemFlags,
    /// `Some(base)` for `Index` mode (`base + idx * elem_bytes`); `None` for `Pointer` mode (`comp`).
    index_base: Option<Value>,
    /// Proof provenance (`None` = uncertified, only permitted in full-traversal
    /// `run_count` when unconditionally executed).
    cert_kind: Option<CertKind>,
}

struct SearchPlan {
    dir: Direction,
    shape_kind: LoopShape,
    header: Block,
    /// Block whose terminator edge targets `found_exit` (for promoting direct uses).
    found_pred_blk: Block,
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
    /// Positive magnitude of primary IV step (`1` for Index, `elem_bytes` for Pointer).
    iv_step: u64,
    /// Exclusive upper bound (`Forward`) or inclusive lower bound (`Reverse`).
    /// `None` denotes literal constant `0` (e.g., direct `brif iv_next` after `instcombine`).
    end_val: Option<Value>,
    /// True when every external entry satisfies `init <=u end` (`Forward`) or
    /// `end <=u init` (`Reverse`), eliminating the preheader ordering guard.
    known_start_le_end: bool,
    /// What the certificates of both loads assume, for `vec_pre` to test.
    subslice_checks: SmallVec<[SubsliceCheck; 2]>,
    /// Proof provenance for the primary slice/rodata load (controls emitted `MemFlags`).
    cert_kind: CertKind,
    comp: Option<CompanionIv>,
    load_inst: Inst,
    load_val: Value,
    load_ty: Type,
    load_flags: MemFlags,
    /// Optional second lockstep load (`LoadB`) for 2-input SIMD search (Wave 28.1).
    second: Option<SecondLoad>,
    vec_shape: VecShape,
    pred: PredExpr,
    /// True if `pred == true` branches to `found_exit`; false if `pred == false` does (`all`).
    found_on_true: bool,
    /// Loop-defined values that have direct (non-edge-arg) external uses dominated by `found_exit`.
    promote_to_found: SmallVec<[Value; 4]>,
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

fn fconst_of(f: &Function, v: Value) -> Option<(Type, u64)> {
    match *f.value_inst_data(f.resolve(v))? {
        InstData::Fconst { ty, bits } => Some((ty, bits)),
        _ => None,
    }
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
/// a pure scalar constant that can be cloned into the vector preheader.
fn is_invariant_or_const(f: &Function, iblock: &[Block], loop_blocks: &[Block], v: Value) -> bool {
    is_loop_invariant(f, iblock, loop_blocks, v) || iconst_of(f, v).is_some() || fconst_of(f, v).is_some()
}

/// Matches a pure arithmetic/bitwise expression over one or two loaded elements
/// and loop-invariant values (Lean Wave 28 T6a).
fn match_val_expr(
    mc: PredMatchCtx<'_>,
    v: Value,
    depth: u8,
) -> Option<ValExpr> {
    let PredMatchCtx { f, iblock, loop_blocks, load_val, load_b_val, elem_ty, target } = mc;
    let v = f.resolve(v);
    if v == load_val {
        return Some(ValExpr::LoadA);
    }
    if load_b_val.is_some_and(|lb| v == lb) {
        return Some(ValExpr::LoadB);
    }
    if f.value_type(v) != elem_ty {
        return None;
    }
    if is_invariant_or_const(f, iblock, loop_blocks, v) {
        return Some(ValExpr::Inv(v));
    }
    if depth >= 4 {
        return None;
    }
    let inst = f.value_inst(v)?;
    if !loop_blocks.contains(&iblock[inst.index()]) {
        return None;
    }
    let InstData::Binary { op, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let op_ok = if elem_ty.is_float() {
        matches!(op, BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul)
    } else {
        match op {
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd | BinaryOp::Isub => true,
            // Constant logical shifts are native on x86-64 SSE/AVX2 and AArch64 NEON,
            // but rejected on Wasm32 SIMD128 (`wasm_simd_ok` rejects `Ishl`/`Ushr`/`Sshr`).
            BinaryOp::Ishl | BinaryOp::Ushr => !target.wasm_simd && iconst_of(f, b).is_some(),
            _ => false,
        }
    };
    if !op_ok {
        return None;
    }
    let lhs = match_val_expr(mc, a, depth + 1)?;
    let rhs = match_val_expr(mc, b, depth + 1)?;
    if !val_expr_uses_load(&lhs) && !val_expr_uses_load(&rhs) {
        return None;
    }
    Some(ValExpr::Bin { op, lhs: Box::new(lhs), rhs: Box::new(rhs) })
}

#[derive(Copy, Clone)]
struct PredMatchCtx<'a> {
    f: &'a Function,
    iblock: &'a [Block],
    loop_blocks: &'a [Block],
    load_val: Value,
    load_b_val: Option<Value>,
    elem_ty: Type,
    target: SearchTarget,
}

/// Matches a pure boolean predicate tree over one or two loaded elements (Lean W26 T8, W28 T6b).
fn match_pred_expr(mc: PredMatchCtx<'_>, v: Value, depth: u8) -> Option<PredExpr> {
    let PredMatchCtx { f, iblock, loop_blocks, elem_ty, target, .. } = mc;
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
            if elem_ty.is_float() || f.value_type(a) != elem_ty || f.value_type(b) != elem_ty {
                return None;
            }
            let lhs = match_val_expr(mc, a, 0)?;
            let rhs = match_val_expr(mc, b, 0)?;
            if !val_expr_uses_load(&lhs) && !val_expr_uses_load(&rhs) {
                return None;
            }
            // Wasm32 SIMD128 `I64x2` rejects unsigned ordering (Lean W26 T12).
            if target.wasm_simd
                && elem_ty == Type::I64
                && matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge)
            {
                return None;
            }
            Some(PredExpr::Cmp { cc, lhs, rhs })
        }
        InstData::Fcmp { cc, args: [a, b] } => {
            if !elem_ty.is_float() {
                return None;
            }
            let (a, b) = (f.resolve(a), f.resolve(b));
            if f.value_type(a) != elem_ty || f.value_type(b) != elem_ty {
                return None;
            }
            let lhs = match_val_expr(mc, a, 0)?;
            let rhs = match_val_expr(mc, b, 0)?;
            if !val_expr_uses_load(&lhs) && !val_expr_uses_load(&rhs) {
                return None;
            }
            // Wasm32 SIMD128 rejects `Ord` and `Uno` float comparisons (`wasm_simd_ok`).
            if target.wasm_simd && matches!(cc, FloatCC::Ord | FloatCC::Uno) {
                return None;
            }
            Some(PredExpr::FCmp { cc, lhs, rhs })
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

/// Top-level predicate root matcher (Lean Wave 29 T1–T6).
/// Tries exact boolean [`match_pred_expr`] first; if that fails and `v` is a
/// load-dependent integer expression of width `mc.elem_ty` (produced when
/// `instcombine`/`cfg_simplify` folds `icmp ne x, 0; brif` into `brif x`),
/// synthesizes `PredExpr::Cmp { cc: IntCC::Ne, lhs: expr, rhs: ValExpr::Zero }`.
///
/// MUST ONLY be called from semantic predicate roots (`Brif`/`Select` conditions),
/// NEVER recursively from boolean `Band`/`Bor`/`Bxor`/`Icmp` normalization
/// (because `(1 & 2) != 0` is false even though `1 != 0 && 2 != 0` is true; T5).
fn match_top_pred_expr(mc: PredMatchCtx<'_>, v: Value, depth: u8) -> Option<PredExpr> {
    if let Some(p) = match_pred_expr(mc, v, depth) {
        return Some(p);
    }
    let v = mc.f.resolve(v);
    if mc.elem_ty.is_float() || mc.f.value_type(v) != mc.elem_ty {
        return None;
    }
    let expr = match_val_expr(mc, v, 0)?;
    if !val_expr_uses_load(&expr) {
        return None;
    }
    Some(PredExpr::Cmp { cc: IntCC::Ne, lhs: expr, rhs: ValExpr::Zero })
}

fn is_bool_pred_val(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(
            InstData::Icmp { .. }
                | InstData::Fcmp { .. }
                | InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, .. }
        )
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

/// Proves `val <=u target` unconditionally via exact identity, `umin(a, b)`,
/// or exact unsigned-min `select(a <u|<=u b, a, b)` (Lean Wave 28 T1–T2).
/// Rejects signed compares, mismatched select arms, and unverified arithmetic.
fn proved_ule_val(f: &Function, val: Value, target: Value, depth: u8) -> bool {
    let (val, target) = (strip_nonnull(f, val), strip_nonnull(f, target));
    if val == target {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    let Some(inst) = f.value_inst(val) else { return false };
    match *f.inst(inst) {
        InstData::Binary { op: BinaryOp::Umin, args: [a, b] } => {
            proved_ule_val(f, a, target, depth + 1) || proved_ule_val(f, b, target, depth + 1)
        }
        InstData::Select { cond, args: [t_val, f_val] } => {
            let Some(cinst) = f.value_inst(f.resolve(cond)) else { return false };
            let InstData::Icmp { cc, args: [ca, cb] } = *f.inst(cinst) else { return false };
            let (ca, cb) = (strip_nonnull(f, ca), strip_nonnull(f, cb));
            let (tv, fv) = (strip_nonnull(f, t_val), strip_nonnull(f, f_val));
            let is_umin = (matches!(cc, IntCC::Ult | IntCC::Ule) && tv == ca && fv == cb)
                || (matches!(cc, IntCC::Ugt | IntCC::Uge) && tv == cb && fv == ca);
            is_umin
                && (proved_ule_val(f, ca, target, depth + 1) || proved_ule_val(f, cb, target, depth + 1))
        }
        _ => false,
    }
}

/// Element-count representation extracted from `end_val == ptr_base + count * elem_bytes`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PtrElemCount {
    Dyn(Value),
    Const(u128),
}

/// `k <=u m` for a subslice `[k, m)` of a slice parameter.
type SubsliceCheck = (PtrElemCount, Value);

/// What [`certify_footprint`] says about the elements a loop reads.
struct Footprint {
    /// Every external entry satisfies `init <=u end` (`Forward`) or
    /// `end <=u init` (`Reverse`).
    ordered: bool,
    /// Whose promise it is.
    cert_kind: CertKind,
    /// What the certificate takes for granted and the vector preheader has to
    /// test. The loop does not say that `k <=u m`: when it is false the count
    /// `m - k` wraps, or `ptr + k * E` lies before the slice, and the scalar
    /// loop is still fine if it leaves on a match inside the slice.
    checks: SmallVec<[SubsliceCheck; 2]>,
}

impl Footprint {
    fn whole(ordered: bool, cert_kind: CertKind) -> Option<Self> {
        Some(Self { ordered, cert_kind, checks: SmallVec::new() })
    }
    fn subslice(checks: SmallVec<[SubsliceCheck; 2]>) -> Option<Self> {
        Some(Self { ordered: false, cert_kind: CertKind::CallRoSlice, checks })
    }
}

fn add_check(checks: &mut SmallVec<[SubsliceCheck; 2]>, check: SubsliceCheck) {
    if !checks.contains(&check) {
        checks.push(check);
    }
}

/// Whether the preheader of `header` can compute `checks`. An operand of one
/// of several external initial values need not reach it.
fn checks_available(f: &Function, iblock: &[Block], dt: &forge_ir::analysis::DomTree, header: Block, checks: &[SubsliceCheck]) -> bool {
    let ptr_ty = f.ptr_ty();
    let available = |v: Value| {
        let def = match f.value_def(v) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => iblock[i.index()],
            ValueDef::Alias(_) => return false,
        };
        f.value_type(v) == ptr_ty && def != Block::INVALID && def != header && dt.dominates(def, header)
    };
    checks.iter().all(|&(k, m)| available(f.resolve(m)) && !matches!(k, PtrElemCount::Dyn(k) if !available(f.resolve(k))))
}

/// Computes the conjunction of `guard` and `checks` in `blk`.
fn emit_subslice_checks(f: &mut Function, blk: Block, checks: &[SubsliceCheck], mut guard: Option<Value>, loc_from: Inst) -> Option<Value> {
    let ptr_ty = f.ptr_ty();
    for &(k, m) in checks {
        let k = match k {
            PtrElemCount::Dyn(k) => f.resolve(k),
            PtrElemCount::Const(k) => {
                let (ci, cv) = make_const(f, ptr_ty, k).unwrap();
                f.copy_loc(loc_from, ci);
                f.append_inst(blk, ci);
                cv
            }
        };
        let m = f.resolve(m);
        let (ci, ok) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [k, m] }, Type::I8);
        f.copy_loc(loc_from, ci);
        f.append_inst(blk, ci);
        guard = Some(match guard {
            None => ok,
            Some(prev) => {
                let (bi, both) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [prev, ok] }, Type::I8);
                f.copy_loc(loc_from, bi);
                f.append_inst(blk, bi);
                both
            }
        });
    }
    guard
}

/// Extracts `count` from `end_val == ptr_base + count * elem_bytes` (unwrapping `NonNull`).
fn extract_ptr_elem_count(f: &Function, ptr_base: Value, elem_bytes: u32, end_val: Value) -> Option<PtrElemCount> {
    let ptr_base = strip_nonnull(f, ptr_base);
    let end_val = strip_nonnull(f, end_val);
    let ei = f.value_inst(end_val)?;
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(ei) else {
        return None;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let off = if strip_nonnull(f, a) == ptr_base {
        b
    } else if strip_nonnull(f, b) == ptr_base {
        a
    } else {
        return None;
    };
    let off = f.resolve(off);
    if let Some((_, k)) = iconst_of(f, off) {
        return (k % (elem_bytes as u128) == 0).then_some(PtrElemCount::Const(k / (elem_bytes as u128)));
    }
    if elem_bytes == 1 {
        return Some(PtrElemCount::Dyn(off));
    }
    let si = f.value_inst(off)?;
    match *f.inst(si) {
        InstData::Binary { op: BinaryOp::Ishl, args: [x, sh] } => {
            let bits = f.value_type(f.resolve(x)).bits() as u128;
            (bits > 0 && iconst_of(f, sh).is_some_and(|(_, k)| (k % bits) == elem_bytes.trailing_zeros() as u128))
                .then_some(PtrElemCount::Dyn(f.resolve(x)))
        }
        InstData::Binary { op: BinaryOp::Imul, args: [x, y] } => {
            if iconst_of(f, y).is_some_and(|(_, k)| k == elem_bytes as u128) {
                Some(PtrElemCount::Dyn(f.resolve(x)))
            } else if iconst_of(f, x).is_some_and(|(_, k)| k == elem_bytes as u128) {
                Some(PtrElemCount::Dyn(f.resolve(y)))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// `c` when `end_val == ptr_base + c * elem_bytes` and `c <=u len_val` (Lean Wave 28 T1–T2).
fn match_ptr_end(f: &Function, ptr_base: Value, len_val: Value, elem_bytes: u32, end_val: Value) -> Option<Value> {
    match extract_ptr_elem_count(f, ptr_base, elem_bytes, end_val) {
        Some(PtrElemCount::Dyn(c)) if proved_ule_val(f, c, len_val, 0) => Some(c),
        _ => None,
    }
}

/// For a subslice `&s[k..m]` of a slice with `len_v` elements: matches `m - k`
/// (or `m + (-k)` for constant `k`) with `m <=u len_v`, or `Umin`/`Select`-umin
/// over such a value, and returns `m`. Then `k <=u m` implies
/// `val <=u m - k <=u len_v - k` without wrapping; if `k >u m`, `val` can be
/// almost the whole address space. The caller has to test `k <=u m`
/// (`subslice_simd_reads_in_backing`, `subslice_wrapped_count_counterexample`).
fn match_subslice_count(f: &Function, val: Value, len_v: Value, k: PtrElemCount, depth: u8) -> Option<Value> {
    if depth >= 4 {
        return None;
    }
    let val = strip_nonnull(f, val);
    let either = |a: Value, b: Value| {
        match_subslice_count(f, a, len_v, k, depth + 1).or_else(|| match_subslice_count(f, b, len_v, k, depth + 1))
    };
    match *f.inst(f.value_inst(val)?) {
        InstData::Binary { op: BinaryOp::Isub, args: [m, sub_k] } => {
            let sub_k = f.resolve(sub_k);
            let k_matches = match k {
                PtrElemCount::Dyn(kv) => strip_nonnull(f, sub_k) == strip_nonnull(f, kv),
                PtrElemCount::Const(kc) => iconst_of(f, sub_k).is_some_and(|(_, c)| c == kc),
            };
            (k_matches && proved_ule_val(f, m, len_v, 0)).then(|| f.resolve(m))
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let PtrElemCount::Const(kc) = k else { return None };
            let neg_k = util::mask(f.value_type(val), kc.wrapping_neg());
            let (a, b) = (f.resolve(a), f.resolve(b));
            [(a, b), (b, a)]
                .into_iter()
                .find(|&(m, c)| iconst_of(f, c).is_some_and(|(_, c)| c == neg_k) && proved_ule_val(f, m, len_v, 0))
                .map(|(m, _)| m)
        }
        InstData::Binary { op: BinaryOp::Umin, args: [a, b] } => either(a, b),
        InstData::Select { cond, args: [t_val, f_val] } => {
            let InstData::Icmp { cc, args: [ca, cb] } = *f.inst(f.value_inst(f.resolve(cond))?) else { return None };
            let (ca, cb) = (strip_nonnull(f, ca), strip_nonnull(f, cb));
            let (tv, fv) = (strip_nonnull(f, t_val), strip_nonnull(f, f_val));
            let is_umin = (matches!(cc, IntCC::Ult | IntCC::Ule) && tv == ca && fv == cb)
                || (matches!(cc, IntCC::Ugt | IntCC::Uge) && tv == cb && fv == ca);
            if is_umin { either(ca, cb) } else { None }
        }
        _ => None,
    }
}

/// Context for proving `Function::ro_slice_loads` validity at a loop header
/// (Certificate C; Lean `wave29_lcp_scan_vec.lean`:
/// `TwoStreamMismatchVec.ro_slice_loads_pure_path_sound`).
#[derive(Copy, Clone)]
struct CertCtx<'a> {
    decls: &'a ModuleDecls,
    header: Block,
    loop_blocks: &'a [Block],
    ext_preds: &'a [Block],
    cfg: &'a forge_ir::analysis::Cfg,
    dt: &'a forge_ir::analysis::DomTree,
    iblock: &'a [Block],
}

/// Returns `true` if executing `d` cannot mutate, free, invalidate, or
/// synchronize over any previously loaded `&[T]` shared slice.
fn inst_preserves_ro_slice(d: &InstData) -> bool {
    if d.writes_memory() {
        return false;
    }
    match *d {
        InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
        InstData::AtomicLoad { .. }
        | InstData::Lifetime { .. }
        | InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Invoke { .. }
        | InstData::Fence { .. } => false,
        _ => true,
    }
}

/// Backward DFS from `ext_preds` stopping at `def_blk` (which strictly dominates
/// `header`). Verifies that every instruction strictly after `after_pos` in
/// `def_blk` and every instruction in every intermediate block on any path from
/// `def_blk` to `ext_preds` preserves immutable `&[T]` slice validity
/// (Lean `wave29_lcp_scan_vec.lean`: `TwoStreamMismatchVec.ro_slice_loads_pure_path_sound`).
fn pure_path_between(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    def_blk: Block,
    after_pos: usize,
    ext_preds: &[Block],
) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let def_insts = f.block_insts(def_blk);
    if !def_insts[after_pos + 1..].iter().all(|&i| inst_preserves_ro_slice(f.inst(i))) {
        return false;
    }
    let mut visited: SmallVec<[Block; 32]> = SmallVec::new();
    let mut stack: SmallVec<[Block; 32]> = SmallVec::new();
    for &ep in ext_preds {
        if ep == def_blk {
            continue;
        }
        if !visited.contains(&ep) {
            visited.push(ep);
            stack.push(ep);
        }
    }
    while let Some(b) = stack.pop() {
        if visited.len() > 256 {
            return false;
        }
        if !f.block_insts(b).iter().all(|&i| inst_preserves_ro_slice(f.inst(i))) {
            return false;
        }
        if b == entry {
            return false;
        }
        let preds = cfg.preds(b);
        if preds.is_empty() {
            return false;
        }
        for &p in preds {
            if p == def_blk {
                continue;
            }
            if !visited.contains(&p) {
                visited.push(p);
                stack.push(p);
            }
        }
    }
    true
}

/// Validates that `(raw_sp, raw_sl)` denote a live immutable `&[T]` load in a
/// strictly dominating block `B`:
/// - At least one of `(raw_sp, raw_sl)` remains an unaliased `ValueDef::Result`
///   so cross-block GVN cannot re-anchor both loads into an earlier untyped block
///   (Lean `TwoStreamMismatchVec.cross_block_gvn_unsound_counterexample`);
/// - Both resolved values are `ValueDef::Result(Load)` in the SAME block `B`
///   strictly dominating `cctx.header` (`bp != cctx.header && !loop_blocks.contains(&bp)`);
/// - Every instruction after `min(pos_p, pos_l)` in `B` and along every CFG path
///   from `B` to `cctx.ext_preds` satisfies `inst_preserves_ro_slice`.
fn ro_slice_load_valid_at(f: &Function, cctx: CertCtx<'_>, raw_sp: Value, raw_sl: Value) -> bool {
    let p_unaliased = !matches!(f.values[raw_sp.index()].def, ValueDef::Alias(_));
    let l_unaliased = !matches!(f.values[raw_sl.index()].def, ValueDef::Alias(_));
    if !p_unaliased && !l_unaliased {
        return false;
    }
    let (sp, sl) = (f.resolve(raw_sp), f.resolve(raw_sl));
    if sp == sl {
        return false;
    }
    let ValueDef::Result(ip, 0) = f.values[sp.index()].def else { return false };
    let ValueDef::Result(il, 0) = f.values[sl.index()].def else { return false };
    if !matches!(f.inst(ip), InstData::Load { .. }) || !matches!(f.inst(il), InstData::Load { .. }) {
        return false;
    }
    let bp = cctx.iblock[ip.index()];
    let bl = cctx.iblock[il.index()];
    if bp == Block::INVALID || bp != bl || bp == cctx.header || cctx.loop_blocks.contains(&bp) || !cctx.dt.dominates(bp, cctx.header) {
        return false;
    }
    let insts = f.block_insts(bp);
    let Some(pos_p) = insts.iter().position(|&i| i == ip) else { return false };
    let Some(pos_l) = insts.iter().position(|&i| i == il) else { return false };
    pure_path_between(f, cctx.cfg, bp, pos_p.min(pos_l), cctx.ext_preds)
}

/// Certifies that a companion pointer IV `p2` (with external inits `p2_inits`) covers
/// at least `count` elements in direction `dir` inside an immutable slice or local
/// `ReadOnly` static `DataDecl` (Lean Wave 28 T5, T5b). Returns `Some(cert_kind)`.
fn certify_companion_ptr(
    f: &Function,
    cctx: CertCtx<'_>,
    dir: Direction,
    p2_inits: &[Value],
    count: PtrElemCount,
    elem_bytes: u32,
) -> Option<CertKind> {
    let decls = cctx.decls;
    let entry = f.entry_block()?;
    let entry_params = f.block_params(entry);
    let max_bytes: u128 = if f.ptr_32 { i32::MAX as u128 } else { i64::MAX as u128 };
    if p2_inits.is_empty() {
        return None;
    }

    match dir {
        Direction::Forward => {
            // Forward companion starts at `ptr_b` and reads `count` elements `[ptr_b .. ptr_b + count*E)`.
            let first = strip_nonnull(f, p2_inits[0]);
            if !p2_inits.iter().all(|&v| strip_nonnull(f, v) == first) {
                return None;
            }
            if let PtrElemCount::Dyn(cnt_v) = count {
                for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                    if slice_elem != elem_bytes {
                        continue;
                    }
                    let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                    let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                    if first == ptr_v && proved_ule_val(f, cnt_v, len_v, 0) {
                        return Some(CertKind::CallRoSlice);
                    }
                }
                // Certificate C: `Function::ro_slice_loads` (Lean Wave 29 `ro_slice_loads_pure_path_sound`).
                for &(raw_sp, raw_sl, slice_elem) in &f.ro_slice_loads {
                    let (sp, sl) = (f.resolve(raw_sp), f.resolve(raw_sl));
                    if slice_elem == elem_bytes
                        && first == sp
                        && proved_ule_val(f, cnt_v, sl, 0)
                        && ro_slice_load_valid_at(f, cctx, raw_sp, raw_sl)
                    {
                        return Some(CertKind::LoadRoSlice);
                    }
                }
            }
            if let PtrElemCount::Const(n) = count
                && let Some(&InstData::SymbolAddr { sym: Symbol::Data(did), offset }) = f.value_inst_data(first)
            {
                let d = decls.data(did);
                if offset >= 0
                    && d.linkage == Linkage::Local
                    && d.kind == DataKind::ReadOnly
                    && d.relocs.is_empty()
                    && let Some(total) = n.checked_mul(elem_bytes as u128)
                    && let Some(end_off) = (offset as u128).checked_add(total)
                    && end_off <= d.bytes.len() as u128
                    && total <= max_bytes
                {
                    return Some(CertKind::StaticRodata);
                }
            }
            None
        }
        Direction::Reverse => {
            // Reverse companion starts at `p2_init` and steps down `count` elements:
            // requires `p2_init == base_b + c2 * E` with `count <= c2 <= len_b` so
            // `[p2_init - count*E .. p2_init) ⊆ [base_b .. base_b + len_b*E)`.
            if let PtrElemCount::Dyn(cnt_v) = count {
                for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                    if slice_elem != elem_bytes {
                        continue;
                    }
                    let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                    let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                    let all_ok = p2_inits.iter().all(|&init| {
                        matches!(
                            extract_ptr_elem_count(f, ptr_v, elem_bytes, init),
                            Some(PtrElemCount::Dyn(c2))
                                if proved_ule_val(f, cnt_v, c2, 0) && proved_ule_val(f, c2, len_v, 0)
                        )
                    });
                    if all_ok {
                        return Some(CertKind::CallRoSlice);
                    }
                }
            }
            if let PtrElemCount::Const(n) = count
                && let Some(total) = n.checked_mul(elem_bytes as u128)
                && total <= max_bytes
            {
                // Local static `DataDecl` where every init is `sym + c2 * E` with `n <= c2 <= bytes/E`.
                let mut sym_base: Option<(DataId, i32)> = None;
                let all_ok = p2_inits.iter().all(|&init| {
                    let init_clean = strip_nonnull(f, init);
                    let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(init_clean) else {
                        return false;
                    };
                    let (a, b) = (f.resolve(a), f.resolve(b));
                    let pair = if let Some((_, k)) = iconst_of(f, b) {
                        Some((strip_nonnull(f, a), k))
                    } else if let Some((_, k)) = iconst_of(f, a) {
                        Some((strip_nonnull(f, b), k))
                    } else {
                        None
                    };
                    let Some((base, bytes)) = pair else { return false };
                    let Some(&InstData::SymbolAddr { sym: Symbol::Data(did), offset }) = f.value_inst_data(base) else {
                        return false;
                    };
                    if let Some((prev_did, prev_off)) = sym_base {
                        if prev_did != did || prev_off != offset {
                            return false;
                        }
                    } else {
                        sym_base = Some((did, offset));
                    }
                    let d = decls.data(did);
                    offset >= 0
                        && d.linkage == Linkage::Local
                        && d.kind == DataKind::ReadOnly
                        && d.relocs.is_empty()
                        && bytes % (elem_bytes as u128) == 0
                        && bytes >= total
                        && (offset as u128).checked_add(bytes).is_some_and(|e| e <= d.bytes.len() as u128)
                        && bytes <= max_bytes
                });
                if all_ok && sym_base.is_some() {
                    return Some(CertKind::StaticRodata);
                }
            }
            None
        }
    }
}

/// Checks if `end_val` equals `ptr_base + x * elem_bytes` for ANY loop-invariant
/// `x` (or constant multiple of `elem_bytes`), certifying element-stride congruence
/// `(end_val - ptr_base) % elem_bytes == 0` mod `2^W` (Wave 27.2b).
fn match_any_ptr_stride_congruent(f: &Function, ptr_base: Value, elem_bytes: u32, end_val: Value) -> bool {
    if elem_bytes == 1 {
        return true;
    }
    let end_val = strip_nonnull(f, end_val);
    let Some(ei) = f.value_inst(end_val) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(ei) else {
        return false;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    let is_mult = |v: Value| -> bool {
        let v = f.resolve(v);
        if let Some((_, k)) = iconst_of(f, v) {
            return k % (elem_bytes as u128) == 0;
        }
        let Some(si) = f.value_inst(v) else { return false };
        match *f.inst(si) {
            InstData::Binary { op: BinaryOp::Ishl, args: [x, sh] } => {
                // Forge shifts mask by operand bit-width (`inst.rs:11`): normalize `k % bits`
                // so `ishl.i32 x, 32` (effective shift 0) never establishes alignment (P1-1).
                let bits = f.value_type(f.resolve(x)).bits() as u128;
                bits > 0 && iconst_of(f, sh).is_some_and(|(_, k)| (k % bits) >= elem_bytes.trailing_zeros() as u128)
            }
            InstData::Binary { op: BinaryOp::Imul, args: [x, y] } => {
                iconst_of(f, y).is_some_and(|(_, k)| k % (elem_bytes as u128) == 0)
                    || iconst_of(f, x).is_some_and(|(_, k)| k % (elem_bytes as u128) == 0)
            }
            _ => false,
        }
    };
    (strip_nonnull(f, a) == ptr_base && is_mult(b)) || (strip_nonnull(f, b) == ptr_base && is_mult(a))
}

/// Certifies that speculative reads over `[0 .. end)` / `[ptr_init .. end)` (`Forward`)
/// or `[0 .. start)` / `[lo .. ptr_init)` (`Reverse`) stay strictly within an immutable,
/// initialized, non-trapping object (Lean Wave 26 T1–T4, Wave 27 T1–T2).
///
/// A subslice certificate holds only where the returned
/// [`Footprint::checks`] do.
fn certify_footprint(
    f: &Function,
    cctx: CertCtx<'_>,
    dir: Direction,
    iv_kind: IvKind,
    ext_inits: &[Value],
    end_val: Option<Value>,
    elem_bytes: u32,
) -> Option<Footprint> {
    let decls = cctx.decls;
    let entry = f.entry_block()?;
    let entry_params = f.block_params(entry);
    let end_val_resolved = end_val.map(|v| f.resolve(v));
    let max_bytes: u128 = if f.ptr_32 { i32::MAX as u128 } else { i64::MAX as u128 };

    match (dir, iv_kind) {
        (Direction::Forward, IvKind::Index { base }) => {
            let end_val = end_val_resolved?;
            // Certificate A: `Function::ro_slices` `(ptr_p, len_p, slice_elem)` with `end_val <=u len_v`
            // (Lean W28 T1–T2) or subslice `base == ptr_v + k * elem_bytes` with `end_val <=u m - k` and
            // `m <=u len_v` (`subslice_simd_reads_in_backing`; `vec_pre` tests `k <=u m` and the order).
            for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                if slice_elem != elem_bytes {
                    continue;
                }
                let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                if base == ptr_v && proved_ule_val(f, end_val, len_v, 0) {
                    let all_zero = ext_inits.iter().all(|&v| is_const_zero(f, v));
                    return Footprint::whole(all_zero, CertKind::CallRoSlice);
                }
                if let Some(k) = extract_ptr_elem_count(f, ptr_v, elem_bytes, base)
                    && let Some(m) = match_subslice_count(f, end_val, len_v, k, 0)
                {
                    return Footprint::subslice(smallvec::smallvec![(k, m)]);
                }
            }
            // Certificate C: `Function::ro_slice_loads` `(sp, sl, slice_elem)` with `end_val <=u sl`
            // and a pure dominating path from the `&[T]` scalar-pair load to `header`
            // (Lean `wave29_lcp_scan_vec.lean`: `TwoStreamMismatchVec.ro_slice_loads_pure_path_sound`,
            // `all_loads_in_bounds`).
            let base_clean = strip_nonnull(f, base);
            for &(raw_sp, raw_sl, slice_elem) in &f.ro_slice_loads {
                let (sp, sl) = (f.resolve(raw_sp), f.resolve(raw_sl));
                if slice_elem == elem_bytes
                    && base_clean == sp
                    && proved_ule_val(f, end_val, sl, 0)
                    && ro_slice_load_valid_at(f, cctx, raw_sp, raw_sl)
                {
                    let all_zero = ext_inits.iter().all(|&v| is_const_zero(f, v));
                    return Footprint::whole(all_zero, CertKind::LoadRoSlice);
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
                        return Footprint::whole(all_zero, CertKind::StaticRodata);
                    }
                }
            }
            None
        }
        (Direction::Forward, IvKind::Pointer) => {
            let end_val = end_val_resolved?;
            // Certificate A: `Function::ro_slices` with every external init == `ptr_v`
            // (or subslice `ptr_v + k * elem_bytes`, for which `vec_pre` tests `k <=u m` and
            // `pre_iv <=u end_val`) and `end_val` within `[ptr_v .. ptr_v + len_v * E]`.
            for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                if slice_elem != elem_bytes {
                    continue;
                }
                let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                if let Some(m) = match_ptr_end(f, ptr_v, len_v, elem_bytes, end_val) {
                    if ext_inits.iter().all(|&v| strip_nonnull(f, v) == ptr_v) {
                        return Footprint::whole(true, CertKind::CallRoSlice);
                    }
                    let mut checks = SmallVec::new();
                    if ext_inits.iter().all(|&v| {
                        strip_nonnull(f, v) == ptr_v
                            || extract_ptr_elem_count(f, ptr_v, elem_bytes, v)
                                .map(|k| add_check(&mut checks, (k, m)))
                                .is_some()
                    }) {
                        return Footprint::subslice(checks);
                    }
                }
                if let Some(&first_init) = ext_inits.first() {
                    let p0 = strip_nonnull(f, first_init);
                    if ext_inits.iter().all(|&v| strip_nonnull(f, v) == p0)
                        && let Some(k) = extract_ptr_elem_count(f, ptr_v, elem_bytes, p0)
                        && let Some(PtrElemCount::Dyn(sub_len)) = extract_ptr_elem_count(f, p0, elem_bytes, end_val)
                        && let Some(m) = match_subslice_count(f, sub_len, len_v, k, 0)
                    {
                        return Footprint::subslice(smallvec::smallvec![(k, m)]);
                    }
                }
            }
            // Certificate C: `Function::ro_slice_loads` (Lean Wave 29 `ro_slice_loads_pure_path_sound`).
            for &(raw_sp, raw_sl, slice_elem) in &f.ro_slice_loads {
                let (sp, sl) = (f.resolve(raw_sp), f.resolve(raw_sl));
                if slice_elem == elem_bytes
                    && ext_inits.iter().all(|&v| strip_nonnull(f, v) == sp)
                    && match_ptr_end(f, sp, sl, elem_bytes, end_val).is_some()
                    && ro_slice_load_valid_at(f, cctx, raw_sp, raw_sl)
                {
                    return Footprint::whole(true, CertKind::LoadRoSlice);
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
                                return Footprint::whole(true, CertKind::StaticRodata);
                            }
                        }
                    }
                }
            }
            None
        }
        (Direction::Reverse, IvKind::Index { base }) => {
            // Reverse index loop `i` starts at `len` (every external init certified `<= len`)
            // and descends down to `end_val` (`0` or non-zero subslice lower bound `lo`).
            let end_is_zero = end_val_resolved.is_none_or(|ev| is_const_zero(f, ev));
            // Certificate A: `Function::ro_slices` `(ptr_p, len_p, slice_elem)` with all inits `<=u len_v`
            // (or subslice `base == ptr_v + k * elem_bytes` with all inits `<=u m - k`, `m <=u len_v`).
            for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                if slice_elem != elem_bytes {
                    continue;
                }
                let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                if base == ptr_v && ext_inits.iter().all(|&v| proved_ule_val(f, v, len_v, 0)) {
                    return Footprint::whole(end_is_zero, CertKind::CallRoSlice);
                }
                let mut checks = SmallVec::new();
                if let Some(k) = extract_ptr_elem_count(f, ptr_v, elem_bytes, base)
                    && ext_inits.iter().all(|&v| {
                        match_subslice_count(f, v, len_v, k, 0).map(|m| add_check(&mut checks, (k, m))).is_some()
                    })
                {
                    return Footprint::subslice(checks);
                }
            }
            if !end_is_zero {
                return None;
            }
            // Certificate B: local `ReadOnly` `DataDecl` + constant initial upper index `n`.
            if let Some(&InstData::SymbolAddr { sym: Symbol::Data(did), offset }) = f.value_inst_data(base) {
                let d = decls.data(did);
                if offset >= 0 && d.linkage == Linkage::Local && d.kind == DataKind::ReadOnly && d.relocs.is_empty() {
                    let all_ok = ext_inits.iter().all(|&v| {
                        iconst_of(f, v).is_some_and(|(_, n)| {
                            n.checked_mul(elem_bytes as u128).is_some_and(|total| {
                                (offset as u128).checked_add(total).is_some_and(|e| e <= d.bytes.len() as u128)
                                    && total <= max_bytes
                            })
                        })
                    });
                    if all_ok {
                        return Footprint::whole(true, CertKind::StaticRodata);
                    }
                }
            }
            None
        }
        (Direction::Reverse, IvKind::Pointer) => {
            let end_val = end_val_resolved?;
            // Reverse pointer loop: `end_val` is the inclusive lower bound (`base`), and every
            // external init is the exclusive end `base + len * elem_bytes` (Lean Wave 27 T2).
            let lo_clean = strip_nonnull(f, end_val);
            // Certificate A: `Function::ro_slices` (full slice or subslice `&s[k..]` / `&s[k..m]`).
            for &(ptr_p, len_p, slice_elem) in &f.ro_slices {
                if slice_elem != elem_bytes {
                    continue;
                }
                let Some(&ptr_v) = entry_params.get(ptr_p as usize) else { continue };
                let Some(&len_v) = entry_params.get(len_p as usize) else { continue };
                if lo_clean == ptr_v
                    && ext_inits.iter().all(|&v| match_ptr_end(f, ptr_v, len_v, elem_bytes, v).is_some())
                {
                    return Footprint::whole(true, CertKind::CallRoSlice);
                }
                // Here `k` alone decides where the reads stop, whatever proves
                // the init: a wrapped `k * E` puts `lo` before the slice.
                let mut checks = SmallVec::new();
                if let Some(k) = extract_ptr_elem_count(f, ptr_v, elem_bytes, lo_clean)
                    && ext_inits.iter().all(|&init| {
                        match_ptr_end(f, ptr_v, len_v, elem_bytes, init)
                            .or_else(|| match extract_ptr_elem_count(f, lo_clean, elem_bytes, init) {
                                Some(PtrElemCount::Dyn(sub_len)) => match_subslice_count(f, sub_len, len_v, k, 0),
                                _ => None,
                            })
                            .map(|m| add_check(&mut checks, (k, m)))
                            .is_some()
                    })
                {
                    return Footprint::subslice(checks);
                }
            }
            // Certificate B: local `ReadOnly` `DataDecl` with `lo == sym` and every init `== sym + N * elem`.
            if let Some(&InstData::SymbolAddr { sym: Symbol::Data(did), offset }) = f.value_inst_data(lo_clean) {
                let d = decls.data(did);
                if offset >= 0 && d.linkage == Linkage::Local && d.kind == DataKind::ReadOnly && d.relocs.is_empty() {
                    let all_ok = ext_inits.iter().all(|&init| {
                        let init_clean = strip_nonnull(f, init);
                        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(init_clean) else {
                            return false;
                        };
                        let (a, b) = (f.resolve(a), f.resolve(b));
                        let bytes = if strip_nonnull(f, a) == lo_clean {
                            iconst_of(f, b).map(|(_, k)| k)
                        } else if strip_nonnull(f, b) == lo_clean {
                            iconst_of(f, a).map(|(_, k)| k)
                        } else {
                            None
                        };
                        bytes.is_some_and(|total| {
                            total % (elem_bytes as u128) == 0
                                && (offset as u128).checked_add(total).is_some_and(|e| e <= d.bytes.len() as u128)
                                && total <= max_bytes
                        })
                    });
                    if all_ok {
                        return Footprint::whole(true, CertKind::StaticRodata);
                    }
                }
            }
            None
        }
    }
}

/// Checks if `val` is `expected_base ± step` (`1 <= step <= 64`, unwrapping `NonNull`).
/// Returns signed `step` (`> 0` for forward increment, `< 0` for reverse decrement).
fn match_step_const(f: &Function, val: Value, expected_base: Value, ptr_ty: Type) -> Option<i64> {
    let val = strip_nonnull(f, val);
    let inst = f.value_inst(val)?;
    let mask = if ptr_ty == Type::I32 { u32::MAX as u128 } else { u64::MAX as u128 };
    let decode_signed_add = |k: u128| -> Option<i64> {
        let k = k & mask;
        if (1..=64).contains(&k) {
            return Some(k as i64);
        }
        let neg = (mask.wrapping_sub(k)).wrapping_add(1) & mask;
        if (1..=64).contains(&neg) {
            return Some(-(neg as i64));
        }
        None
    };
    match *f.inst(inst) {
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let (a, b) = (strip_nonnull(f, a), strip_nonnull(f, b));
            if a == expected_base
                && let Some((ty, k)) = iconst_of(f, b)
                && ty == ptr_ty
            {
                return decode_signed_add(k);
            }
            if b == expected_base
                && let Some((ty, k)) = iconst_of(f, a)
                && ty == ptr_ty
            {
                return decode_signed_add(k);
            }
            None
        }
        InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
            let a = strip_nonnull(f, a);
            if a == expected_base
                && let Some((ty, k)) = iconst_of(f, b)
                && ty == ptr_ty
                && (1..=64).contains(&k)
            {
                return Some(-(k as i64));
            }
            None
        }
        _ => None,
    }
}

/// Parses a bound condition:
/// - `Forward`: continue when `cmp_val <u end` or `cmp_val != end`.
/// - `Reverse`: continue when `cmp_val >u lo` or `cmp_val != lo`, including direct
///   `brif cmp_val` (`cmp_val != 0`, returned as `bound_val = None`) after `instcombine`.
///
/// Returns `(bound_val, continue_on_true)`.
fn match_bound_cond(
    f: &Function,
    iblock: &[Block],
    loop_blocks: &[Block],
    cond: Value,
    cmp_val: Value,
    dir: Direction,
) -> Option<(Option<Value>, bool)> {
    let cond = f.resolve(cond);
    let cmp_clean = strip_nonnull(f, cmp_val);
    if dir == Direction::Reverse && strip_nonnull(f, cond) == cmp_clean {
        return Some((None, true));
    }
    let inst = f.value_inst(cond)?;
    let InstData::Icmp { cc, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a_raw, b_raw) = (f.resolve(a), f.resolve(b));
    let (a, b) = (strip_nonnull(f, a_raw), strip_nonnull(f, b_raw));
    let is_inv_or_const = |v: Value| is_loop_invariant(f, iblock, loop_blocks, v) || iconst_of(f, v).is_some();
    let (cc, bound_val) = if a == cmp_clean && is_inv_or_const(b_raw) {
        (cc, b_raw)
    } else if b == cmp_clean && is_inv_or_const(a_raw) {
        (swap_cc(cc), a_raw)
    } else {
        return None;
    };
    match (dir, cc) {
        (Direction::Forward, IntCC::Ult | IntCC::Ne) => Some((Some(bound_val), true)),
        (Direction::Forward, IntCC::Uge | IntCC::Eq) => Some((Some(bound_val), false)),
        (Direction::Reverse, IntCC::Ugt | IntCC::Ne) => Some((Some(bound_val), true)),
        (Direction::Reverse, IntCC::Ule | IntCC::Eq) => Some((Some(bound_val), false)),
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
        if lp.blocks.iter().any(|b| f.blocks[b.index()].cold) {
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
                        let neg_elem = -(ty.bytes() as i32);
                        if flags.contains(MemFlags::VOLATILE)
                            || (offset != 0 && offset != neg_elem)
                            || target.shape_for(ty).is_none()
                        {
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
        if impure || loads.is_empty() || loads.len() > 2 {
            continue;
        }
        // Choose primary load block (`load_blk`) in CFG entry order so `load_blk` matches
        // `header` (bottom-tested) or `header`'s in-loop successor (top-tested), regardless
        // of `lp.blocks` iteration order.
        if loads.len() == 2 {
            let h_body = f.terminator(header).and_then(|t| match *f.inst(t) {
                InstData::Brif { then_dest, else_dest, .. } => {
                    if lp.blocks.contains(&then_dest.block) && !lp.blocks.contains(&else_dest.block) {
                        Some(then_dest.block)
                    } else if lp.blocks.contains(&else_dest.block) && !lp.blocks.contains(&then_dest.block) {
                        Some(else_dest.block)
                    } else {
                        None
                    }
                }
                _ => None,
            });
            if loads[1].0 == header && loads[0].0 != header {
                loads.swap(0, 1);
            } else if let Some(hb) = h_body
                && loads[0].0 != header
                && loads[0].0 != hb
                && loads[1].0 == hb
            {
                loads.swap(0, 1);
            }
        }
        let (load_blk, mut load_inst) = loads[0];
        let InstData::Load { ty: load_ty, flags: mut load_flags, addr: load_addr, offset: load_offset } =
            *f.inst(load_inst)
        else {
            continue;
        };
        let mut load_val = f.first_result(load_inst);
        let elem_bytes = load_ty.bytes();
        let Some(vec_shape) = target.shape_for(load_ty) else { continue };
        let mut second_raw = if loads.len() == 2 {
            let (b2, i2) = loads[1];
            let InstData::Load { ty: ty2, flags: flags2, addr: addr2, offset: off2 } = *f.inst(i2) else {
                continue;
            };
            if ty2 != load_ty {
                continue;
            }
            Some((b2, i2, f.first_result(i2), flags2, addr2, off2))
        } else {
            None
        };

        // Classify loop CFG into Shape 1A (`HeaderBody` / short-circuit chain),
        // Shape 1B (`HeaderBodyLatch` / short-circuit chain + latch),
        // or Shape 2 (`BodyLatch`).
        let Some(h_term) = f.terminator(header) else { continue };
        let InstData::Brif { cond: h_cond, then_dest: h_then, else_dest: h_else } = *f.inst(h_term) else {
            continue;
        };

        // Chain of `(pred_cond, trigger_on_true)` across short-circuit predicate blocks,
        // plus whether the chain is a conjunction (`&&`, all must hold to hit `found_exit`)
        // vs disjunction (`||`, any triggers `found_exit`).
        let mut pred_chain: SmallVec<[(Value, bool); 6]> = SmallVec::new();
        let mut chain_is_and = false;
        let (
            shape_kind,
            found_pred_blk,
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
            // Try OR-chain first: every block exits to the SAME `found_exit` with identical args.
            let mut cur_blk = body_blk;
            let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
            visited.push(header);
            let mut common_found: Option<(Block, usize, SmallVec<[Value; 8]>)> = None;
            let mut end_target = Block::INVALID;
            let mut last_found_pred = body_blk;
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
                last_found_pred = cur_blk;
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
            // Fallback: AND-chain (`b != ' ' && b != '\t' && ... -> found_exit`):
            // every step branches to `latch` (a pure `Jump header` block) on miss, and
            // the final step branches out to `found_exit` when all checks pass.
            if !chain_ok && latch != header && matches!(f.inst(back_term), InstData::Jump { .. }) {
                pred_chain.clear();
                visited.clear();
                visited.push(header);
                visited.push(latch);
                let mut cur = body_blk;
                let mut final_found: Option<(Block, usize, SmallVec<[Value; 8]>)> = None;
                let mut and_ok = false;
                for _ in 0..6 {
                    if visited.contains(&cur) {
                        break;
                    }
                    visited.push(cur);
                    let Some(ct) = f.terminator(cur) else { break };
                    let InstData::Brif { cond: b_cond, then_dest: b_then, else_dest: b_else } = *f.inst(ct) else {
                        break;
                    };
                    let (cont_on_true, next_bc, next_idx) = if b_then.block == latch && b_then.args.is_empty() {
                        (false, b_else, 1usize)
                    } else if b_else.block == latch && b_else.args.is_empty() {
                        (true, b_then, 0usize)
                    } else {
                        break;
                    };
                    pred_chain.push((b_cond, cont_on_true));
                    if !lp.blocks.contains(&next_bc.block) {
                        let f_args: SmallVec<[Value; 8]> = f.list(next_bc.args).iter().map(|&v| f.resolve(v)).collect();
                        final_found = Some((next_bc.block, next_idx, f_args));
                        last_found_pred = cur;
                        and_ok = visited.len() == lp.blocks.len();
                        break;
                    }
                    if cfg.preds(next_bc.block) != [cur] {
                        break;
                    }
                    cur = next_bc.block;
                }
                if and_ok && let Some(ff) = final_found {
                    common_found = Some(ff);
                    end_target = latch;
                    chain_is_and = true;
                    chain_ok = true;
                }
            }
            if !chain_ok {
                continue;
            }
            let (f_exit, f_idx, f_args) = common_found.unwrap();
            let sk = if end_target == header { LoopShape::HeaderBody } else { LoopShape::HeaderBodyLatch };
            (
                sk,
                last_found_pred,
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
        } else if latch != header {
            // Shape 2: rotated bottom-tested loop (`header` = start of body, `latch` checks bound).
            // Supports single-block body, short-circuit OR-chain, AND short-circuit AND-chain!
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
            // Try OR-chain (includes single-block `header -> found | latch`).
            let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
            visited.push(latch);
            let mut cur = header;
            let mut common_found: Option<(Block, usize, SmallVec<[Value; 8]>)> = None;
            let mut last_found_pred = header;
            let mut chain_ok = false;
            for _ in 0..6 {
                if visited.contains(&cur) {
                    break;
                }
                visited.push(cur);
                let Some(ct) = f.terminator(cur) else { break };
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
                last_found_pred = cur;
                pred_chain.push((b_cond, f_on_true));
                if next_blk == latch {
                    chain_ok = cfg.preds(latch) == [cur] && visited.len() == lp.blocks.len();
                    break;
                }
                if cfg.preds(next_blk) != [cur] {
                    break;
                }
                cur = next_blk;
            }
            // Fallback: rotated AND-chain (`header -> ... -> found_exit`, all misses jump to `latch`).
            if !chain_ok {
                pred_chain.clear();
                visited.clear();
                visited.push(latch);
                let mut cur2 = header;
                let mut final_found: Option<(Block, usize, SmallVec<[Value; 8]>)> = None;
                let mut and_ok = false;
                for _ in 0..6 {
                    if visited.contains(&cur2) {
                        break;
                    }
                    visited.push(cur2);
                    let Some(ct) = f.terminator(cur2) else { break };
                    let InstData::Brif { cond: b_cond, then_dest: b_then, else_dest: b_else } = *f.inst(ct) else {
                        break;
                    };
                    let (cont_on_true, next_bc, next_idx) = if b_then.block == latch && b_then.args.is_empty() {
                        (false, b_else, 1usize)
                    } else if b_else.block == latch && b_else.args.is_empty() {
                        (true, b_then, 0usize)
                    } else {
                        break;
                    };
                    pred_chain.push((b_cond, cont_on_true));
                    if !lp.blocks.contains(&next_bc.block) {
                        let f_args: SmallVec<[Value; 8]> = f.list(next_bc.args).iter().map(|&v| f.resolve(v)).collect();
                        final_found = Some((next_bc.block, next_idx, f_args));
                        last_found_pred = cur2;
                        and_ok = visited.len() == lp.blocks.len();
                        break;
                    }
                    if cfg.preds(next_bc.block) != [cur2] {
                        break;
                    }
                    cur2 = next_bc.block;
                }
                if and_ok && let Some(ff) = final_found {
                    common_found = Some(ff);
                    chain_is_and = true;
                    chain_ok = true;
                }
            }
            if !chain_ok {
                continue;
            }
            let (f_exit, f_idx, f_args) = common_found.unwrap();
            (
                LoopShape::BodyLatch,
                last_found_pred,
                l_cond,
                cont_on_true,
                f_exit,
                f_idx,
                f_args,
                nf_bc.block,
                nf_idx,
                f.list(nf_bc.args).iter().map(|&v| f.resolve(v)).collect::<SmallVec<[Value; 4]>>(),
                pred_chain.len(),
            )
        } else {
            continue;
        };

        // Match primary IV (and optional companion IV) stepping by signed constant `±step`.
        let mut steps: SmallVec<[i64; 2]> = SmallVec::new();
        let mut all_affine = true;
        for (idx, &pv) in header_params.iter().enumerate() {
            if let Some(st) = match_step_const(f, back_args[idx], pv, ptr_ty) {
                steps.push(st);
            } else {
                all_affine = false;
                break;
            }
        }
        if !all_affine {
            continue;
        }

        // Identify which header param is the primary bound-tested IV (Forward or Reverse).
        // If two pointer loads exist and `loads[1]` is the one addressed by the bound-tested
        // primary IV, swap `(load_a, load_b)` so `load_a` always tracks the primary IV.
        let mut primary: Option<(usize, Direction, IvKind, Option<Value>, bool)> = None;
        for (idx, &pv) in header_params.iter().enumerate() {
            let dir = if steps[idx] > 0 { Direction::Forward } else { Direction::Reverse };
            let cmp_val = if shape_kind == LoopShape::BodyLatch { back_args[idx] } else { pv };
            let Some((end_val, cond_cont_on_true)) = match_bound_cond(f, &iblock, &lp.blocks, bound_cond, cmp_val, dir) else {
                continue;
            };
            if cond_cont_on_true != bound_continue_on_true {
                continue;
            }
            let addr_iv = match dir {
                Direction::Forward => pv,
                // Reverse search uses pre-decrement semantics: `i_dec = i - 1; load(base + i_dec * elem)`.
                Direction::Reverse => back_args[idx],
            };
            if load_offset == 0
                && steps[idx].unsigned_abs() == 1
                && let Some(base) = match_index_addr(f, &iblock, &lp.blocks, addr_iv, elem_bytes, load_addr)
            {
                primary = Some((idx, dir, IvKind::Index { base }, end_val, false));
                break;
            }
            if steps[idx].unsigned_abs() == u64::from(elem_bytes) {
                let ptr_match = |addr: Value, off: i32| {
                    if off == 0 {
                        strip_nonnull(f, addr) == strip_nonnull(f, addr_iv)
                    } else {
                        dir == Direction::Reverse
                            && off == -(elem_bytes as i32)
                            && strip_nonnull(f, addr) == strip_nonnull(f, pv)
                    }
                };
                if ptr_match(load_addr, load_offset) {
                    primary = Some((idx, dir, IvKind::Pointer, end_val, false));
                    break;
                }
                if let Some((_, _, _, _, addr2, off2)) = second_raw
                    && ptr_match(addr2, off2)
                {
                    primary = Some((idx, dir, IvKind::Pointer, end_val, true));
                    break;
                }
            }
        }
        let Some((iv_param_idx, dir, iv_kind, end_val, swap_loads)) = primary else { continue };
        if swap_loads && let Some((_b2, i2, val2, flags2, _addr2, _off2)) = second_raw {
            second_raw = Some((load_blk, load_inst, load_val, load_flags, load_addr, load_offset));
            load_inst = i2;
            load_val = val2;
            load_flags = flags2;
        }
        let iv_val = header_params[iv_param_idx];
        let iv_next = back_args[iv_param_idx];
        let iv_step = steps[iv_param_idx].unsigned_abs();

        let comp = if header_params.len() == 2 {
            let c_idx = 1 - iv_param_idx;
            let c_abs = steps[c_idx].unsigned_abs();
            if c_abs != 1 && c_abs != u64::from(elem_bytes) {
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

        // Certify speculative read footprint for load A (Lean Wave 26 T1–T4, Wave 27 T1–T2, Wave 28 T1–T5, Wave 29).
        let ext_inits: SmallVec<[Value; 4]> = ext_edges
            .iter()
            .map(|&(t, e_idx)| f.resolve(f.list(edge(f, t, e_idx).args)[iv_param_idx]))
            .collect();
        let ext_preds: SmallVec<[Block; 4]> = ext_edges.iter().map(|&(t, _)| iblock[t.index()]).collect();
        let cctx = CertCtx {
            decls: cx.decls,
            header,
            loop_blocks: &lp.blocks,
            ext_preds: &ext_preds,
            cfg,
            dt,
            iblock: &iblock,
        };
        let Some(Footprint { ordered: known_start_le_end, cert_kind, checks: mut subslice_checks }) =
            certify_footprint(f, cctx, dir, iv_kind, &ext_inits, end_val, elem_bytes)
        else {
            continue;
        };

        // Match & independently certify optional second lockstep load (`LoadB`, Wave 28.1).
        let second = if let Some((_b2, i2, val2, flags2, addr2, off2)) = second_raw {
            let addr_iv = match dir {
                Direction::Forward => iv_val,
                Direction::Reverse => iv_next,
            };
            match iv_kind {
                IvKind::Index { .. } => {
                    if off2 != 0 {
                        continue;
                    }
                    let Some(base2) = match_index_addr(f, &iblock, &lp.blocks, addr_iv, elem_bytes, addr2) else {
                        continue;
                    };
                    let Some(cert2) =
                        certify_footprint(f, cctx, dir, IvKind::Index { base: base2 }, &ext_inits, end_val, elem_bytes)
                    else {
                        continue;
                    };
                    cert2.checks.iter().for_each(|&c| add_check(&mut subslice_checks, c));
                    Some(SecondLoad {
                        inst: i2,
                        val: val2,
                        flags: flags2,
                        index_base: Some(base2),
                        cert_kind: Some(cert2.cert_kind),
                    })
                }
                IvKind::Pointer => {
                    // Pointer-mode 2-input requires a companion pointer IV stepping by the exact
                    // same signed `±elem_bytes` AND certified for the exact same element count (Lean T5).
                    let Some(ref c) = comp else { continue };
                    let expected_step = if dir == Direction::Forward { elem_bytes as i64 } else { -(elem_bytes as i64) };
                    if c.step != expected_step {
                        continue;
                    }
                    let c_addr_iv = match dir {
                        Direction::Forward => c.param_val,
                        Direction::Reverse => c.next_val,
                    };
                    let ptr2_ok = if off2 == 0 {
                        strip_nonnull(f, addr2) == strip_nonnull(f, c_addr_iv)
                    } else {
                        dir == Direction::Reverse
                            && off2 == -(elem_bytes as i32)
                            && strip_nonnull(f, addr2) == strip_nonnull(f, c.param_val)
                    };
                    if !ptr2_ok {
                        continue;
                    }
                    // Extract exact element count traversed by primary pointer IV `p1`.
                    let Some(ev) = end_val else { continue };
                    let count = match dir {
                        Direction::Forward => {
                            let first_p1 = strip_nonnull(f, ext_inits[0]);
                            if !ext_inits.iter().all(|&v| strip_nonnull(f, v) == first_p1) {
                                continue;
                            }
                            let Some(cnt) = extract_ptr_elem_count(f, first_p1, elem_bytes, ev) else {
                                continue;
                            };
                            cnt
                        }
                        Direction::Reverse => {
                            let lo1 = strip_nonnull(f, ev);
                            let Some(cnt0) = extract_ptr_elem_count(f, lo1, elem_bytes, ext_inits[0]) else {
                                continue;
                            };
                            if !ext_inits
                                .iter()
                                .all(|&v| extract_ptr_elem_count(f, lo1, elem_bytes, v) == Some(cnt0))
                            {
                                continue;
                            }
                            cnt0
                        }
                    };
                    let comp_inits: SmallVec<[Value; 4]> = ext_edges
                        .iter()
                        .map(|&(t, e_idx)| f.resolve(f.list(edge(f, t, e_idx).args)[c.param_idx]))
                        .collect();
                    let Some(cert2) = certify_companion_ptr(f, cctx, dir, &comp_inits, count, elem_bytes) else {
                        continue;
                    };
                    Some(SecondLoad {
                        inst: i2,
                        val: val2,
                        flags: flags2,
                        index_base: None,
                        cert_kind: Some(cert2),
                    })
                }
            }
        } else {
            None
        };
        if !checks_available(f, &iblock, dt, header, &subslice_checks) {
            continue;
        }

        // Match pure vectorizable predicate tree (single block, OR-chain, or AND-chain).
        let mc = PredMatchCtx {
            f,
            iblock: &iblock,
            loop_blocks: &lp.blocks,
            load_val,
            load_b_val: second.map(|s| s.val),
            elem_ty: load_ty,
            target,
        };
        let (pred, found_on_true) = if pred_chain.len() == 1 {
            let (pc, fot) = pred_chain[0];
            let Some(p) = match_top_pred_expr(mc, pc, 0) else { continue };
            (p, fot)
        } else {
            let mut acc: Option<PredExpr> = None;
            let mut ok = true;
            for &(pc, fot) in &pred_chain {
                let Some(mut p) = match_top_pred_expr(mc, pc, 0) else {
                    ok = false;
                    break;
                };
                if !fot {
                    p = PredExpr::Not(Box::new(p));
                }
                acc = Some(match acc {
                    None => p,
                    Some(prev) if chain_is_and => PredExpr::And(Box::new(prev), Box::new(p)),
                    Some(prev) => PredExpr::Or(Box::new(prev), Box::new(p)),
                });
            }
            if !ok {
                continue;
            }
            (acc.unwrap(), true)
        };

        // Check ALL loop-defined values for external uses & exact exit reconstruction (Lean W26 T11, W28 T7–T8b).
        let reconstructible = |v: Value| -> bool {
            let v = f.resolve(v);
            v == iv_val
                || v == iv_next
                || v == load_val
                || second.is_some_and(|s| v == s.val)
                || comp.as_ref().is_some_and(|c| v == c.param_val || v == c.next_val)
                || iconst_of(f, v).is_some()
                || fconst_of(f, v).is_some()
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
                    || Some(v) == end_val
                    || comp.as_ref().is_some_and(|c| v == c.next_val)
                    || iconst_of(f, v).is_some()
                    || fconst_of(f, v).is_some()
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

        let mut promote_to_found: SmallVec<[Value; 4]> = SmallVec::new();
        let mut ext_ok = true;
        let found_unique_pred = (chain_len == 1 || chain_is_and) && cfg.preds(found_exit) == [found_pred_blk];
        let found_shared_header_pred = shape_kind != LoopShape::BodyLatch
            && found_exit == not_found_exit
            && (chain_len == 1 || chain_is_and)
            && header != found_pred_blk
            && cfg.preds(found_exit).len() == 2
            && cfg.preds(found_exit).contains(&header)
            && cfg.preds(found_exit).contains(&found_pred_blk);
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
            // When `found_exit == not_found_exit` has ONLY `{header, found_pred_blk}` as predecessors,
            // header-defined IV params (`iv_val`, `comp.param_val`) can be promoted to `found_exit`
            // block params by appending to both `found_pred_blk -> found_exit` and `header -> not_found_exit`.
            let is_header_iv = dv == iv_val || comp.as_ref().is_some_and(|c| dv == c.param_val);
            if found_shared_header_pred
                && is_header_iv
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
            dir,
            shape_kind,
            header,
            found_pred_blk,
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
            subslice_checks,
            cert_kind,
            comp,
            load_inst,
            load_val,
            load_ty,
            load_flags,
            second,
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
    } else if let Some((ty, bits)) = fconst_of(f, scalar) {
        let (ci, cv) = make1(f, InstData::Fconst { ty, bits }, ty);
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
    ec: PredEmitCtx,
    expr: &ValExpr,
) -> Value {
    let PredEmitCtx { pre_blk, body_blk, shape, vec_load, vec_load_b, loc_from, .. } = ec;
    match expr {
        ValExpr::LoadA => vec_load,
        ValExpr::LoadB => vec_load_b.expect("LoadB emitted without second vector load"),
        ValExpr::Inv(v) => emit_splat_val(f, pre_blk, shape, *v, loc_from),
        ValExpr::Zero => {
            let (ci, cv) = make_const(f, shape.lane_ty(), 0).unwrap();
            f.copy_loc(loc_from, ci);
            f.append_inst(pre_blk, ci);
            let (si, sv) = make1(f, InstData::Splat { shape, arg: cv }, shape.vec_type());
            f.copy_loc(loc_from, si);
            f.append_inst(pre_blk, si);
            sv
        }
        ValExpr::Bin { op, lhs, rhs } => {
            let lv = emit_val_expr(f, ec, lhs);
            let rv = emit_val_expr(f, ec, rhs);
            let (bi, bv) = make1(f, InstData::VBinary { op: *op, shape, args: [lv, rv] }, shape.vec_type());
            f.copy_loc(loc_from, bi);
            f.append_inst(body_blk, bi);
            bv
        }
    }
}

fn emit_all_ones(f: &mut Function, pre_blk: Block, shape: VecShape, loc_from: Inst) -> Value {
    let int_shape = shape.as_int();
    let lane_ty = int_shape.lane_ty();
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
    emit_splat_val(f, pre_blk, int_shape, cv, loc_from)
}

#[derive(Copy, Clone)]
struct PredEmitCtx {
    pre_blk: Block,
    body_blk: Block,
    shape: VecShape,
    vec_load: Value,
    vec_load_b: Option<Value>,
    loc_from: Inst,
    target: SearchTarget,
}

/// Evaluates a constant-only `LoadA` byte `ValExpr` for byte `b`.
fn eval_const_byte_val(f: &Function, e: &ValExpr, b: u8) -> Option<u8> {
    match e {
        ValExpr::LoadA => Some(b),
        ValExpr::LoadB => None,
        ValExpr::Zero => Some(0),
        ValExpr::Inv(v) => iconst_of(f, *v).map(|(_, k)| k as u8),
        ValExpr::Bin { op, lhs, rhs } => {
            let l = eval_const_byte_val(f, lhs, b)?;
            let r = eval_const_byte_val(f, rhs, b)?;
            Some(match op {
                BinaryOp::Band => l & r,
                BinaryOp::Bor => l | r,
                BinaryOp::Bxor => l ^ r,
                BinaryOp::Iadd => l.wrapping_add(r),
                BinaryOp::Isub => l.wrapping_sub(r),
                BinaryOp::Ishl => l.wrapping_shl((r & 7) as u32),
                BinaryOp::Ushr => l.wrapping_shr((r & 7) as u32),
                _ => return None,
            })
        }
    }
}

/// Evaluates a constant-only `LoadA` byte `PredExpr` for byte `b` and counts
/// its `Cmp` leaves (returning `None` if it uses `LoadB`, `FCmp`, or any runtime invariant).
fn eval_const_byte_pred(f: &Function, pred: &PredExpr, b: u8, eq_leaves: &mut usize) -> Option<bool> {
    match pred {
        PredExpr::FCmp { .. } => None,
        PredExpr::Cmp { cc, lhs, rhs } => {
            if matches!(cc, IntCC::Eq | IntCC::Ne) {
                *eq_leaves += 1;
            }
            let l = eval_const_byte_val(f, lhs, b)?;
            let r = eval_const_byte_val(f, rhs, b)?;
            Some(match cc {
                IntCC::Eq => l == r,
                IntCC::Ne => l != r,
                IntCC::Ult => l < r,
                IntCC::Ule => l <= r,
                IntCC::Ugt => l > r,
                IntCC::Uge => l >= r,
                IntCC::Slt => (l as i8) < (r as i8),
                IntCC::Sle => (l as i8) <= (r as i8),
                IntCC::Sgt => (l as i8) > (r as i8),
                IntCC::Sge => (l as i8) >= (r as i8),
            })
        }
        PredExpr::And(a, c) => Some(eval_const_byte_pred(f, a, b, eq_leaves)? && eval_const_byte_pred(f, c, b, eq_leaves)?),
        PredExpr::Or(a, c) => Some(eval_const_byte_pred(f, a, b, eq_leaves)? || eval_const_byte_pred(f, c, b, eq_leaves)?),
        PredExpr::Xor(a, c) => Some(eval_const_byte_pred(f, a, b, eq_leaves)? ^ eval_const_byte_pred(f, c, b, eq_leaves)?),
        PredExpr::Not(inner) => Some(!eval_const_byte_pred(f, inner, b, eq_leaves)?),
    }
}

fn emit_lut_vec(f: &mut Function, pre_blk: Block, shape: VecShape, bytes: [u8; 16], loc_from: Inst) -> Value {
    let w0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let w1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let (ci, cv) = make1(f, InstData::Vconst { bits: [w0, w1] }, Type::V128);
    f.copy_loc(loc_from, ci);
    f.append_inst(pre_blk, ci);
    if shape == VecShape::I8x32 {
        let (ki, kv) = make1(f, InstData::VConcat { args: [cv, cv] }, Type::V256);
        f.copy_loc(loc_from, ki);
        f.append_inst(pre_blk, ki);
        kv
    } else {
        cv
    }
}

/// Emits the 6-op `vpshufb`/`tbl` two-nibble `Swizzle` LUT when `pred` on `I8x16`/`I8x32`
/// depends only on `LoadA` with `>= 3` byte equality leaves and `S` (or `!S`) touches `<= 8`
/// distinct high nibbles (Lean Wave 32 `nibble_lut_exact_general`).
/// Gated off on Wasm32 because `VBinary(Ushr, I8x16)` does not lower in `forge-wasm`.
fn try_emit_nibble_lut(f: &mut Function, ec: PredEmitCtx, pred: &PredExpr, invert: bool) -> Option<Value> {
    let PredEmitCtx { pre_blk, body_blk, shape, vec_load, loc_from, target, .. } = ec;
    if target.wasm_simd || !matches!(shape, VecShape::I8x16 | VecShape::I8x32) {
        return None;
    }
    let mut eq_leaves = 0usize;
    let b0 = eval_const_byte_pred(f, pred, 0, &mut eq_leaves)? ^ invert;
    if eq_leaves < 3 {
        return None;
    }
    let mut table = [false; 256];
    table[0] = b0;
    let mut hi_mask_pos = if b0 { 1u16 } else { 0u16 };
    let mut hi_mask_neg = if b0 { 0u16 } else { 1u16 };
    for (b, slot_val) in table.iter_mut().enumerate().skip(1) {
        let mut dummy = 0usize;
        let hit = eval_const_byte_pred(f, pred, b as u8, &mut dummy)? ^ invert;
        *slot_val = hit;
        if hit {
            hi_mask_pos |= 1u16 << (b >> 4);
        } else {
            hi_mask_neg |= 1u16 << (b >> 4);
        }
    }
    let (target_val, hi_mask, negate_result) = if hi_mask_pos.count_ones() <= 8 {
        (true, hi_mask_pos, false)
    } else if hi_mask_neg.count_ones() <= 8 {
        (false, hi_mask_neg, true)
    } else {
        return None;
    };
    let mut slot: [Option<u8>; 16] = [None; 16];
    let mut next_bit = 0u8;
    for (h, s) in slot.iter_mut().enumerate() {
        if (hi_mask & (1u16 << h)) != 0 {
            *s = Some(next_bit);
            next_bit += 1;
        }
    }
    let mut hi_lut = [0u8; 16];
    let mut lo_lut = [0u8; 16];
    for h in 0..16usize {
        if let Some(j) = slot[h] {
            hi_lut[h] = 1u8 << j;
            for l in 0..16usize {
                if table[(h << 4) | l] == target_val {
                    lo_lut[l] |= 1u8 << j;
                }
            }
        }
    }
    let vty = shape.vec_type();
    let lo_lut_v = emit_lut_vec(f, pre_blk, shape, lo_lut, loc_from);
    let hi_lut_v = emit_lut_vec(f, pre_blk, shape, hi_lut, loc_from);
    let (c0f_i, c0f_v) = make_const(f, Type::I8, 0x0f).unwrap();
    let (c4_i, c4_v) = make_const(f, Type::I8, 4).unwrap();
    let (c0_i, c0_v) = make_const(f, Type::I8, 0).unwrap();
    for ci in [c0f_i, c4_i, c0_i] {
        f.copy_loc(loc_from, ci);
        f.append_inst(pre_blk, ci);
    }
    let mask_0f = emit_splat_val(f, pre_blk, shape, c0f_v, loc_from);
    let sh_4 = emit_splat_val(f, pre_blk, shape, c4_v, loc_from);
    let zero_v = emit_splat_val(f, pre_blk, shape, c0_v, loc_from);

    let (i1, lo_idx) = make1(f, InstData::VBinary { op: BinaryOp::Band, shape, args: [vec_load, mask_0f] }, vty);
    let (i2, hi_idx) = make1(f, InstData::VBinary { op: BinaryOp::Ushr, shape, args: [vec_load, sh_4] }, vty);
    let (i3, lo_hit) = make1(f, InstData::VBinary { op: BinaryOp::Swizzle, shape, args: [lo_lut_v, lo_idx] }, vty);
    let (i4, hi_hit) = make1(f, InstData::VBinary { op: BinaryOp::Swizzle, shape, args: [hi_lut_v, hi_idx] }, vty);
    let (i5, both) = make1(f, InstData::VBinary { op: BinaryOp::Band, shape, args: [lo_hit, hi_hit] }, vty);
    let cmp_cc = if negate_result { IntCC::Eq } else { IntCC::Ne };
    let (i6, mask) = make1(f, InstData::VIcmp { cc: cmp_cc, shape, args: [both, zero_v] }, vty);
    for inst in [i1, i2, i3, i4, i5, i6] {
        f.copy_loc(loc_from, inst);
        f.append_inst(body_blk, inst);
    }
    Some(mask)
}

fn emit_pred_root(f: &mut Function, ec: PredEmitCtx, pred: &PredExpr, invert: bool) -> Value {
    if let Some(mask) = try_emit_nibble_lut(f, ec, pred, invert) {
        return mask;
    }
    emit_pred_expr(f, ec, pred, invert)
}

fn emit_pred_expr(f: &mut Function, ec: PredEmitCtx, pred: &PredExpr, invert: bool) -> Value {
    let PredEmitCtx { pre_blk, body_blk, shape, loc_from, .. } = ec;
    let mask_shape = shape.as_int();
    match pred {
        PredExpr::Cmp { cc, lhs, rhs } => {
            let eff_cc = if invert { invert_cc(*cc) } else { *cc };
            let lv = emit_val_expr(f, ec, lhs);
            let rv = emit_val_expr(f, ec, rhs);
            let (ci, cv) = make1(f, InstData::VIcmp { cc: eff_cc, shape, args: [lv, rv] }, shape.vec_type());
            f.copy_loc(loc_from, ci);
            f.append_inst(body_blk, ci);
            cv
        }
        PredExpr::FCmp { cc, lhs, rhs } => {
            let lv = emit_val_expr(f, ec, lhs);
            let rv = emit_val_expr(f, ec, rhs);
            // Only `Eq <-> Ne` and `Ord <-> Uno` are exact IEEE-754 negations;
            // `Lt|Le|Gt|Ge` MUST invert via XOR with all-ones to preserve NaN semantics
            // (Lean Wave 32 `float_negation_nan_counterexample`, `float_xor_allones_invert_exact`).
            let (eff_cc, need_xor) = if !invert {
                (*cc, false)
            } else {
                match *cc {
                    FloatCC::Eq => (FloatCC::Ne, false),
                    FloatCC::Ne => (FloatCC::Eq, false),
                    FloatCC::Ord => (FloatCC::Uno, false),
                    FloatCC::Uno => (FloatCC::Ord, false),
                    FloatCC::Lt | FloatCC::Le | FloatCC::Gt | FloatCC::Ge => (*cc, true),
                }
            };
            let (ci, cv) = make1(f, InstData::VFcmp { cc: eff_cc, shape, args: [lv, rv] }, shape.vec_type());
            f.copy_loc(loc_from, ci);
            f.append_inst(body_blk, ci);
            if need_xor {
                let ones = emit_all_ones(f, pre_blk, mask_shape, loc_from);
                let (ni, nv) = make1(
                    f,
                    InstData::VBinary { op: BinaryOp::Bxor, shape: mask_shape, args: [cv, ones] },
                    shape.vec_type(),
                );
                f.copy_loc(loc_from, ni);
                f.append_inst(body_blk, ni);
                nv
            } else {
                cv
            }
        }
        PredExpr::Not(inner) => emit_pred_expr(f, ec, inner, !invert),
        PredExpr::And(a, b) => {
            let av = emit_pred_expr(f, ec, a, false);
            let bv = emit_pred_expr(f, ec, b, false);
            let (mi, mv) = make1(f, InstData::VBinary { op: BinaryOp::Band, shape: mask_shape, args: [av, bv] }, shape.vec_type());
            f.copy_loc(loc_from, mi);
            f.append_inst(body_blk, mi);
            if invert {
                let ones = emit_all_ones(f, pre_blk, mask_shape, loc_from);
                let (ni, nv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape: mask_shape, args: [mv, ones] }, shape.vec_type());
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
            let (mi, mv) = make1(f, InstData::VBinary { op: BinaryOp::Bor, shape: mask_shape, args: [av, bv] }, shape.vec_type());
            f.copy_loc(loc_from, mi);
            f.append_inst(body_blk, mi);
            if invert {
                let ones = emit_all_ones(f, pre_blk, mask_shape, loc_from);
                let (ni, nv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape: mask_shape, args: [mv, ones] }, shape.vec_type());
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
            let (mi, mv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape: mask_shape, args: [av, bv] }, shape.vec_type());
            f.copy_loc(loc_from, mi);
            f.append_inst(body_blk, mi);
            if invert {
                let ones = emit_all_ones(f, pre_blk, mask_shape, loc_from);
                let (ni, nv) = make1(f, InstData::VBinary { op: BinaryOp::Bxor, shape: mask_shape, args: [mv, ones] }, shape.vec_type());
                f.copy_loc(loc_from, ni);
                f.append_inst(body_blk, ni);
                nv
            } else {
                mv
            }
        }
    }
}

/// Returns `true` if `pred` (under `invert`) evaluates to a top-level `VIcmp::Ne`
/// comparison, which on x86-64/Wasm (`!target.use_umax_i8x16`) lowers faster as
/// `VIcmp::Eq` + `VBitmask` + `icmp ne eq_bm, all_lanes` in the hot loop and
/// `bxor eq_bm, all_lanes` only in the cold `vec_hit` block
/// (Lean `wave29_lcp_scan_vec.lean`: `TwoStreamMismatchVec.eq_mask_complement_exact`).
fn is_top_level_ne(pred: &PredExpr, invert: bool) -> bool {
    match pred {
        PredExpr::Cmp { cc, .. } => {
            let eff_cc = if invert { invert_cc(*cc) } else { *cc };
            eff_cc == IntCC::Ne
        }
        PredExpr::Not(inner) => is_top_level_ne(inner, !invert),
        _ => false,
    }
}

/// Redirects every outgoing edge of `term` targeting `from` to `to` through
/// `util::edge_mut` (which clones shared switch tables via `util::switch_mut`).
fn redirect_edges_to(f: &mut Function, term: Inst, from: Block, to: Block) {
    let ne = num_edges(f, term);
    for e in 0..ne {
        if edge(f, term, e).block == from {
            edge_mut(f, term, e).block = to;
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
        let body_term = f.terminator(plan.found_pred_blk).unwrap();
        let mut cur_args: SmallVec<[Value; 8]> =
            f.list(edge(f, body_term, plan.found_edge_idx).args).iter().copied().collect();
        for &(dv, _) in &new_params {
            cur_args.push(dv);
        }
        let new_list = f.make_list(&cur_args);
        edge_mut(f, body_term, plan.found_edge_idx).args = new_list;
        if plan.found_exit == plan.not_found_exit && plan.shape_kind != LoopShape::BodyLatch {
            let header_term = f.terminator(plan.header).unwrap();
            let mut nf_args: SmallVec<[Value; 8]> =
                f.list(edge(f, header_term, plan.not_found_edge_idx).args).iter().copied().collect();
            for &(dv, _) in &new_params {
                nf_args.push(dv);
            }
            let new_nf_list = f.make_list(&nf_args);
            edge_mut(f, header_term, plan.not_found_edge_idx).args = new_nf_list;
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
        redirect_edges_to(f, t, plan.header, vec_pre);
    }

    // Build `vec_pre` constant `chunk_step = VL * iv_step`.
    let (step_ci, step_cv) = make_const(f, ptr_ty, chunk_step as u128).unwrap();
    f.copy_loc(loc_from, step_ci);
    f.append_inst(vec_pre, step_ci);
    let end_val_pre = match plan.end_val {
        None => {
            let (ci, cv) = make_const(f, ptr_ty, 0).unwrap();
            f.copy_loc(loc_from, ci);
            f.append_inst(vec_pre, ci);
            cv
        }
        Some(ev) => {
            if let Some((ty, k)) = iconst_of(f, ev) {
                let (ci, cv) = make_const(f, ty, k).unwrap();
                f.copy_loc(loc_from, ci);
                f.append_inst(vec_pre, ci);
                cv
            } else {
                ev
            }
        }
    };

    // Build `vec_body`: chunk start (`v_iv` forward, `v_iv - chunk_step` reverse,
    // Lean Wave 27 T1–T2), wide load, vector predicate evaluation, match test.
    let chunk_base_iv = match plan.dir {
        Direction::Forward => v_iv,
        Direction::Reverse => {
            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [v_iv, step_cv] }, ptr_ty);
            f.copy_loc(loc_from, si);
            f.append_inst(vec_body, si);
            sv
        }
    };
    let (load_addr, idx_off_val) = match plan.iv_kind {
        IvKind::Pointer => (chunk_base_iv, None),
        IvKind::Index { base } => {
            let off_val = if elem_bytes == 1 {
                chunk_base_iv
            } else {
                let (shi, shv) = make_const(f, ptr_ty, elem_bytes.trailing_zeros() as u128).unwrap();
                f.copy_loc(loc_from, shi);
                f.append_inst(vec_pre, shi);
                let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [chunk_base_iv, shv] }, ptr_ty);
                f.copy_loc(loc_from, si);
                f.append_inst(vec_body, si);
                sv
            };
            let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, off_val] }, ptr_ty);
            f.copy_loc(loc_from, ai);
            f.append_inst(vec_body, ai);
            (av, Some(off_val))
        }
    };
    let wide_flags = plan.cert_kind.wide_flags(plan.load_flags);
    let (vload_i, vload_v) = make1(
        f,
        InstData::Load { ty: plan.vec_shape.vec_type(), flags: wide_flags, addr: load_addr, offset: 0 },
        plan.vec_shape.vec_type(),
    );
    f.copy_loc(loc_from, vload_i);
    f.append_inst(vec_body, vload_i);

    let (chunk_base_comp, vload_b_v) = if let Some(sec) = plan.second {
        let (cb_comp, load_b_addr) = match sec.index_base {
            Some(base_b) => {
                let off_val = idx_off_val.expect("index mode offset");
                let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base_b, off_val] }, ptr_ty);
                f.copy_loc(sec.inst, ai);
                f.append_inst(vec_body, ai);
                (None, av)
            }
            None => {
                let comp_v = v_comp.expect("pointer-mode second load requires companion IV");
                let cb = match plan.dir {
                    Direction::Forward => comp_v,
                    Direction::Reverse => {
                        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [comp_v, step_cv] }, ptr_ty);
                        f.copy_loc(sec.inst, si);
                        f.append_inst(vec_body, si);
                        sv
                    }
                };
                (Some(cb), cb)
            }
        };
        let wide_flags_b = sec.cert_kind.map_or_else(|| sec.flags.widened(), |ck| ck.wide_flags(sec.flags));
        let (vli, vlv) = make1(
            f,
            InstData::Load { ty: plan.vec_shape.vec_type(), flags: wide_flags_b, addr: load_b_addr, offset: 0 },
            plan.vec_shape.vec_type(),
        );
        f.copy_loc(sec.inst, vli);
        f.append_inst(vec_body, vli);
        (cb_comp, Some(vlv))
    } else {
        (None, None)
    };

    let invert_pred = !plan.found_on_true;
    let ec = PredEmitCtx {
        pre_blk: vec_pre,
        body_blk: vec_body,
        shape: plan.vec_shape,
        vec_load: vload_v,
        vec_load_b: vload_b_v,
        loc_from,
        target,
    };
    let complement_ne = !target.use_umax_i8x16 && is_top_level_ne(&plan.pred, invert_pred);
    let mask_v = emit_pred_root(f, ec, &plan.pred, if complement_ne { !invert_pred } else { invert_pred });
    let mask_shape = plan.vec_shape.as_int();

    let (bm_in_body, hit_cond, all_lanes_const) = if target.use_umax_i8x16 {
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
        (None, cv, None)
    } else if complement_ne {
        // Fast x86-64/Wasm mismatch path (Lean `wave29_lcp_scan_vec.lean`:
        // `TwoStreamMismatchVec.eq_mask_complement_exact` + `result_eq_scalar`):
        // emit `vpcmpeqb` + `vpmovmskb` + `cmp all_lanes` in the hot loop and
        // complement `eq_bm ^ all_lanes` only in the cold `vec_hit` exit.
        let bm_ty = mask_shape.bitmask_ty();
        let all_lanes: u128 = (1u128 << mask_shape.lanes()) - 1;
        let (bi, bv) = make1(f, InstData::VBitmask { shape: mask_shape, arg: mask_v }, bm_ty);
        let (ai, av) = make_const(f, bm_ty, all_lanes).unwrap();
        let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [bv, av] }, Type::I8);
        f.copy_loc(loc_from, bi);
        f.copy_loc(loc_from, ai);
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_pre, ai);
        f.append_inst(vec_body, bi);
        f.append_inst(vec_body, ci);
        (Some(bv), cv, Some(av))
    } else {
        let bm_ty = mask_shape.bitmask_ty();
        let (bi, bv) = make1(f, InstData::VBitmask { shape: mask_shape, arg: mask_v }, bm_ty);
        let (zi, zv) = make_const(f, bm_ty, 0).unwrap();
        let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [bv, zv] }, Type::I8);
        f.copy_loc(loc_from, bi);
        f.copy_loc(loc_from, zi);
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_pre, zi);
        f.append_inst(vec_body, bi);
        f.append_inst(vec_body, ci);
        (Some(bv), cv, None)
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

    // Build `vec_hdr`:
    // - Forward: `rem = end - v_iv`, `has_chunk = rem >=u chunk_step` (Lean Wave 26 T2, T4).
    // - Reverse: `rem = v_iv - lo`, `has_chunk = rem >=u chunk_step` (Lean Wave 27 T1, T2).
    let rem_args = match plan.dir {
        Direction::Forward => [end_val_pre, v_iv],
        Direction::Reverse => [v_iv, end_val_pre],
    };
    let (remi, remv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: rem_args }, ptr_ty);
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
            } else if let Some((ty, bits)) = fconst_of(f, a) {
                let (ci, cv) = make1(f, InstData::Fconst { ty, bits }, ty);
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
    // In `Reverse`, `chunk_base_iv == v_iv - chunk_step` is already computed in `vec_body`.
    let mut adv_args: SmallVec<[Value; 2]> = SmallVec::new();
    let next_ivv = match plan.dir {
        Direction::Forward => {
            let (next_ivi, v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_iv, step_cv] }, ptr_ty);
            f.copy_loc(loc_from, next_ivi);
            f.append_inst(vec_adv, next_ivi);
            v
        }
        Direction::Reverse => chunk_base_iv,
    };
    let next_comp_v = plan.comp.as_ref().map(|c| {
        let delta = vl * c.step.unsigned_abs();
        let op = if c.step > 0 { BinaryOp::Iadd } else { BinaryOp::Isub };
        let (csi, csv) = make_const(f, ptr_ty, delta as u128).unwrap();
        let (ci, cv) = make1(f, InstData::Binary { op, args: [v_comp.unwrap(), csv] }, ptr_ty);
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

    // Build `vec_hit`: reconstruct exact matching lane:
    // - Forward: first matching lane `ctz(bm)` (Lean Wave 26 T6, T11).
    // - Reverse: last matching lane `(bm_ty.bits() - 1) - clz(bm)` (Lean Wave 27 T3–T7;
    //   x86-64 folds `31 - clz(bm)` into a single `BSR` when `bm != 0`).
    // Omitted entirely when no `found_exit` argument depends on the matched lane!
    let needs_lane = found_edge_args.iter().any(|&a| {
        a == plan.iv_val
            || a == plan.iv_next
            || a == plan.load_val
            || plan.second.is_some_and(|s| a == s.val)
            || plan.comp.as_ref().is_some_and(|c| a == c.param_val || a == c.next_val)
    });
    let lane_ptr = if needs_lane {
        let bm_ty = mask_shape.bitmask_ty();
        let mut bm_val = match bm_in_body {
            Some(bv) => bv,
            None => {
                let (bi, bv) = make1(
                    f,
                    InstData::VBitmask { shape: mask_shape, arg: mask_v },
                    bm_ty,
                );
                f.copy_loc(loc_from, bi);
                f.append_inst(vec_hit, bi);
                bv
            }
        };
        if let Some(all_v) = all_lanes_const {
            let (xi, xv) = make1(f, InstData::Binary { op: BinaryOp::Bxor, args: [bm_val, all_v] }, bm_ty);
            f.copy_loc(loc_from, xi);
            f.append_inst(vec_hit, xi);
            bm_val = xv;
        }
        let lane_bm = match plan.dir {
            Direction::Forward => {
                let (ctzi, ctzv) = make1(f, InstData::Unary { op: UnaryOp::Ctz, arg: bm_val, ty: bm_ty }, bm_ty);
                f.copy_loc(loc_from, ctzi);
                f.append_inst(vec_hit, ctzi);
                ctzv
            }
            Direction::Reverse => {
                let (clzi, clzv) = make1(f, InstData::Unary { op: UnaryOp::Clz, arg: bm_val, ty: bm_ty }, bm_ty);
                let (ti, tv) = make_const(f, bm_ty, (bm_ty.bits() - 1) as u128).unwrap();
                let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [tv, clzv] }, bm_ty);
                f.copy_loc(loc_from, clzi);
                f.copy_loc(loc_from, ti);
                f.copy_loc(loc_from, si);
                f.append_inst(vec_hit, clzi);
                f.append_inst(vec_hit, ti);
                f.append_inst(vec_hit, si);
                sv
            }
        };
        if ptr_ty == bm_ty {
            Some(lane_bm)
        } else {
            let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, arg: lane_bm, ty: ptr_ty }, ptr_ty);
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

    let mut hit_elem_cache: Option<Value> = None;
    let mut hit_comp_cache: Option<Value> = None;
    let mut hit_load_cache: Option<Value> = None;
    let mut hit_load_b_cache: Option<Value> = None;
    // Exact matched element index/pointer:
    // - Forward: `v_iv + lane * iv_step` (`== plan.iv_val`, while `plan.iv_next == hit + iv_step`).
    // - Reverse: `(v_iv - chunk_step) + lane * iv_step` (`== plan.iv_next`, while pre-decrement `plan.iv_val == hit + iv_step`).
    let mut get_hit_elem = |f: &mut Function| -> Value {
        if let Some(v) = hit_elem_cache {
            return v;
        }
        let off = scale_lane(f, lane_ptr.unwrap(), plan.iv_step);
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [chunk_base_iv, off] }, ptr_ty);
        f.copy_loc(loc_from, ai);
        f.append_inst(vec_hit, ai);
        hit_elem_cache = Some(av);
        av
    };

    let mut rebuilt_found_args: SmallVec<[Value; 8]> = SmallVec::new();
    for &a in &found_edge_args {
        let is_hit_elem = match plan.dir {
            Direction::Forward => a == plan.iv_val,
            Direction::Reverse => a == plan.iv_next,
        };
        let is_hit_plus_one = match plan.dir {
            Direction::Forward => a == plan.iv_next,
            Direction::Reverse => a == plan.iv_val,
        };
        if is_hit_elem {
            rebuilt_found_args.push(get_hit_elem(f));
        } else if is_hit_plus_one {
            let hiv = get_hit_elem(f);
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
            let c_abs = c.step.unsigned_abs();
            let c_op = if c.step > 0 { BinaryOp::Iadd } else { BinaryOp::Isub };
            let hcomp = if let Some(v) = hit_comp_cache {
                v
            } else {
                // Forward visits `lane` elements before hit; reverse visits `(VL - 1) - lane` (Lean Wave 27 T7).
                let steps_before = match plan.dir {
                    Direction::Forward => lane_ptr.unwrap(),
                    Direction::Reverse => {
                        let (mi, mv) = make_const(f, ptr_ty, (vl - 1) as u128).unwrap();
                        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [mv, lane_ptr.unwrap()] }, ptr_ty);
                        f.copy_loc(loc_from, mi);
                        f.copy_loc(loc_from, si);
                        f.append_inst(vec_hit, mi);
                        f.append_inst(vec_hit, si);
                        sv
                    }
                };
                let off = scale_lane(f, steps_before, c_abs);
                let (ai, av) = make1(f, InstData::Binary { op: c_op, args: [v_comp.unwrap(), off] }, ptr_ty);
                f.copy_loc(loc_from, ai);
                f.append_inst(vec_hit, ai);
                hit_comp_cache = Some(av);
                av
            };
            if a == c.param_val {
                rebuilt_found_args.push(hcomp);
            } else {
                let (ci, cv) = make_const(f, ptr_ty, c_abs as u128).unwrap();
                let (ai, av) = make1(f, InstData::Binary { op: c_op, args: [hcomp, cv] }, ptr_ty);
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
                let hiv = get_hit_elem(f);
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
                let hit_flags = plan.cert_kind.hit_flags(plan.load_flags);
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
        } else if let Some(sec) = plan.second
            && a == sec.val
        {
            let hload_b = if let Some(v) = hit_load_b_cache {
                v
            } else {
                let haddr_b = match sec.index_base {
                    Some(base_b) => {
                        let hiv = get_hit_elem(f);
                        let off = if elem_bytes == 1 {
                            hiv
                        } else {
                            let (shi, shv) = make_const(f, ptr_ty, elem_bytes.trailing_zeros() as u128).unwrap();
                            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [hiv, shv] }, ptr_ty);
                            f.copy_loc(sec.inst, shi);
                            f.copy_loc(sec.inst, si);
                            f.append_inst(vec_hit, shi);
                            f.append_inst(vec_hit, si);
                            sv
                        };
                        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base_b, off] }, ptr_ty);
                        f.copy_loc(sec.inst, ai);
                        f.append_inst(vec_hit, ai);
                        av
                    }
                    None => {
                        // Pointer-mode second load: `chunk_base_comp + lane * elem_bytes`
                        // equals `p2 + lane*E` (Forward) and `p2 - (VL - lane)*E` (Reverse, Lean W28 T8b).
                        let cb = chunk_base_comp.expect("pointer-mode chunk_base_comp");
                        let off = scale_lane(f, lane_ptr.unwrap(), elem_bytes);
                        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [cb, off] }, ptr_ty);
                        f.copy_loc(sec.inst, ai);
                        f.append_inst(vec_hit, ai);
                        av
                    }
                };
                let hit_flags_b = sec.cert_kind.map_or(sec.flags, |ck| ck.hit_flags(sec.flags));
                let (li, lv) = make1(
                    f,
                    InstData::Load { ty: plan.load_ty, flags: hit_flags_b, addr: haddr_b, offset: 0 },
                    plan.load_ty,
                );
                f.copy_loc(sec.inst, li);
                f.append_inst(vec_hit, li);
                hit_load_b_cache = Some(lv);
                lv
            };
            rebuilt_found_args.push(hload_b);
        } else if let Some((ty, k)) = iconst_of(f, a) {
            let (ci, cv) = make_const(f, ty, k).unwrap();
            f.copy_loc(loc_from, ci);
            f.append_inst(vec_hit, ci);
            rebuilt_found_args.push(cv);
        } else if let Some((ty, bits)) = fconst_of(f, a) {
            let (ci, cv) = make1(f, InstData::Fconst { ty, bits }, ty);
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
    // where entry needs strict ordering), guard before entering `vec_hdr`. A
    // subslice certificate also needs its `k <=u m`.
    let pre_list = f.make_list(&pre_params);
    let mut pre_guard: Option<Value> = None;
    if !plan.known_start_le_end || plan.shape_kind == LoopShape::BodyLatch {
        let cc = match (plan.dir, plan.shape_kind == LoopShape::BodyLatch) {
            (Direction::Forward, true) => IntCC::Ult,
            (Direction::Forward, false) => IntCC::Ule,
            (Direction::Reverse, true) => IntCC::Ugt,
            (Direction::Reverse, false) => IntCC::Uge,
        };
        let (gi, gv) = make1(f, InstData::Icmp { cc, args: [pre_iv, end_val_pre] }, Type::I8);
        f.copy_loc(loc_from, gi);
        f.append_inst(vec_pre, gi);
        pre_guard = Some(gv);
    }
    pre_guard = emit_subslice_checks(f, vec_pre, &plan.subslice_checks, pre_guard, loc_from);
    let pre_term = match pre_guard {
        None => InstData::Jump { dest: BlockCall { block: vec_hdr, args: pre_list } },
        Some(cond) => InstData::Brif {
            cond,
            then_dest: BlockCall { block: vec_hdr, args: pre_list },
            else_dest: BlockCall { block: plan.header, args: pre_list },
        },
    };
    let pre_term = f.make_inst(pre_term, &[]);
    f.copy_loc(loc_from, pre_term);
    f.append_inst(vec_pre, pre_term);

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
    crate::util::pipe_fast_mark_cfg_dirty();
    let _ = plan.not_found_edge_idx;
}

/// Runs Wave 26.1 + Wave 27.2a cross-architecture forward & reverse early-exit
/// SIMD search vectorization.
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

// ============================================================================
// Wave 27.2b — Cross-Architecture SIMD Predicate Count (`filter().count()`,
// `bytecount`, UTF-8 non-continuation `(b & 0xC0) != 0x80` count).
// Lean 4 Wave 27 `T17–T23` (core axioms only).
// ============================================================================

struct CountPlan {
    shape_kind: LoopShape,
    header: Block,
    loop_blocks: SmallVec<[Block; 8]>,
    exit: Block,
    exit_args: SmallVec<[Value; 4]>,
    iv_param_idx: usize,
    iv_next: Value,
    iv_kind: IvKind,
    iv_step: u64,
    end_val: Value,
    acc_param_idx: usize,
    acc_val: Value,
    acc_next: Value,
    acc_ty: Type,
    /// Optional companion pointer IV `(param_idx, param_val, next_val)` for 2-input pointer count (Wave 28.1).
    comp_ptr: Option<(usize, Value, Value)>,
    known_start_le_end: bool,
    /// What the certificates of both loads assume, for `vec_pre` to test.
    subslice_checks: SmallVec<[SubsliceCheck; 2]>,
    /// Proof provenance (`None` = uncertified full-traversal, keep `load_flags.widened()`).
    cert_kind: Option<CertKind>,
    load_inst: Inst,
    load_ty: Type,
    load_flags: MemFlags,
    /// Optional second lockstep load (`LoadB`) for 2-input SIMD predicate count (Wave 28.1).
    second: Option<SecondLoad>,
    vec_shape: VecShape,
    pred: PredExpr,
    count_on_true: bool,
}

fn is_const_one(f: &Function, v: Value) -> bool {
    iconst_of(f, v).is_some_and(|(_, k)| k == 1)
}

fn is_acc_plus_one(f: &Function, val: Value, acc_val: Value, acc_ty: Type) -> bool {
    let val = f.resolve(val);
    let Some(inst) = f.value_inst(val) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(inst) else {
        return false;
    };
    let (a, b) = (f.resolve(a), f.resolve(b));
    (a == acc_val && iconst_of(f, b).is_some_and(|(t, k)| t == acc_ty && k == 1))
        || (b == acc_val && iconst_of(f, a).is_some_and(|(t, k)| t == acc_ty && k == 1))
}

/// Matches a guaranteed `{0, 1}`-valued `I8` boolean expression into `(PredExpr, count_on_true)`.
fn match_bool01_pred(mc: PredMatchCtx<'_>, v: Value, depth: u8) -> Option<(PredExpr, bool)> {
    if depth > 6 {
        return None;
    }
    let v = mc.f.resolve(v);
    let inst = mc.f.value_inst(v)?;
    match *mc.f.inst(inst) {
        InstData::Icmp { .. } | InstData::Fcmp { .. } => Some((match_pred_expr(mc, v, depth)?, true)),
        InstData::Select { cond, args: [t, e] } => {
            let p = match_top_pred_expr(mc, cond, depth + 1)?;
            if is_const_one(mc.f, t) && is_const_zero(mc.f, e) {
                Some((p, true))
            } else if is_const_zero(mc.f, t) && is_const_one(mc.f, e) {
                Some((p, false))
            } else {
                None
            }
        }
        InstData::Binary { op: BinaryOp::Bxor, args: [a, b] } => {
            if is_const_one(mc.f, b) {
                let (p, pol) = match_bool01_pred(mc, a, depth + 1)?;
                Some((p, !pol))
            } else if is_const_one(mc.f, a) {
                let (p, pol) = match_bool01_pred(mc, b, depth + 1)?;
                Some((p, !pol))
            } else {
                None
            }
        }
        InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [a, b] } => {
            let (pa, pola) = match_bool01_pred(mc, a, depth + 1)?;
            let (pb, polb) = match_bool01_pred(mc, b, depth + 1)?;
            let pa = if pola { pa } else { PredExpr::Not(Box::new(pa)) };
            let pb = if polb { pb } else { PredExpr::Not(Box::new(pb)) };
            let comb = if op == BinaryOp::Band {
                PredExpr::And(Box::new(pa), Box::new(pb))
            } else {
                PredExpr::Or(Box::new(pa), Box::new(pb))
            };
            Some((comb, true))
        }
        _ => None,
    }
}

/// Matches branchless accumulator update `acc + (pred ? 1 : 0)`, `pred ? acc + 1 : acc`,
/// or nested if-converted disjunctions `p1 ? acc + 1 : (p2 ? acc + 1 : acc)` (e.g. `count_json_delims`).
fn match_branchless_count_update(
    mc: PredMatchCtx<'_>,
    acc_val: Value,
    acc_ty: Type,
    acc_next: Value,
    depth: u8,
) -> Option<(PredExpr, bool)> {
    if depth > 4 {
        return None;
    }
    let acc_next = mc.f.resolve(acc_next);
    let inst = mc.f.value_inst(acc_next)?;
    match *mc.f.inst(inst) {
        InstData::Select { cond, args: [t, e] } => {
            let (t, e) = (mc.f.resolve(t), mc.f.resolve(e));
            let p = match_top_pred_expr(mc, cond, 0)?;
            if is_acc_plus_one(mc.f, t, acc_val, acc_ty) && e == acc_val {
                Some((p, true))
            } else if t == acc_val && is_acc_plus_one(mc.f, e, acc_val, acc_ty) {
                Some((p, false))
            } else if is_acc_plus_one(mc.f, t, acc_val, acc_ty)
                && let Some((p2, pol2)) = match_branchless_count_update(mc, acc_val, acc_ty, e, depth + 1)
            {
                let p2 = if pol2 { p2 } else { PredExpr::Not(Box::new(p2)) };
                Some((PredExpr::Or(Box::new(p), Box::new(p2)), true))
            } else if is_acc_plus_one(mc.f, e, acc_val, acc_ty)
                && let Some((p2, pol2)) = match_branchless_count_update(mc, acc_val, acc_ty, t, depth + 1)
            {
                let p2 = if pol2 { p2 } else { PredExpr::Not(Box::new(p2)) };
                Some((PredExpr::Or(Box::new(PredExpr::Not(Box::new(p))), Box::new(p2)), true))
            } else {
                None
            }
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let (a, b) = (mc.f.resolve(a), mc.f.resolve(b));
            let inc = if a == acc_val {
                b
            } else if b == acc_val {
                a
            } else {
                return None;
            };
            let inc_inst = mc.f.value_inst(inc)?;
            match *mc.f.inst(inc_inst) {
                InstData::Select { cond, args: [t, e] } => {
                    let p = match_top_pred_expr(mc, cond, 0)?;
                    if is_const_one(mc.f, t) && is_const_zero(mc.f, e) {
                        Some((p, true))
                    } else if is_const_zero(mc.f, t) && is_const_one(mc.f, e) {
                        Some((p, false))
                    } else {
                        None
                    }
                }
                InstData::Unary { op: UnaryOp::Uext, arg, ty }
                    if ty == acc_ty && mc.f.value_type(mc.f.resolve(arg)) == Type::I8 =>
                {
                    match_bool01_pred(mc, arg, 0)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Resolves one arm of a diamond `Brif` targeting `join` directly or via a single-pred
/// pure arm block ending in `Jump { dest: join(...) }`.
fn resolve_diamond_arm(
    f: &Function,
    cfg: &Cfg,
    body: Block,
    join: Block,
    dest: BlockCall,
    visited: &mut SmallVec<[Block; 8]>,
) -> Option<SmallVec<[Value; 3]>> {
    if dest.block == join {
        return Some(f.list(dest.args).iter().map(|&v| f.resolve(v)).collect());
    }
    let arm = dest.block;
    if !dest.args.is_empty() || cfg.preds(arm) != [body] || !f.block_params(arm).is_empty() {
        return None;
    }
    let term = f.terminator(arm)?;
    let InstData::Jump { dest: jdest } = *f.inst(term) else { return None };
    if jdest.block != join {
        return None;
    }
    if !visited.contains(&arm) {
        visited.push(arm);
    }
    Some(f.list(jdest.args).iter().map(|&v| f.resolve(v)).collect())
}

type CountChainResult = (SmallVec<[(Value, bool); 6]>, SmallVec<[Value; 3]>, SmallVec<[Value; 3]>);

/// Walks a single-block diamond OR a short-circuit `||` predicate chain starting at
/// `start_blk` and merging into `join`, where every step branches on its matching arm
/// to a single shared `inc_blk` (ending in `Jump join(inc_args)`) or directly to `join(inc_args)`,
/// and the final step's miss arm goes to `join(skip_args)` (or a single-pred skip block).
/// Returns `(chain_of_(cond, inc_on_true), inc_args, skip_args)` when all blocks are covered.
fn walk_count_diamond_or_chain(
    f: &Function,
    cfg: &Cfg,
    lp_blocks: &[Block],
    start_blk: Block,
    join: Block,
    visited: &mut SmallVec<[Block; 8]>,
) -> Option<CountChainResult> {
    let bt0 = f.terminator(start_blk)?;
    let InstData::Brif { cond: c0, then_dest: t0, else_dest: e0 } = *f.inst(bt0) else {
        return None;
    };
    if !lp_blocks.contains(&t0.block) || !lp_blocks.contains(&e0.block) {
        return None;
    }
    // Fast path: 1-block diamond directly or via single-pred arms.
    let mut v1 = visited.clone();
    if let (Some(ta), Some(ea)) = (
        resolve_diamond_arm(f, cfg, start_blk, join, t0, &mut v1),
        resolve_diamond_arm(f, cfg, start_blk, join, e0, &mut v1),
    ) && v1.len() == lp_blocks.len()
    {
        *visited = v1;
        let mut ch = SmallVec::new();
        ch.push((c0, true));
        return Some((ch, ta, ea));
    }

    // General path: short-circuit `||` chain where every block targets the SAME `inc_dest`
    // (either an `inc_blk` jumping to `join`, or `join` directly) on one arm and falls
    // through to the next single-pred block on the other arm.
    for &(inc_first, first_on_true, next_first) in &[(t0, true, e0), (e0, false, t0)] {
        if inc_first.block == next_first.block {
            continue;
        }
        // Resolve the shared `inc` destination to its `join` edge args.
        let mut v2 = visited.clone();
        let inc_args: SmallVec<[Value; 3]> = if inc_first.block == join {
            f.list(inc_first.args).iter().map(|&v| f.resolve(v)).collect()
        } else {
            let ib = inc_first.block;
            if !inc_first.args.is_empty() || !f.block_params(ib).is_empty() {
                continue;
            }
            let Some(it) = f.terminator(ib) else { continue };
            let InstData::Jump { dest: idest } = *f.inst(it) else { continue };
            if idest.block != join {
                continue;
            }
            if !v2.contains(&ib) {
                v2.push(ib);
            }
            f.list(idest.args).iter().map(|&v| f.resolve(v)).collect()
        };
        let inc_blk_target = inc_first.block;
        let inc_bc_args: SmallVec<[Value; 3]> = f.list(inc_first.args).iter().map(|&v| f.resolve(v)).collect();

        let mut chain: SmallVec<[(Value, bool); 6]> = SmallVec::new();
        chain.push((c0, first_on_true));
        let mut cur_prev = start_blk;
        let mut cur_bc = next_first;
        let mut skip_args_opt: Option<SmallVec<[Value; 3]>> = None;
        for _ in 0..6 {
            if cur_bc.block == join {
                skip_args_opt = Some(f.list(cur_bc.args).iter().map(|&v| f.resolve(v)).collect());
                break;
            }
            let cur = cur_bc.block;
            if !cur_bc.args.is_empty()
                || !lp_blocks.contains(&cur)
                || v2.contains(&cur)
                || !f.block_params(cur).is_empty()
                || cfg.preds(cur) != [cur_prev]
            {
                break;
            }
            v2.push(cur);
            let Some(ct) = f.terminator(cur) else { break };
            match *f.inst(ct) {
                InstData::Jump { dest: jdest } if jdest.block == join => {
                    skip_args_opt = Some(f.list(jdest.args).iter().map(|&v| f.resolve(v)).collect());
                    break;
                }
                InstData::Brif { cond: cc, then_dest: td, else_dest: ed } => {
                    let td_args: SmallVec<[Value; 3]> = f.list(td.args).iter().map(|&v| f.resolve(v)).collect();
                    let ed_args: SmallVec<[Value; 3]> = f.list(ed.args).iter().map(|&v| f.resolve(v)).collect();
                    if td.block == inc_blk_target && td_args == inc_bc_args {
                        chain.push((cc, true));
                        cur_prev = cur;
                        cur_bc = ed;
                    } else if ed.block == inc_blk_target && ed_args == inc_bc_args {
                        chain.push((cc, false));
                        cur_prev = cur;
                        cur_bc = td;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        if let Some(skip_args) = skip_args_opt
            && v2.len() == lp_blocks.len()
        {
            *visited = v2;
            return Some((chain, inc_args, skip_args));
        }
    }
    None
}

fn find_one_count_plan(f: &Function, cx: &PassCtx, target: SearchTarget, skip_headers: &[Block]) -> Option<CountPlan> {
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
        if lp.blocks.iter().any(|b| f.blocks[b.index()].cold) {
            continue;
        }
        let header = lp.header;
        if skip_headers.contains(&header) {
            continue;
        }
        let header_params = f.block_params(header);
        if header_params.len() != 2 && header_params.len() != 3 {
            continue;
        }
        let n_params = header_params.len();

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
        if back_edges.is_empty() || back_edges.len() > 2 || ext_edges.is_empty() {
            continue;
        }
        if ext_edges.iter().any(|&(t, _)| matches!(f.inst(t), InstData::Invoke { .. })) {
            continue;
        }

        // Positive whitelist of pure, side-effect-free loop instructions + single load.
        let mut loads: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut impure = false;
        for &b in &lp.blocks {
            if b != header && f.block_params(b).len() > 1 {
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
        if impure || loads.is_empty() || loads.len() > 2 {
            continue;
        }
        if n_params == 3 && loads.len() != 2 {
            continue;
        }
        if loads.len() == 2 {
            let h_body = f.terminator(header).and_then(|t| match *f.inst(t) {
                InstData::Brif { then_dest, else_dest, .. } => {
                    if lp.blocks.contains(&then_dest.block) && !lp.blocks.contains(&else_dest.block) {
                        Some(then_dest.block)
                    } else if lp.blocks.contains(&else_dest.block) && !lp.blocks.contains(&then_dest.block) {
                        Some(else_dest.block)
                    } else {
                        None
                    }
                }
                _ => None,
            });
            if loads[1].0 == header && loads[0].0 != header {
                loads.swap(0, 1);
            } else if let Some(hb) = h_body
                && loads[0].0 != header
                && loads[0].0 != hb
                && loads[1].0 == hb
            {
                loads.swap(0, 1);
            }
        }
        let (load_blk, mut load_inst) = loads[0];
        let InstData::Load { ty: load_ty, flags: mut load_flags, addr: load_addr, .. } = *f.inst(load_inst) else {
            continue;
        };
        let mut load_val = f.first_result(load_inst);
        let elem_bytes = load_ty.bytes();
        let Some(vec_shape) = target.shape_for(load_ty) else { continue };
        let mut second_raw = if loads.len() == 2 {
            let (b2, i2) = loads[1];
            let InstData::Load { ty: ty2, flags: flags2, addr: addr2, .. } = *f.inst(i2) else {
                continue;
            };
            if ty2 != load_ty {
                continue;
            }
            Some((b2, i2, f.first_result(i2), flags2, addr2))
        } else {
            None
        };

        // Classify full-traversal loop CFG (zero early exits!).
        // Either:
        // - Top-tested (`load_blk != header`): `header` tests bound -> `body` vs `exit`.
        //   `body` updates `(iv_next, acc_next)` via branchless update or diamond branch
        //   and returns to `header` (directly or via `latch`).
        // - Bottom-tested (`load_blk == header`): `header` (= body) updates `acc_next`
        //   (branchless or diamond to `latch`), and `latch` tests bound -> `header` vs `exit`.
        enum AccSource {
            Branchless,
            Diamond { chain: SmallVec<[(Value, bool); 6]>, then_acc: Value, else_acc: Value },
        }

        let Some(h_term) = f.terminator(header) else { continue };
        let (shape_kind, bound_cond, bound_cont_on_true, exit, exit_args, back_iv_candidates, acc_src, acc_exit_val) =
            if load_blk != header {
                let InstData::Brif { cond: h_cond, then_dest: h_then, else_dest: h_else } = *f.inst(h_term) else {
                    continue;
                };
                let (body_blk, ex_bc, cont_on_true) = if h_then.block == load_blk && !lp.blocks.contains(&h_else.block) {
                    (h_then.block, h_else, true)
                } else if h_else.block == load_blk && !lp.blocks.contains(&h_then.block) {
                    (h_else.block, h_then, false)
                } else {
                    continue;
                };
                if !f.block_params(body_blk).is_empty() || cfg.preds(body_blk) != [header] {
                    continue;
                }
                let Some(bt) = f.terminator(body_blk) else { continue };
                let ex_args: SmallVec<[Value; 4]> = f.list(ex_bc.args).iter().map(|&v| f.resolve(v)).collect();
                match *f.inst(bt) {
                    InstData::Jump { dest } if dest.block == header => {
                        if lp.blocks.len() != 2 || back_edges.len() != 1 {
                            continue;
                        }
                        let ba: SmallVec<[Value; 3]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                        if ba.len() != n_params {
                            continue;
                        }
                        (
                            LoopShape::HeaderBody,
                            h_cond,
                            cont_on_true,
                            ex_bc.block,
                            ex_args,
                            (ba, None),
                            AccSource::Branchless,
                            Value::INVALID,
                        )
                    }
                    InstData::Brif { then_dest: d_then, else_dest: d_else, .. }
                        if lp.blocks.contains(&d_then.block) && lp.blocks.contains(&d_else.block) =>
                    {
                        let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
                        visited.push(header);
                        visited.push(body_blk);
                        // Case 1: diamond / short-circuit `||` chain directly back to `header`.
                        if let Some((ch, ta, ea)) =
                            walk_count_diamond_or_chain(f, cfg, &lp.blocks, body_blk, header, &mut visited)
                            && ta.len() == n_params
                            && ea.len() == n_params
                        {
                            (
                                LoopShape::HeaderBody,
                                h_cond,
                                cont_on_true,
                                ex_bc.block,
                                ex_args,
                                (ta, Some(ea)),
                                AccSource::Diamond { chain: ch, then_acc: Value::INVALID, else_acc: Value::INVALID },
                                Value::INVALID,
                            )
                        } else {
                            // Case 2: diamond / short-circuit `||` chain merges at `latch(acc_merged)` -> `Jump header`.
                            if back_edges.len() != 1 {
                                continue;
                            }
                            let (bt_latch, _, latch) = back_edges[0];
                            if latch == header || latch == body_blk {
                                continue;
                            }
                            let InstData::Jump { dest: ldest } = *f.inst(bt_latch) else { continue };
                            if ldest.block != header || f.block_params(latch).len() != 1 {
                                continue;
                            }
                            let mut visited2: SmallVec<[Block; 8]> = SmallVec::new();
                            visited2.push(header);
                            visited2.push(body_blk);
                            visited2.push(latch);
                            let Some((ch, ta, ea)) =
                                walk_count_diamond_or_chain(f, cfg, &lp.blocks, body_blk, latch, &mut visited2)
                            else {
                                continue;
                            };
                            if ta.len() != 1 || ea.len() != 1 {
                                continue;
                            }
                            let la: SmallVec<[Value; 3]> = f.list(ldest.args).iter().map(|&v| f.resolve(v)).collect();
                            if la.len() != n_params {
                                continue;
                            }
                            let merged = f.block_params(latch)[0];
                            if !la.contains(&merged) {
                                continue;
                            }
                            (
                                LoopShape::HeaderBodyLatch,
                                h_cond,
                                cont_on_true,
                                ex_bc.block,
                                ex_args,
                                (la, None),
                                AccSource::Diamond { chain: ch, then_acc: ta[0], else_acc: ea[0] },
                                merged,
                            )
                        }
                    }
                    _ => continue,
                }
            } else {
                // Bottom-tested count loop (`load_blk == header`, `back_edges.len() == 1`).
                if back_edges.len() != 1 {
                    continue;
                }
                let (back_term, _, latch) = back_edges[0];
                let InstData::Brif { cond: l_cond, then_dest: l_then, else_dest: l_else } = *f.inst(back_term) else {
                    continue;
                };
                let (back_bc, ex_bc, cont_on_true) = if l_then.block == header && !lp.blocks.contains(&l_else.block) {
                    (l_then, l_else, true)
                } else if l_else.block == header && !lp.blocks.contains(&l_then.block) {
                    (l_else, l_then, false)
                } else {
                    continue;
                };
                let ba: SmallVec<[Value; 3]> = f.list(back_bc.args).iter().map(|&v| f.resolve(v)).collect();
                if ba.len() != n_params {
                    continue;
                }
                let ex_args: SmallVec<[Value; 4]> = f.list(ex_bc.args).iter().map(|&v| f.resolve(v)).collect();
                if latch == header {
                    if lp.blocks.len() != 1 {
                        continue;
                    }
                    (
                        LoopShape::BodyLatch,
                        l_cond,
                        cont_on_true,
                        ex_bc.block,
                        ex_args,
                        (ba, None),
                        AccSource::Branchless,
                        Value::INVALID,
                    )
                } else {
                    // `header` branches via diamond or short-circuit `||` chain into `latch(acc_merged)`, which tests bound.
                    if !matches!(*f.inst(h_term), InstData::Brif { .. }) || f.block_params(latch).len() != 1 {
                        continue;
                    }
                    let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
                    visited.push(header);
                    visited.push(latch);
                    let Some((ch, ta, ea)) =
                        walk_count_diamond_or_chain(f, cfg, &lp.blocks, header, latch, &mut visited)
                    else {
                        continue;
                    };
                    if ta.len() != 1 || ea.len() != 1 {
                        continue;
                    }
                    let merged = f.block_params(latch)[0];
                    if !ba.contains(&merged) {
                        continue;
                    }
                    (
                        LoopShape::BodyLatch,
                        l_cond,
                        cont_on_true,
                        ex_bc.block,
                        ex_args,
                        (ba, None),
                        AccSource::Diamond { chain: ch, then_acc: ta[0], else_acc: ea[0] },
                        merged,
                    )
                }
            };

        // Identify primary forward IV vs accumulator block param (and swap `(load_a, load_b)`
        // in 2-input pointer mode if `loads[1]` is the one addressed by the bound-tested IV).
        let (ba0, ba1_opt) = back_iv_candidates;
        let mut primary: Option<(usize, IvKind, u64, Value, Value, bool)> = None;
        for (idx, &pv) in header_params.iter().enumerate() {
            if f.value_type(pv) != ptr_ty {
                continue;
            }
            let Some(st0) = match_step_const(f, ba0[idx], pv, ptr_ty) else { continue };
            if st0 <= 0 {
                continue;
            }
            if let Some(ref ba1) = ba1_opt {
                let Some(st1) = match_step_const(f, ba1[idx], pv, ptr_ty) else { continue };
                if st1 != st0 {
                    continue;
                }
            }
            let step = st0 as u64;
            let cmp_val = if shape_kind == LoopShape::BodyLatch { ba0[idx] } else { pv };
            let Some((Some(end_val), cond_cont_on_true)) =
                match_bound_cond(f, &iblock, &lp.blocks, bound_cond, cmp_val, Direction::Forward)
            else {
                continue;
            };
            if cond_cont_on_true != bound_cont_on_true {
                continue;
            }
            if step == 1
                && let Some(base) = match_index_addr(f, &iblock, &lp.blocks, pv, elem_bytes, load_addr)
            {
                primary = Some((idx, IvKind::Index { base }, 1, ba0[idx], end_val, false));
                break;
            }
            if step == u64::from(elem_bytes) {
                if strip_nonnull(f, load_addr) == pv {
                    primary = Some((idx, IvKind::Pointer, u64::from(elem_bytes), ba0[idx], end_val, false));
                    break;
                }
                if let Some((b2, _, _, _, addr2)) = second_raw
                    && b2 == load_blk
                    && strip_nonnull(f, addr2) == pv
                {
                    primary = Some((idx, IvKind::Pointer, u64::from(elem_bytes), ba0[idx], end_val, true));
                    break;
                }
            }
        }
        let Some((iv_param_idx, iv_kind, iv_step, iv_next, end_val, swap_loads)) = primary else { continue };
        if swap_loads && let Some((_b2, i2, val2, flags2, _addr2)) = second_raw {
            second_raw = Some((load_blk, load_inst, load_val, load_flags, load_addr));
            load_inst = i2;
            load_val = val2;
            load_flags = flags2;
        }
        let iv_val = header_params[iv_param_idx];

        // Identify optional companion pointer IV (for 3-param 2-input pointer count) and accumulator.
        let (comp_ptr, acc_param_idx) = if n_params == 3 {
            if iv_kind != IvKind::Pointer {
                continue;
            }
            let Some((_, _, _, _, addr2)) = second_raw else { continue };
            let mut found_comp: Option<(usize, Value, Value)> = None;
            for (idx, &pv) in header_params.iter().enumerate() {
                if idx == iv_param_idx || f.value_type(pv) != ptr_ty {
                    continue;
                }
                let Some(st0) = match_step_const(f, ba0[idx], pv, ptr_ty) else { continue };
                if st0 != elem_bytes as i64 {
                    continue;
                }
                if let Some(ref ba1) = ba1_opt
                    && match_step_const(f, ba1[idx], pv, ptr_ty) != Some(st0)
                {
                    continue;
                }
                if strip_nonnull(f, addr2) == strip_nonnull(f, pv) {
                    found_comp = Some((idx, pv, ba0[idx]));
                    break;
                }
            }
            let Some(cp) = found_comp else { continue };
            let acc_idx = 3 - iv_param_idx - cp.0;
            (Some(cp), acc_idx)
        } else {
            (None, 1 - iv_param_idx)
        };
        let acc_val = header_params[acc_param_idx];
        let acc_ty = f.value_type(acc_val);
        if !matches!(acc_ty, Type::I32 | Type::I64) {
            continue;
        }
        let acc_next = if acc_exit_val != Value::INVALID { acc_exit_val } else { ba0[acc_param_idx] };

        // Check full-traversal footprint & pointer stride congruence for load A (Lean W27 T22, W28 T1–T5, W29).
        let ext_inits: SmallVec<[Value; 4]> = ext_edges
            .iter()
            .map(|&(t, e_idx)| f.resolve(f.list(edge(f, t, e_idx).args)[iv_param_idx]))
            .collect();
        let ext_preds: SmallVec<[Block; 4]> = ext_edges.iter().map(|&(t, _)| iblock[t.index()]).collect();
        let cctx = CertCtx {
            decls: cx.decls,
            header,
            loop_blocks: &lp.blocks,
            ext_preds: &ext_preds,
            cfg,
            dt,
            iblock: &iblock,
        };
        let cert = certify_footprint(f, cctx, Direction::Forward, iv_kind, &ext_inits, Some(end_val), elem_bytes)
            .filter(|c| checks_available(f, &iblock, dt, header, &c.checks));
        let mut subslice_checks = SmallVec::new();
        let (known_start_le_end, cert_kind) = match cert {
            Some(c) => {
                subslice_checks = c.checks;
                (c.ordered, Some(c.cert_kind))
            }
            None => {
                if iv_kind == IvKind::Pointer
                    && !ext_inits
                        .iter()
                        .all(|&init| match_any_ptr_stride_congruent(f, strip_nonnull(f, init), elem_bytes, end_val))
                {
                    continue;
                }
                let known = matches!(iv_kind, IvKind::Index { .. }) && ext_inits.iter().all(|&v| is_const_zero(f, v));
                (known, None)
            }
        };

        // Validate optional second lockstep load (`LoadB`, Wave 28.1) with Astra 6 P0 guard:
        // if `load_b` is NOT in the single unconditionally-executed `load_blk`, it MUST be certified
        // so eager SIMD loads can never fault when a short-circuit guard skips `load_b` (Lean W28 T13).
        let second = if let Some((b2, i2, val2, flags2, addr2)) = second_raw {
            let uncond_b = b2 == load_blk;
            match iv_kind {
                IvKind::Index { .. } => {
                    let Some(base2) = match_index_addr(f, &iblock, &lp.blocks, iv_val, elem_bytes, addr2) else {
                        continue;
                    };
                    let cert_b = certify_footprint(
                        f,
                        cctx,
                        Direction::Forward,
                        IvKind::Index { base: base2 },
                        &ext_inits,
                        Some(end_val),
                        elem_bytes,
                    )
                    .filter(|c| checks_available(f, &iblock, dt, header, &c.checks))
                    .map(|c| {
                        c.checks.iter().for_each(|&c| add_check(&mut subslice_checks, c));
                        c.cert_kind
                    });
                    if !uncond_b && cert_b.is_none() {
                        continue;
                    }
                    Some(SecondLoad {
                        inst: i2,
                        val: val2,
                        flags: flags2,
                        index_base: Some(base2),
                        cert_kind: cert_b,
                    })
                }
                IvKind::Pointer => {
                    let Some((c_idx, _, _)) = comp_ptr else { continue };
                    let comp_inits: SmallVec<[Value; 4]> = ext_edges
                        .iter()
                        .map(|&(t, e_idx)| f.resolve(f.list(edge(f, t, e_idx).args)[c_idx]))
                        .collect();
                    let cert_b = {
                        let first_p1 = strip_nonnull(f, ext_inits[0]);
                        if ext_inits.iter().all(|&v| strip_nonnull(f, v) == first_p1)
                            && let Some(cnt) = extract_ptr_elem_count(f, first_p1, elem_bytes, end_val)
                        {
                            certify_companion_ptr(f, cctx, Direction::Forward, &comp_inits, cnt, elem_bytes)
                        } else {
                            None
                        }
                    };
                    if !uncond_b && cert_b.is_none() {
                        continue;
                    }
                    Some(SecondLoad {
                        inst: i2,
                        val: val2,
                        flags: flags2,
                        index_base: None,
                        cert_kind: cert_b,
                    })
                }
            }
        } else {
            None
        };

        // Match predicate expression for the accumulator increment.
        let mc = PredMatchCtx {
            f,
            iblock: &iblock,
            loop_blocks: &lp.blocks,
            load_val,
            load_b_val: second.map(|s| s.val),
            elem_ty: load_ty,
            target,
        };
        let (pred, count_on_true) = match acc_src {
            AccSource::Branchless => {
                let Some(r) = match_branchless_count_update(mc, acc_val, acc_ty, ba0[acc_param_idx], 0) else {
                    continue;
                };
                r
            }
            AccSource::Diamond { chain, then_acc, else_acc } => {
                let (ta, ea) = if then_acc == Value::INVALID {
                    let Some(ref ba1) = ba1_opt else { continue };
                    (ba0[acc_param_idx], ba1[acc_param_idx])
                } else {
                    if ba0[acc_param_idx] != acc_exit_val {
                        continue;
                    }
                    (then_acc, else_acc)
                };
                let (pred_expr, base_pol) = if chain.len() == 1 {
                    let (cc, pol) = chain[0];
                    let Some(p) = match_top_pred_expr(mc, cc, 0) else { continue };
                    (p, pol)
                } else {
                    let mut acc: Option<PredExpr> = None;
                    let mut ok = true;
                    for &(cc, pol) in &chain {
                        let Some(mut p) = match_top_pred_expr(mc, cc, 0) else {
                            ok = false;
                            break;
                        };
                        if !pol {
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
                if is_acc_plus_one(f, ta, acc_val, acc_ty) && ea == acc_val {
                    (pred_expr, base_pol)
                } else if ta == acc_val && is_acc_plus_one(f, ea, acc_val, acc_ty) {
                    (pred_expr, !base_pol)
                } else if is_acc_plus_one(f, ta, acc_val, acc_ty)
                    && let Some((p2, pol2)) = match_branchless_count_update(mc, acc_val, acc_ty, ea, 0)
                {
                    let p1 = if base_pol { pred_expr } else { PredExpr::Not(Box::new(pred_expr)) };
                    let p2 = if pol2 { p2 } else { PredExpr::Not(Box::new(p2)) };
                    (PredExpr::Or(Box::new(p1), Box::new(p2)), true)
                } else if is_acc_plus_one(f, ea, acc_val, acc_ty)
                    && let Some((p2, pol2)) = match_branchless_count_update(mc, acc_val, acc_ty, ta, 0)
                {
                    let p1 = if base_pol { PredExpr::Not(Box::new(pred_expr)) } else { pred_expr };
                    let p2 = if pol2 { p2 } else { PredExpr::Not(Box::new(p2)) };
                    (PredExpr::Or(Box::new(p1), Box::new(p2)), true)
                } else {
                    continue;
                }
            }
        };

        // Validate exit arguments & external direct uses.
        if shape_kind == LoopShape::BodyLatch {
            let ex_ok = exit_args.iter().all(|&v| {
                v == acc_next
                    || v == iv_next
                    || v == end_val
                    || comp_ptr.is_some_and(|(_, _, c_next)| v == c_next)
                    || iconst_of(f, v).is_some()
                    || is_loop_invariant(f, &iblock, &lp.blocks, v)
            });
            if !ex_ok {
                continue;
            }
        }
        let mut loop_defs: SmallVec<[Value; 16]> = SmallVec::new();
        for &pv in header_params {
            loop_defs.push(pv);
        }
        for &b in &lp.blocks {
            if b != header {
                for &pv in f.block_params(b) {
                    loop_defs.push(pv);
                }
            }
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    loop_defs.push(r);
                }
            }
        }
        let ex_unique_pred = shape_kind != LoopShape::BodyLatch && cfg.preds(exit) == [header];
        let mut ext_ok = true;
        for &dv in &loop_defs {
            let ext_blks = external_direct_uses(f, &lp.blocks, dv);
            if ext_blks.is_empty() {
                continue;
            }
            if ex_unique_pred && ext_blks.iter().all(|&ub| dt.dominates(exit, ub)) {
                continue;
            }
            ext_ok = false;
            break;
        }
        if !ext_ok {
            continue;
        }

        return Some(CountPlan {
            shape_kind,
            header,
            loop_blocks: lp.blocks.iter().copied().collect(),
            exit,
            exit_args,
            iv_param_idx,
            iv_next,
            iv_kind,
            iv_step,
            end_val,
            acc_param_idx,
            acc_val,
            acc_next,
            acc_ty,
            comp_ptr,
            known_start_le_end,
            subslice_checks,
            cert_kind,
            load_inst,
            load_ty,
            load_flags,
            second,
            vec_shape,
            pred,
            count_on_true,
        });
    }
    None
}

/// Applies Wave 27.2b SIMD predicate-count vectorization; returns `(vec_hdr, plan.header)`.
fn apply_count_plan(f: &mut Function, target: SearchTarget, plan: CountPlan) -> (Block, Block) {
    let ptr_ty = f.ptr_ty();
    let loc_from = plan.load_inst;
    let vl = plan.vec_shape.lanes() as u64;
    let elem_bytes = plan.load_ty.bytes() as u64;
    let chunk_step = vl * plan.iv_step;

    let vec_pre = f.create_block();
    let vec_hdr = f.create_block();
    let vec_body = f.create_block();
    let vec_tail_chk = (plan.shape_kind == LoopShape::BodyLatch).then(|| f.create_block());

    let n_params = if plan.comp_ptr.is_some() { 3 } else { 2 };
    let mut pre_params: SmallVec<[Value; 3]> = SmallVec::new();
    let mut hdr_params: SmallVec<[Value; 3]> = SmallVec::new();
    for p_idx in 0..n_params {
        let ty = if p_idx == plan.acc_param_idx { plan.acc_ty } else { ptr_ty };
        pre_params.push(f.append_block_param(vec_pre, ty));
        hdr_params.push(f.append_block_param(vec_hdr, ty));
    }
    let pre_iv = pre_params[plan.iv_param_idx];
    let v_iv = hdr_params[plan.iv_param_idx];
    let v_acc = hdr_params[plan.acc_param_idx];
    let pre_comp = plan.comp_ptr.map(|(idx, _, _)| pre_params[idx]);
    let v_comp = plan.comp_ptr.map(|(idx, _, _)| hdr_params[idx]);

    // Redirect all external incoming edges targeting `plan.header` to `vec_pre`.
    let orig_layout: Vec<Block> = f.layout.clone();
    for &b in &orig_layout {
        if plan.loop_blocks.contains(&b) {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        redirect_edges_to(f, t, plan.header, vec_pre);
    }

    let (step_ci, step_cv) = make_const(f, ptr_ty, chunk_step as u128).unwrap();
    f.copy_loc(loc_from, step_ci);
    f.append_inst(vec_pre, step_ci);
    let end_val_pre = if let Some((ty, k)) = iconst_of(f, plan.end_val) {
        let (ci, cv) = make_const(f, ty, k).unwrap();
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_pre, ci);
        cv
    } else {
        plan.end_val
    };

    // Build `vec_body`: wide load(s), predicate mask, ISA-optimal chunk count (Lean W27 T17–T21, W28 T11–T12).
    let (load_addr, idx_off_val) = match plan.iv_kind {
        IvKind::Pointer => (v_iv, None),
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
            (av, Some(off_val))
        }
    };
    let wide_flags = plan.cert_kind.map_or_else(|| plan.load_flags.widened(), |ck| ck.wide_flags(plan.load_flags));
    let (vload_i, vload_v) = make1(
        f,
        InstData::Load { ty: plan.vec_shape.vec_type(), flags: wide_flags, addr: load_addr, offset: 0 },
        plan.vec_shape.vec_type(),
    );
    f.copy_loc(loc_from, vload_i);
    f.append_inst(vec_body, vload_i);

    let vload_b_v = plan.second.map(|sec| {
        let load_b_addr = match sec.index_base {
            Some(base_b) => {
                let off_val = idx_off_val.expect("index mode offset");
                let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [base_b, off_val] }, ptr_ty);
                f.copy_loc(sec.inst, ai);
                f.append_inst(vec_body, ai);
                av
            }
            None => v_comp.expect("pointer-mode count second load requires companion IV"),
        };
        let wide_flags_b = sec.cert_kind.map_or_else(|| sec.flags.widened(), |ck| ck.wide_flags(sec.flags));
        let (vli, vlv) = make1(
            f,
            InstData::Load { ty: plan.vec_shape.vec_type(), flags: wide_flags_b, addr: load_b_addr, offset: 0 },
            plan.vec_shape.vec_type(),
        );
        f.copy_loc(sec.inst, vli);
        f.append_inst(vec_body, vli);
        vlv
    });

    let ec = PredEmitCtx {
        pre_blk: vec_pre,
        body_blk: vec_body,
        shape: plan.vec_shape,
        vec_load: vload_v,
        vec_load_b: vload_b_v,
        loc_from,
        target,
    };
    let mask_v = emit_pred_root(f, ec, &plan.pred, !plan.count_on_true);
    let mask_shape = plan.vec_shape.as_int();

    let (raw_cnt, raw_ty) = if target.use_umax_i8x16 {
        // Apple Silicon / AArch64 NEON (Lean T18–T19): `Band(mask, splat(1))` -> `VReduce::Iadd` (`addv`/`addp`).
        let lane_ty = mask_shape.lane_ty();
        let (ci, cv) = make_const(f, lane_ty, 1).unwrap();
        let (si, one_splat) = make1(f, InstData::Splat { shape: mask_shape, arg: cv }, mask_shape.vec_type());
        f.copy_loc(loc_from, ci);
        f.copy_loc(loc_from, si);
        f.append_inst(vec_pre, ci);
        f.append_inst(vec_pre, si);
        let (bi, bv) = make1(
            f,
            InstData::VBinary { op: BinaryOp::Band, shape: mask_shape, args: [mask_v, one_splat] },
            mask_shape.vec_type(),
        );
        let (ri, rv) = make1(
            f,
            InstData::VReduce { op: BinaryOp::Iadd, shape: mask_shape, arg: bv },
            lane_ty,
        );
        f.copy_loc(loc_from, bi);
        f.copy_loc(loc_from, ri);
        f.append_inst(vec_body, bi);
        f.append_inst(vec_body, ri);
        (rv, lane_ty)
    } else {
        // x86-64 (SSE/AVX2) & Wasm32 SIMD128 (Lean T17): `VBitmask` -> `Popcnt`.
        let bm_ty = mask_shape.bitmask_ty();
        let (bi, bv) = make1(f, InstData::VBitmask { shape: mask_shape, arg: mask_v }, bm_ty);
        let (pi, pv) = make1(f, InstData::Unary { op: UnaryOp::Popcnt, arg: bv, ty: bm_ty }, bm_ty);
        f.copy_loc(loc_from, bi);
        f.copy_loc(loc_from, pi);
        f.append_inst(vec_body, bi);
        f.append_inst(vec_body, pi);
        (pv, bm_ty)
    };

    let chunk_cnt = if raw_ty == plan.acc_ty {
        raw_cnt
    } else if plan.acc_ty.bits() > raw_ty.bits() {
        let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, arg: raw_cnt, ty: plan.acc_ty }, plan.acc_ty);
        f.copy_loc(loc_from, ei);
        f.append_inst(vec_body, ei);
        ev
    } else {
        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, arg: raw_cnt, ty: plan.acc_ty }, plan.acc_ty);
        f.copy_loc(loc_from, ti);
        f.append_inst(vec_body, ti);
        tv
    };

    let (acci, accv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_acc, chunk_cnt] }, plan.acc_ty);
    let (next_ivi, next_ivv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [v_iv, step_cv] }, ptr_ty);
    f.copy_loc(loc_from, acci);
    f.copy_loc(loc_from, next_ivi);
    f.append_inst(vec_body, acci);
    f.append_inst(vec_body, next_ivi);
    let next_comp_v = v_comp.map(|vc| {
        let (ci, cv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [vc, step_cv] }, ptr_ty);
        f.copy_loc(loc_from, ci);
        f.append_inst(vec_body, ci);
        cv
    });

    let mut adv_args: SmallVec<[Value; 3]> = SmallVec::new();
    for p_idx in 0..n_params {
        if p_idx == plan.iv_param_idx {
            adv_args.push(next_ivv);
        } else if p_idx == plan.acc_param_idx {
            adv_args.push(accv);
        } else {
            adv_args.push(next_comp_v.unwrap());
        }
    }
    let adv_list = f.make_list(&adv_args);
    let jmp_back = f.make_inst(InstData::Jump { dest: BlockCall { block: vec_hdr, args: adv_list } }, &[]);
    f.copy_loc(loc_from, jmp_back);
    f.append_inst(vec_body, jmp_back);

    // Build `vec_hdr`: `rem = end - v_iv`, `has_chunk = rem >=u chunk_step`.
    let (remi, remv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [end_val_pre, v_iv] }, ptr_ty);
    let (hasi, hasv) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [remv, step_cv] }, Type::I8);
    f.copy_loc(loc_from, remi);
    f.copy_loc(loc_from, hasi);
    f.append_inst(vec_hdr, remi);
    f.append_inst(vec_hdr, hasi);

    let hdr_to_scalar = f.make_list(&hdr_params);
    let fall_dest = match vec_tail_chk {
        Some(tc) => BlockCall { block: tc, args: ValueList::EMPTY },
        None => BlockCall { block: plan.header, args: hdr_to_scalar },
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

    if let Some(tc) = vec_tail_chk {
        let (zi, zv) = make_const(f, ptr_ty, 0).unwrap();
        let (eqi, eqv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [remv, zv] }, Type::I8);
        f.copy_loc(loc_from, zi);
        f.copy_loc(loc_from, eqi);
        f.append_inst(tc, zi);
        f.append_inst(tc, eqi);
        let mut ex_rebuilt: SmallVec<[Value; 4]> = SmallVec::new();
        for &a in &plan.exit_args {
            if a == plan.acc_next || a == plan.acc_val {
                ex_rebuilt.push(v_acc);
            } else if a == plan.iv_next {
                ex_rebuilt.push(v_iv);
            } else if plan.comp_ptr.is_some_and(|(_, _, c_next)| a == c_next) {
                ex_rebuilt.push(v_comp.unwrap());
            } else if let Some((ty, k)) = iconst_of(f, a) {
                let (ci, cv) = make_const(f, ty, k).unwrap();
                f.copy_loc(loc_from, ci);
                f.append_inst(tc, ci);
                ex_rebuilt.push(cv);
            } else {
                ex_rebuilt.push(a);
            }
        }
        let ex_list = f.make_list(&ex_rebuilt);
        let br_tc = f.make_inst(
            InstData::Brif {
                cond: eqv,
                then_dest: BlockCall { block: plan.exit, args: ex_list },
                else_dest: BlockCall { block: plan.header, args: hdr_to_scalar },
            },
            &[],
        );
        f.copy_loc(loc_from, br_tc);
        f.append_inst(tc, br_tc);
    }

    // Finish `vec_pre`:
    // 1. Order guard (`pre_iv <=u end` / `<u` for `BodyLatch`) when not statically known.
    // 2. For uncertified `IvKind::Index { base }`, emit a runtime non-wrapping address-footprint
    //    guard `end * elem <= (MAX_PTR - base)` (Lean Wave 27 T22b, Astra 6 P0-3) so wide
    //    loads can never cross the Wasm32/64 address-space boundary where wrapping scalar loads
    //    would not trap.
    let pre_list = f.make_list(&pre_params);
    let mut pre_guard: Option<Value> = None;
    if !plan.known_start_le_end || plan.shape_kind == LoopShape::BodyLatch {
        let cc = if plan.shape_kind == LoopShape::BodyLatch { IntCC::Ult } else { IntCC::Ule };
        let (gi, gv) = make1(f, InstData::Icmp { cc, args: [pre_iv, end_val_pre] }, Type::I8);
        f.copy_loc(loc_from, gi);
        f.append_inst(vec_pre, gi);
        pre_guard = Some(gv);
    }
    pre_guard = emit_subslice_checks(f, vec_pre, &plan.subslice_checks, pre_guard, loc_from);
    let emit_index_nonwrap = |f: &mut Function, base: Value, pre_guard: &mut Option<Value>| {
        let max_ptr: u128 = if f.ptr_32 { u32::MAX as u128 } else { u64::MAX as u128 };
        let (mi, mv) = make_const(f, ptr_ty, max_ptr).unwrap();
        let (ai, avail) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [mv, base] }, ptr_ty);
        f.copy_loc(loc_from, mi);
        f.copy_loc(loc_from, ai);
        f.append_inst(vec_pre, mi);
        f.append_inst(vec_pre, ai);
        let nonwrap = if elem_bytes == 1 {
            let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [avail, end_val_pre] }, Type::I8);
            f.copy_loc(loc_from, ci);
            f.append_inst(vec_pre, ci);
            cv
        } else {
            let (mei, mev) = make_const(f, ptr_ty, max_ptr / (elem_bytes as u128)).unwrap();
            let (mci, mcv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [end_val_pre, mev] }, Type::I8);
            let (shi, shv) = make_const(f, ptr_ty, elem_bytes.trailing_zeros() as u128).unwrap();
            let (ebi, ebv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [end_val_pre, shv] }, ptr_ty);
            let (aci, acv) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [avail, ebv] }, Type::I8);
            let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [mcv, acv] }, Type::I8);
            for inst in [mei, mci, shi, ebi, aci, bi] {
                f.copy_loc(loc_from, inst);
                f.append_inst(vec_pre, inst);
            }
            bv
        };
        *pre_guard = Some(match *pre_guard {
            None => nonwrap,
            Some(prev) => {
                let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [prev, nonwrap] }, Type::I8);
                f.copy_loc(loc_from, bi);
                f.append_inst(vec_pre, bi);
                bv
            }
        });
    };
    if plan.cert_kind.is_none()
        && let IvKind::Index { base } = plan.iv_kind
    {
        emit_index_nonwrap(f, base, &mut pre_guard);
    }
    if let Some(sec) = plan.second
        && sec.cert_kind.is_none()
    {
        match sec.index_base {
            Some(base_b) => emit_index_nonwrap(f, base_b, &mut pre_guard),
            None => {
                // Uncertified companion pointer `pre_comp`: guard `MAX_PTR - pre_comp >= (end - pre_iv)`
                // so wide loads on the second slice cannot wrap the address-space boundary (Lean W28 T2).
                let max_ptr: u128 = if f.ptr_32 { u32::MAX as u128 } else { u64::MAX as u128 };
                let (mi, mv) = make_const(f, ptr_ty, max_ptr).unwrap();
                let (ai, avail) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [mv, pre_comp.unwrap()] }, ptr_ty);
                let (si, span) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [end_val_pre, pre_iv] }, ptr_ty);
                let (ci, nonwrap) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [avail, span] }, Type::I8);
                for inst in [mi, ai, si, ci] {
                    f.copy_loc(loc_from, inst);
                    f.append_inst(vec_pre, inst);
                }
                pre_guard = Some(match pre_guard {
                    None => nonwrap,
                    Some(prev) => {
                        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [prev, nonwrap] }, Type::I8);
                        f.copy_loc(loc_from, bi);
                        f.append_inst(vec_pre, bi);
                        bv
                    }
                });
            }
        }
    }
    if let Some(gv) = pre_guard {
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
    } else {
        let jmp_pre = f.make_inst(InstData::Jump { dest: BlockCall { block: vec_hdr, args: pre_list } }, &[]);
        f.copy_loc(loc_from, jmp_pre);
        f.append_inst(vec_pre, jmp_pre);
    }

    let insert_pos = f.layout.iter().position(|&b| b == plan.header).unwrap();
    let mut new_blks: SmallVec<[Block; 4]> = SmallVec::new();
    new_blks.push(vec_pre);
    new_blks.push(vec_hdr);
    new_blks.push(vec_body);
    if let Some(tc) = vec_tail_chk {
        new_blks.push(tc);
    }
    f.layout.splice(insert_pos..insert_pos, new_blks);
    crate::util::pipe_fast_mark_cfg_dirty();
    (vec_hdr, plan.header)
}

/// Runs Wave 27.2b cross-architecture SIMD predicate-count vectorization.
/// Returns the headers (`vec_hdr` and scalar tail `header`) that subsequent
/// loop vectorization (`vectorize_loops`) must skip so tails are never double-vectorized.
pub(crate) fn run_count(f: &mut Function, cx: &PassCtx, avx2: bool) -> SmallVec<[Block; 8]> {
    let mut skipped: SmallVec<[Block; 8]> = SmallVec::new();
    let Some(target) = SearchTarget::for_func(f, cx, avx2) else {
        return skipped;
    };
    if f.layout.len() < 2 {
        return skipped;
    }
    for _ in 0..16 {
        let Some(plan) = find_one_count_plan(f, cx, target, &skipped) else {
            break;
        };
        let (vhdr, shdr) = apply_count_plan(f, target, plan);
        skipped.push(vhdr);
        skipped.push(shdr);
    }
    skipped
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

    fn run_count_target(src: &str, x86_64: bool, aarch64: bool, avx2: bool, wasm: bool) -> (Module, bool) {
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
            !run_count(f, &cx, avx2).is_empty()
        };
        verify_module(&m).unwrap();
        (m, changed)
    }

    #[test]
    fn wave27_reverse_index_and_pointer_search_match_interpreter_across_all_archs() {
        // 1. Reverse index search: `while i > 0 { i -= 1; if s[i] == needle { return i; } } return len;`
        let rev_idx = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  jump block1(v1)
block1(v3: i64):
  v4 = iconst.i64 0
  v5 = icmp ugt v3, v4
  brif v5, block2, block3
block2:
  v6 = iconst.i64 1
  v7 = isub v3, v6
  v8 = iadd v0, v7
  v9 = load.i8 v8
  v10 = icmp eq v9, v2
  brif v10, block4(v7), block1(v7)
block3:
  return v1
block4(v11: i64):
  return v11
}
"#;
        let orig = parse_module(rev_idx).unwrap();
        let fid = orig.decls.func_by_name("f").unwrap();
        let (opt_avx2, ch_avx2) = run_target(rev_idx, true, false, true, false);
        assert!(ch_avx2);
        let txt_avx2 = dump(&opt_avx2);
        assert!(txt_avx2.contains("vbitmask.i8x32"), "expected AVX2 vbitmask.i8x32:\n{txt_avx2}");
        assert!(txt_avx2.contains("clz.i32"), "expected reverse clz.i32:\n{txt_avx2}");

        let (opt_a64, ch_a64) = run_target(rev_idx, false, true, false, false);
        assert!(ch_a64);
        let txt_a64 = dump(&opt_a64);
        assert!(txt_a64.contains("vreduce_umax.i8x16"), "expected AArch64 NEON umaxv:\n{txt_a64}");
        assert!(txt_a64.contains("clz.i32"), "expected AArch64 reverse clz.i32:\n{txt_a64}");

        let rev_idx_w32 = rev_idx.replace("i64", "i32");
        let (opt_w32, ch_w32) = run_target(&rev_idx_w32, false, false, false, true);
        assert!(ch_w32);
        assert!(dump(&opt_w32).contains("vbitmask.i8x16"));
        assert!(dump(&opt_w32).contains("clz.i32"));

        // Exhaustive interpreter checks across boundary lengths & multiple-hit last-lane selection.
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65] {
            let mut cases: Vec<Vec<u8>> = vec![vec![b'a'; len]];
            if len > 0 {
                let mut first = vec![b'a'; len];
                first[0] = b'Z';
                cases.push(first);
                let mut last = vec![b'a'; len];
                last[len - 1] = b'Z';
                cases.push(last);
                let mut multi = vec![b'a'; len];
                multi[0] = b'Z';
                multi[len / 2] = b'Z';
                if len > 16 {
                    multi[len - 16] = b'Z';
                }
                cases.push(multi);
            }
            for buf in &cases {
                let want = eval_slice_u64(&orig, fid, buf, &[forge_interp::Val::i8(b'Z' as i8)]);
                let got_avx2 = eval_slice_u64(&opt_avx2, fid, buf, &[forge_interp::Val::i8(b'Z' as i8)]);
                let got_a64 = eval_slice_u64(&opt_a64, fid, buf, &[forge_interp::Val::i8(b'Z' as i8)]);
                assert_eq!(got_avx2, want, "avx2 mismatch len={len}");
                assert_eq!(got_a64, want, "aarch64 mismatch len={len}");
            }
        }

        // 2. Reverse pointer IV (`slice::Iter::next_back` + companion IV counting steps from end).
        let rev_ptr = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = iadd v0, v1
  v4 = iconst.i64 0
  jump block1(v3, v4)
block1(v5: i64, v6: i64):
  v7 = icmp ne v5, v0
  brif v7, block2, block3
block2:
  v8 = iconst.i64 -1
  v9 = iadd v5, v8
  v10 = nonnull.i64 v9
  v11 = load.i8 v10
  v12 = icmp eq v11, v2
  v13 = iconst.i64 1
  v14 = iadd v6, v13
  brif v12, block4(v6), block1(v9, v14)
block3:
  v15 = iconst.i64 9999
  return v15
block4(v16: i64):
  return v16
}
"#;
        let orig_p = parse_module(rev_ptr).unwrap();
        let fid_p = orig_p.decls.func_by_name("f").unwrap();
        let (opt_p, ch_p) = run_target(rev_ptr, true, false, true, false);
        assert!(ch_p);
        for len in [0usize, 1, 15, 32, 33, 70] {
            let mut buf = vec![b'.'; len];
            if len > 5 {
                buf[2] = b'X';
                buf[len - 4] = b'X';
            }
            let want = eval_slice_u64(&orig_p, fid_p, &buf, &[forge_interp::Val::i8(b'X' as i8)]);
            let got = eval_slice_u64(&opt_p, fid_p, &buf, &[forge_interp::Val::i8(b'X' as i8)]);
            assert_eq!(got, want, "rev_ptr companion mismatch len={len}");
        }
    }

    #[test]
    fn wave27_predicate_count_vectorizes_across_x86_avx2_aarch64_and_wasm() {
        // 1. UTF-8 non-continuation count `(b & 0xC0) != 0x80` with diamond branch + initial acc = 7.
        let utf8_diamond = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 7
  jump block1(v2, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2, block5
block2:
  v7 = iadd v0, v4
  v8 = load.i8 v7
  v9 = iconst.i8 192
  v10 = band v8, v9
  v11 = iconst.i8 128
  v12 = icmp ne v10, v11
  v13 = iconst.i64 1
  v14 = iadd v4, v13
  brif v12, block3, block4
block3:
  v15 = iconst.i64 1
  v16 = iadd v5, v15
  jump block1(v14, v16)
block4:
  jump block1(v14, v5)
block5:
  return v5
}
"#;
        let orig = parse_module(utf8_diamond).unwrap();
        let fid = orig.decls.func_by_name("f").unwrap();

        // x86-64 AVX2: 32 bytes/iter via vbitmask.i8x32 + popcnt
        let (opt_avx2, ch_avx2) = run_count_target(utf8_diamond, true, false, true, false);
        assert!(ch_avx2);
        let txt_avx2 = dump(&opt_avx2);
        assert!(txt_avx2.contains("vbitmask.i8x32"), "expected AVX2 vbitmask.i8x32:\n{txt_avx2}");
        assert!(txt_avx2.contains("popcnt.i32"), "expected popcnt.i32:\n{txt_avx2}");

        // Apple Silicon AArch64 NEON: 16 bytes/iter via vband.i8x16 + vreduce.iadd.i8x16 (ZERO vbitmask!)
        let (opt_a64, ch_a64) = run_count_target(utf8_diamond, false, true, false, false);
        assert!(ch_a64);
        let txt_a64 = dump(&opt_a64);
        assert!(txt_a64.contains("vreduce_iadd.i8x16"), "expected AArch64 NEON addv:\n{txt_a64}");
        assert!(!txt_a64.contains("vbitmask"), "AArch64 count must not emit vbitmask:\n{txt_a64}");

        // Wasm32 SIMD128: 16 bytes/iter via vbitmask.i8x16 + popcnt.i32
        let utf8_w32 = utf8_diamond.replace("i64", "i32");
        let (opt_w32, ch_w32) = run_count_target(&utf8_w32, false, false, false, true);
        assert!(ch_w32);
        let txt_w32 = dump(&opt_w32);
        assert!(txt_w32.contains("vbitmask.i8x16"), "expected Wasm32 vbitmask.i8x16:\n{txt_w32}");
        assert!(txt_w32.contains("popcnt.i32"), "expected Wasm32 popcnt.i32:\n{txt_w32}");

        // Exhaustive interpreter check over full 0..=255 byte range & edge lengths.
        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 64, 137] {
            let buf: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let want = eval_slice_u64(&orig, fid, &buf, &[]);
            assert_eq!(eval_slice_u64(&opt_avx2, fid, &buf, &[]), want, "avx2 count mismatch len={len}");
            assert_eq!(eval_slice_u64(&opt_a64, fid, &buf, &[]), want, "a64 count mismatch len={len}");
        }

        // 2. Uncertified branchless full-traversal count (NO `ro_slices`!):
        //    must still vectorize cleanly while preserving plain load flags (NO `readonly`/`notrap`).
        let uncert_branchless = r#"
func @f(i64, i64, i8) -> i64 export {
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2, block3
block2:
  v7 = iadd v0, v4
  v8 = load.i8 v7
  v9 = icmp eq v8, v2
  v10 = uext.i64 v9
  v11 = iadd v5, v10
  v12 = iconst.i64 1
  v13 = iadd v4, v12
  jump block1(v13, v11)
block3:
  return v5
}
"#;
        let orig_u = parse_module(uncert_branchless).unwrap();
        let fid_u = orig_u.decls.func_by_name("f").unwrap();
        let (opt_u, ch_u) = run_count_target(uncert_branchless, true, false, true, false);
        assert!(ch_u);
        let txt_u = dump(&opt_u);
        assert!(txt_u.contains("vbitmask.i8x32"));
        assert!(!txt_u.contains("readonly"), "uncertified count load must not manufacture readonly:\n{txt_u}");
        assert!(!txt_u.contains("notrap"), "uncertified count load must not manufacture notrap:\n{txt_u}");
        let mut buf = vec![b'x'; 75];
        buf[0] = b'\n';
        buf[31] = b'\n';
        buf[32] = b'\n';
        buf[74] = b'\n';
        assert_eq!(
            eval_slice_u64(&opt_u, fid_u, &buf, &[forge_interp::Val::i8(b'\n' as i8)]),
            eval_slice_u64(&orig_u, fid_u, &buf, &[forge_interp::Val::i8(b'\n' as i8)])
        );
        assert_eq!(eval_slice_u64(&opt_u, fid_u, &buf, &[forge_interp::Val::i8(b'\n' as i8)]), 4);

        // 3. Negative test: forward count loop with nonzero load offset `-1` must be rejected.
        let bad_off_count = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i64 0
  jump block1(v3, v3)
block1(v4: i64, v5: i64):
  v6 = icmp ult v4, v1
  brif v6, block2, block3
block2:
  v7 = iadd v0, v4
  v8 = load.i8 v7-1
  v9 = icmp eq v8, v2
  v10 = uext.i64 v9
  v11 = iadd v5, v10
  v12 = iconst.i64 1
  v13 = iadd v4, v12
  jump block1(v13, v11)
block3:
  return v5
}
"#;
        assert!(!run_count_target(bad_off_count, true, false, true, false).1, "count_vec must reject nonzero load offset");

        // 4. Reverse pointer IV with folded `load.i8 v6-1` (`s.iter().rposition`) matches interpreter.
        let rev_folded = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  v3 = nonnull.i64 v0
  v4 = iadd v1, v3
  jump block1(v1, v4)
block1(v5: i64, v6: i64):
  v7 = icmp eq v3, v6
  brif v7, block2, block3
block2:
  return v1
block3:
  v8 = nonnull.i64 v6
  v9 = iconst.i64 -1
  v10 = iadd v8, v9
  v11 = iadd v5, v9
  v12 = load.i8 v6-1
  v13 = icmp eq v2, v12
  brif v13, block4, block1(v11, v10)
block4:
  return v11
}
"#;
        let orig_rf = parse_module(rev_folded).unwrap();
        let fid_rf = orig_rf.decls.func_by_name("f").unwrap();
        let (opt_rf, ch_rf) = run_target(rev_folded, true, false, true, false);
        assert!(ch_rf, "folded offset -1 reverse pointer search must vectorize");
        for len in [0usize, 1, 31, 32, 33, 66] {
            let mut b = vec![b'a'; len];
            if len > 2 {
                b[1] = b'Q';
                b[len - 2] = b'Q';
            }
            assert_eq!(
                eval_slice_u64(&opt_rf, fid_rf, &b, &[forge_interp::Val::i8(b'Q' as i8)]),
                eval_slice_u64(&orig_rf, fid_rf, &b, &[forge_interp::Val::i8(b'Q' as i8)]),
                "rev_folded mismatch len={len}"
            );
        }

        // 5. Astra 6 P0-3 & P1-1 regressions:
        //    (a) Uncertified Wasm32 indexed count MUST emit runtime non-wrapping guard
        //        (`0xffffffff - base >=u end` + `brif` fallback, plus `end <=u MAX/4` for `i32`).
        let uncert_w32 = uncert_branchless.replace("i64", "i32");
        let (opt_uw32, ch_uw32) = run_count_target(&uncert_w32, false, false, false, true);
        assert!(ch_uw32);
        let txt_uw32 = dump(&opt_uw32);
        assert!(
            (txt_uw32.contains("iconst.i32 4294967295") || txt_uw32.contains("iconst.i32 -1"))
                && txt_uw32.contains("icmp uge")
                && txt_uw32.contains("block1("),
            "uncertified Wasm32 indexed count must emit MAX_PTR non-wrap guard + scalar fallback:\n{txt_uw32}"
        );

        let uncert_w32_i32 = r#"
func @f(i32, i32, i32) -> i32 export {
block0(v0: i32, v1: i32, v2: i32):
  z = iconst.i32 0
  jump block1(z, z)
block1(i: i32, acc: i32):
  c = icmp ult i, v1
  brif c, block2, block3
block2:
  sh = iconst.i32 2
  off = ishl i, sh
  addr = iadd v0, off
  x = load.i32 addr
  eq = icmp eq x, v2
  inc = uext.i32 eq
  acc2 = iadd acc, inc
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let (opt_uw32_4, ch_uw32_4) = run_count_target(uncert_w32_i32, false, false, false, true);
        assert!(ch_uw32_4);
        let txt_uw32_4 = dump(&opt_uw32_4);
        assert!(
            txt_uw32_4.contains("iconst.i32 1073741823") && txt_uw32_4.contains("icmp ule"),
            "scaled uncertified Wasm32 count must guard end <=u MAX_PTR/4:\n{txt_uw32_4}"
        );

        //    (b) Pointer stride congruence must reject `ishl.i32 x, 32` (effective shift 0 mod 32!).
        let bad_shl32 = r#"
func @f(i32, i32, i32) -> i32 export {
block0(v0: i32, v1: i32, v2: i32):
  sh = iconst.i32 32
  bytes = ishl v1, sh
  end = iadd v0, bytes
  z = iconst.i32 0
  jump block1(v0, z)
block1(p: i32, acc: i32):
  c = icmp ult p, end
  brif c, block2, block3
block2:
  x = load.i32 p
  eq = icmp eq x, v2
  inc = uext.i32 eq
  acc2 = iadd acc, inc
  st = iconst.i32 4
  p2 = iadd p, st
  jump block1(p2, acc2)
block3:
  return acc
}
"#;
        assert!(
            !run_count_target(bad_shl32, false, false, false, true).1,
            "ishl.i32 by 32 is effective shift 0 and must not certify 4-byte pointer stride congruence"
        );

        // 6. P2 coverage: full 0..=255 UTF-8 byte table + AArch64 I64x2 -> I32 count reduction +
        //    reverse BodyLatch direct `brif iv_next` + reverse AND-chain with promoted external use.
        let full_256: Vec<u8> = (0u8..=255u8).collect();
        assert_eq!(eval_slice_u64(&opt_avx2, fid, &full_256, &[]), eval_slice_u64(&orig, fid, &full_256, &[]));
        assert_eq!(eval_slice_u64(&opt_a64, fid, &full_256, &[]), eval_slice_u64(&orig, fid, &full_256, &[]));
        assert_eq!(eval_slice_u64(&opt_avx2, fid, &full_256, &[]), 7 + 192);

        let a64_i64_to_i32 = r#"
func @f(i64, i64, i64) -> i32 export {
  ro_slices 0 1 8
block0(v0: i64, v1: i64, v2: i64):
  z64 = iconst.i64 0
  z32 = iconst.i32 0
  jump block1(z64, z32)
block1(i: i64, acc: i32):
  c = icmp ult i, v1
  brif c, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  addr = iadd v0, off
  x = load.i64 addr
  eq = icmp eq x, v2
  inc = uext.i32 eq
  acc2 = iadd acc, inc
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let (opt_i64_a64, ch_i64_a64) = run_count_target(a64_i64_to_i32, false, true, false, false);
        assert!(ch_i64_a64);
        let txt_i64 = dump(&opt_i64_a64);
        assert!(txt_i64.contains("vreduce_iadd.i64x2") && txt_i64.contains("trunc.i32"), "{txt_i64}");

        // Reverse BodyLatch with direct `brif iv_next` (`end_val = None`) and exact multiple len=32.
        let rev_bl = r#"
func @f(i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64, v2: i8):
  brif v1, block1(v1), block3
block1(i: i64):
  one = iconst.i64 1
  i_dec = isub i, one
  addr = iadd v0, i_dec
  x = load.i8 addr
  eq = icmp eq x, v2
  brif eq, block4, block2
block2:
  brif i_dec, block1(i_dec), block3
block3:
  return v1
block4:
  return i_dec
}
"#;
        let orig_bl = parse_module(rev_bl).unwrap();
        let fid_bl = orig_bl.decls.func_by_name("f").unwrap();
        let (opt_bl, ch_bl) = run_target(rev_bl, true, false, true, false);
        assert!(ch_bl);
        for len in [0usize, 1, 31, 32, 33, 64] {
            let mut b = vec![b'.'; len];
            assert_eq!(
                eval_slice_u64(&opt_bl, fid_bl, &b, &[forge_interp::Val::i8(b'!' as i8)]),
                eval_slice_u64(&orig_bl, fid_bl, &b, &[forge_interp::Val::i8(b'!' as i8)]),
                "rev BodyLatch not-found len={len}"
            );
            if len > 0 {
                b[0] = b'!';
                b[len - 1] = b'!';
                assert_eq!(
                    eval_slice_u64(&opt_bl, fid_bl, &b, &[forge_interp::Val::i8(b'!' as i8)]),
                    eval_slice_u64(&orig_bl, fid_bl, &b, &[forge_interp::Val::i8(b'!' as i8)]),
                    "rev BodyLatch hit len={len}"
                );
            }
        }

        // Reverse short-circuit AND-chain (`b != ' ' && b != '\t' -> found_exit`) with promoted direct external use.
        let rev_and_chain = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(v0: i64, v1: i64):
  brif v1, block1(v1), block5
block1(i: i64):
  one = iconst.i64 1
  i_dec = isub i, one
  addr = iadd v0, i_dec
  x = load.i8 addr
  sp = iconst.i8 32
  c1 = icmp eq x, sp
  brif c1, block3, block2
block2:
  tb = iconst.i8 9
  c2 = icmp eq x, tb
  brif c2, block3, block4
block3:
  brif i_dec, block1(i_dec), block5
block4:
  return i
block5:
  z = iconst.i64 0
  return z
}
"#;
        let orig_and = parse_module(rev_and_chain).unwrap();
        let fid_and = orig_and.decls.func_by_name("f").unwrap();
        let (opt_and, ch_and) = run_target(rev_and_chain, true, false, true, false);
        assert!(ch_and, "reverse BodyLatch short-circuit AND-chain must vectorize");
        for len in [0usize, 1, 15, 32, 33, 65] {
            let mut b = vec![b' '; len];
            assert_eq!(eval_slice_u64(&opt_and, fid_and, &b, &[]), eval_slice_u64(&orig_and, fid_and, &b, &[]));
            if len > 4 {
                b[len - 3] = b'\t';
                b[len / 2] = b'A';
                assert_eq!(eval_slice_u64(&opt_and, fid_and, &b, &[]), eval_slice_u64(&orig_and, fid_and, &b, &[]));
            }
        }
    }

    fn eval_two_slices_u64(
        m: &Module,
        fid: FuncId,
        a: &[u8],
        b: &[u8],
        extra: &[forge_interp::Val],
    ) -> u64 {
        let mut interp = forge_interp::Interpreter::new(m);
        let pa = interp.mem.malloc(a.len().max(1) as u64).unwrap();
        if !a.is_empty() {
            interp.mem.slice_mut(pa, a.len() as u64).unwrap().copy_from_slice(a);
        }
        let pb = interp.mem.malloc(b.len().max(1) as u64).unwrap();
        if !b.is_empty() {
            interp.mem.slice_mut(pb, b.len() as u64).unwrap().copy_from_slice(b);
        }
        let mut args = vec![
            forge_interp::Val::u64(pa),
            forge_interp::Val::u64(a.len() as u64),
            forge_interp::Val::u64(pb),
            forge_interp::Val::u64(b.len() as u64),
        ];
        args.extend_from_slice(extra);
        interp.call(fid, &args).unwrap()[0].as_u64()
    }

    #[test]
    fn wave28_two_input_search_and_count_across_all_isas_and_guards() {
        // 1. Forward 2-input mismatch with `end = umin(len_a, len_b)` across x86-64 AVX2, AArch64 NEON, Wasm32 SIMD128.
        let fwd_mismatch = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  pa = iadd a, i
  xa = load.i8 pa
  pb = iadd b, i
  xb = load.i8 pb
  ne = icmp ne xa, xb
  brif ne, block3, block5
block3:
  return i
block4:
  return n
block5:
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2)
}
"#;
        let orig_fm = parse_module(fwd_mismatch).unwrap();
        let fid_fm = orig_fm.decls.func_by_name("f").unwrap();
        let (opt_avx2, ch_avx2) = run_target(fwd_mismatch, true, false, true, false);
        assert!(ch_avx2);
        assert!(dump(&opt_avx2).contains("vbitmask.i8x32"));
        let (opt_a64, ch_a64) = run_target(fwd_mismatch, false, true, false, false);
        assert!(ch_a64);
        assert!(dump(&opt_a64).contains("vreduce_umax.i8x16"));
        let fm_w32 = fwd_mismatch.replace("i64", "i32");
        let (opt_w32, ch_w32) = run_target(&fm_w32, false, false, false, true);
        assert!(ch_w32);
        assert!(dump(&opt_w32).contains("vbitmask.i8x16"));

        for (la, lb) in [(0usize, 0), (1, 1), (15, 16), (32, 32), (33, 65), (70, 70)] {
            let a = vec![b'a'; la];
            let mut b = vec![b'a'; lb];
            assert_eq!(eval_two_slices_u64(&opt_avx2, fid_fm, &a, &b, &[]), eval_two_slices_u64(&orig_fm, fid_fm, &a, &b, &[]));
            assert_eq!(eval_two_slices_u64(&opt_a64, fid_fm, &a, &b, &[]), eval_two_slices_u64(&orig_fm, fid_fm, &a, &b, &[]));
            let m = la.min(lb);
            if m > 0 {
                for pos in [0, m / 2, m - 1] {
                    b[pos] = b'Z';
                    assert_eq!(
                        eval_two_slices_u64(&opt_avx2, fid_fm, &a, &b, &[]),
                        eval_two_slices_u64(&orig_fm, fid_fm, &a, &b, &[]),
                        "fwd mismatch avx2 la={la} lb={lb} pos={pos}"
                    );
                    assert_eq!(
                        eval_two_slices_u64(&opt_a64, fid_fm, &a, &b, &[]),
                        eval_two_slices_u64(&orig_fm, fid_fm, &a, &b, &[]),
                        "fwd mismatch a64 la={la} lb={lb} pos={pos}"
                    );
                    b[pos] = b'a';
                }
            }
        }

        // 2. Reverse 2-input pointer-mode mismatch with folded `-1` offset AND exit reconstruction
        //    of BOTH loaded values (`load_a` and `load_b`, Lean W28 T4, T8b).
        let rev_ptr2 = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  ea = iadd a, n
  eb = iadd b, n
  jump block1(ea, eb)
block1(pa: i64, pb: i64):
  done = icmp eq pa, a
  brif done, block4, block2
block2:
  m1 = iconst.i64 -1
  pa2 = iadd pa, m1
  pb2 = iadd pb, m1
  xa = load.i8 pa-1
  xb = load.i8 pb-1
  ne = icmp ne xa, xb
  brif ne, block3(xa, xb), block1(pa2, pb2)
block3(ra: i8, rb: i8):
  ua = uext.i64 ra
  ub = uext.i64 rb
  sh = iconst.i64 8
  hi = ishl ua, sh
  out = bor hi, ub
  return out
block4:
  z = iconst.i64 0
  return z
}
"#;
        let orig_rp = parse_module(rev_ptr2).unwrap();
        let fid_rp = orig_rp.decls.func_by_name("f").unwrap();
        let (opt_rp, ch_rp) = run_target(rev_ptr2, true, false, true, false);
        assert!(ch_rp, "reverse 2-input pointer search must vectorize");
        for len in [0usize, 1, 15, 32, 33, 66] {
            let mut a = vec![b'k'; len];
            let mut b = vec![b'k'; len];
            assert_eq!(eval_two_slices_u64(&opt_rp, fid_rp, &a, &b, &[]), eval_two_slices_u64(&orig_rp, fid_rp, &a, &b, &[]));
            if len > 3 {
                a[1] = 0x12;
                b[1] = 0x34;
                a[len - 2] = 0x56;
                b[len - 2] = 0x78;
                assert_eq!(
                    eval_two_slices_u64(&opt_rp, fid_rp, &a, &b, &[]),
                    eval_two_slices_u64(&orig_rp, fid_rp, &a, &b, &[]),
                    "rev_ptr2 hit load reconstruction len={len}"
                );
            }
        }

        // 3. Two-input predicate count (Hamming distance `a[i] != b[i]`), uncertified index mode
        //    AND 3-param pointer mode — verifies per-base nonwrap guards on Wasm32 + exactness.
        let count2_idx = r#"
func @f(i64, i64, i64, i64) -> i64 export {
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  pa = iadd a, i
  xa = load.i8 pa
  pb = iadd b, i
  xb = load.i8 pb
  ne = icmp ne xa, xb
  inc = uext.i64 ne
  acc2 = iadd acc, inc
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let orig_c2 = parse_module(count2_idx).unwrap();
        let fid_c2 = orig_c2.decls.func_by_name("f").unwrap();
        let (opt_c2_avx2, ch_c2_avx2) = run_count_target(count2_idx, true, false, true, false);
        assert!(ch_c2_avx2);
        let (opt_c2_a64, ch_c2_a64) = run_count_target(count2_idx, false, true, false, false);
        assert!(ch_c2_a64);
        assert!(dump(&opt_c2_a64).contains("vreduce_iadd.i8x16"));
        let c2_w32 = count2_idx.replace("i64", "i32");
        let (opt_c2_w32, ch_c2_w32) = run_count_target(&c2_w32, false, false, false, true);
        assert!(ch_c2_w32);
        // Both uncertified indexed bases must emit independent MAX_PTR nonwrap guards (`icmp uge` >= 2 in preheader).
        let txt_c2_w32 = dump(&opt_c2_w32);
        assert!(txt_c2_w32.matches("icmp uge").count() >= 3, "expected 2 preheader nonwrap uge + 1 loop uge:\n{txt_c2_w32}");
        for len in [0usize, 1, 16, 31, 32, 33, 75] {
            let a: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            let b: Vec<u8> = (0..len).map(|i| if i % 5 == 0 { (i * 7 + 1) as u8 } else { (i * 7) as u8 }).collect();
            let want = eval_two_slices_u64(&orig_c2, fid_c2, &a, &b, &[]);
            assert_eq!(eval_two_slices_u64(&opt_c2_avx2, fid_c2, &a, &b, &[]), want);
            assert_eq!(eval_two_slices_u64(&opt_c2_a64, fid_c2, &a, &b, &[]), want);
        }

        // 4. 3-param pointer-mode 2-input predicate count (`p1, p2, acc`).
        let count2_ptr = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  end = iadd a, n
  z = iconst.i64 0
  jump block1(a, b, z)
block1(pa: i64, pb: i64, acc: i64):
  c = icmp ult pa, end
  brif c, block2, block3
block2:
  xa = load.i8 pa
  xb = load.i8 pb
  ne = icmp ne xa, xb
  inc = uext.i64 ne
  acc2 = iadd acc, inc
  one = iconst.i64 1
  pa2 = iadd pa, one
  pb2 = iadd pb, one
  jump block1(pa2, pb2, acc2)
block3:
  return acc
}
"#;
        let orig_cp = parse_module(count2_ptr).unwrap();
        let fid_cp = orig_cp.decls.func_by_name("f").unwrap();
        let (opt_cp, ch_cp) = run_count_target(count2_ptr, true, false, true, false);
        assert!(ch_cp, "3-param pointer-mode 2-input count must vectorize");
        let a: Vec<u8> = (0..67).map(|i| i as u8).collect();
        let b: Vec<u8> = (0..67).map(|i| if i % 3 == 0 { 255 } else { i as u8 }).collect();
        assert_eq!(eval_two_slices_u64(&opt_cp, fid_cp, &a, &b, &[]), eval_two_slices_u64(&orig_cp, fid_cp, &a, &b, &[]));

        // 5. NEGATIVE REGRESSIONS (Astra 6 P0 & Lean W28 T5b, T13):
        // 5a. Astra 6 P0 / P1 regression (Lean T13): short-circuit `a[i] == 0 || b[i] == 7`
        //     with exact `acc + 1` arm MUST vectorize when `b` IS certified via `ro_slices`,
        //     and MUST be rejected when `b` is NOT certified (isolating the conditional-load guard!).
        let cond_b_base = r#"
func @f(i64, i64, i64, i64) -> i64 export {
{RO_SLICES}block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block6
block2:
  pa = iadd a, i
  xa = load.i8 pa
  z8 = iconst.i8 0
  is_z = icmp eq xa, z8
  one = iconst.i64 1
  i2 = iadd i, one
  brif is_z, block4, block3
block3:
  pb = iadd b, i
  xb = load.i8 pb
  k7 = iconst.i8 7
  eq7 = icmp eq xb, k7
  brif eq7, block4, block5
block4:
  acc2 = iadd acc, one
  jump block1(i2, acc2)
block5:
  jump block1(i2, acc)
block6:
  return acc
}
"#;
        let cond_b_uncert = cond_b_base.replace("{RO_SLICES}", "  ro_slices 0 1 1\n");
        assert!(
            !run_count_target(&cond_b_uncert, true, false, true, false).1,
            "uncertified conditional second load in short-circuit || count must be rejected (Astra 6 P0 / Lean T13)"
        );
        let cond_b_cert = cond_b_base.replace("{RO_SLICES}", "  ro_slices 0 1 1 2 3 1\n");
        let orig_cbc = parse_module(&cond_b_cert).unwrap();
        let fid_cbc = orig_cbc.decls.func_by_name("f").unwrap();
        let (opt_cbc, ch_cbc) = run_count_target(&cond_b_cert, true, false, true, false);
        assert!(
            ch_cbc,
            "same short-circuit || count MUST vectorize once second slice is certified via ro_slices"
        );
        let a_cb: Vec<u8> = (0..67).map(|i| if i % 4 == 0 { 0 } else { 1 }).collect();
        let b_cb: Vec<u8> = (0..67).map(|i| if i % 6 == 3 { 7 } else { 2 }).collect();
        assert_eq!(
            eval_two_slices_u64(&opt_cbc, fid_cbc, &a_cb, &b_cb, &[]),
            eval_two_slices_u64(&orig_cbc, fid_cbc, &a_cb, &b_cb, &[])
        );

        // 5b. Pointer-mode 2-input search where `p1` traverses `la` (64) and `p2` has unrelated `lb` (1) MUST be rejected!
        let bad_ptr_unequal = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  end = iadd a, la
  jump block1(a, b)
block1(pa: i64, pb: i64):
  c = icmp ult pa, end
  brif c, block2, block4
block2:
  xa = load.i8 pa
  xb = load.i8 pb
  ne = icmp ne xa, xb
  one = iconst.i64 1
  pa2 = iadd pa, one
  pb2 = iadd pb, one
  brif ne, block3, block1(pa2, pb2)
block3:
  r1 = iconst.i64 1
  return r1
block4:
  r0 = iconst.i64 0
  return r0
}
"#;
        assert!(
            !run_target(bad_ptr_unequal, true, false, true, false).1,
            "pointer-mode 2-input search without proven count <= len_b must be rejected (Lean T5b)"
        );

        // 5c. Signed select bound `select(la <s lb, la, lb)` MUST NOT certify `ro_slices`!
        let bad_signed_select = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  lt = icmp slt la, lb
  n = select lt, la, lb
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  pa = iadd a, i
  xa = load.i8 pa
  pb = iadd b, i
  xb = load.i8 pb
  ne = icmp ne xa, xb
  one = iconst.i64 1
  i2 = iadd i, one
  brif ne, block3, block1(i2)
block3:
  return i
block4:
  return n
}
"#;
        assert!(
            !run_target(bad_signed_select, true, false, true, false).1,
            "signed select must not certify unsigned slice bound"
        );

        // 5d. Wasm32 must reject shifts in ValExpr (`wasm_simd_ok` rejects `Ushr`/`Ishl`).
        let wasm_shift = r#"
func @f(i32, i32, i32, i32) -> i32 export {
  ro_slices 0 1 1 2 3 1
block0(a: i32, la: i32, b: i32, lb: i32):
  n = umin la, lb
  z = iconst.i32 0
  jump block1(z)
block1(i: i32):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  pa = iadd a, i
  xa = load.i8 pa
  sh = iconst.i8 1
  xs = ushr xa, sh
  pb = iadd b, i
  xb = load.i8 pb
  ne = icmp ne xs, xb
  one = iconst.i32 1
  i2 = iadd i, one
  brif ne, block3, block1(i2)
block3:
  return i
block4:
  return n
}
"#;
        assert!(
            !run_target(wasm_shift, false, false, false, true).1,
            "Wasm32 SIMD128 must reject vector shift in ValExpr"
        );
    }

    #[test]
    fn wave29_truthy_brif_and_non_bool_guards() {
        // 1. `bitwise_disjoint_u64`: `v = band xa, xb; brif v, hit, cont` (no explicit `icmp ne v, 0`)
        //    must vectorize across x86-64 AVX2, AArch64 NEON, and Wasm32 SIMD128 (Lean W29 T1–T4).
        let disjoint_u64 = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 8 2 3 8
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  s3 = iconst.i64 3
  off = ishl i, s3
  pa = iadd a, off
  xa = load.i64 notrap pa
  pb = iadd b, off
  xb = load.i64 notrap pb
  both = band xa, xb
  one = iconst.i64 1
  i2 = iadd i, one
  brif both, block3, block1(i2)
block3:
  r0 = iconst.i64 0
  return r0
block4:
  r1 = iconst.i64 1
  return r1
}
"#;
        let eval_two_u64_slices = |m: &Module, fid: FuncId, a: &[u8], b: &[u8]| -> u64 {
            let mut interp = forge_interp::Interpreter::new(m);
            let pa = interp.mem.malloc(a.len().max(1) as u64).unwrap();
            if !a.is_empty() {
                interp.mem.slice_mut(pa, a.len() as u64).unwrap().copy_from_slice(a);
            }
            let pb = interp.mem.malloc(b.len().max(1) as u64).unwrap();
            if !b.is_empty() {
                interp.mem.slice_mut(pb, b.len() as u64).unwrap().copy_from_slice(b);
            }
            let args = vec![
                forge_interp::Val::u64(pa),
                forge_interp::Val::u64((a.len() / 8) as u64),
                forge_interp::Val::u64(pb),
                forge_interp::Val::u64((b.len() / 8) as u64),
            ];
            interp.call(fid, &args).unwrap()[0].as_u64()
        };
        let orig_u64 = parse_module(disjoint_u64).unwrap();
        let fid_u64 = orig_u64.decls.func_by_name("f").unwrap();
        // Note: `run_target` signature is `(src, x86_64, aarch64, avx2, wasm_simd)`.
        for (lbl, x86, a64, avx2, expect_shape) in [
            ("x86-sse", true, false, false, VecShape::I64x2),
            ("x86-avx2", true, false, true, VecShape::I64x4),
            ("aarch64-neon", false, true, false, VecShape::I64x2),
        ] {
            let (opt, ch) = run_target(disjoint_u64, x86, a64, avx2, false);
            assert!(ch, "{lbl}: bitwise_disjoint_u64 (brif band) must vectorize");
            let opt_f = opt.body(fid_u64).unwrap();
            assert!(
                opt_f.layout.iter().flat_map(|&b| opt_f.block_insts(b)).any(|&i| matches!(
                    *opt_f.inst(i),
                    InstData::VIcmp { shape, .. } if shape == expect_shape
                )),
                "{lbl}: expected emitted VIcmp with shape {expect_shape:?}"
            );
            let mut a_bytes = vec![0u8; 64 * 8];
            let mut b_bytes = vec![0u8; 64 * 8];
            for idx in 0..64usize {
                a_bytes[idx * 8..(idx + 1) * 8].copy_from_slice(&0x5555_5555_5555_5555u64.to_le_bytes());
                b_bytes[idx * 8..(idx + 1) * 8].copy_from_slice(&0xAAAA_AAAA_AAAA_AAAAu64.to_le_bytes());
            }
            assert_eq!(eval_two_u64_slices(&opt, fid_u64, &a_bytes, &b_bytes), 1);
            for hit_pos in [0usize, 1, 3, 4, 31, 63] {
                let mut b2 = b_bytes.clone();
                b2[hit_pos * 8] |= 1;
                assert_eq!(
                    eval_two_u64_slices(&opt, fid_u64, &a_bytes, &b2),
                    eval_two_u64_slices(&orig_u64, fid_u64, &a_bytes, &b2),
                    "{lbl} hit_pos={hit_pos}"
                );
            }
        }
        // Wasm32 SIMD128 `I64x2` `!= 0` is legal (`i64x2.ne`).
        let disjoint_u64_wasm = r#"
ptr32
wasm_simd
func @f(i32, i32, i32, i32) -> i32 export {
  ro_slices 0 1 8 2 3 8
block0(a: i32, la: i32, b: i32, lb: i32):
  n = umin la, lb
  z = iconst.i32 0
  jump block1(z)
block1(i: i32):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  s3 = iconst.i32 3
  off = ishl i, s3
  pa = iadd a, off
  xa = load.i64 notrap pa
  pb = iadd b, off
  xb = load.i64 notrap pb
  both = band xa, xb
  one = iconst.i32 1
  i2 = iadd i, one
  brif both, block3, block1(i2)
block3:
  r0 = iconst.i32 0
  return r0
block4:
  r1 = iconst.i32 1
  return r1
}
"#;
        let (opt_w, ch_w) = run_target(disjoint_u64_wasm, false, false, false, true);
        assert!(ch_w, "Wasm32 SIMD128 must vectorize bitwise_disjoint_u64 via i64x2.ne");
        let fid_w = opt_w.decls.func_by_name("f").unwrap();
        let opt_wf = opt_w.body(fid_w).unwrap();
        assert!(
            opt_wf.layout.iter().flat_map(|&b| opt_wf.block_insts(b)).any(|&i| matches!(
                opt_wf.inst(i),
                InstData::VIcmp { shape: VecShape::I64x2, .. }
            )),
            "Wasm32 must emit I64x2 VIcmp"
        );

        // 2. Non-boolean `i8` `(a & b)` and `(a ^ b)` MUST NOT decompose into boolean `&&` / `xor`
        //    (Lean W29 T5: `1 & 2 == 0` even though `1 != 0 && 2 != 0`; `1 ^ 2 == 3 != 0` even though
        //    `xor (1 != 0) (2 != 0) == false`). Verify BOTH polarities + exact interpreter match!
        for (op, name) in [("band", "i8_band"), ("bxor", "i8_bxor")] {
            for inv in [false, true] {
                let br = if inv { "brif v, block1(i2), block3" } else { "brif v, block3, block1(i2)" };
                let src = format!(
                    r#"
func @f(i64, i64, i64, i64) -> i64 export {{
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  pa = iadd a, i
  xa = load.i8 notrap pa
  pb = iadd b, i
  xb = load.i8 notrap pb
  v = {op} xa, xb
  one = iconst.i64 1
  i2 = iadd i, one
  {br}
block3:
  return i
block4:
  return n
}}
"#
                );
                let orig = parse_module(&src).unwrap();
                let fid = orig.decls.func_by_name("f").unwrap();
                let (opt, ch) = run_target(&src, true, false, true, false);
                assert!(ch, "{name} inv={inv} must vectorize");
                let mut a_buf = vec![1u8; 64];
                let mut b_buf = vec![2u8; 64]; // 1 & 2 == 0, 1 ^ 2 == 3 != 0
                a_buf[37] = 3;
                b_buf[37] = 3; // 3 & 3 == 3 != 0, 3 ^ 3 == 0
                assert_eq!(
                    eval_two_slices_u64(&opt, fid, &a_buf, &b_buf, &[]),
                    eval_two_slices_u64(&orig, fid, &a_buf, &b_buf, &[]),
                    "{name} inv={inv} (1,2) / (3,3)"
                );
                // Also test swapped (2, 1).
                assert_eq!(
                    eval_two_slices_u64(&opt, fid, &b_buf, &a_buf, &[]),
                    eval_two_slices_u64(&orig, fid, &b_buf, &a_buf, &[]),
                    "{name} inv={inv} (2,1) / (3,3)"
                );
            }
        }

        // 3. Raw truthy `i8` load (`brif x, found, cont` and inverted) + two-input short-circuit truthy chain.
        let raw_i8_chain = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block5
block2:
  pa = iadd a, i
  xa = load.i8 notrap pa
  brif xa, block4(i), block3
block3:
  pb = iadd b, i
  xb = load.i8 notrap pb
  one = iconst.i64 1
  i2 = iadd i, one
  brif xb, block4(i), block1(i2)
block4(res: i64):
  return res
block5:
  return n
}
"#;
        let orig_rc = parse_module(raw_i8_chain).unwrap();
        let fid_rc = orig_rc.decls.func_by_name("f").unwrap();
        let (opt_rc, ch_rc) = run_target(raw_i8_chain, true, false, true, false);
        assert!(ch_rc, "two-input short-circuit raw truthy i8 chain must vectorize");
        let mut a_rc = vec![0u8; 70];
        let mut b_rc = vec![0u8; 70];
        b_rc[43] = 4;
        assert_eq!(
            eval_two_slices_u64(&opt_rc, fid_rc, &a_rc, &b_rc, &[]),
            eval_two_slices_u64(&orig_rc, fid_rc, &a_rc, &b_rc, &[])
        );
        a_rc[19] = 2;
        assert_eq!(
            eval_two_slices_u64(&opt_rc, fid_rc, &a_rc, &b_rc, &[]),
            eval_two_slices_u64(&orig_rc, fid_rc, &a_rc, &b_rc, &[])
        );

        // 4. Negative guard: mixed `Band(i8_cmp, i8_load)` MUST be rejected (not decomposed as boolean &&).
        let mixed_band = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  n = umin la, lb
  z = iconst.i64 0
  k5 = iconst.i8 5
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block4
block2:
  pa = iadd a, i
  xa = load.i8 notrap pa
  cmp = icmp eq xa, k5
  pb = iadd b, i
  xb = load.i8 notrap pb
  mix = band cmp, xb
  one = iconst.i64 1
  i2 = iadd i, one
  brif mix, block3, block1(i2)
block3:
  return i
block4:
  return n
}
"#;
        assert!(
            !run_target(mixed_band, true, false, true, false).1,
            "mixed Band(i8_cmp, i8_load) must be rejected (true_as_i8 & 2 == 0)"
        );

        // 5. Negative guard: count `acc + uext(load_i8)` where `load_i8` can be `2` MUST be rejected!
        let bad_uext_count = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(a: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  pa = iadd a, i
  x = load.i8 notrap pa
  inc = uext.i64 x
  acc2 = iadd acc, inc
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        assert!(
            !run_count_target(bad_uext_count, true, false, true, false).1,
            "count uext(load_i8) is NOT guaranteed 0/1 and must be rejected"
        );
    }

    #[test]
    fn wave32_float_search_with_nan_neg_zero_and_inverted_predicates() {
        let eval_typed_slice = |m: &Module, fid: FuncId, buf: &[u8], elem_bytes: usize| -> u64 {
            let mut it = forge_interp::Interpreter::new(m);
            let p = it.mem.malloc(buf.len().max(1) as u64).unwrap();
            if !buf.is_empty() {
                it.mem.slice_mut(p, buf.len() as u64).unwrap().copy_from_slice(buf);
            }
            let args = vec![forge_interp::Val::u64(p), forge_interp::Val::u64((buf.len() / elem_bytes) as u64)];
            it.call(fid, &args).unwrap()[0].as_u64()
        };
        // 1. F32 inverted `!(x < 0.0)` search (`all(|&x| x < 0.0)` early-exits when `!(x < 0.0)`):
        //    NaN MUST trigger early exit (`!(NaN < 0.0) == true`), whereas naive `fcmp ge` would miss NaN!
        let f32_all_lt = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 4
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 2
  fzero = fconst.f32 0x0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, len
  brif go, block2, block4
block2:
  off = ishl i, sh
  p = iadd ptr, off
  x = load.f32 notrap p
  lt = fcmp lt x, fzero
  i2 = iadd i, one
  brif lt, block1(i2), block3
block3:
  return i
block4:
  return len
}
"#;
        // Test across x86-64 SSE, x86-64 AVX2, AArch64 NEON, and Wasm32 SIMD128!
        for (name, x86, a64, avx2, wasm) in [
            ("sse", true, false, false, false),
            ("avx2", true, false, true, false),
            ("aarch64", false, true, false, false),
            ("wasm", false, false, false, true),
        ] {
            let src = if wasm {
                format!("ptr32\n{}", f32_all_lt.replace("i64", "i32"))
            } else {
                f32_all_lt.to_string()
            };
            let orig = parse_module(&src).unwrap();
            let fid = orig.decls.func_by_name("f").unwrap();
            let (opt, ch) = run_target(&src, x86, a64, avx2, wasm);
            assert!(ch, "{name}: F32 inverted lt search must vectorize");
            let ir = dump(&opt);
            assert!(ir.contains("vfcmp.f32x"), "{name}: expected vfcmp.f32x:\n{ir}");
            assert!(ir.contains("vbxor.i32x"), "{name}: inverted lt must use XOR all-ones for NaN safety:\n{ir}");
            if !wasm {
                // Build F32 slice: all negative, with NaN at pos 19, -0.0 at pos 5.
                let mut vals: Vec<f32> = (0..40).map(|k| -1.0 - (k as f32)).collect();
                let to_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() };
                // All negative: not found (returns 40).
                assert_eq!(eval_typed_slice(&opt, fid, &to_bytes(&vals), 4), 40);
                // NaN at index 19: `!(NaN < 0.0)` is TRUE -> MUST return 19!
                vals[19] = f32::NAN;
                let got_nan = eval_typed_slice(&opt, fid, &to_bytes(&vals), 4);
                let exp_nan = eval_typed_slice(&orig, fid, &to_bytes(&vals), 4);
                assert_eq!(got_nan, 19, "{name}: NaN must match !(x < 0.0)");
                assert_eq!(got_nan, exp_nan);
                // `-0.0 < 0.0` is FALSE -> `!(-0.0 < 0.0)` is TRUE -> MUST return 5!
                vals[5] = -0.0f32;
                assert_eq!(eval_typed_slice(&opt, fid, &to_bytes(&vals), 4), 5);
                assert_eq!(
                    eval_typed_slice(&opt, fid, &to_bytes(&vals), 4),
                    eval_typed_slice(&orig, fid, &to_bytes(&vals), 4)
                );
            }
        }

        // 2. F64 `eq 0.0` search (`-0.0 == 0.0` MUST match, `NaN == 0.0` MUST NOT match) + Wasm32 rejects `uno`.
        let f64_eq = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 8
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 3
  fzero = fconst.f64 0x0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, len
  brif go, block2, block4
block2:
  off = ishl i, sh
  p = iadd ptr, off
  x = load.f64 notrap p
  eq = fcmp eq x, fzero
  i2 = iadd i, one
  brif eq, block3, block1(i2)
block3:
  return i
block4:
  return len
}
"#;
        let orig64 = parse_module(f64_eq).unwrap();
        let fid64 = orig64.decls.func_by_name("f").unwrap();
        let (opt64, ch64) = run_target(f64_eq, true, false, true, false);
        assert!(ch64, "F64 AVX2 search must vectorize");
        assert!(dump(&opt64).contains("vfcmp.f64x4 eq"));
        let mut vals64 = [1.5f64; 20];
        vals64[7] = f64::NAN;
        vals64[13] = -0.0f64;
        let bytes64: Vec<u8> = vals64.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(eval_typed_slice(&opt64, fid64, &bytes64, 8), 13);
        assert_eq!(eval_typed_slice(&opt64, fid64, &bytes64, 8), eval_typed_slice(&orig64, fid64, &bytes64, 8));

        // Negative: Wasm32 MUST reject `fcmp uno` / `fcmp ord`, while x86-64 accepts it!
        let f64_uno_wasm = format!(
            "ptr32\n{}",
            f64_eq.replace("i64", "i32").replace("fcmp eq", "fcmp uno")
        );
        assert!(!run_target(&f64_uno_wasm, false, false, false, true).1, "wasm32 must reject fcmp uno");
        let f64_uno_x86 = f64_eq.replace("fcmp eq", "fcmp uno");
        assert!(run_target(&f64_uno_x86, true, false, true, false).1, "x86-64 AVX2 accepts fcmp uno");
    }

    #[test]
    fn wave32_subslice_forward_and_reverse_search() {
        // 1. Forward pointer subslice `&s[k..]`: `p_init = ptr + k`, `end = ptr + len`.
        let fwd_ptr_sub = r#"
func @f(i64, i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(ptr: i64, len: i64, k: i64, needle: i8):
  p0 = iadd ptr, k
  end = iadd ptr, len
  one = iconst.i64 1
  jump block1(p0)
block1(p: i64):
  go = icmp ult p, end
  brif go, block2, block4
block2:
  x = load.i8 notrap p
  hit = icmp eq x, needle
  p2 = iadd p, one
  brif hit, block3, block1(p2)
block3:
  off = isub p, ptr
  return off
block4:
  return len
}
"#;
        let orig_fp = parse_module(fwd_ptr_sub).unwrap();
        let fid_fp = orig_fp.decls.func_by_name("f").unwrap();
        let (opt_fp, ch_fp) = run_target(fwd_ptr_sub, true, false, true, false);
        assert!(ch_fp, "forward pointer subslice `&s[k..]` must vectorize");
        let mut buf = vec![b'a'; 80];
        buf[2] = b'Z';
        buf[55] = b'Z';
        // `k = 5` skips buf[2] and finds buf[55]!
        for k in [0i64, 3, 5, 40, 55, 56, 79, 80, 90] {
            let got = eval_slice_u64(&opt_fp, fid_fp, &buf, &[forge_interp::Val::i64(k), forge_interp::Val::i8(b'Z' as i8)]);
            let exp = eval_slice_u64(&orig_fp, fid_fp, &buf, &[forge_interp::Val::i64(k), forge_interp::Val::i8(b'Z' as i8)]);
            assert_eq!(got, exp, "fwd ptr subslice k={k}");
        }

        // 2. Forward index subslice `&s[k..]`: `base = ptr + k`, `sub_len = len - k`.
        let fwd_idx_sub = r#"
func @f(i64, i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(ptr: i64, len: i64, k: i64, needle: i8):
  base = iadd ptr, k
  sub_len = isub len, k
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, sub_len
  brif go, block2, block4
block2:
  p = iadd base, i
  x = load.i8 notrap p
  hit = icmp eq x, needle
  i2 = iadd i, one
  brif hit, block3, block1(i2)
block3:
  return i
block4:
  return sub_len
}
"#;
        let orig_fi = parse_module(fwd_idx_sub).unwrap();
        let fid_fi = orig_fi.decls.func_by_name("f").unwrap();
        let (opt_fi, ch_fi) = run_target(fwd_idx_sub, true, false, true, false);
        assert!(ch_fi, "forward index subslice `&s[k..]` must vectorize");
        for k in [0i64, 3, 10, 55, 56, 80] {
            let got = eval_slice_u64(&opt_fi, fid_fi, &buf, &[forge_interp::Val::i64(k), forge_interp::Val::i8(b'Z' as i8)]);
            let exp = eval_slice_u64(&orig_fi, fid_fi, &buf, &[forge_interp::Val::i64(k), forge_interp::Val::i8(b'Z' as i8)]);
            assert_eq!(got, exp, "fwd idx subslice k={k}");
        }

        // 3. Reverse pointer subslice `&s[k..]` (`lo = ptr + k`, `init = ptr + len`).
        let rev_ptr_sub = r#"
func @f(i64, i64, i64, i8) -> i64 export {
  ro_slices 0 1 1
block0(ptr: i64, len: i64, k: i64, needle: i8):
  lo = iadd ptr, k
  hi = iadd ptr, len
  one = iconst.i64 1
  jump block1(hi)
block1(p: i64):
  go = icmp ugt p, lo
  brif go, block2, block4
block2:
  p2 = isub p, one
  x = load.i8 notrap p2
  hit = icmp eq x, needle
  brif hit, block3, block1(p2)
block3:
  off = isub p2, ptr
  return off
block4:
  return len
}
"#;
        let orig_rp = parse_module(rev_ptr_sub).unwrap();
        let fid_rp = orig_rp.decls.func_by_name("f").unwrap();
        let (opt_rp, ch_rp) = run_target(rev_ptr_sub, true, false, true, false);
        assert!(ch_rp, "reverse pointer subslice `&s[k..]` must vectorize");
        for k in [0i64, 3, 10, 55, 56, 80] {
            let got = eval_slice_u64(&opt_rp, fid_rp, &buf, &[forge_interp::Val::i64(k), forge_interp::Val::i8(b'Z' as i8)]);
            let exp = eval_slice_u64(&orig_rp, fid_rp, &buf, &[forge_interp::Val::i64(k), forge_interp::Val::i8(b'Z' as i8)]);
            assert_eq!(got, exp, "rev ptr subslice k={k}");
        }
    }

    #[test]
    fn wave32_vpshufb_two_nibble_lut_whitespace_and_json_search_and_count() {
        // 1. 4-delimiter ASCII whitespace count (`' ' | '\t' | '\n' | '\r'`).
        let ws_count = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  c_sp = iconst.i8 32
  c_tb = iconst.i8 9
  c_nl = iconst.i8 10
  c_cr = iconst.i8 13
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, len
  brif go, block2, block3
block2:
  p = iadd ptr, i
  b = load.i8 notrap p
  m1 = icmp eq b, c_sp
  m2 = icmp eq b, c_tb
  m3 = icmp eq b, c_nl
  m4 = icmp eq b, c_cr
  o1 = bor m1, m2
  o2 = bor m3, m4
  hit = bor o1, o2
  acc_inc = iadd acc, one
  acc2 = select hit, acc_inc, acc
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        // 2. 6-delimiter JSON search (`' ' | '\t' | '\n' | '\r' | '"' | '\\'`), plus inverted `!is_ws` search.
        let json_search = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  c_sp = iconst.i8 32
  c_tb = iconst.i8 9
  c_nl = iconst.i8 10
  c_cr = iconst.i8 13
  c_qt = iconst.i8 34
  c_bs = iconst.i8 92
  jump block1(z)
block1(i: i64):
  go = icmp ult i, len
  brif go, block2, block4
block2:
  p = iadd ptr, i
  b = load.i8 notrap p
  m1 = icmp eq b, c_sp
  m2 = icmp eq b, c_tb
  m3 = icmp eq b, c_nl
  m4 = icmp eq b, c_cr
  m5 = icmp eq b, c_qt
  m6 = icmp eq b, c_bs
  o1 = bor m1, m2
  o2 = bor m3, m4
  o3 = bor m5, m6
  o12 = bor o1, o2
  hit = bor o12, o3
  i2 = iadd i, one
  brif hit, block3, block1(i2)
block3:
  return i
block4:
  return len
}
"#;
        let ws_skip_search = r#"
func @f(i64, i64) -> i64 export {
  ro_slices 0 1 1
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  c_sp = iconst.i8 32
  c_tb = iconst.i8 9
  c_nl = iconst.i8 10
  c_cr = iconst.i8 13
  jump block1(z)
block1(i: i64):
  go = icmp ult i, len
  brif go, block2, block4
block2:
  p = iadd ptr, i
  b = load.i8 notrap p
  m1 = icmp eq b, c_sp
  m2 = icmp eq b, c_tb
  m3 = icmp eq b, c_nl
  m4 = icmp eq b, c_cr
  o1 = bor m1, m2
  o2 = bor m3, m4
  is_ws = bor o1, o2
  i2 = iadd i, one
  brif is_ws, block1(i2), block3
block3:
  return i
block4:
  return len
}
"#;

        // Exhaustive 256-byte buffer (every possible byte 0x00..=0xFF) + non-aligned length 271!
        let mut all_bytes: Vec<u8> = (0u8..=255u8).collect();
        all_bytes.extend_from_slice(b"hello\t\n\r \"world");

        let orig_wc = parse_module(ws_count).unwrap();
        let fid_wc = orig_wc.decls.func_by_name("f").unwrap();
        let orig_js = parse_module(json_search).unwrap();
        let fid_js = orig_js.decls.func_by_name("f").unwrap();
        let orig_ws = parse_module(ws_skip_search).unwrap();
        let fid_ws = orig_ws.decls.func_by_name("f").unwrap();

        for (name, x86, a64, avx2, expect_swizzle) in [
            ("sse_i8x16", true, false, false, "vswizzle.i8x16"),
            ("avx2_i8x32", true, false, true, "vswizzle.i8x32"),
            ("aarch64_i8x16", false, true, false, "vswizzle.i8x16"),
        ] {
            // Count whitespace via 2-nibble LUT.
            let (opt_wc, ch_wc) = run_count_target(ws_count, x86, a64, avx2, false);
            assert!(ch_wc, "{name}: ws_count must vectorize");
            let ir_wc = dump(&opt_wc);
            assert!(ir_wc.contains(expect_swizzle), "{name}: expected {expect_swizzle} in ws_count:\n{ir_wc}");
            assert_eq!(eval_slice_u64(&opt_wc, fid_wc, &all_bytes, &[]), eval_slice_u64(&orig_wc, fid_wc, &all_bytes, &[]));
            assert_eq!(eval_slice_u64(&opt_wc, fid_wc, &all_bytes, &[]), 8);

            // JSON 6-delim search via 2-nibble LUT.
            let (opt_js, ch_js) = run_target(json_search, x86, a64, avx2, false);
            assert!(ch_js, "{name}: json_search must vectorize");
            let ir_js = dump(&opt_js);
            assert!(ir_js.contains(expect_swizzle), "{name}: expected {expect_swizzle} in json_search:\n{ir_js}");
            // Test every single byte value `b in 0..=255` at offset 37 (past 1 AVX2 chunk!).
            let mut probe = vec![b'x'; 70];
            for b in 0u8..=255u8 {
                probe[37] = b;
                let got = eval_slice_u64(&opt_js, fid_js, &probe, &[]);
                let exp = eval_slice_u64(&orig_js, fid_js, &probe, &[]);
                assert_eq!(got, exp, "{name}: json_search mismatch at byte 0x{b:02x}");
            }

            // Inverted `!is_ws` skip search via 2-nibble LUT (`VIcmp Eq` on `both == 0`).
            let (opt_ws, ch_ws) = run_target(ws_skip_search, x86, a64, avx2, false);
            assert!(ch_ws, "{name}: ws_skip_search must vectorize");
            let ir_ws = dump(&opt_ws);
            assert!(ir_ws.contains(expect_swizzle), "{name}: expected {expect_swizzle} in ws_skip_search:\n{ir_ws}");
            let mut ws_buf: Vec<u8> = b" \t\n\r".iter().copied().cycle().take(70).collect();
            assert_eq!(eval_slice_u64(&opt_ws, fid_ws, &ws_buf, &[]), 70);
            ws_buf[41] = b'Q';
            assert_eq!(eval_slice_u64(&opt_ws, fid_ws, &ws_buf, &[]), 41);
            assert_eq!(eval_slice_u64(&opt_ws, fid_ws, &ws_buf, &[]), eval_slice_u64(&orig_ws, fid_ws, &ws_buf, &[]));
        }

        // Wasm32 SIMD128: MUST vectorize WITHOUT `vushr.i8x16` / `vswizzle` (falls back to `vicmp`+`vbor`).
        let ws_count_wasm = format!("ptr32\n{}", ws_count.replace("i64", "i32"));
        let (opt_wasm, ch_wasm) = run_count_target(&ws_count_wasm, false, false, false, true);
        assert!(ch_wasm, "wasm32 ws_count must vectorize via standard vicmp+vbor");
        let ir_wasm = dump(&opt_wasm);
        assert!(!ir_wasm.contains("vushr.i8x16"), "wasm32 must not emit vushr.i8x16:\n{ir_wasm}");
    }

    #[test]
    fn wave29_two_stream_lcp_ro_slice_loads_avx2_and_shared_exit() {
        // 1. Two-stream mismatch scan certified via `ro_slice_loads` (as produced
        //    when indexing `&[&[u8]]` in `rk-store-api::tests::lcp_bench`), with
        //    nested `umin(umin(len_a, len_b), take_n)`. Must vectorize to AVX2
        //    `vicmp.eq` + `vbitmask` + `bxor` + `ctz` (no `vicmp.ne` in hot loop).
        let lcp_src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64, take_n: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  npa = nonnull.i64 pa
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  npb = nonnull.i64 pb
  m1 = umin la, lb
  lim = umin m1, take_n
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd npa, i
  ba = iadd npb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        let orig = parse_module(lcp_src).unwrap();
        let (opt, changed) = run_target(lcp_src, true, false, true, false);
        assert!(changed, "2-stream ro_slice_loads mismatch scan must vectorize on AVX2");
        let ir = dump(&opt);
        assert!(ir.contains("vicmp.i8x32 eq"), "hot loop must use vpcmpeqb (vicmp.i8x32 eq):\n{ir}");
        assert!(!ir.contains("vicmp.i8x32 ne"), "hot loop must not emit vicmp.i8x32 ne:\n{ir}");
        assert!(ir.contains("vbitmask.i8x32"), "must emit vpmovmskb:\n{ir}");
        assert!(ir.contains("bxor"), "must complement eq mask in cold vec_hit:\n{ir}");
        assert!(ir.contains("ctz.i32"), "must emit tzcnt on mismatch mask:\n{ir}");
        // P3: `ro_slice_loads`-certified wide loads must NOT claim `READONLY`, `SCOPED`, or `NOTRAP`.
        let opt_f = opt.body(opt.decls.func_by_name("f").unwrap()).unwrap();
        let wide_loads: Vec<MemFlags> = opt_f
            .layout_insts()
            .filter_map(|(_, i)| match *opt_f.inst(i) {
                InstData::Load { ty, flags, .. } if ty.is_vector() => Some(flags),
                _ => None,
            })
            .collect();
        assert_eq!(wide_loads.len(), 2, "expected 2 wide vector loads");
        for fl in wide_loads {
            assert!(!fl.contains(MemFlags::READONLY), "LoadRoSlice wide load must not set READONLY: {fl:?}");
            assert!(!fl.contains(MemFlags::SCOPED), "LoadRoSlice wide load must not set SCOPED: {fl:?}");
            assert!(!fl.contains(MemFlags::NOTRAP), "LoadRoSlice wide load must not set NOTRAP: {fl:?}");
        }

        let fid = orig.decls.func_by_name("f").unwrap();
        for &(la, lb, take_n, mm) in &[
            (0usize, 0usize, 0usize, 0usize),
            (0, 40, 40, 0),
            (1, 1, 1, 0),
            (1, 1, 1, 1),
            (15, 15, 15, 7),
            (31, 31, 31, 31),
            (32, 32, 32, 0),
            (32, 32, 32, 17),
            (32, 32, 32, 31),
            (32, 32, 32, 32),
            (33, 33, 33, 32),
            (64, 64, 60, 60),
            (64, 64, 64, 60),
            (65, 64, 100, 64),
            (130, 130, 128, 95),
            (130, 130, 130, 130),
        ] {
            let a_buf = vec![b'a'; la];
            let mut b_buf = vec![b'a'; lb];
            if mm < lb {
                b_buf[mm] = b'z';
            }
            let eval = |m: &Module| -> u64 {
                let mut interp = forge_interp::Interpreter::new(m);
                let pa = interp.mem.malloc(la.max(1) as u64).unwrap();
                let pb = interp.mem.malloc(lb.max(1) as u64).unwrap();
                if !a_buf.is_empty() {
                    interp.mem.slice_mut(pa, la as u64).unwrap().copy_from_slice(&a_buf);
                }
                if !b_buf.is_empty() {
                    interp.mem.slice_mut(pb, lb as u64).unwrap().copy_from_slice(&b_buf);
                }
                let sa = interp.mem.malloc(16).unwrap();
                let sb = interp.mem.malloc(16).unwrap();
                let mut raw_a = [0u8; 16];
                raw_a[..8].copy_from_slice(&pa.to_le_bytes());
                raw_a[8..].copy_from_slice(&(la as u64).to_le_bytes());
                let mut raw_b = [0u8; 16];
                raw_b[..8].copy_from_slice(&pb.to_le_bytes());
                raw_b[8..].copy_from_slice(&(lb as u64).to_le_bytes());
                interp.mem.slice_mut(sa, 16).unwrap().copy_from_slice(&raw_a);
                interp.mem.slice_mut(sb, 16).unwrap().copy_from_slice(&raw_b);
                interp
                    .call(
                        fid,
                        &[
                            forge_interp::Val::u64(sa),
                            forge_interp::Val::u64(sb),
                            forge_interp::Val::u64(take_n as u64),
                        ],
                    )
                    .unwrap()[0]
                    .as_u64()
            };
            let expect = la.min(lb).min(take_n).min(mm) as u64;
            assert_eq!(eval(&orig), expect);
            assert_eq!(eval(&opt), expect, "mismatch for la={la} lb={lb} take={take_n} mm={mm}");
        }

        // 2. Shared exit (`found_exit == not_found_exit`) with direct external use of `i`
        //    (e.g. `a.iter().zip(b).take_while(|(x,y)| x == y).count()` without `.take(n)`).
        let shared_exit_src = r#"
func @f(i64, i64, i64, i64) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64):
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3
block2:
  aa = iadd a, i
  ba = iadd b, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3
block3:
  return i
}
"#;
        let orig2 = parse_module(shared_exit_src).unwrap();
        let (opt2, changed2) = run_target(shared_exit_src, true, false, true, false);
        assert!(changed2, "shared-exit direct-use 2-stream mismatch scan must vectorize");
        let fid2 = orig2.decls.func_by_name("f").unwrap();
        for &(la, lb, mm) in &[(0usize, 0usize, 0usize), (10, 10, 10), (32, 32, 15), (64, 48, 48), (70, 70, 67)] {
            let a_buf = vec![b'k'; la];
            let mut b_buf = vec![b'k'; lb];
            if mm < lb {
                b_buf[mm] = b'q';
            }
            let eval2 = |m: &Module| -> u64 {
                let mut interp = forge_interp::Interpreter::new(m);
                let pa = interp.mem.malloc(la.max(1) as u64).unwrap();
                let pb = interp.mem.malloc(lb.max(1) as u64).unwrap();
                if !a_buf.is_empty() {
                    interp.mem.slice_mut(pa, la as u64).unwrap().copy_from_slice(&a_buf);
                }
                if !b_buf.is_empty() {
                    interp.mem.slice_mut(pb, lb as u64).unwrap().copy_from_slice(&b_buf);
                }
                interp
                    .call(
                        fid2,
                        &[
                            forge_interp::Val::u64(pa),
                            forge_interp::Val::u64(la as u64),
                            forge_interp::Val::u64(pb),
                            forge_interp::Val::u64(lb as u64),
                        ],
                    )
                    .unwrap()[0]
                    .as_u64()
            };
            assert_eq!(eval2(&orig2), eval2(&opt2));
        }

        // 3. CSE-aliased `ro_slice_loads` (as in `rk-store-api::bytewise`, where
        //    `first.len()` loads `la1 = load p+8` before `first.iter()` loads
        //    `(pa, la2)` and CSE aliases `la2 -> la1` in the same block).
        let cse_src = r#"
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  la1 = load.i64 notrap aligned slot_a+8
  pa = load.i64 notrap aligned slot_a
  la2 = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  lim = umin la2, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la2 1 pb lb 1
}
"#;
        let mut cse_m = parse_module(cse_src).unwrap();
        cse_m.decls.x86_64 = true;
        let cse_id = cse_m.decls.func_by_name("f").unwrap();
        let vec_ok = {
            let cx_cse = PassCtx { decls: &cse_m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = cse_m.bodies[cse_id.index()].as_mut().unwrap();
            crate::cse::cse(f, &cx_cse);
            crate::compact::compact(f);
            run(f, &cx_cse, true)
        };
        verify_module(&cse_m).unwrap();
        assert!(vec_ok, "CSE-deduplicated ro_slice_loads in same block must survive compact and vectorize");
    }

    #[test]
    fn wave29_load_ro_slice_hit_flags_stripped() {
        // P3: 2-stream `ro_slice_loads` search passing BOTH mismatching elements
        // `(xa, xb)` to `found_exit`, exercising `CertKind::LoadRoSlice::hit_flags`
        // (`search_vec.rs:170`) for both primary and secondary scalar loads in `vec_hit`.
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block4
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap readonly aligned aa
  xb = load.i8 notrap readonly aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i, xa, xb)
block3(idx: i64, va: i8, vb: i8):
  ea = uext.i64 va
  eb = uext.i64 vb
  k256 = iconst.i64 256
  t1 = imul idx, k256
  t2 = iadd t1, ea
  t3 = imul t2, k256
  res = iadd t3, eb
  return res
block4:
  return lim
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        let orig = parse_module(src).unwrap();
        let (opt, changed) = run_target(src, true, false, true, false);
        assert!(changed, "2-stream ro_slice_loads find-mismatch returning (i, xa, xb) must vectorize");
        verify_module(&opt).unwrap();

        let f = opt.body(opt.decls.func_by_name("f").unwrap()).unwrap();
        let vec_hit = f
            .layout
            .iter()
            .copied()
            .find(|&b| f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Unary { op: UnaryOp::Ctz, .. })))
            .expect("expected vec_hit block containing ctz");
        let hit_loads: Vec<MemFlags> = f
            .block_insts(vec_hit)
            .iter()
            .filter_map(|&i| match *f.inst(i) {
                InstData::Load { ty: Type::I8, flags, .. } => Some(flags),
                _ => None,
            })
            .collect();
        assert_eq!(hit_loads.len(), 2, "expected 2 scalar hit loads in vec_hit (primary + secondary)");
        for fl in hit_loads {
            assert!(!fl.contains(MemFlags::READONLY), "LoadRoSlice hit load must not set READONLY: {fl:?}");
            assert!(!fl.contains(MemFlags::SCOPED), "LoadRoSlice hit load must not set SCOPED: {fl:?}");
            assert!(!fl.contains(MemFlags::NOTRAP), "LoadRoSlice hit load must not set NOTRAP: {fl:?}");
        }

        // Interpreter parity across lengths and mismatch positions.
        let fid = orig.decls.func_by_name("f").unwrap();
        for &(len, mm) in &[(0usize, 0usize), (1, 0), (15, 7), (31, 30), (32, 0), (32, 19), (32, 31), (32, 32), (65, 33), (97, 96)] {
            let a_buf = vec![b'A'; len];
            let mut b_buf = a_buf.clone();
            if mm < len {
                b_buf[mm] = b'Z';
            }
            let eval = |m: &Module| {
                let mut it = forge_interp::Interpreter::new(m);
                let pa = it.mem.malloc(a_buf.len().max(1) as u64).unwrap();
                if !a_buf.is_empty() {
                    it.mem.slice_mut(pa, a_buf.len() as u64).unwrap().copy_from_slice(&a_buf);
                }
                let pb = it.mem.malloc(b_buf.len().max(1) as u64).unwrap();
                if !b_buf.is_empty() {
                    it.mem.slice_mut(pb, b_buf.len() as u64).unwrap().copy_from_slice(&b_buf);
                }
                let sa = it.mem.malloc(16).unwrap();
                it.mem.write_uint(sa, 8, pa as u128).unwrap();
                it.mem.write_uint(sa + 8, 8, len as u128).unwrap();
                let sb = it.mem.malloc(16).unwrap();
                it.mem.write_uint(sb, 8, pb as u128).unwrap();
                it.mem.write_uint(sb + 8, 8, len as u128).unwrap();
                it.call(fid, &[forge_interp::Val::u64(sa), forge_interp::Val::u64(sb)]).unwrap()
            };
            assert_eq!(eval(&opt), eval(&orig), "len={len} mm={mm}");
        }
    }

    #[test]
    fn wave29_ro_slice_loads_and_shared_exit_negative_controls() {
        // 1. Missing `ro_slice_loads` (uncertified raw pointer loads) MUST be rejected!
        let uncert = r#"
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
}
"#;
        assert!(!run_target(uncert, true, false, true, false).1, "uncertified loads must not vectorize");

        // 2. Store between `ro_slice_loads` and loop MUST be rejected (Lean mutating_path counterexample)!
        let with_store = r#"
func @f(i64, i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64, mut_p: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  z = iconst.i64 0
  store notrap aligned z, mut_p
  lim = umin la, lb
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        assert!(!run_target(with_store, true, false, true, false).1, "store on path must invalidate ro_slice_loads");

        // 3. Call between `ro_slice_loads` and loop MUST be rejected!
        let with_call = r#"
decl @side_effect() import
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  call @side_effect()
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        assert!(!run_target(with_call, true, false, true, false).1, "call on path must invalidate ro_slice_loads");

        // 4. Volatile load between `ro_slice_loads` and loop MUST be rejected!
        let with_vol = r#"
func @f(i64, i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64, vp: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  _v = load.i64 volatile vp
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        assert!(!run_target(with_vol, true, false, true, false).1, "volatile load must invalidate ro_slice_loads");

        // 5. `ptr` and `len` loads in DIFFERENT blocks MUST be rejected!
        let split_blocks = r#"
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  pa = load.i64 notrap aligned slot_a
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  jump block0b
block0b:
  la = load.i64 notrap aligned slot_a+8
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        assert!(!run_target(split_blocks, true, false, true, false).1, "split-block ro_slice_loads must be rejected");

        // 6. Unbounded `end_val` (not `<=u la`) MUST be rejected!
        let bad_bound = r#"
func @f(i64, i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64, bad_lim: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  lim = umin bad_lim, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        assert!(!run_target(bad_bound, true, false, true, false).1, "unbounded end_val must be rejected");

        // 7. Shared exit with an extra external predecessor to `found_exit` MUST reject direct-use promotion!
        let extra_pred_shared = r#"
func @f(i64, i64, i64, i64, i8) -> i64 export {
  ro_slices 0 1 1 2 3 1
block0(a: i64, la: i64, b: i64, lb: i64, flag: i8):
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3
block2:
  aa = iadd a, i
  ba = iadd b, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block4
block4:
  brif flag, block3, block5
block5:
  jump block3
block3:
  return i
}
"#;
        assert!(!run_target(extra_pred_shared, true, false, true, false).1, "extra pred to shared exit must reject promotion");

        // 8. Cross-block GVN alias hazard (P3-1): untyped loads `(pa0, la0)` in `block0`,
        //    tagged `ro_slice_loads (pa5, la5)` in `block5` (on `flag != 0`) CSE-aliased to
        //    `(pa0, la0)`, while the loop lives in sibling `block2` (on `flag == 0`) where
        //    `block5` NEVER executed -> MUST be dropped by `compact` and rejected by `search_vec`!
        let gvn_cross_blk = r#"
func @f(i64, i64, i8) -> i64 export {
block0(slot_a: i64, slot_b: i64, is_slice: i8):
  pa0 = load.i64 notrap aligned slot_a
  la0 = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  brif is_slice, block5, block2
block5:
  pa5 = load.i64 notrap aligned slot_a
  la5 = load.i64 notrap aligned slot_a+8
  sum5 = iadd pa5, la5
  return sum5
block2:
  lim = umin la0, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block3, block4(i)
block3:
  aa = iadd pa0, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block4(i)
block4(res: i64):
  return res
  ro_slice_loads pa5 la5 1 pb lb 1
}
"#;
        let mut gm = parse_module(gvn_cross_blk).unwrap();
        gm.decls.x86_64 = true;
        let gid = gm.decls.func_by_name("f").unwrap();
        let gf = gm.bodies[gid.index()].as_mut().unwrap();
        let gcx = PassCtx { decls: &gm.decls, level: crate::OptLevel::O3, attrs: None };
        crate::cse::run(gf, &gcx);
        // Even before compact, search_vec must reject the both-aliased entry.
        assert!(!run(gf, &gcx, true), "cross-block GVN aliased ro_slice_loads must not certify sibling branch before compact");
        crate::compact::run(gf, &gcx);
        // Compact must drop `(pa5, la5)` since both were aliased into `block0`.
        assert!(!run(gf, &gcx, true), "cross-block GVN aliased ro_slice_loads must be dropped by compact and not vectorize sibling branch");
        verify_module(&gm).unwrap();

        // 9. Direct unit tests for `ro_slice_load_valid_at` header, loop-block, and dominance guards:
        //    each fails if the corresponding check in `ro_slice_load_valid_at` is removed.
        // 9a. `bp == cctx.header` (loads inside header itself, full `run` + direct check):
        let in_header = r#"
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  lim = umin la, lb
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        assert!(!run_target(in_header, true, false, true, false).1, "loads inside loop header must be rejected");
        {
            let hm = parse_module(in_header).unwrap();
            let hf = hm.body(hm.decls.func_by_name("f").unwrap()).unwrap();
            let ana = crate::util::analyses_loops(hf);
            let ib = crate::util::inst_blocks(hf);
            let hdr = hf.layout[1];
            let ext_preds = [hf.layout[0]];
            let (pa, la, _) = hf.ro_slice_loads[0];
            // Even with `loop_blocks` excluding `hdr`, `bp == cctx.header` must reject.
            let cctx_hdr = CertCtx {
                decls: &hm.decls,
                header: hdr,
                loop_blocks: &[],
                ext_preds: &ext_preds,
                cfg: &ana.cfg,
                dt: ana.dt(),
                iblock: &ib,
            };
            assert!(!ro_slice_load_valid_at(hf, cctx_hdr, pa, la), "bp == cctx.header guard must reject");
        }

        // 9b. `cctx.loop_blocks.contains(&bp)` (isolated from `bp == header` and `!dominates`):
        let pre_load = r#"
func @f(i64, i64) -> i64 export {
block0(slot_a: i64, slot_b: i64):
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  lim = umin la, lb
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lim
  brif lt, block2, block3(i)
block2:
  aa = iadd pa, i
  ba = iadd pb, i
  xa = load.i8 notrap aligned aa
  xb = load.i8 notrap aligned ba
  eq = icmp eq xa, xb
  i2 = iadd i, one
  brif eq, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        {
            let lm = parse_module(pre_load).unwrap();
            let lf = lm.body(lm.decls.func_by_name("f").unwrap()).unwrap();
            let ana = crate::util::analyses_loops(lf);
            let ib = crate::util::inst_blocks(lf);
            let b0 = lf.layout[0];
            let hdr = lf.layout[1];
            let ext_preds = [b0];
            let (pa, la, _) = lf.ro_slice_loads[0];
            // Control: valid when `b0` is outside `loop_blocks`.
            let cctx_ok = CertCtx {
                decls: &lm.decls,
                header: hdr,
                loop_blocks: &[hdr, lf.layout[2]],
                ext_preds: &ext_preds,
                cfg: &ana.cfg,
                dt: ana.dt(),
                iblock: &ib,
            };
            assert!(ro_slice_load_valid_at(lf, cctx_ok, pa, la), "control strictly dominating load must pass");
            // When `b0` is in `loop_blocks`, `loop_blocks.contains(&bp)` MUST reject even though `b0 != hdr` and `dom(b0, hdr)`.
            let cctx_in_lp = CertCtx {
                decls: &lm.decls,
                header: hdr,
                loop_blocks: &[b0, hdr, lf.layout[2]],
                ext_preds: &ext_preds,
                cfg: &ana.cfg,
                dt: ana.dt(),
                iblock: &ib,
            };
            assert!(!ro_slice_load_valid_at(lf, cctx_in_lp, pa, la), "loop_blocks.contains(&bp) guard must reject");
        }

        // 9c. `!cctx.dt.dominates(bp, cctx.header)` (sibling block does not dominate header):
        let nondom = r#"
func @f(i64, i64, i8) -> i64 export {
block0(slot_a: i64, slot_b: i64, flag: i8):
  pb = load.i64 notrap aligned slot_b
  lb = load.i64 notrap aligned slot_b+8
  z = iconst.i64 0
  one = iconst.i64 1
  brif flag, block4, block1(z)
block4:
  pa = load.i64 notrap aligned slot_a
  la = load.i64 notrap aligned slot_a+8
  jump block1(z)
block1(i: i64):
  lt = icmp ult i, lb
  brif lt, block2, block3(i)
block2:
  ba = iadd pb, i
  xb = load.i8 notrap aligned ba
  i2 = iadd i, one
  brif xb, block1(i2), block3(i)
block3(res: i64):
  return res
  ro_slice_loads pa la 1 pb lb 1
}
"#;
        {
            let nm = parse_module(nondom).unwrap();
            let nf = nm.body(nm.decls.func_by_name("f").unwrap()).unwrap();
            let ana = crate::util::analyses_loops(nf);
            let ib = crate::util::inst_blocks(nf);
            let hdr = nf.layout[2]; // block1
            let ext_preds = [nf.layout[1]]; // only block4 in ext_preds so pure_path_between would pass if dominance weren't checked!
            let (pa, la, _) = nf.ro_slice_loads[0];
            let cctx_nd = CertCtx {
                decls: &nm.decls,
                header: hdr,
                loop_blocks: &[hdr, nf.layout[3]],
                ext_preds: &ext_preds,
                cfg: &ana.cfg,
                dt: ana.dt(),
                iblock: &ib,
            };
            assert!(!ro_slice_load_valid_at(nf, cctx_nd, pa, la), "non-dominating block4 must be rejected by dominance guard");
        }
    }
}
