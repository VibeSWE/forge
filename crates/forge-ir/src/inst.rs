//! Instruction set of Forge IR.
//!
//! Design rules:
//! * Every instruction is a fixed-size [`InstData`] (32 bytes); variable-length
//!   operand lists live in the function's value pool ([`ValueList`]).
//! * Results are allocated contiguously when the instruction is created; their
//!   types are fixed at creation.
//! * Control flow uses block parameters instead of phi nodes. Each block ends
//!   with exactly one terminator.
//! * Undefined behaviour is "frontend promises it doesn't happen" (e.g. divide
//!   by zero). Shift and rotate amounts are defined modulo the bit width.

use crate::entity::*;
use crate::types::Type;

/// A slice of the function's value pool.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct ValueList {
    pub start: u32,
    pub len: u32,
}

impl ValueList {
    pub const EMPTY: ValueList = ValueList { start: 0, len: 0 };
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn len(self) -> usize {
        self.len as usize
    }
}

/// A branch target with its block arguments.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct BlockCall {
    pub block: Block,
    pub args: ValueList,
}

/// Result type is given explicitly in [`InstData::Unary::ty`].
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    Ineg,
    Bnot,
    Clz,
    Ctz,
    Popcnt,
    Bswap,
    Bitrev,
    /// Sign-extend to the (wider) result type.
    Sext,
    /// Zero-extend to the (wider) result type.
    Uext,
    /// Truncate to the (narrower) result type.
    Trunc,
    Fneg,
    Fabs,
    Sqrt,
    Floor,
    Ceil,
    /// Round toward zero.
    FTrunc,
    /// Round to nearest, ties to even.
    Nearest,
    /// Round to nearest, ties away from zero (Rust's `f64::round`).
    Round,
    /// Signed int -> float.
    SToF,
    /// Unsigned int -> float.
    UToF,
    /// Float -> signed int, saturating, NaN -> 0 (Rust `as` semantics).
    FToSSat,
    /// Float -> unsigned int, saturating, NaN -> 0 (Rust `as` semantics).
    FToUSat,
    FPromote,
    FDemote,
    /// Reinterpret bits between same-sized int and float types, or between
    /// `v128` and `i128`.
    Bitcast,
    /// Returns its operand unchanged; the operand is never zero (UB
    /// otherwise). Emitted for references, `NonNull`, `Box`, `NonZero*` so
    /// the optimizer can fold null checks (e.g. `Option<&T>` in iterators).
    NonNull,
}

impl UnaryOp {
    pub const ALL: &'static [UnaryOp] = &[
        UnaryOp::Ineg, UnaryOp::Bnot, UnaryOp::Clz, UnaryOp::Ctz, UnaryOp::Popcnt, UnaryOp::Bswap,
        UnaryOp::Bitrev, UnaryOp::Sext, UnaryOp::Uext, UnaryOp::Trunc, UnaryOp::Fneg, UnaryOp::Fabs,
        UnaryOp::Sqrt, UnaryOp::Floor, UnaryOp::Ceil, UnaryOp::FTrunc, UnaryOp::Nearest, UnaryOp::Round,
        UnaryOp::SToF, UnaryOp::UToF, UnaryOp::FToSSat, UnaryOp::FToUSat, UnaryOp::FPromote,
        UnaryOp::FDemote, UnaryOp::Bitcast, UnaryOp::NonNull,
    ];
    pub fn name(self) -> &'static str {
        match self {
            UnaryOp::Ineg => "ineg",
            UnaryOp::Bnot => "bnot",
            UnaryOp::Clz => "clz",
            UnaryOp::Ctz => "ctz",
            UnaryOp::Popcnt => "popcnt",
            UnaryOp::Bswap => "bswap",
            UnaryOp::Bitrev => "bitrev",
            UnaryOp::Sext => "sext",
            UnaryOp::Uext => "uext",
            UnaryOp::Trunc => "trunc",
            UnaryOp::Fneg => "fneg",
            UnaryOp::Fabs => "fabs",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Floor => "floor",
            UnaryOp::Ceil => "ceil",
            UnaryOp::FTrunc => "ftrunc",
            UnaryOp::Nearest => "nearest",
            UnaryOp::Round => "round",
            UnaryOp::SToF => "stof",
            UnaryOp::UToF => "utof",
            UnaryOp::FToSSat => "ftos_sat",
            UnaryOp::FToUSat => "ftou_sat",
            UnaryOp::FPromote => "fpromote",
            UnaryOp::FDemote => "fdemote",
            UnaryOp::Bitcast => "bitcast",
            UnaryOp::NonNull => "nonnull",
        }
    }
}

/// Binary ops. Both operands have the same type, which is also the result
/// type. Shift/rotate amounts are taken modulo the bit width. Division and
/// remainder are UB for a zero divisor and for signed `MIN / -1` (rustc
/// always guards both with explicit checks).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    Iadd,
    Isub,
    Imul,
    /// High half of the signed double-width product.
    Smulhi,
    /// High half of the unsigned double-width product.
    Umulhi,
    Sdiv,
    Udiv,
    Srem,
    Urem,
    Band,
    Bor,
    Bxor,
    Ishl,
    Ushr,
    Sshr,
    Rotl,
    Rotr,
    Smin,
    Smax,
    Umin,
    Umax,
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    /// IEEE minNum (NaN-ignoring), matches Rust `f64::min`.
    Fmin,
    /// IEEE maxNum (NaN-ignoring), matches Rust `f64::max`.
    Fmax,
    Fcopysign,
    /// Vector only (`i16x8`, `i32x4`): saturating doubling multiply, high
    /// half: `sat((2 * a * b) >> lane_bits)` (NEON `sqdmulh`).
    Sqdmulh,
    /// Vector only (`i16x8`, `i32x4`): like `sqdmulh`, rounding:
    /// `sat((2 * a * b + (1 << (lane_bits - 1))) >> lane_bits)` (NEON
    /// `sqrdmulh`, wasm `q15mulr_sat_s`).
    Sqrdmulh,
    /// Vector only (`i8x16`): table lookup with dynamic indices:
    /// `r[i] = b[i] < 16 ? a[b[i]] : 0` (NEON `tbl`, wasm `swizzle`).
    Swizzle,
}

impl BinaryOp {
    pub const ALL: &'static [BinaryOp] = &[
        BinaryOp::Iadd, BinaryOp::Isub, BinaryOp::Imul, BinaryOp::Smulhi, BinaryOp::Umulhi,
        BinaryOp::Sdiv, BinaryOp::Udiv, BinaryOp::Srem, BinaryOp::Urem, BinaryOp::Band,
        BinaryOp::Bor, BinaryOp::Bxor, BinaryOp::Ishl, BinaryOp::Ushr, BinaryOp::Sshr,
        BinaryOp::Rotl, BinaryOp::Rotr, BinaryOp::Smin, BinaryOp::Smax, BinaryOp::Umin,
        BinaryOp::Umax, BinaryOp::Fadd, BinaryOp::Fsub, BinaryOp::Fmul, BinaryOp::Fdiv,
        BinaryOp::Fmin, BinaryOp::Fmax, BinaryOp::Fcopysign, BinaryOp::Sqdmulh, BinaryOp::Sqrdmulh,
        BinaryOp::Swizzle,
    ];
    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Iadd => "iadd",
            BinaryOp::Isub => "isub",
            BinaryOp::Imul => "imul",
            BinaryOp::Smulhi => "smulhi",
            BinaryOp::Umulhi => "umulhi",
            BinaryOp::Sdiv => "sdiv",
            BinaryOp::Udiv => "udiv",
            BinaryOp::Srem => "srem",
            BinaryOp::Urem => "urem",
            BinaryOp::Band => "band",
            BinaryOp::Bor => "bor",
            BinaryOp::Bxor => "bxor",
            BinaryOp::Ishl => "ishl",
            BinaryOp::Ushr => "ushr",
            BinaryOp::Sshr => "sshr",
            BinaryOp::Rotl => "rotl",
            BinaryOp::Rotr => "rotr",
            BinaryOp::Smin => "smin",
            BinaryOp::Smax => "smax",
            BinaryOp::Umin => "umin",
            BinaryOp::Umax => "umax",
            BinaryOp::Fadd => "fadd",
            BinaryOp::Fsub => "fsub",
            BinaryOp::Fmul => "fmul",
            BinaryOp::Fdiv => "fdiv",
            BinaryOp::Fmin => "fmin",
            BinaryOp::Fmax => "fmax",
            BinaryOp::Fcopysign => "fcopysign",
            BinaryOp::Sqdmulh => "sqdmulh",
            BinaryOp::Sqrdmulh => "sqrdmulh",
            BinaryOp::Swizzle => "swizzle",
        }
    }
    pub fn is_commutative(self) -> bool {
        matches!(
            self,
            BinaryOp::Iadd
                | BinaryOp::Imul
                | BinaryOp::Smulhi
                | BinaryOp::Umulhi
                | BinaryOp::Band
                | BinaryOp::Bor
                | BinaryOp::Bxor
                | BinaryOp::Smin
                | BinaryOp::Smax
                | BinaryOp::Umin
                | BinaryOp::Umax
                | BinaryOp::Fadd
                | BinaryOp::Fmul
        )
    }
    pub fn is_float(self) -> bool {
        matches!(
            self,
            BinaryOp::Fadd
                | BinaryOp::Fsub
                | BinaryOp::Fmul
                | BinaryOp::Fdiv
                | BinaryOp::Fmin
                | BinaryOp::Fmax
                | BinaryOp::Fcopysign
        )
    }
    /// Ops that only exist as lane-wise vector instructions (`VBinary`).
    pub fn is_vector_only(self) -> bool {
        matches!(self, BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle)
    }
    /// Division/remainder: UB on zero divisor, so not freely speculatable.
    pub fn can_trap(self) -> bool {
        matches!(self, BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem)
    }
}

/// Arithmetic with overflow detection. Results: `(value, overflowed: i8)`.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum OverflowOp {
    Uadd,
    Sadd,
    Usub,
    Ssub,
    Umul,
    Smul,
}

impl OverflowOp {
    pub const ALL: &'static [OverflowOp] =
        &[OverflowOp::Uadd, OverflowOp::Sadd, OverflowOp::Usub, OverflowOp::Ssub, OverflowOp::Umul, OverflowOp::Smul];
    pub fn name(self) -> &'static str {
        match self {
            OverflowOp::Uadd => "uadd_overflow",
            OverflowOp::Sadd => "sadd_overflow",
            OverflowOp::Usub => "usub_overflow",
            OverflowOp::Ssub => "ssub_overflow",
            OverflowOp::Umul => "umul_overflow",
            OverflowOp::Smul => "smul_overflow",
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum IntCC {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl IntCC {
    pub const ALL: &'static [IntCC] = &[
        IntCC::Eq, IntCC::Ne, IntCC::Slt, IntCC::Sle, IntCC::Sgt, IntCC::Sge, IntCC::Ult, IntCC::Ule,
        IntCC::Ugt, IntCC::Uge,
    ];
    pub fn name(self) -> &'static str {
        match self {
            IntCC::Eq => "eq",
            IntCC::Ne => "ne",
            IntCC::Slt => "slt",
            IntCC::Sle => "sle",
            IntCC::Sgt => "sgt",
            IntCC::Sge => "sge",
            IntCC::Ult => "ult",
            IntCC::Ule => "ule",
            IntCC::Ugt => "ugt",
            IntCC::Uge => "uge",
        }
    }
    /// `!(a cc b)` == `a cc.inverse() b`
    pub fn inverse(self) -> IntCC {
        match self {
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
    /// `a cc b` == `b cc.swap() a`
    pub fn swap(self) -> IntCC {
        match self {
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
    pub fn is_signed(self) -> bool {
        matches!(self, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge)
    }
}

/// Float comparisons. `Ne` is *unordered or not equal* (Rust `!=`), and `Uno`
/// is *unordered* (true if either operand is NaN). All other comparisons are
/// ordered (false if either operand is NaN).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum FloatCC {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Ord,
    Uno,
}

impl FloatCC {
    pub const ALL: &'static [FloatCC] =
        &[FloatCC::Eq, FloatCC::Ne, FloatCC::Lt, FloatCC::Le, FloatCC::Gt, FloatCC::Ge, FloatCC::Ord, FloatCC::Uno];
    pub fn name(self) -> &'static str {
        match self {
            FloatCC::Eq => "eq",
            FloatCC::Ne => "ne",
            FloatCC::Lt => "lt",
            FloatCC::Le => "le",
            FloatCC::Gt => "gt",
            FloatCC::Ge => "ge",
            FloatCC::Ord => "ord",
            FloatCC::Uno => "uno",
        }
    }
}

/// Lane layout of a `v128`, `v256` or `v512` value, used by the lane-wise vector instructions.
/// Lane 0 is the least significant lane (the lowest address in memory).
///
/// Ops allowed per shape (checked by the verifier):
/// * `VBinary`, integer shapes: `iadd isub imul band bor bxor ishl ushr sshr
///   smin smax umin umax`. Shift amounts are per lane, modulo the lane width.
///   `sqdmulh sqrdmulh` on `i16x8`/`i32x4`, `swizzle` on `i8x16`.
/// * `VBinary`, float shapes: `fadd fsub fmul fdiv fmin fmax fcopysign`
///   (`fmin`/`fmax` are IEEE minNum/maxNum like the scalar ops).
/// * `VUnary`, integer shapes: `ineg bnot`, `popcnt` on `i8x16`, and `clz`
///   on `i8x16`/`i16x8`/`i32x4` (currently emitted by AArch64 only).
/// * `VUnary`, float shapes: `fneg fabs sqrt floor ceil ftrunc nearest round`.
/// * `VUnary` conversions between same-width lanes, `shape` = result shape:
///   `stof utof` (result `f32x4`/`f64x2`/`f32x8`/`f64x4`), `ftos_sat ftou_sat` (result
///   `i32x4`/`i64x2`/`i32x8`/`i64x4`, Rust `as` semantics: saturating, NaN -> 0).
/// * `VReduce`: `iadd` (wrapping) `smin smax umin umax` on integer shapes;
///   `fadd fmin fmax` on float shapes. Every reduction is a sequential left
///   fold over the shape's lanes: `op(op(l0, l1), l2) ...`. Thus `fadd` is
///   not reassociated, and `fmin`/`fmax` retain their operand-order NaN
///   behavior.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum VecShape {
    I8x16,
    I16x8,
    I32x4,
    I64x2,
    F32x4,
    F64x2,
    I8x32,
    I16x16,
    I32x8,
    I64x4,
    F32x8,
    F64x4,
    I8x64,
    I16x32,
    I32x16,
    I64x8,
    F32x16,
    F64x8,
}

impl VecShape {
    /// Shuffle two low i32 lanes with a zero vector to produce two i64 lanes.
    pub const WIDEN_LOW_U32: [u8; 16] = [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19];
    /// Shuffle two high i32 lanes with a zero vector to produce two i64 lanes.
    pub const WIDEN_HIGH_U32: [u8; 16] = [8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15, 16, 17, 18, 19];

    /// All 128-bit vector shapes.
    pub const ALL: &'static [VecShape] =
        &[VecShape::I8x16, VecShape::I16x8, VecShape::I32x4, VecShape::I64x2, VecShape::F32x4, VecShape::F64x2];
    /// All vector shapes in wire-tag order (128-bit `0..6`, 256-bit `6..12`,
    /// 512-bit `12..18`).
    pub const WIRE: &'static [VecShape] = &[
        VecShape::I8x16, VecShape::I16x8, VecShape::I32x4, VecShape::I64x2, VecShape::F32x4, VecShape::F64x2,
        VecShape::I8x32, VecShape::I16x16, VecShape::I32x8, VecShape::I64x4, VecShape::F32x8, VecShape::F64x4,
        VecShape::I8x64, VecShape::I16x32, VecShape::I32x16, VecShape::I64x8, VecShape::F32x16, VecShape::F64x8,
    ];
    /// Total width of the vector: 128, 256 or 512.
    #[inline]
    pub fn bits(self) -> u32 {
        match self {
            VecShape::I8x16
            | VecShape::I16x8
            | VecShape::I32x4
            | VecShape::I64x2
            | VecShape::F32x4
            | VecShape::F64x2 => 128,
            VecShape::I8x32
            | VecShape::I16x16
            | VecShape::I32x8
            | VecShape::I64x4
            | VecShape::F32x8
            | VecShape::F64x4 => 256,
            VecShape::I8x64
            | VecShape::I16x32
            | VecShape::I32x16
            | VecShape::I64x8
            | VecShape::F32x16
            | VecShape::F64x8 => 512,
        }
    }
    #[inline]
    pub fn vec_type(self) -> Type {
        match self.bits() {
            128 => Type::V128,
            256 => Type::V256,
            _ => Type::V512,
        }
    }
    /// The shape of `bits` total width (128, 256 or 512) whose lanes are `lane`.
    pub fn with_lane(lane: Type, bits: u32) -> Option<VecShape> {
        Some(match (lane, bits) {
            (Type::I8, 128) => VecShape::I8x16,
            (Type::I16, 128) => VecShape::I16x8,
            (Type::I32, 128) => VecShape::I32x4,
            (Type::I64, 128) => VecShape::I64x2,
            (Type::F32, 128) => VecShape::F32x4,
            (Type::F64, 128) => VecShape::F64x2,
            (Type::I8, 256) => VecShape::I8x32,
            (Type::I16, 256) => VecShape::I16x16,
            (Type::I32, 256) => VecShape::I32x8,
            (Type::I64, 256) => VecShape::I64x4,
            (Type::F32, 256) => VecShape::F32x8,
            (Type::F64, 256) => VecShape::F64x4,
            (Type::I8, 512) => VecShape::I8x64,
            (Type::I16, 512) => VecShape::I16x32,
            (Type::I32, 512) => VecShape::I32x16,
            (Type::I64, 512) => VecShape::I64x8,
            (Type::F32, 512) => VecShape::F32x16,
            (Type::F64, 512) => VecShape::F64x8,
            _ => return None,
        })
    }
    /// The 128-bit shape with the same lane type (identity for 128-bit shapes).
    #[inline]
    pub fn half(self) -> VecShape {
        match self.lane_ty() {
            Type::I8 => VecShape::I8x16,
            Type::I16 => VecShape::I16x8,
            Type::I32 => VecShape::I32x4,
            Type::I64 => VecShape::I64x2,
            Type::F32 => VecShape::F32x4,
            _ => VecShape::F64x2,
        }
    }
    /// The shape one width step down with the same lane type (512 to 256,
    /// 256 to 128), or `None` for a 128-bit shape.
    #[inline]
    pub fn narrower(self) -> Option<VecShape> {
        VecShape::with_lane(self.lane_ty(), self.bits() / 2)
    }
    /// The shape one width step up with the same lane type (128 to 256,
    /// 256 to 512), or `None` for a 512-bit shape.
    #[inline]
    pub fn wider(self) -> Option<VecShape> {
        VecShape::with_lane(self.lane_ty(), self.bits() * 2)
    }
    pub fn lane_ty(self) -> Type {
        match self {
            VecShape::I8x16 | VecShape::I8x32 | VecShape::I8x64 => Type::I8,
            VecShape::I16x8 | VecShape::I16x16 | VecShape::I16x32 => Type::I16,
            VecShape::I32x4 | VecShape::I32x8 | VecShape::I32x16 => Type::I32,
            VecShape::I64x2 | VecShape::I64x4 | VecShape::I64x8 => Type::I64,
            VecShape::F32x4 | VecShape::F32x8 | VecShape::F32x16 => Type::F32,
            VecShape::F64x2 | VecShape::F64x4 | VecShape::F64x8 => Type::F64,
        }
    }
    #[inline]
    pub fn lane_bits(self) -> u32 {
        self.lane_ty().bits()
    }
    #[inline]
    pub fn lanes(self) -> u32 {
        self.bits() / self.lane_bits()
    }
    #[inline]
    pub fn is_float(self) -> bool {
        self.lane_ty().is_float()
    }
    /// The shape whose lanes are `lane` (128 / lane bits of them).
    pub fn from_lane(lane: Type) -> Option<VecShape> {
        VecShape::with_lane(lane, 128)
    }
    /// Integer lanes of the same width (identity for integer shapes).
    pub fn as_int(self) -> VecShape {
        match self {
            VecShape::F32x4 => VecShape::I32x4,
            VecShape::F64x2 => VecShape::I64x2,
            VecShape::F32x8 => VecShape::I32x8,
            VecShape::F64x4 => VecShape::I64x4,
            VecShape::F32x16 => VecShape::I32x16,
            VecShape::F64x8 => VecShape::I64x8,
            s => s,
        }
    }
    /// Float lanes of the same width, if there is such a shape.
    pub fn as_float(self) -> Option<VecShape> {
        match self {
            VecShape::I32x4 | VecShape::F32x4 => Some(VecShape::F32x4),
            VecShape::I64x2 | VecShape::F64x2 => Some(VecShape::F64x2),
            VecShape::I32x8 | VecShape::F32x8 => Some(VecShape::F32x8),
            VecShape::I64x4 | VecShape::F64x4 => Some(VecShape::F64x4),
            VecShape::I32x16 | VecShape::F32x16 => Some(VecShape::F32x16),
            VecShape::I64x8 | VecShape::F64x8 => Some(VecShape::F64x8),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            VecShape::I8x16 => "i8x16",
            VecShape::I16x8 => "i16x8",
            VecShape::I32x4 => "i32x4",
            VecShape::I64x2 => "i64x2",
            VecShape::F32x4 => "f32x4",
            VecShape::F64x2 => "f64x2",
            VecShape::I8x32 => "i8x32",
            VecShape::I16x16 => "i16x16",
            VecShape::I32x8 => "i32x8",
            VecShape::I64x4 => "i64x4",
            VecShape::F32x8 => "f32x8",
            VecShape::F64x4 => "f64x4",
            VecShape::I8x64 => "i8x64",
            VecShape::I16x32 => "i16x32",
            VecShape::I32x16 => "i32x16",
            VecShape::I64x8 => "i64x8",
            VecShape::F32x16 => "f32x16",
            VecShape::F64x8 => "f64x8",
        }
    }
    pub fn from_name(s: &str) -> Option<VecShape> {
        VecShape::WIRE.iter().copied().find(|v| v.name() == s)
    }
    /// The integer type `VBitmask` gives for this shape: `i64` for the 64
    /// lanes of `i8x64`, `i32` for every other shape.
    #[inline]
    pub fn bitmask_ty(self) -> Type {
        if self.lanes() > 32 { Type::I64 } else { Type::I32 }
    }
}

impl std::fmt::Display for VecShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Memory access flags.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct MemFlags(pub u8);

impl MemFlags {
    /// The access is known not to fault (dereferenceable pointer).
    pub const NOTRAP: MemFlags = MemFlags(1);
    /// The address is aligned to the access size.
    pub const ALIGNED: MemFlags = MemFlags(2);
    /// The memory is never written while the function runs.
    pub const READONLY: MemFlags = MemFlags(4);
    /// Volatile: never removed, merged or reordered with other volatile accesses.
    pub const VOLATILE: MemFlags = MemFlags(8);
    /// Points to a stack slot of the current function.
    pub const STACK: MemFlags = MemFlags(16);
    /// `readonly` only holds inside this function (a load through a `&T`
    /// argument): inlining drops `readonly` from such loads.
    pub const SCOPED: MemFlags = MemFlags(32);
    /// The loaded value is 0 or 1 (a Rust `bool`: validity invariant).
    pub const BOOL: MemFlags = MemFlags(64);
    /// The address is aligned to at least 16 bytes.
    pub const ALIGN16: MemFlags = MemFlags(128);

    pub const NAMES: &'static [(&'static str, MemFlags)] = &[
        ("notrap", MemFlags::NOTRAP),
        ("aligned", MemFlags::ALIGNED),
        ("readonly", MemFlags::READONLY),
        ("volatile", MemFlags::VOLATILE),
        ("stack", MemFlags::STACK),
        ("scoped", MemFlags::SCOPED),
        ("bool", MemFlags::BOOL),
        ("align16", MemFlags::ALIGN16),
    ];

    #[inline]
    pub fn without(self, other: MemFlags) -> MemFlags {
        MemFlags(self.0 & !other.0)
    }
    /// Guarantees shared by both accesses. A scoped readonly guarantee
    /// ends at the call boundary. Dropping its scope alone would make
    /// that part of the access permanently readonly after inlining.
    pub fn common(self, other: MemFlags) -> MemFlags {
        let common = MemFlags(self.0 & other.0);
        if self.contains(Self::SCOPED) != other.contains(Self::SCOPED) {
            common.without(Self::READONLY)
        } else {
            common
        }
    }
    /// Scalar alignment and the scalar boolean range do not cover a wide access.
    pub fn widened(self) -> MemFlags {
        self.without(Self::ALIGNED).without(Self::BOOL).without(Self::ALIGN16)
    }
    /// Adjust alignment guarantees when shifting an access by `delta` bytes:
    /// `ALIGN16` only survives shifts that are multiples of 16 bytes.
    #[inline]
    pub const fn shifted(self, delta: i64) -> MemFlags {
        if delta.rem_euclid(16) == 0 {
            self
        } else {
            MemFlags(self.0 & !Self::ALIGN16.0)
        }
    }
    pub fn trusted() -> Self {
        MemFlags(MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0)
    }
    #[inline]
    pub fn contains(self, other: MemFlags) -> bool {
        self.0 & other.0 == other.0
    }
    #[inline]
    pub fn with(self, other: MemFlags) -> MemFlags {
        MemFlags(self.0 | other.0)
    }
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum AtomicOrdering {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

impl AtomicOrdering {
    pub const ALL: &'static [AtomicOrdering] = &[
        AtomicOrdering::Relaxed,
        AtomicOrdering::Acquire,
        AtomicOrdering::Release,
        AtomicOrdering::AcqRel,
        AtomicOrdering::SeqCst,
    ];
    pub fn name(self) -> &'static str {
        match self {
            AtomicOrdering::Relaxed => "relaxed",
            AtomicOrdering::Acquire => "acquire",
            AtomicOrdering::Release => "release",
            AtomicOrdering::AcqRel => "acqrel",
            AtomicOrdering::SeqCst => "seqcst",
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum AtomicRmwOp {
    Xchg,
    Add,
    Sub,
    And,
    Nand,
    Or,
    Xor,
    Smin,
    Smax,
    Umin,
    Umax,
}

impl AtomicRmwOp {
    pub const ALL: &'static [AtomicRmwOp] = &[
        AtomicRmwOp::Xchg, AtomicRmwOp::Add, AtomicRmwOp::Sub, AtomicRmwOp::And, AtomicRmwOp::Nand,
        AtomicRmwOp::Or, AtomicRmwOp::Xor, AtomicRmwOp::Smin, AtomicRmwOp::Smax, AtomicRmwOp::Umin,
        AtomicRmwOp::Umax,
    ];
    pub fn name(self) -> &'static str {
        match self {
            AtomicRmwOp::Xchg => "xchg",
            AtomicRmwOp::Add => "add",
            AtomicRmwOp::Sub => "sub",
            AtomicRmwOp::And => "and",
            AtomicRmwOp::Nand => "nand",
            AtomicRmwOp::Or => "or",
            AtomicRmwOp::Xor => "xor",
            AtomicRmwOp::Smin => "smin",
            AtomicRmwOp::Smax => "smax",
            AtomicRmwOp::Umin => "umin",
            AtomicRmwOp::Umax => "umax",
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum MemOpKind {
    /// `memcpy(dst, src, len)`, non-overlapping.
    Copy,
    /// `memmove(dst, src, len)`.
    Move,
    /// `memset(dst, byte, len)`; `src` is an i8 value.
    Set,
}

impl MemOpKind {
    pub fn name(self) -> &'static str {
        match self {
            MemOpKind::Copy => "memcpy",
            MemOpKind::Move => "memmove",
            MemOpKind::Set => "memset",
        }
    }
}

/// The smallest slot that producers of lifetime markers scope (the
/// frontend's locals, the inliner's copies of a callee's slots). Sharing a
/// smaller slot saves a few bytes of frame, and its markers would sit in
/// far more code, where they keep passes from moving accesses across them.
pub const SCOPED_SLOT_MIN_BYTES: u32 = 64;

/// Which end of a stack slot's lifetime an [`InstData::Lifetime`] marks.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum LifetimeKind {
    /// `lifetime_start`: the slot is allocated from here on, with
    /// unspecified contents (MIR `StorageLive`).
    Start,
    /// `lifetime_end`: the slot is dead from here on (MIR `StorageDead`).
    End,
}

impl LifetimeKind {
    pub fn name(self) -> &'static str {
        match self {
            LifetimeKind::Start => "lifetime_start",
            LifetimeKind::End => "lifetime_end",
        }
    }
}

/// A trap reason. Code 1 is Rust's `unreachable` (the marker
/// [`ModuleDecls::unreachable_traps`](crate::ModuleDecls::unreachable_traps)
/// relies on); 0 is a plain trap (an abort, as the stack protector emits), 2
/// `abort_immediate` and 3 `breakpoint`.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct TrapCode(pub u16);

/// Trap codes from this value up are the immediate of the trap instruction
/// itself (AArch64 `brk #imm`), for platform conventions such as Windows'
/// `__fastfail` (`brk 0xF003`). Smaller codes only tell traps apart.
pub const TRAP_BRK_IMM: u16 = 0x100;

#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct SwitchData {
    /// `(case value, target)`. Case values are compared against the
    /// selector's bit pattern zero-extended to u64. Of equal case values the
    /// first one wins (later ones are dead). The selector must be at most 64
    /// bits wide (no i128 switches).
    pub cases: Vec<(u64, BlockCall)>,
    pub default: BlockCall,
}

/// One instruction. The opcode-specific operands are inline; results live in
/// [`crate::Function::results`].
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum InstData {
    /// Integer constant; the immediate is sign- or zero-agnostic bits,
    /// truncated to `ty`. I128 constants hold the low 64 bits sign-extended.
    Iconst { ty: Type, imm: i64 },
    /// Float constant (raw IEEE bits; f16 uses the low 16 bits and f32 the
    /// low 32 bits).
    Fconst { ty: Type, bits: u64 },
    Unary { op: UnaryOp, ty: Type, arg: Value },
    Binary { op: BinaryOp, args: [Value; 2] },
    /// Two results: `(value, overflow flag: i8)`.
    Overflow { op: OverflowOp, args: [Value; 2] },
    /// Result is i8 0/1.
    Icmp { cc: IntCC, args: [Value; 2] },
    /// Result is i8 0/1.
    Fcmp { cc: FloatCC, args: [Value; 2] },
    /// `cond != 0 ? a : b`
    Select { cond: Value, args: [Value; 2] },
    Load { ty: Type, flags: MemFlags, addr: Value, offset: i32 },
    Store { flags: MemFlags, value: Value, addr: Value, offset: i32 },
    StackAddr { slot: StackSlot, offset: i32 },
    /// Lifetime marker of a stack slot (MIR `StorageLive`/`StorageDead`).
    ///
    /// A slot with markers in its function is *scoped*: it is dead when
    /// the function starts, `lifetime_start` allocates it with unspecified
    /// contents (the old ones are gone, also when it was allocated), and
    /// `lifetime_end` frees it. Writing a dead slot (through any pointer)
    /// is undefined behaviour and reading one gives unspecified bytes, so
    /// scoped slots whose lifetimes never overlap can share storage
    /// (`forge_codegen::stack_slots`). A slot without markers lives as long
    /// as the frame.
    ///
    /// To the passes a marker writes every byte of its slot. A pass may
    /// drop every marker of a slot (it is then no longer scoped) or an
    /// `end` alone, never a `start` alone, and it never moves an access of
    /// the slot (through any pointer) across one of its markers.
    Lifetime { kind: LifetimeKind, slot: StackSlot },
    /// Initial cursor for the calling convention's pointer-based va_list.
    /// Its address is relative to this invocation's incoming argument area.
    VariadicStart,
    /// Address of a function or data object plus a constant offset.
    SymbolAddr { sym: Symbol, offset: i32 },
    /// Address of a thread-local data object for the current thread.
    TlsAddr { data: DataId },
    Call { callee: FuncId, args: ValueList },
    CallIndirect { sig: SigRef, callee: Value, args: ValueList },
    /// `args = [dst, src_or_byte, len]`
    MemOp { kind: MemOpKind, args: [Value; 3] },
    AtomicLoad { ty: Type, order: AtomicOrdering, addr: Value },
    AtomicStore { order: AtomicOrdering, value: Value, addr: Value },
    /// Returns the old value.
    AtomicRmw { op: AtomicRmwOp, ty: Type, order: AtomicOrdering, addr: Value, value: Value },
    /// Returns the old value (success iff old == expected).
    AtomicCas { ty: Type, order: AtomicOrdering, addr: Value, expected: Value, replacement: Value },
    Fence { order: AtomicOrdering },

    // ---- 128-bit vectors: every vector value is `v128`; `shape` says how
    // ---- the instruction views its lanes (see [`VecShape`]).
    /// 128-bit constant: `bits[0]` = bytes 0..8 (low lanes), `bits[1]` = bytes 8..16.
    Vconst { bits: [u64; 2] },
    /// Every lane = `arg` (of the lane type).
    Splat { shape: VecShape, arg: Value },
    /// Lane `lane` of `arg`, as a scalar of the lane type.
    ExtractLane { shape: VecShape, lane: u8, arg: Value },
    /// `args[0]` with lane `lane` replaced by `args[1]` (of the lane type).
    InsertLane { shape: VecShape, lane: u8, args: [Value; 2] },
    /// Lane-wise unary op or same-width conversion (`shape` = result shape).
    VUnary { op: UnaryOp, shape: VecShape, arg: Value },
    /// Lane-wise binary op.
    VBinary { op: BinaryOp, shape: VecShape, args: [Value; 2] },
    /// Lane-wise integer compare: each lane is all ones if true, zero if false.
    VIcmp { cc: IntCC, shape: VecShape, args: [Value; 2] },
    /// Lane-wise float compare (same `FloatCC` meaning as `fcmp`): all ones / zero.
    VFcmp { cc: FloatCC, shape: VecShape, args: [Value; 2] },
    /// Bitwise select, `args = [mask, a, b]`: `(mask & a) | (!mask & b)`.
    VSelect { args: [Value; 3] },
    /// Byte shuffle: result byte `i` = byte `idx[i]` of `args[0] ++ args[1]`
    /// (`idx[i] < 32`; 0..16 select from `args[0]`).
    Shuffle { args: [Value; 2], idx: [u8; 16] },
    /// Horizontal reduction of all lanes to a scalar of the lane type.
    VReduce { op: BinaryOp, shape: VecShape, arg: Value },
    /// Sign bits of the lanes as an integer of [`VecShape::bitmask_ty`]
    /// (`i32`, or `i64` for the 64 lanes of `i8x64`): bit `i` = most
    /// significant bit of lane `i`, the other bits zero
    /// (`pmovmskb`/`movmskps`/`movmskpd`).
    VBitmask { shape: VecShape, arg: Value },
    /// Concatenate two halves of the same type (`args[0]` = low half,
    /// `args[1]` = high half): two `v128` into a `v256`, or two `v256` into
    /// a `v512`.
    VConcat { args: [Value; 2] },
    /// Extract the low (`hi == false`) or high (`hi == true`) half: a `v128`
    /// of a `v256`, or a `v256` of a `v512`.
    VHalf { hi: bool, arg: Value },
    /// The exception pointer of the unwind edge the block was entered
    /// through (see [`InstData::Invoke`]). Only valid in a block reached by
    /// unwind edges; one result of pointer type.
    LandingPad,

    // ---- terminators ----
    Jump { dest: BlockCall },
    Brif { cond: Value, then_dest: BlockCall, else_dest: BlockCall },
    Switch { arg: Value, table: SwitchRef },
    Return { args: ValueList },
    Trap { code: TrapCode },
    /// Ends a block whose last call may unwind (`panic=unwind`): the call
    /// right before this terminator (the *invoking call*) continues at
    /// `normal` when it returns and at `unwind` when it unwinds. No other
    /// instruction sits between that call and the terminator, the call's
    /// results are not available on the unwind path, and every other call
    /// of the block does not unwind. Without a call in the block, this is
    /// a jump to `normal`. `catch`: the unwind edge stops the unwinder's
    /// search phase (`catch_unwind`); otherwise it is a cleanup, which must
    /// end by resuming the unwind.
    Invoke { normal: BlockCall, unwind: BlockCall, catch: bool },
}

impl InstData {
    #[inline]
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            InstData::Jump { .. }
                | InstData::Brif { .. }
                | InstData::Switch { .. }
                | InstData::Return { .. }
                | InstData::Trap { .. }
                | InstData::Invoke { .. }
        )
    }

    /// True if the instruction has no side effects and cannot trap, so it
    /// can be removed when unused, deduplicated, and moved freely.
    #[inline]
    pub fn is_pure(&self) -> bool {
        match self {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Unary { .. }
            | InstData::Overflow { .. }
            | InstData::Icmp { .. }
            | InstData::Fcmp { .. }
            | InstData::Select { .. }
            | InstData::VariadicStart
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::Vconst { .. }
            | InstData::Splat { .. }
            | InstData::ExtractLane { .. }
            | InstData::InsertLane { .. }
            | InstData::VUnary { .. }
            | InstData::VBinary { .. }
            | InstData::VIcmp { .. }
            | InstData::VFcmp { .. }
            | InstData::VSelect { .. }
            | InstData::Shuffle { .. }
            | InstData::VReduce { .. }
            | InstData::VBitmask { .. }
            | InstData::VConcat { .. }
            | InstData::VHalf { .. } => true,
            InstData::TlsAddr { .. } => true,
            InstData::Binary { op, .. } => !op.can_trap(),
            _ => false,
        }
    }

    /// True if removing the instruction when its results are unused is valid.
    #[inline]
    pub fn is_removable_if_unused(&self) -> bool {
        match self {
            InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
            InstData::Binary { .. } | InstData::TlsAddr { .. } => true,
            _ => self.is_pure(),
        }
    }

    #[inline]
    pub fn reads_memory(&self) -> bool {
        matches!(
            self,
            InstData::Load { .. }
                | InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::MemOp { .. }
                | InstData::AtomicLoad { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. }
        )
    }

    /// True if the instruction may change memory. A
    /// [`InstData::Lifetime`] marker does: it clobbers its slot.
    #[inline]
    pub fn writes_memory(&self) -> bool {
        matches!(
            self,
            InstData::Store { .. }
                | InstData::Lifetime { .. }
                | InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::MemOp { .. }
                | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. }
        )
    }

    /// An instruction other threads can synchronize with: a fence, any
    /// atomic write, or an atomic load stronger than `relaxed`. Plain
    /// memory accesses must not move across it (an `acquire` load may
    /// observe another thread's `release` of data, or of its freeing).
    #[inline]
    pub fn is_sync_barrier(&self) -> bool {
        match *self {
            InstData::Fence { .. } | InstData::AtomicStore { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => true,
            InstData::AtomicLoad { order, .. } => order != AtomicOrdering::Relaxed,
            _ => false,
        }
    }

    /// The slot of an [`InstData::Lifetime`] marker.
    #[inline]
    pub fn lifetime_slot(&self) -> Option<StackSlot> {
        match *self {
            InstData::Lifetime { slot, .. } => Some(slot),
            _ => None,
        }
    }

    #[inline]
    pub fn is_call(&self) -> bool {
        matches!(self, InstData::Call { .. } | InstData::CallIndirect { .. })
    }

    pub fn opcode_name(&self) -> &'static str {
        match self {
            InstData::Iconst { .. } => "iconst",
            InstData::Fconst { .. } => "fconst",
            InstData::Unary { op, .. } => op.name(),
            InstData::Binary { op, .. } => op.name(),
            InstData::Overflow { op, .. } => op.name(),
            InstData::Icmp { .. } => "icmp",
            InstData::Fcmp { .. } => "fcmp",
            InstData::Select { .. } => "select",
            InstData::Load { .. } => "load",
            InstData::Store { .. } => "store",
            InstData::VariadicStart => "variadic_start",
            InstData::StackAddr { .. } => "stack_addr",
            InstData::Lifetime { kind, .. } => kind.name(),
            InstData::SymbolAddr { .. } => "symbol_addr",
            InstData::TlsAddr { .. } => "tls_addr",
            InstData::Call { .. } => "call",
            InstData::CallIndirect { .. } => "call_indirect",
            InstData::MemOp { kind, .. } => kind.name(),
            InstData::AtomicLoad { .. } => "atomic_load",
            InstData::AtomicStore { .. } => "atomic_store",
            InstData::AtomicRmw { .. } => "atomic_rmw",
            InstData::AtomicCas { .. } => "atomic_cas",
            InstData::Fence { .. } => "fence",
            InstData::Vconst { .. } => "vconst",
            InstData::Splat { .. } => "splat",
            InstData::ExtractLane { .. } => "extractlane",
            InstData::InsertLane { .. } => "insertlane",
            InstData::VUnary { .. } => "vunary",
            InstData::VBinary { .. } => "vbinary",
            InstData::VIcmp { .. } => "vicmp",
            InstData::VFcmp { .. } => "vfcmp",
            InstData::VSelect { .. } => "vselect",
            InstData::Shuffle { .. } => "shuffle",
            InstData::VReduce { .. } => "vreduce",
            InstData::VBitmask { .. } => "vbitmask",
            InstData::VConcat { .. } => "vconcat",
            InstData::VHalf { .. } => "vhalf",
            InstData::LandingPad => "landingpad",
            InstData::Jump { .. } => "jump",
            InstData::Brif { .. } => "brif",
            InstData::Switch { .. } => "switch",
            InstData::Return { .. } => "return",
            InstData::Trap { .. } => "trap",
            InstData::Invoke { .. } => "invoke",
        }
    }
}

const _: () = assert!(std::mem::size_of::<InstData>() <= 32);

#[cfg(test)]
mod tests {
    use super::MemFlags;

    #[test]
    fn mem_flags_align16_roundtrip_and_widened() {
        let ir = r#"func @f(i64) -> f32 export {
block0(p: i64):
  v = load.f32 notrap aligned align16 p
  return v
}
"#;
        let m = crate::parse::parse_module(ir).unwrap();
        crate::verify::verify_module(&m).unwrap();
        let printed = m.to_string();
        assert!(printed.contains("align16"), "printed IR missing align16:\n{printed}");
        let m2 = crate::parse::parse_module(&printed).unwrap();
        crate::verify::verify_module(&m2).unwrap();
        let f = m2.bodies[0].as_ref().unwrap();
        let has_align16 = f.layout_insts().any(|(_, i)| {
            matches!(*f.inst(i), crate::InstData::Load { flags, .. } if flags.contains(MemFlags::ALIGN16))
        });
        assert!(has_align16);
        let wide = MemFlags::NOTRAP.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16).with(MemFlags::BOOL).widened();
        assert!(wide.contains(MemFlags::NOTRAP));
        assert!(!wide.contains(MemFlags::ALIGNED));
        assert!(!wide.contains(MemFlags::ALIGN16));
        assert!(!wide.contains(MemFlags::BOOL));

        let a16 = MemFlags::NOTRAP.with(MemFlags::ALIGNED).with(MemFlags::ALIGN16);
        assert!(a16.shifted(0).contains(MemFlags::ALIGN16));
        assert!(a16.shifted(16).contains(MemFlags::ALIGN16));
        assert!(a16.shifted(-16).contains(MemFlags::ALIGN16));
        for delta in [4, 8, 12, -4, -8, 1] {
            let s = a16.shifted(delta);
            assert!(!s.contains(MemFlags::ALIGN16), "delta={delta} must clear ALIGN16");
            assert!(s.contains(MemFlags::NOTRAP) && s.contains(MemFlags::ALIGNED));
        }
    }
}
