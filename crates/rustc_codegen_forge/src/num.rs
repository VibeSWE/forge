//! Arithmetic, comparisons and numeric casts.

use forge_ir::{BinaryOp, FloatCC, InstData, IntCC, OverflowOp, Type, UnaryOp, Value};
use rustc_middle::mir::BinOp;
use rustc_middle::ty::{self, Ty};

use crate::base::{FunctionCx, type_sign};
use crate::place::{CValue, bug};

fn bin_op_to_intcc(op: BinOp, signed: bool) -> IntCC {
    match (op, signed) {
        (BinOp::Eq, _) => IntCC::Eq,
        (BinOp::Ne, _) => IntCC::Ne,
        (BinOp::Lt, true) => IntCC::Slt,
        (BinOp::Lt, false) => IntCC::Ult,
        (BinOp::Le, true) => IntCC::Sle,
        (BinOp::Le, false) => IntCC::Ule,
        (BinOp::Gt, true) => IntCC::Sgt,
        (BinOp::Gt, false) => IntCC::Ugt,
        (BinOp::Ge, true) => IntCC::Sge,
        (BinOp::Ge, false) => IntCC::Uge,
        _ => unreachable!(),
    }
}

pub(crate) fn codegen_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let lty = lhs.layout().ty;
    match bin_op {
        BinOp::Eq | BinOp::Lt | BinOp::Le | BinOp::Ne | BinOp::Ge | BinOp::Gt
            if matches!(lty.kind(), ty::Bool | ty::Uint(_) | ty::Int(_) | ty::Char) =>
        {
            let signed = type_sign(lty);
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            let v = fx.bcx.icmp(bin_op_to_intcc(bin_op, signed), a, b);
            return CValue::by_val(v, fx.layout_of(fx.tcx.types.bool));
        }
        BinOp::Cmp if matches!(lty.kind(), ty::Bool | ty::Uint(_) | ty::Int(_) | ty::Char) => {
            let signed = type_sign(lty);
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            let gt = fx.bcx.icmp(bin_op_to_intcc(BinOp::Gt, signed), a, b);
            let lt = fx.bcx.icmp(bin_op_to_intcc(BinOp::Lt, signed), a, b);
            let v = fx.bcx.isub(gt, lt);
            return CValue::by_val(v, fx.layout_of(fx.tcx.ty_ordering_enum(fx.mir.span)));
        }
        _ => {}
    }
    match lty.kind() {
        ty::Bool => {
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            let v = match bin_op {
                BinOp::BitXor => fx.bcx.bxor(a, b),
                BinOp::BitAnd => fx.bcx.band(a, b),
                BinOp::BitOr => fx.bcx.bor(a, b),
                _ => bug(format_args!("{bin_op:?} on bool")),
            };
            CValue::by_val(v, fx.layout_of(fx.tcx.types.bool))
        }
        ty::Uint(_) | ty::Int(_) => codegen_int_binop(fx, bin_op, lhs, rhs),
        ty::Float(_) => codegen_float_binop(fx, bin_op, lhs, rhs),
        ty::RawPtr(..) | ty::FnPtr(..) => codegen_ptr_binop(fx, bin_op, lhs, rhs),
        _ => bug(format_args!("{bin_op:?} on {lty:?}")),
    }
}

pub(crate) fn codegen_int_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let signed = type_sign(lhs.layout().ty);
    let a = lhs.load_scalar(fx);
    let b = rhs.load_scalar(fx);
    let ty = fx.bcx.ty(a);
    let op = match bin_op {
        BinOp::Add | BinOp::AddUnchecked => BinaryOp::Iadd,
        BinOp::Sub | BinOp::SubUnchecked => BinaryOp::Isub,
        BinOp::Mul | BinOp::MulUnchecked => BinaryOp::Imul,
        BinOp::Div => {
            if signed {
                BinaryOp::Sdiv
            } else {
                BinaryOp::Udiv
            }
        }
        BinOp::Rem => {
            if signed {
                BinaryOp::Srem
            } else {
                BinaryOp::Urem
            }
        }
        BinOp::BitXor => BinaryOp::Bxor,
        BinOp::BitAnd => BinaryOp::Band,
        BinOp::BitOr => BinaryOp::Bor,
        BinOp::Shl | BinOp::ShlUnchecked => BinaryOp::Ishl,
        BinOp::Shr | BinOp::ShrUnchecked => {
            if signed {
                BinaryOp::Sshr
            } else {
                BinaryOp::Ushr
            }
        }
        _ => bug(format_args!("int binop {bin_op:?}")),
    };
    let b = if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) { fx.bcx.int_cast(b, ty, false) } else { b };
    // 128-bit `udiv`/`sdiv`/`urem`/`srem` stay IR operations on every
    // target, so `forge-opt` can turn a constant divisor into a shift or a
    // multiply-high (`instcombine::udiv_const`/`sdiv_const`). Whatever
    // survives is lowered after optimization to the same runtime helper the
    // frontend used to call directly, with the same C signature
    // `(i128, i128) -> i128`:
    // * SysV x86-64 / AArch64 (AAPCS64, Darwin): `legalize_i128` emits
    //   `LibCall::{Udivti3, Divti3, Umodti3, Modti3}`, which the ISA lowers
    //   with `libcall_signature` (an `i128` is a `(lo, hi)` register pair,
    //   dividend first) through the same `lower_call` as a declared callee,
    //   and whose symbol binds to a same-named declaration or definition
    //   (`forge-object` `Symbols::target`, Mach-O `runtime_names`);
    // * Win64: the x86-64 backend's wide-libcall adapter passes both
    //   operands by reference and takes the result in `xmm0`, the ABI
    //   compiler_builtins defines these helpers with on Windows;
    // * wasm32: `forge-wasm` calls the helper with the C ABI's `sret`
    //   pointer that compiler_builtins defines it with.
    // compiler_builtins is never merged by LTO (`lto.rs`), so the helper
    // stays an external, non-unwinding call either way. A zero divisor and
    // `MIN / -1` reach the same helper: `fold::binary` declines both.
    let mut v = fx.bcx.binary(op, a, b);
    if bin_op == BinOp::MulUnchecked && ty != Type::I128 && fx.emit_nonnull {
        // The product does not wrap: it is zero only if a factor is.
        // `cap * size_of::<T>()` of a `Vec` whose `cap` was just tested
        // is not tested again before the buffer is freed.
        let za = fx.bcx.icmp_imm(IntCC::Eq, a, 0);
        let zb = fx.bcx.icmp_imm(IntCC::Eq, b, 0);
        let z = fx.bcx.bor(za, zb);
        let zero = fx.bcx.iconst(ty, 0);
        let nz = fx.bcx.unary(UnaryOp::NonNull, ty, v);
        v = fx.bcx.select(z, zero, nz);
    }
    CValue::by_val(v, lhs.layout())
}

pub(crate) fn codegen_checked_int_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let signed = type_sign(lhs.layout().ty);
    let a = lhs.load_scalar(fx);
    let b = rhs.load_scalar(fx);
    let op = match (bin_op, signed) {
        (BinOp::Add, false) => OverflowOp::Uadd,
        (BinOp::Add, true) => OverflowOp::Sadd,
        (BinOp::Sub, false) => OverflowOp::Usub,
        (BinOp::Sub, true) => OverflowOp::Ssub,
        (BinOp::Mul, false) => OverflowOp::Umul,
        (BinOp::Mul, true) => OverflowOp::Smul,
        _ => bug(format_args!("checked {bin_op:?}")),
    };
    let (v, of) = fx.bcx.overflow(op, a, b);
    let out = fx.layout_of(Ty::new_tup(fx.tcx, &[lhs.layout().ty, fx.tcx.types.bool]));
    CValue::by_val_pair(v, of, out)
}

pub(crate) fn codegen_saturating_int_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let signed = type_sign(lhs.layout().ty);
    let checked = codegen_checked_int_binop(fx, bin_op, lhs, rhs);
    let (val, of) = checked.load_scalar_pair(fx);
    let ty = fx.bcx.ty(val);
    let r = rhs.load_scalar(fx);
    let (min, max) = int_min_max(fx, ty, signed);
    let v = match (bin_op, signed) {
        (BinOp::Add, false) => fx.bcx.select(of, max, val),
        (BinOp::Sub, false) => fx.bcx.select(of, min, val),
        // An exact result out of range has the sign of the first operand.
        (_, true) if matches!(ty, Type::I32 | Type::I64) && fx.bcx.func.iconst_value(r).is_none() => {
            let k = fx.bcx.iconst(ty, i64::from(ty.bits()) - 1);
            let l = lhs.load_scalar(fx);
            let sign = fx.bcx.sshr(l, k);
            let sat = fx.bcx.bxor(sign, max);
            fx.bcx.select(of, sat, val)
        }
        (_, true) => {
            let z = fx.bcx.iconst(ty, 0);
            let ge = fx.bcx.icmp(IntCC::Sge, r, z);
            let (up, down) = if bin_op == BinOp::Add { (max, min) } else { (min, max) };
            let sat = fx.bcx.select(ge, up, down);
            fx.bcx.select(of, sat, val)
        }
        _ => unreachable!(),
    };
    CValue::by_val(v, lhs.layout())
}

fn int_min_max(fx: &mut FunctionCx<'_, '_, '_>, ty: Type, signed: bool) -> (Value, Value) {
    let bits = ty.bits();
    let (min, max): (u128, u128) = if signed {
        let min = 1u128 << (bits - 1);
        (min, min - 1)
    } else {
        (0, if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 })
    };
    (fx.iconst_bits(ty, min), fx.iconst_bits(ty, max))
}

/// Binary128 arithmetic and comparisons via compiler-builtins / libgcc.
/// Win64 passes operands by address and uses sret for a binary128 result;
/// AAPCS64 and SysV x86-64 pass and return binary128 directly in `q0..q7` / `xmm0..xmm7` (`Type::V128`).
pub(crate) fn quad_binop<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: BinOp, lhs: CValue<'tcx>, rhs: CValue<'tcx>) -> CValue<'tcx> {
    let win64 = crate::is_win64(&fx.tcx.sess.target);
    let cmp = match op {
        BinOp::Eq => Some(("__eqtf2", IntCC::Eq)),
        BinOp::Ne => Some(("__netf2", IntCC::Ne)),
        BinOp::Lt => Some(("__lttf2", IntCC::Slt)),
        BinOp::Le => Some(("__letf2", IntCC::Sle)),
        BinOp::Gt => Some(("__gttf2", IntCC::Sgt)),
        BinOp::Ge => Some(("__getf2", IntCC::Sge)),
        _ => None,
    };
    if let Some((name, cc)) = cmp {
        // `compiler_builtins::float::cmp::CmpResult` is `i32` on AArch64 and
        // `isize` (`i64`) on x86-64 (both SysV and Win64); truncate to `i32`
        // before comparing against 0 so both 32-bit C `int` and 64-bit `isize`
        // callees work without IR signature mismatches against `compiler_builtins`.
        let cmp_ty = if fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64 { Type::I32 } else { Type::I64 };
        let r = if win64 {
            let a = lhs.force_stack(fx).0.get_addr(fx);
            let b = rhs.force_stack(fx).0.get_addr(fx);
            fx.lib_call(name, &[Type::PTR; 2], &[cmp_ty], &[a, b])[0]
        } else {
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            fx.lib_call(name, &[Type::V128, Type::V128], &[cmp_ty], &[a, b])[0]
        };
        let r = if cmp_ty != Type::I32 { fx.bcx.int_cast(r, Type::I32, false) } else { r };
        return CValue::by_val(fx.bcx.icmp_imm(cc, r, 0), fx.layout_of(fx.tcx.types.bool));
    }
    let name = match op {
        BinOp::Add => "__addtf3",
        BinOp::Sub => "__subtf3",
        BinOp::Mul => "__multf3",
        BinOp::Div => "__divtf3",
        BinOp::Rem => "fmodf128",
        _ => bug(format_args!("unsupported f128 operation {op:?}")),
    };
    if win64 {
        let a = lhs.force_stack(fx).0.get_addr(fx);
        let b = rhs.force_stack(fx).0.get_addr(fx);
        let result = fx.create_stack_slot(16, 16);
        let out = result.get_addr(fx);
        fx.lib_call(name, &[Type::PTR; 3], &[], &[out, a, b]);
        CValue::by_ref(result, lhs.layout())
    } else {
        let a = lhs.load_scalar(fx);
        let b = rhs.load_scalar(fx);
        let v = fx.lib_call(name, &[Type::V128, Type::V128], &[Type::V128], &[a, b])[0];
        CValue::by_val(v, lhs.layout())
    }
}

/// Lower `x % (±2^-k)` for small fractional powers of two. The range
/// [2^-k, 2^(precision - 1 - k)) is the only finite interval that needs
/// arithmetic: smaller magnitudes are unchanged, and larger ones are
/// exact multiples (their smallest ulp is already 2^-k).
fn rem_fractional_power_of_two(fx: &mut FunctionCx<'_, '_, '_>, ty: Type, x: Value, divisor: Value) -> Option<Value> {
    if !crate::simd::fn_has_avx2(fx) && !crate::simd::has_a64_feature(fx, "neon") {
        return None;
    }
    let (ity, frac, bias) = match ty {
        Type::F32 => (Type::I32, 23u32, 127u64),
        Type::F64 => (Type::I64, 52u32, 1023u64),
        _ => return None,
    };
    let InstData::Fconst { bits, .. } = *fx.bcx.func.value_inst_data(fx.bcx.func.resolve(divisor))? else { return None };
    let magnitude_mask = (1u64 << (ty.bits() - 1)) - 1;
    let d = bits & magnitude_mask;
    let k = bias.checked_sub(d >> frac)?;
    if !(1..=15).contains(&k) || d & ((1 << frac) - 1) != 0 {
        return None;
    }
    let limit = (bias + u64::from(frac) - k) << frac;
    let inf = (2 * bias + 1) << frac;

    let bits = fx.bcx.unary(UnaryOp::Bitcast, ity, x);
    let abs = fx.bcx.band_imm(bits, magnitude_mask as i64);
    let dlo = fx.bcx.iconst(ity, d as i64);
    let delta = fx.bcx.isub(abs, dlo);
    let active = fx.bcx.icmp_imm(IntCC::Ult, delta, (limit - d) as i64);
    let zero = fx.bcx.fconst_bits(ty, 0);
    let bounded = fx.bcx.select(active, x, zero);

    // Only finite normal inputs reach the arithmetic. Power-of-two
    // scaling is exact in this bounded range; subtraction is exact by
    // Sterbenz (the truncated multiple lies between |x|/2 and |x|).
    let scale = fx.bcx.fconst_bits(ty, (bias + k) << frac);
    let dfloat = fx.bcx.fconst_bits(ty, d);
    let scaled = fx.bcx.binary(BinaryOp::Fmul, bounded, scale);
    let whole = fx.bcx.unary(UnaryOp::FTrunc, ty, scaled);
    let multiple = fx.bcx.binary(BinaryOp::Fmul, whole, dfloat);
    let r = fx.bcx.binary(BinaryOp::Fsub, bounded, multiple);
    let signed = fx.bcx.binary(BinaryOp::Fcopysign, r, x);

    // Return the original bits below the divisor (including subnormals
    // and negative zero). Nonfinite inputs become quiet NaNs without
    // ever being included in the floating-point computation above.
    let small = fx.bcx.icmp_imm(IntCC::Ult, abs, d as i64);
    let finite_r = fx.bcx.select(small, x, signed);
    let special = fx.bcx.icmp_imm(IntCC::Uge, abs, inf as i64);
    let quiet = fx.bcx.iconst(ity, (1u64 << (frac - 1)) as i64);
    let nan_bits = fx.bcx.bor(bits, quiet);
    let nan = fx.bcx.unary(UnaryOp::Bitcast, ty, nan_bits);
    Some(fx.bcx.select(special, nan, finite_r))
}

pub(crate) fn codegen_float_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    if matches!(lhs.layout().ty.kind(), ty::Float(ty::FloatTy::F128)) {
        return quad_binop(fx, bin_op, lhs, rhs);
    }
    let a = lhs.load_scalar(fx);
    let b = rhs.load_scalar(fx);
    let ty = fx.bcx.ty(a);
    let v = match bin_op {
        BinOp::Add => fx.bcx.binary(BinaryOp::Fadd, a, b),
        BinOp::Sub => fx.bcx.binary(BinaryOp::Fsub, a, b),
        BinOp::Mul => fx.bcx.binary(BinaryOp::Fmul, a, b),
        BinOp::Div => fx.bcx.binary(BinaryOp::Fdiv, a, b),
        BinOp::Rem => {
            if ty == Type::F16 {
                let a = fx.bcx.unary(UnaryOp::FPromote, Type::F32, a);
                let b = fx.bcx.unary(UnaryOp::FPromote, Type::F32, b);
                let v = fx.lib_call("fmodf", &[Type::F32, Type::F32], &[Type::F32], &[a, b])[0];
                let v = fx.bcx.unary(UnaryOp::FDemote, Type::F16, v);
                return CValue::by_val(v, lhs.layout());
            }
            if let Some(v) = rem_fractional_power_of_two(fx, ty, a, b) {
                return CValue::by_val(v, lhs.layout());
            }
            let name = if ty == Type::F32 { "fmodf" } else { "fmod" };
            fx.lib_call(name, &[ty, ty], &[ty], &[a, b])[0]
        }
        BinOp::Eq | BinOp::Lt | BinOp::Le | BinOp::Ne | BinOp::Ge | BinOp::Gt => {
            let cc = match bin_op {
                BinOp::Eq => FloatCC::Eq,
                BinOp::Lt => FloatCC::Lt,
                BinOp::Le => FloatCC::Le,
                BinOp::Ne => FloatCC::Ne,
                BinOp::Ge => FloatCC::Ge,
                _ => FloatCC::Gt,
            };
            let v = fx.bcx.fcmp(cc, a, b);
            return CValue::by_val(v, fx.layout_of(fx.tcx.types.bool));
        }
        _ => bug(format_args!("float binop {bin_op:?}")),
    };
    CValue::by_val(v, lhs.layout())
}

fn codegen_ptr_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let is_thin = !matches!(lhs.layout().backend_repr, rustc_abi::BackendRepr::ScalarPair { .. })
        || lhs.layout().ty.builtin_deref(true).map(|t| !fx.type_has_metadata(t)).unwrap_or(true);
    let bool_layout = fx.layout_of(fx.tcx.types.bool);
    if is_thin {
        match bin_op {
            BinOp::Eq | BinOp::Lt | BinOp::Le | BinOp::Ne | BinOp::Ge | BinOp::Gt => {
                let a = lhs.load_scalar(fx);
                let b = rhs.load_scalar(fx);
                let v = fx.bcx.icmp(bin_op_to_intcc(bin_op, false), a, b);
                CValue::by_val(v, bool_layout)
            }
            BinOp::Offset => {
                let pointee = lhs.layout().ty.builtin_deref(true).unwrap();
                let size = fx.layout_of(pointee).size.bytes() as i64;
                let off = rhs.load_scalar(fx);
                let diff = fx.bcx.imul_imm(off, size);
                let base = lhs.load_scalar(fx);
                CValue::by_val(fx.bcx.iadd(base, diff), lhs.layout())
            }
            _ => bug(format_args!("{bin_op:?} on thin pointer")),
        }
    } else {
        let (lp, le) = lhs.load_scalar_pair(fx);
        let (rp, re) = rhs.load_scalar_pair(fx);
        let v = match bin_op {
            BinOp::Eq => {
                let a = fx.bcx.icmp(IntCC::Eq, lp, rp);
                let b = fx.bcx.icmp(IntCC::Eq, le, re);
                fx.bcx.band(a, b)
            }
            BinOp::Ne => {
                let a = fx.bcx.icmp(IntCC::Ne, lp, rp);
                let b = fx.bcx.icmp(IntCC::Ne, le, re);
                fx.bcx.bor(a, b)
            }
            BinOp::Lt | BinOp::Le | BinOp::Ge | BinOp::Gt => {
                let eq = fx.bcx.icmp(IntCC::Eq, lp, rp);
                let cc = bin_op_to_intcc(bin_op, false);
                let pc = fx.bcx.icmp(cc, lp, rp);
                let ec = fx.bcx.icmp(cc, le, re);
                fx.bcx.select(eq, ec, pc)
            }
            _ => bug(format_args!("{bin_op:?} on wide pointer")),
        };
        CValue::by_val(v, bool_layout)
    }
}

/// Binary128 conversions via compiler-builtins / libgcc.
/// On Win64, binary128 and i128 parameters use 16-byte indirect storage, a
/// binary128 result uses sret, and an i128 result uses xmm0 (`Type::V128`).
/// On AAPCS64 and SysV x86-64, both binary128 (`Type::V128`) and i128 (`Type::I128`)
/// are passed and returned directly by value.
fn quad_cast(fx: &mut FunctionCx<'_, '_, '_>, value: Value, signed: bool, to: Type, to_signed: bool) -> Value {
    let win64 = crate::is_win64(&fx.tcx.sess.target);
    let from = fx.bcx.ty(value);
    let by_ref = |fx: &mut FunctionCx<'_, '_, '_>, v| {
        let addr = fx.create_stack_slot(16, 16).get_addr(fx);
        fx.bcx.store(forge_ir::MemFlags::NOTRAP, v, addr, 0);
        addr
    };
    if to == Type::V128 {
        let (param, name) = match (from, signed) {
            (Type::V128, _) => return value,
            (Type::F16, _) if !win64 => (value, "__extendhftf2"),
            (Type::F16, _) => (fx.bcx.unary(UnaryOp::FPromote, Type::F32, value), "__extendsftf2"),
            (Type::F32, _) => (value, "__extendsftf2"),
            (Type::F64, _) => (value, "__extenddftf2"),
            (Type::I128, true) => (if win64 { by_ref(fx, value) } else { value }, "__floattitf"),
            (Type::I128, false) => (if win64 { by_ref(fx, value) } else { value }, "__floatuntitf"),
            (Type::I64, true) => (value, "__floatditf"),
            (Type::I64, false) => (value, "__floatunditf"),
            (_, true) => (fx.bcx.int_cast(value, Type::I32, true), "__floatsitf"),
            (_, false) => (fx.bcx.int_cast(value, Type::I32, false), "__floatunsitf"),
        };
        if win64 {
            let result = fx.create_stack_slot(16, 16).get_addr(fx);
            fx.lib_call(name, &[Type::PTR, fx.bcx.ty(param)], &[], &[result, param]);
            return fx.bcx.load(Type::V128, forge_ir::MemFlags::NOTRAP, result, 0);
        }
        return fx.lib_call(name, &[fx.bcx.ty(param)], &[Type::V128], &[param])[0];
    }
    if to.is_float() {
        if to == Type::F16 && win64 {
            let wide = quad_cast(fx, value, signed, Type::F64, false);
            return fx.bcx.unary(UnaryOp::FDemote, Type::F16, wide);
        }
        let name = match to {
            Type::F16 => "__trunctfhf2",
            Type::F32 => "__trunctfsf2",
            _ => "__trunctfdf2",
        };
        if win64 {
            let arg = by_ref(fx, value);
            return fx.lib_call(name, &[Type::PTR], &[to], &[arg])[0];
        }
        return fx.lib_call(name, &[Type::V128], &[to], &[value])[0];
    }

    // Outside the integer range the runtime helper is unspecified. Feed it
    // zero there and select Rust's saturating result, including zero for NaN.
    let bits = fx.bitcast_to(value, Type::I128);
    let mask = fx.iconst_bits(Type::I128, u128::MAX >> 1);
    let abs = fx.bcx.band(bits, mask);
    let exponent = to.bits() - u32::from(to_signed);
    let cutoff = fx.iconst_bits(Type::I128, u128::from(16383 + exponent) << 112);
    let overflow = fx.bcx.icmp(IntCC::Uge, abs, cutoff);
    let negative = fx.bcx.icmp_imm(IntCC::Slt, bits, 0);
    let invalid = if to_signed { overflow } else { fx.bcx.bor(overflow, negative) };
    let zero = fx.bcx.iconst(Type::I128, 0);
    let safe = fx.bcx.select(invalid, zero, bits);
    let (name, carrier) = match (to, to_signed) {
        (Type::I128, true) => ("__fixtfti", if win64 { Type::V128 } else { Type::I128 }),
        (Type::I128, false) => ("__fixunstfti", if win64 { Type::V128 } else { Type::I128 }),
        (Type::I64, true) => ("__fixtfdi", Type::I64),
        (Type::I64, false) => ("__fixunstfdi", Type::I64),
        (_, true) => ("__fixtfsi", Type::I32),
        (_, false) => ("__fixunstfsi", Type::I32),
    };
    let raw = if win64 {
        let arg = by_ref(fx, safe);
        fx.lib_call(name, &[Type::PTR], &[carrier], &[arg])[0]
    } else {
        let arg = fx.bitcast_to(safe, Type::V128);
        fx.lib_call(name, &[Type::V128], &[carrier], &[arg])[0]
    };
    let raw = if to == Type::I128 { fx.bitcast_to(raw, to) } else { fx.bcx.int_cast(raw, to, false) };
    let maximum = u128::MAX >> (128 - exponent);
    let max = fx.iconst_bits(to, maximum);
    let min = fx.iconst_bits(to, if to_signed { 1u128 << exponent } else { 0 });
    let limit = fx.bcx.select(negative, min, max);
    let finite = fx.bcx.select(invalid, limit, raw);
    let inf = fx.iconst_bits(Type::I128, 0x7fffu128 << 112);
    let nan = fx.bcx.icmp(IntCC::Ugt, abs, inf);
    let zero = fx.iconst_bits(to, 0);
    fx.bcx.select(nan, zero, finite)
}

/// Rust `as` between scalar int/float types.
pub(crate) fn int_or_float_cast(
    fx: &mut FunctionCx<'_, '_, '_>,
    from: Value,
    from_signed: bool,
    to: Type,
    to_signed: bool,
) -> Value {
    let from_ty = fx.bcx.ty(from);
    if from_ty == Type::V128 || to == Type::V128 {
        return quad_cast(fx, from, from_signed, to, to_signed);
    }
    if from_ty == Type::F16 && to == Type::I128 {
        let from = fx.bcx.unary(UnaryOp::FPromote, Type::F32, from);
        return int_or_float_cast(fx, from, from_signed, to, to_signed);
    }
    if to == Type::F16 && from_ty == Type::I128 {
        let wide = int_or_float_cast(fx, from, from_signed, Type::F64, false);
        return fx.bcx.unary(UnaryOp::FDemote, Type::F16, wide);
    }
    match (from_ty.is_int(), to.is_int()) {
        (true, true) => fx.bcx.int_cast(from, to, from_signed),
        (false, false) => match from_ty.bits().cmp(&to.bits()) {
            std::cmp::Ordering::Less => fx.bcx.unary(UnaryOp::FPromote, to, from),
            std::cmp::Ordering::Greater => fx.bcx.unary(UnaryOp::FDemote, to, from),
            std::cmp::Ordering::Equal => from,
        },
        (true, false) => {
            if from_ty == Type::I128 && !crate::is_win64(&fx.tcx.sess.target) {
                let name = match (from_signed, to) {
                    (true, Type::F32) => "__floattisf",
                    (true, _) => "__floattidf",
                    (false, Type::F32) => "__floatuntisf",
                    (false, _) => "__floatuntidf",
                };
                return fx.lib_call(name, &[Type::I128], &[to], &[from])[0];
            }
            let op = if from_signed { UnaryOp::SToF } else { UnaryOp::UToF };
            fx.bcx.unary(op, to, from)
        }
        (false, true) => {
            if to == Type::I128 {
                return float_to_i128_sat(fx, from, to_signed);
            }
            if to.bits() < 32 {
                // Saturate through i32, then clamp to the narrow range.
                let op = if to_signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
                let wide = fx.bcx.unary(op, Type::I32, from);
                let (lo, hi): (i64, i64) = if to_signed {
                    (-(1i64 << (to.bits() - 1)), (1i64 << (to.bits() - 1)) - 1)
                } else {
                    (0, (1i64 << to.bits()) - 1)
                };
                let clamped = if to_signed {
                    let lo = fx.bcx.iconst(Type::I32, lo);
                    let hi = fx.bcx.iconst(Type::I32, hi);
                    let t = fx.bcx.binary(BinaryOp::Smax, wide, lo);
                    fx.bcx.binary(BinaryOp::Smin, t, hi)
                } else {
                    let hi = fx.bcx.iconst(Type::I32, hi);
                    fx.bcx.binary(BinaryOp::Umin, wide, hi)
                };
                fx.bcx.unary(UnaryOp::Trunc, to, clamped)
            } else {
                let op = if to_signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
                fx.bcx.unary(op, to, from)
            }
        }
    }
}

/// Saturating float -> i128/u128 conversion via compiler-builtins.
fn float_to_i128_sat(fx: &mut FunctionCx<'_, '_, '_>, from: Value, signed: bool) -> Value {
    let fty = fx.bcx.ty(from);
    let wasm = fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
    let raw = if crate::is_win64(&fx.tcx.sess.target) || wasm {
        fx.bcx.unary(if signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat }, Type::I128, from)
    } else {
        let name = match (signed, fty) {
            (true, Type::F32) => "__fixsfti",
            (true, _) => "__fixdfti",
            (false, Type::F32) => "__fixunssfti",
            (false, _) => "__fixunsdfti",
        };
        fx.lib_call(name, &[fty], &[Type::I128], &[from])[0]
    };
    // Clamp out-of-range and NaN explicitly (builtins are not saturating).
    let (min_f, max_f, min_i, max_i): (f64, f64, u128, u128) = if signed {
        (-(2f64.powi(127)), 2f64.powi(127), 1u128 << 127, (1u128 << 127) - 1)
    } else {
        (0.0, 2f64.powi(128), 0, u128::MAX)
    };
    let lo = if fty == Type::F32 { fx.bcx.f32const(min_f as f32) } else { fx.bcx.f64const(min_f) };
    let hi = if fty == Type::F32 { fx.bcx.f32const(max_f as f32) } else { fx.bcx.f64const(max_f) };
    let below = fx.bcx.fcmp(FloatCC::Lt, from, lo);
    let above = fx.bcx.fcmp(FloatCC::Ge, from, hi);
    let nan = fx.bcx.fcmp(FloatCC::Uno, from, from);
    let min_v = fx.iconst_bits(Type::I128, min_i);
    let max_v = fx.iconst_bits(Type::I128, max_i);
    let zero = fx.bcx.iconst(Type::I128, 0);
    let v = fx.bcx.select(below, min_v, raw);
    let v = fx.bcx.select(above, max_v, v);
    fx.bcx.select(nan, zero, v)
}

#[cfg(test)]
#[test]
fn wasm_float_to_i128_matches_builtin_sret_abi() {
    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let plugin = std::env::var_os("FORGE_BACKEND")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file())
        })
        .or_else(|| {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target-plugin/release")
                .join(lib_name);
            p.is_file().then_some(p)
        });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };
    let dir = std::env::temp_dir().join(format!("forge-wasm-fixti-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rs = dir.join("probe.rs");
    let obj = dir.join("probe.o");
    std::fs::write(
        &rs,
        r#"
#![feature(no_core, lang_items)]
#![no_core]
#![crate_type = "rlib"]

#[lang = "pointee_sized"] trait PointeeSized {}
#[lang = "meta_sized"] trait MetaSized: PointeeSized {}
#[lang = "sized"] trait Sized: MetaSized {}
#[lang = "copy"] trait Copy {}
impl Copy for f32 {}
impl Copy for f64 {}
impl Copy for i128 {}
impl Copy for u128 {}

#[unsafe(no_mangle)] pub extern "C" fn __fixsfti(_: f32) -> i128 { loop {} }
#[unsafe(no_mangle)] pub extern "C" fn __fixdfti(_: f64) -> i128 { loop {} }
#[unsafe(no_mangle)] pub extern "C" fn __fixunssfti(_: f32) -> u128 { loop {} }
#[unsafe(no_mangle)] pub extern "C" fn __fixunsdfti(_: f64) -> u128 { loop {} }

#[unsafe(no_mangle)]
pub extern "C" fn conv(a: f32, b: f64) -> (i128, i128, u128, u128) {
    (a as i128, b as i128, a as u128, b as u128)
}
"#,
    )
    .unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = std::process::Command::new(rustc)
        .args(["--edition=2024", "--target", "wasm32-unknown-unknown", "--emit=obj", "-O", "-o"])
        .arg(&obj)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg(&rs)
        .env("FORGE_VERIFY_EACH_PASS", "1")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "rustc failed:\n{}", String::from_utf8_lossy(&out.stderr));
}
