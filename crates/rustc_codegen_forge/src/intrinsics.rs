//! Compiler intrinsics. Anything not handled here falls back to the
//! intrinsic's Rust fallback body (returned as `Err(instance)`).

use forge_ir::{
    AtomicOrdering, AtomicRmwOp, BinaryOp, Block, IntCC, MemFlags, MemOpKind, Type, UnaryOp, Value, VecShape,
};
use rustc_abi::{BackendRepr, FieldsShape, Float, Primitive, Size, Variants};
use rustc_middle::mir::{self, BinOp, Operand};
use rustc_middle::ty::layout::ValidityRequirement;
use rustc_middle::ty::print::{with_no_trimmed_paths, with_no_visible_paths};
use rustc_middle::ty::{self, Instance};
use rustc_middle::ty::layout::HasTypingEnv;
use rustc_session::config::OptLevel;
use rustc_span::{Spanned, sym};

use std::num::NonZero;

use crate::base::{FunctionCx, codegen_operand, type_sign};
use crate::place::{CPlace, CValue, Pointer};

macro_rules! args {
    ($fx:expr, $args:expr => ($($arg:ident),*)) => {
        #[allow(unused_parens)]
        let ($($arg),*) = if let [$($arg),*] = $args {
            ($(codegen_operand($fx, &($arg).node)),*)
        } else {
            panic!("wrong intrinsic argument count")
        };
    };
}

/// `x / d` for an exact multiple `x` of `d`. Shift out the power of two in
/// `d`, then divide by its odd part by multiplying by the inverse modulo
/// the width of `x`. This also gives negative signed quotients.
fn exact_div(fx: &mut FunctionCx<'_, '_, '_>, x: Value, d: NonZero<u64>, unsigned: bool) -> Value {
    let (shift, odd, inverse) = exact_divisor(d);
    let mut q = x;
    if shift != 0 {
        let ty = fx.bcx.ty(x);
        let k = fx.bcx.iconst(ty, i64::from(shift));
        q = fx.bcx.binary(if unsigned { BinaryOp::Ushr } else { BinaryOp::Sshr }, q, k);
    }
    if odd != 1 {
        q = fx.bcx.imul_imm(q, inverse as i64);
    }
    q
}

/// The exponent of two in `d`, its odd part, and the inverse of that modulo
/// 2^64 (so, truncated, modulo any smaller power of two).
fn exact_divisor(d: NonZero<u64>) -> (u32, u64, u64) {
    let shift = d.trailing_zeros();
    let odd = d.get() >> shift;
    let mut inverse = 1u64;
    // Each Newton step doubles the number of correct low bits.
    for _ in 0..6 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
    }
    (shift, odd, inverse)
}

#[cfg(test)]
#[test]
fn exact_divisors_invert_exact_multiples() {
    for d in (1..=1000).chain([u64::MAX, 1 << 63, (1 << 63) - 1]) {
        let (shift, _, inverse) = exact_divisor(NonZero::new(d).unwrap());
        for q in [0, 1, 2, 3, 12345, u64::MAX / d] {
            if let Some(x) = d.checked_mul(q) {
                assert_eq!((x >> shift).wrapping_mul(inverse), q, "{x} / {d}");
            }
            if let Some(x) = (d as i64).checked_mul(-(q as i32 as i64)).filter(|_| d < 1 << 31) {
                assert_eq!((x >> shift).wrapping_mul(inverse as i64), -(q as i32 as i64), "{x} / {d}");
            }
            // Narrower: the low bits alone.
            if d < 256 && (q as u8 as u64) * d < 256 {
                let x = q as u8 * d as u8;
                assert_eq!((x >> shift).wrapping_mul(inverse as u8), q as u8, "{x} / {d}");
            }
        }
    }
}

/// Distance in elements of two pointers `diff` bytes apart.
fn element_distance(fx: &mut FunctionCx<'_, '_, '_>, diff: Value, stride: u64, unsigned: bool) -> Value {
    match NonZero::new(stride) {
        Some(stride) => exact_div(fx, diff, stride, unsigned),
        None => {
            let zero = fx.bcx.iconst(fx.ptr_ty(), 0);
            fx.bcx.binary(if unsigned { BinaryOp::Udiv } else { BinaryOp::Sdiv }, diff, zero)
        }
    }
}

pub(crate) fn emit_invalid_monomorphization(
    fx: &FunctionCx<'_, '_, '_>,
    span: rustc_span::Span,
    name: rustc_span::Symbol,
    detail: impl std::fmt::Display,
) {
    let mut diag = fx.tcx.dcx().struct_span_err(
        span,
        format!("invalid monomorphization of `{name}` intrinsic: {detail}"),
    );
    diag.code(rustc_errors::codes::E0511);
    diag.emit();
}

fn require_basic_int<'tcx>(
    fx: &FunctionCx<'_, '_, 'tcx>,
    span: rustc_span::Span,
    name: rustc_span::Symbol,
    ty: ty::Ty<'tcx>,
) -> bool {
    if matches!(ty.kind(), ty::Int(_) | ty::Uint(_)) {
        true
    } else {
        emit_invalid_monomorphization(fx, span, name, format_args!("expected basic integer type, found `{ty}`"));
        false
    }
}

pub(crate) fn codegen_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    instance: Instance<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    target: Option<Block>,
    source_info: mir::SourceInfo,
) -> Result<(), Instance<'tcx>> {
    let intrinsic = fx.tcx.item_name(instance.def_id());
    let generic_args = instance.args;
    let usize_layout = fx.layout_of(fx.tcx.types.usize);
    let name = intrinsic.as_str();

    if name.starts_with("simd_") {
        crate::simd::codegen_simd_intrinsic_call(fx, intrinsic, generic_args, args, ret, source_info.span);
        finish(fx, target);
        return Ok(());
    }

    // Float math lowered to IR ops or libm calls.
    if let Some(v) = codegen_float_intrinsic(fx, name, args) {
        let v = CValue::by_val(v, ret.layout());
        ret.write_cvalue(fx, v);
        finish(fx, target);
        return Ok(());
    }

    match intrinsic {
        #[cfg(forge_rustc_1_101)]
        sym::abort_immediate => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
            fx.bcx.trap(2);
            return Ok(());
        }
        #[cfg(not(forge_rustc_1_101))]
        sym::abort | sym::immediate_abort => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
            fx.bcx.trap(2);
            return Ok(());
        }
        sym::breakpoint => {
            fx.bcx.trap(3);
            return Ok(());
        }
        sym::cold_path => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
        }
        sym::prefetch_read_data
        | sym::prefetch_write_data
        | sym::prefetch_read_instruction
        | sym::prefetch_write_instruction => {
            let (write, cache) = match intrinsic {
                sym::prefetch_read_data => (0, 1),
                sym::prefetch_write_data => (1, 1),
                sym::prefetch_read_instruction => (0, 0),
                _ => (1, 0),
            };
            codegen_prefetch(fx, generic_args, args, write, cache);
        }
        sym::copy => {
            args!(fx, args => (src, dst, count));
            let elem = fx.layout_of(generic_args.type_at(0)).size.bytes();
            let (s, d, c) = (src.load_scalar(fx), dst.load_scalar(fx), count.load_scalar(fx));
            let bytes = fx.bcx.imul_imm(c, elem as i64);
            fx.bcx.memop(MemOpKind::Move, d, s, bytes);
        }
        // `mem::swap`, lowered where rustc_codegen_ssa lowers it: values in
        // registers (scalars, pairs, vectors) at every level, values in
        // memory at -Copt-level=0 only. The fallback body there is
        // `ptr::swap_nonoverlapping`: a debug-assertion precondition check,
        // then a loop of chunk swaps, each a call. Optimized builds keep that
        // body for values in memory, with its checks under
        // `-Cdebug-assertions`, as LLVM's do.
        sym::typed_swap_nonoverlapping
            if !matches!(fx.layout_of(generic_args.type_at(0)).backend_repr, BackendRepr::Memory { .. })
                || fx.tcx.sess.opts.optimize == OptLevel::No =>
        {
            args!(fx, args => (x, y));
            let layout = fx.layout_of(generic_args.type_at(0));
            let x = CPlace::for_ptr(Pointer::new(x.load_scalar(fx)), layout);
            let y = CPlace::for_ptr(Pointer::new(y.load_scalar(fx)), layout);
            // `x` is read before either write (into registers, else a stack
            // copy), so `x == y` leaves the value as it was. A ZST moves nothing.
            let old_x = match layout.backend_repr {
                BackendRepr::Scalar(_) => CValue::by_val(x.to_cvalue(fx).load_scalar(fx), layout),
                BackendRepr::ScalarPair { .. } => {
                    let (a, b) = x.to_cvalue(fx).load_scalar_pair(fx);
                    CValue::by_val_pair(a, b, layout)
                }
                _ => {
                    let tmp = CPlace::new_stack_slot(fx, layout);
                    let v = x.to_cvalue(fx);
                    tmp.write_cvalue(fx, v);
                    tmp.to_cvalue(fx)
                }
            };
            let old_y = y.to_cvalue(fx);
            x.write_cvalue(fx, old_y);
            y.write_cvalue(fx, old_x);
        }
        sym::volatile_copy_memory | sym::volatile_copy_nonoverlapping_memory => {
            args!(fx, args => (dst, src, count));
            let elem = fx.layout_of(generic_args.type_at(0));
            let (d, s, c) = (dst.load_scalar(fx), src.load_scalar(fx), count.load_scalar(fx));
            let overlap = intrinsic == sym::volatile_copy_memory;
            volatile::copy(&mut fx.bcx, overlap, d, s, c, elem.size.bytes(), elem.align.bytes());
        }
        sym::volatile_set_memory => {
            args!(fx, args => (dst, val, count));
            let elem = fx.layout_of(generic_args.type_at(0));
            let (d, v, c) = (dst.load_scalar(fx), val.load_scalar(fx), count.load_scalar(fx));
            volatile::set(&mut fx.bcx, d, v, c, elem.size.bytes(), elem.align.bytes());
        }
        sym::write_bytes => {
            args!(fx, args => (dst, val, count));
            let pointee = dst.layout().ty.builtin_deref(true).unwrap();
            let elem = fx.layout_of(pointee).size.bytes();
            let v = val.load_scalar(fx);
            let c = count.load_scalar(fx);
            let bytes = fx.bcx.imul_imm(c, elem as i64);
            let d = dst.load_scalar(fx);
            fx.bcx.memop(MemOpKind::Set, d, v, bytes);
        }
        sym::size_of_val | sym::align_of_val => {
            args!(fx, args => (ptr));
            // The call is what needs the layout: a type too big for the target is reported there.
            let layout = fx.spanned_layout_of(generic_args.type_at(0), source_info.span);
            let meta =
                if let BackendRepr::ScalarPair { .. } = ptr.layout().backend_repr { Some(ptr.load_scalar_pair(fx).1) } else { None };
            let (size, align) = crate::base::size_and_align_of(fx, layout, meta);
            let v = if intrinsic == sym::size_of_val { size } else { align };
            ret.write_cvalue(fx, CValue::by_val(v, usize_layout));
        }
        sym::vtable_size | sym::vtable_align => {
            args!(fx, args => (vtable));
            let vt = vtable.load_scalar(fx);
            let idx = if intrinsic == sym::vtable_size { ty::COMMON_VTABLE_ENTRIES_SIZE } else { ty::COMMON_VTABLE_ENTRIES_ALIGN };
            let v = crate::base::vtable_entry(fx, vt, idx);
            ret.write_cvalue(fx, CValue::by_val(v, usize_layout));
        }
        sym::exact_div => {
            let arg_ty = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
            if !require_basic_int(fx, source_info.span, intrinsic, arg_ty) {
                finish(fx, target);
                return Ok(());
            }
            args!(fx, args => (x, y));
            let signed = type_sign(x.layout().ty);
            let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
            let ty = fx.bcx.ty(a);
            // A positive constant divisor (constants are zero-extended).
            let divisor = fx.bcx.func.iconst_value(b).filter(|_| ty.bits() <= 64).and_then(|d| {
                let negative = signed && (d as u64) >> (ty.bits() - 1) & 1 != 0;
                NonZero::new(d as u64).filter(|_| !negative)
            });
            let r = match divisor {
                Some(d) => CValue::by_val(exact_div(fx, a, d, !signed), x.layout()),
                None => crate::num::codegen_int_binop(fx, BinOp::Div, x, y),
            };
            ret.write_cvalue(fx, r);
        }
        #[cfg(forge_rustc_1_100)]
        sym::integer_max | sym::integer_min if ret.layout().size <= Size::from_bits(64) => {
            args!(fx, args => (lhs, rhs));
            let signed = type_sign(lhs.layout().ty);
            let (a, b) = (lhs.load_scalar(fx), rhs.load_scalar(fx));
            let op = match (intrinsic == sym::integer_max, signed) {
                (true, false) => BinaryOp::Umax,
                (true, true) => BinaryOp::Smax,
                (false, false) => BinaryOp::Umin,
                (false, true) => BinaryOp::Smin,
            };
            let v = fx.bcx.binary(op, a, b);
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        // Aggregates take the branch of the fallback body.
        sym::select_unpredictable
            if matches!(ret.layout().backend_repr, BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. }) =>
        {
            args!(fx, args => (cond, yes, no));
            let cond = cond.load_scalar(fx);
            let layout = ret.layout();
            let v = if let BackendRepr::Scalar(_) = layout.backend_repr {
                let (a, b) = (yes.load_scalar(fx), no.load_scalar(fx));
                CValue::by_val(fx.bcx.select(cond, a, b), layout)
            } else {
                let ((a0, a1), (b0, b1)) = (yes.load_scalar_pair(fx), no.load_scalar_pair(fx));
                CValue::by_val_pair(fx.bcx.select(cond, a0, b0), fx.bcx.select(cond, a1, b1), layout)
            };
            ret.write_cvalue(fx, v);
        }
        sym::saturating_add | sym::saturating_sub => {
            let arg_ty = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
            if !require_basic_int(fx, source_info.span, intrinsic, arg_ty) {
                finish(fx, target);
                return Ok(());
            }
            args!(fx, args => (lhs, rhs));
            let op = if intrinsic == sym::saturating_add { BinOp::Add } else { BinOp::Sub };
            let r = crate::num::codegen_saturating_int_binop(fx, op, lhs, rhs);
            ret.write_cvalue(fx, r);
        }
        sym::rotate_left | sym::rotate_right => {
            let arg_ty = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
            if !require_basic_int(fx, source_info.span, intrinsic, arg_ty) {
                finish(fx, target);
                return Ok(());
            }
            args!(fx, args => (x, y));
            let layout = x.layout();
            let xv = x.load_scalar(fx);
            let ty = fx.bcx.ty(xv);
            let yv = y.load_scalar(fx);
            let yv = fx.bcx.int_cast(yv, ty, false);
            let op = if intrinsic == sym::rotate_left { BinaryOp::Rotl } else { BinaryOp::Rotr };
            let v = fx.bcx.binary(op, xv, yv);
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::arith_offset => {
            args!(fx, args => (base, offset));
            let pointee = base.layout().ty.builtin_deref(true).unwrap();
            let size = fx.layout_of(pointee).size.bytes() as i64;
            let off = offset.load_scalar(fx);
            let d = fx.bcx.imul_imm(off, size);
            let b = base.load_scalar(fx);
            let v = fx.bcx.iadd(b, d);
            ret.write_cvalue(fx, CValue::by_val(v, base.layout()));
        }
        sym::ptr_mask => {
            args!(fx, args => (ptr, mask));
            let layout = ptr.layout();
            let (p, m) = (ptr.load_scalar(fx), mask.load_scalar(fx));
            let v = fx.bcx.band(p, m);
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::ctlz | sym::ctlz_nonzero | sym::cttz | sym::cttz_nonzero | sym::ctpop => {
            let arg_ty = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
            if !require_basic_int(fx, source_info.span, intrinsic, arg_ty) {
                finish(fx, target);
                return Ok(());
            }
            args!(fx, args => (arg));
            let v = arg.load_scalar(fx);
            let ty = fx.bcx.ty(v);
            let op = match intrinsic {
                sym::ctlz | sym::ctlz_nonzero => UnaryOp::Clz,
                sym::cttz | sym::cttz_nonzero => UnaryOp::Ctz,
                _ => UnaryOp::Popcnt,
            };
            let r = fx.bcx.unary(op, ty, v);
            let r = fx.bcx.int_cast(r, Type::I32, false);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        sym::bitreverse | sym::bswap => {
            let arg_ty = fx.monomorphize(args[0].node.ty(fx.mir, fx.tcx));
            if !require_basic_int(fx, source_info.span, intrinsic, arg_ty) {
                finish(fx, target);
                return Ok(());
            }
            args!(fx, args => (arg));
            let v = arg.load_scalar(fx);
            let ty = fx.bcx.ty(v);
            let r = if intrinsic == sym::bswap && ty == Type::I8 {
                v
            } else {
                fx.bcx.unary(if intrinsic == sym::bswap { UnaryOp::Bswap } else { UnaryOp::Bitrev }, ty, v)
            };
            ret.write_cvalue(fx, CValue::by_val(r, arg.layout()));
        }
        sym::assert_inhabited | sym::assert_zero_valid | sym::assert_mem_uninitialized_valid => {
            let ty = generic_args.type_at(0);
            if let Some(req) = ValidityRequirement::from_intrinsic(intrinsic) {
                let ok = fx
                    .tcx
                    .check_validity_requirement((req, fx.typing_env().as_query_input(ty)))
                    .expect("layout during codegen");
                if !ok {
                    let layout = fx.layout_of(ty);
                    let msg = with_no_visible_paths!({
                        with_no_trimmed_paths!({
                            if layout.is_uninhabited() {
                                format!("attempted to instantiate uninhabited type `{ty}`")
                            } else if intrinsic == sym::assert_zero_valid {
                                format!("attempted to zero-initialize type `{ty}`, which is invalid")
                            } else {
                                format!("attempted to leave type `{ty}` uninitialized, which is invalid")
                            }
                        })
                    });
                    crate::base::codegen_panic_nounwind(fx, &msg, source_info.span);
                    return Ok(());
                }
            }
        }
        sym::volatile_load | sym::unaligned_volatile_load => {
            args!(fx, args => (ptr));
            let inner = fx.layout_of(ptr.layout().ty.builtin_deref(true).unwrap());
            let p = ptr.load_scalar(fx);
            match inner.backend_repr {
                BackendRepr::Scalar(s) => {
                    let ty = fx.scalar_ty(s);
                    let v = fx.bcx.load(ty, MemFlags::VOLATILE, p, 0);
                    ret.write_cvalue(fx, CValue::by_val(v, inner));
                }
                BackendRepr::ScalarPair { a, b, b_offset } => {
                    let (ta, tb) = (fx.scalar_ty(a), fx.scalar_ty(b));
                    let va = fx.bcx.load(ta, MemFlags::VOLATILE, p, 0);
                    let vb = fx.bcx.load(tb, MemFlags::VOLATILE, p, b_offset.bytes() as i32);
                    ret.write_cvalue(fx, CValue::by_val_pair(va, vb, inner));
                }
                _ if inner.size.bytes() > 0 => {
                    let dst = if ret.try_to_ptr().is_some() { ret } else { CPlace::new_stack_slot(fx, inner) };
                    let dst_addr = dst.to_ptr().get_addr(fx);
                    let count = fx.bcx.iconst(fx.ptr_ty(), 1);
                    let align = if intrinsic == sym::unaligned_volatile_load { 1 } else { inner.align.bytes() };
                    volatile::copy_with(
                        &mut fx.bcx,
                        false,
                        dst_addr,
                        p,
                        count,
                        inner.size.bytes(),
                        align,
                        MemFlags::VOLATILE,
                        MemFlags::default(),
                    );
                    if ret.try_to_ptr().is_none() {
                        let v = dst.to_cvalue(fx);
                        ret.write_cvalue(fx, v);
                    }
                }
                _ => {}
            }
        }
        sym::volatile_store | sym::unaligned_volatile_store => {
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            match val.layout().backend_repr {
                BackendRepr::Scalar(_) => {
                    let v = val.load_scalar(fx);
                    fx.bcx.store(MemFlags::VOLATILE, v, p, 0);
                }
                BackendRepr::ScalarPair { b_offset, .. } => {
                    let (a, b) = val.load_scalar_pair(fx);
                    fx.bcx.store(MemFlags::VOLATILE, a, p, 0);
                    fx.bcx.store(MemFlags::VOLATILE, b, p, b_offset.bytes() as i32);
                }
                _ if val.layout().size.bytes() > 0 => {
                    let (src, _) = val.force_stack(fx);
                    let src_addr = src.get_addr(fx);
                    let count = fx.bcx.iconst(fx.ptr_ty(), 1);
                    let align = if intrinsic == sym::unaligned_volatile_store { 1 } else { val.layout().align.bytes() };
                    volatile::copy_with(
                        &mut fx.bcx,
                        false,
                        p,
                        src_addr,
                        count,
                        val.layout().size.bytes(),
                        align,
                        MemFlags::default(),
                        MemFlags::VOLATILE,
                    );
                }
                _ => {}
            }
        }
        sym::nontemporal_store => {
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            match val.layout().backend_repr {
                BackendRepr::Scalar(_) => {
                    let v = val.load_scalar(fx);
                    fx.bcx.store(MemFlags::VOLATILE, v, p, 0);
                }
                _ => {
                    let dest = CPlace::for_ptr(Pointer::new(p), val.layout());
                    dest.write_cvalue(fx, val);
                }
            }
        }
        sym::ptr_offset_from | sym::ptr_offset_from_unsigned => {
            args!(fx, args => (ptr, base));
            let (p, b) = (ptr.load_scalar(fx), base.load_scalar(fx));
            let stride = fx.layout_of(generic_args.type_at(0)).size.bytes();
            let diff = fx.bcx.isub(p, b);
            let unsigned = intrinsic == sym::ptr_offset_from_unsigned;
            let layout = if unsigned { usize_layout } else { fx.layout_of(fx.tcx.types.isize) };
            let v = element_distance(fx, diff, stride, unsigned);
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::caller_location => {
            let loc = fx.get_caller_location(source_info);
            ret.write_cvalue(fx, loc);
        }
        sym::atomic_fence => {
            fx.bcx.fence(atomic_order(generic_args, 0));
        }
        sym::atomic_singlethreadfence => {
            fx.bcx.fence(AtomicOrdering::SeqCst);
        }
        sym::atomic_load => {
            let elem_ty = generic_args.type_at(0);
            let layout = fx.layout_of(elem_ty);
            let Some(ty) = atomic_ty(fx, intrinsic, layout, source_info) else {
                finish(fx, target);
                return Ok(());
            };
            args!(fx, args => (ptr));
            let p = ptr.load_scalar(fx);
            let v = if ty == Type::I128 && outlined_atomics(fx) {
                outlined_update(fx, p, |_, old| old)
            } else if ty == Type::I128 {
                let out = wide_slot(fx);
                wide_atomic_call(fx, "__atomic_load", &[p, out]);
                fx.bcx.load(Type::I128, MemFlags::NOTRAP, out, 0)
            } else {
                fx.bcx.atomic_load(ty, atomic_order(generic_args, 1), p)
            };
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::atomic_store => {
            let elem_ty = generic_args.type_at(0);
            let layout = fx.layout_of(elem_ty);
            let Some(ty) = atomic_ty(fx, intrinsic, layout, source_info) else {
                finish(fx, target);
                return Ok(());
            };
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            let v = val.load_scalar(fx);
            if ty == Type::I128 && outlined_atomics(fx) {
                outlined_update(fx, p, |_, _| v);
            } else if ty == Type::I128 {
                let src = wide_slot(fx);
                fx.bcx.store(MemFlags::NOTRAP, v, src, 0);
                wide_atomic_call(fx, "__atomic_store", &[p, src]);
            } else {
                fx.bcx.atomic_store(atomic_order(generic_args, 1), v, p);
            }
        }
        sym::atomic_xchg
        | sym::atomic_xadd
        | sym::atomic_xsub
        | sym::atomic_and
        | sym::atomic_nand
        | sym::atomic_or
        | sym::atomic_xor
        | sym::atomic_max
        | sym::atomic_min
        | sym::atomic_umax
        | sym::atomic_umin => {
            let elem_ty = generic_args.type_at(0);
            let elem_layout = fx.layout_of(elem_ty);
            let Some(ty) = atomic_ty(fx, intrinsic, elem_layout, source_info) else {
                finish(fx, target);
                return Ok(());
            };
            if matches!(
                intrinsic,
                sym::atomic_xadd
                    | sym::atomic_xsub
                    | sym::atomic_and
                    | sym::atomic_nand
                    | sym::atomic_or
                    | sym::atomic_xor
            ) {
                let rhs_ty = generic_args.type_at(1);
                let rhs_ok = match elem_ty.kind() {
                    ty::RawPtr(..) => matches!(rhs_ty.kind(), ty::Uint(ty::UintTy::Usize)),
                    _ => rhs_ty == elem_ty,
                };
                if !rhs_ok {
                    emit_invalid_monomorphization(
                        fx,
                        source_info.span,
                        intrinsic,
                        format_args!("expected basic integer or pointer type, found `{elem_ty}`"),
                    );
                    finish(fx, target);
                    return Ok(());
                }
            }
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            let v = val.load_scalar(fx);
            if ty == Type::I128 {
                let old = wide_atomic_rmw(fx, intrinsic, p, v);
                ret.write_cvalue(fx, CValue::by_val(old, elem_layout));
                finish(fx, target);
                return Ok(());
            }
            let op = match intrinsic {
                sym::atomic_xchg => AtomicRmwOp::Xchg,
                sym::atomic_xadd => AtomicRmwOp::Add,
                sym::atomic_xsub => AtomicRmwOp::Sub,
                sym::atomic_and => AtomicRmwOp::And,
                sym::atomic_nand => AtomicRmwOp::Nand,
                sym::atomic_or => AtomicRmwOp::Or,
                sym::atomic_xor => AtomicRmwOp::Xor,
                sym::atomic_max => AtomicRmwOp::Smax,
                sym::atomic_min => AtomicRmwOp::Smin,
                sym::atomic_umax => AtomicRmwOp::Umax,
                _ => AtomicRmwOp::Umin,
            };
            let old = fx.bcx.atomic_rmw(op, atomic_order(generic_args, generic_args.len() - 1), p, v);
            ret.write_cvalue(fx, CValue::by_val(old, elem_layout));
        }
        sym::atomic_cxchg | sym::atomic_cxchgweak => {
            let elem_ty = generic_args.type_at(0);
            let layout = fx.layout_of(elem_ty);
            let Some(ty) = atomic_ty(fx, intrinsic, layout, source_info) else {
                finish(fx, target);
                return Ok(());
            };
            args!(fx, args => (ptr, test_old, new));
            let p = ptr.load_scalar(fx);
            let t = test_old.load_scalar(fx);
            let n = new.load_scalar(fx);
            let old = if ty == Type::I128 && outlined_atomics(fx) {
                outlined_update(fx, p, |fx, old| {
                    let matches = fx.bcx.icmp(IntCC::Eq, old, t);
                    fx.bcx.select(matches, n, old)
                })
            } else if ty == Type::I128 {
                let (exp, new) = (wide_slot(fx), wide_slot(fx));
                fx.bcx.store(MemFlags::NOTRAP, t, exp, 0);
                fx.bcx.store(MemFlags::NOTRAP, n, new, 0);
                // No libatomic on x86-64 (rustc links none, macOS has none):
                // `core::arch::x86_64::cmpxchg16b` is the instruction.
                if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 {
                    crate::asm::sysv_compare_exchange_128(fx, p, exp, new);
                } else {
                    wide_atomic_cas(fx, p, exp, new);
                }
                fx.bcx.load(Type::I128, MemFlags::NOTRAP, exp, 0)
            } else {
                fx.bcx.atomic_cas(cas_order(atomic_order(generic_args, 1), atomic_order(generic_args, 2)), p, t, n)
            };
            let eq = fx.bcx.icmp(IntCC::Eq, old, t);
            ret.write_cvalue(fx, CValue::by_val_pair(old, eq, ret.layout()));
        }
        sym::fadd_fast
        | sym::fsub_fast
        | sym::fmul_fast
        | sym::fdiv_fast
        | sym::frem_fast
        | sym::fadd_algebraic
        | sym::fsub_algebraic
        | sym::fmul_algebraic
        | sym::fdiv_algebraic
        | sym::frem_algebraic => {
            args!(fx, args => (x, y));
            let op = match intrinsic {
                sym::fadd_fast | sym::fadd_algebraic => BinOp::Add,
                sym::fsub_fast | sym::fsub_algebraic => BinOp::Sub,
                sym::fmul_fast | sym::fmul_algebraic => BinOp::Mul,
                sym::fdiv_fast | sym::fdiv_algebraic => BinOp::Div,
                _ => BinOp::Rem,
            };
            let r = crate::num::codegen_float_binop(fx, op, x, y);
            ret.write_cvalue(fx, r);
        }
        sym::float_to_int_unchecked => {
            args!(fx, args => (f));
            let v = f.load_scalar(fx);
            let to = match ret.layout().backend_repr {
                BackendRepr::Scalar(s) => fx.scalar_ty(s),
                _ => unreachable!(),
            };
            let r = crate::num::int_or_float_cast(fx, v, false, to, type_sign(ret.layout().ty));
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        sym::raw_eq => {
            args!(fx, args => (lhs, rhs));
            let (l, r) = (lhs.load_scalar(fx), rhs.load_scalar(fx));
            let size = fx.layout_of(generic_args.type_at(0)).size;
            let v = if size == Size::ZERO {
                fx.bcx.iconst(Type::I8, 1)
            } else if let Some(t) = Type::int(size.bits() as u32).filter(|t| *t != Type::I128) {
                let a = fx.bcx.load(t, MemFlags::NOTRAP, l, 0);
                let b = fx.bcx.load(t, MemFlags::NOTRAP, r, 0);
                fx.bcx.icmp(IntCC::Eq, a, b)
            } else if (33..=64).contains(&size.bytes()) && fx.emit_nonnull {
                // Past what the optimizer expands of a `memcmp`.
                let neon = fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64;
                vector_eq(&mut fx.bcx, neon, l, r, size.bytes())
            } else {
                let ptr = fx.ptr_ty();
                let n = fx.bcx.iconst(ptr, size.bytes() as i64);
                let c = fx.lib_call("memcmp", &[ptr, ptr, ptr], &[Type::I32], &[l, r, n])[0];
                fx.bcx.icmp_imm(IntCC::Eq, c, 0)
            };
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        sym::compare_bytes => {
            args!(fx, args => (lhs, rhs, n));
            let (l, r, n) = (lhs.load_scalar(fx), rhs.load_scalar(fx), n.load_scalar(fx));
            let ptr = fx.ptr_ty();
            let c = fx.lib_call("memcmp", &[ptr, ptr, ptr], &[Type::I32], &[l, r, n])[0];
            ret.write_cvalue(fx, CValue::by_val(c, ret.layout()));
        }
        sym::is_val_statically_known => {
            // Folded to true by instcombine when the operand becomes a
            // constant; the backend lowers what is left to false.
            args!(fx, args => (a));
            let v = if a.layout().backend_repr.is_scalar() && a.layout().size.bits() <= 64 && a.layout().size.bits() > 0 {
                let x = a.load_scalar(fx);
                let t = fx.bcx.func.value_type(x);
                let name = format!("__forge_is_constant_{t}");
                fx.lib_call(&name, &[t], &[Type::I8], &[x])[0]
            } else {
                fx.bcx.iconst(Type::I8, 0)
            };
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        sym::black_box => {
            args!(fx, args => (a));
            // Optimization barrier: round-trip through a volatile stack slot.
            let layout = a.layout();
            if layout.is_zst() {
                // Still a barrier (LLVM's is an empty `asm!`): a volatile
                // store. `black_box(())` after a call keeps that call out
                // of tail position, which std relies on for the frame of
                // `__rust_end_short_backtrace` (no frame, no backtrace).
                let slot = fx.create_stack_slot(1, 1).get_addr(fx);
                let zero = fx.bcx.iconst(Type::I8, 0);
                fx.bcx.store(MemFlags::VOLATILE, zero, slot, 0);
                ret.write_cvalue(fx, a);
            } else if matches!(layout.backend_repr, BackendRepr::Memory { .. })
                && layout.size.bytes() > volatile::INLINE_BYTES
            {
                // Make the result itself the barrier slot. A distinct input
                // slot can be built in place by memcpyopt if it dies here.
                // A projected or indirect input could overlap the result.
                let (src, _) = a.force_stack(fx);
                let src = src.get_addr(fx);
                let dst = ret.to_ptr().get_addr(fx);
                let len = fx.bcx.iconst(fx.ptr_ty(), layout.size.bytes() as i64);
                fx.bcx.memop(MemOpKind::Move, dst, src, len);
                // Reload through an opaque pointer so no value can be
                // forwarded across the barrier. At run time it names dst
                // itself, so this must be memmove, never memcpy.
                let opaque = opaque_pointer(fx, dst);
                fx.bcx.memop(MemOpKind::Move, dst, opaque, len);
            } else {
                let use_v128 = matches!(layout.backend_repr, BackendRepr::Memory { .. })
                    && layout.size.bytes() > 0
                    && layout.size.bytes() <= volatile::INLINE_BYTES
                    && layout.size.bytes().is_multiple_of(16)
                    && ret.try_to_ptr().is_some()
                    && crate::place::simd_vector_copy_ok(fx, 16)
                    && is_float_or_v128_aggregate(fx, layout);
                let tmp = if use_v128 {
                    let align = (layout.align.bytes() as u32).max(16);
                    CPlace::for_ptr(fx.create_stack_slot(layout.size.bytes() as u32, align), layout)
                } else {
                    CPlace::new_stack_slot(fx, layout)
                };
                if use_v128
                    && let Some((from_ptr, None)) = a.try_to_ptr()
                    && matches!(from_ptr.base, crate::place::PointerBase::Addr(_))
                {
                    // Copy external by-ref float/SIMD aggregates straight into
                    // the volatile barrier slot via v128 so LICM keeps
                    // loop-invariant inputs in vector registers instead of
                    // hoisting i64 GPR loads and repacking each iteration.
                    let src = from_ptr.get_addr(fx);
                    let dst = tmp.to_ptr().get_addr(fx);
                    volatile::inline_copy_v128(
                        &mut fx.bcx,
                        dst,
                        src,
                        layout.size.bytes(),
                        MemFlags::NOTRAP,
                        MemFlags::NOTRAP.with(MemFlags::STACK),
                    );
                } else {
                    tmp.write_cvalue(fx, a);
                }
                if use_v128 && let Some(dst) = ret.try_to_ptr() {
                    let src = tmp.to_ptr().get_addr(fx);
                    let dst = dst.get_addr(fx);
                    volatile::inline_copy_v128(
                        &mut fx.bcx,
                        dst,
                        src,
                        layout.size.bytes(),
                        MemFlags::VOLATILE,
                        MemFlags::default(),
                    );
                } else if matches!(layout.backend_repr, BackendRepr::Memory { .. })
                    && layout.size.bytes() <= volatile::INLINE_BYTES
                    && let Some(dst) = ret.try_to_ptr()
                {
                    // As for scalar pairs, make the value itself opaque, not
                    // the address. Read every piece from the private copy even
                    // if the result is unused. Avoid a loop for large values.
                    let src = tmp.to_ptr().get_addr(fx);
                    let dst = dst.get_addr(fx);
                    volatile::inline_copy(&mut fx.bcx, dst, src, layout.size.bytes(), MemFlags::VOLATILE, MemFlags::default());
                } else {
                    let v = escape_and_reload(fx, tmp, layout);
                    ret.write_cvalue(fx, v);
                }
            }
        }
        sym::catch_unwind => {
            args!(fx, args => (f, data, catch_fn));
            let f = f.load_scalar(fx);
            let data = data.load_scalar(fx);
            let catch_fn = catch_fn.load_scalar(fx);
            let ptr = fx.ptr_ty();
            let sig = forge_ir::Signature::new(&[ptr], &[]);
            let sig = fx.bcx.func.import_signature(sig);
            fx.bcx.call_indirect(sig, f, &[data]);
            let result = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: i64| {
                let z = fx.bcx.iconst(Type::I32, v);
                let z = match ret.layout().backend_repr {
                    BackendRepr::Scalar(s) => {
                        let t = fx.scalar_ty(s);
                        fx.bcx.int_cast(z, t, false)
                    }
                    _ => z,
                };
                ret.write_cvalue(fx, CValue::by_val(z, ret.layout()));
            };
            if fx.mcx.unwind {
                // `f(data)` unwinding lands in a catching pad, which hands
                // the exception to `catch_fn(data, exception)`: result 1.
                crate::base::declare_personality(fx);
                if fx.mcx.msvc_eh {
                    crate::base::define_msvc_catch_typeinfo(fx.mcx);
                }
                let ok = fx.bcx.create_block();
                let caught = fx.bcx.create_block();
                fx.bcx.set_cold(caught);
                fx.bcx.invoke(ok, caught, true);
                fx.bcx.seal_block(ok);
                fx.bcx.seal_block(caught);
                fx.bcx.switch_to_block(caught);
                let e = fx.bcx.landingpad();
                let ptr = fx.ptr_ty();
                // On wasm32 the pad receives every exception, and only
                // Rust's are for `catch_fn`: the pseudo-op gives the
                // address of one and throws any other again (the
                // embedder's, which has none). That one unwinds to what
                // is around this call, as it goes past LLVM's `catch` of
                // the tag.
                let e = if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 {
                    let id = fx.mcx.lib_func(forge_ir::wasm_intrinsic::CATCH, &[ptr], &[ptr]);
                    fx.mcx.module.decls.funcs[id.index()].nounwind = false;
                    let call = fx.bcx.call(id, &[e], &[ptr]);
                    let address = fx.bcx.func.first_result(call);
                    crate::base::invoke_after_call(fx, true);
                    address
                } else {
                    e
                };
                let sig2 = forge_ir::Signature::new(&[ptr, ptr], &[]);
                let sig2 = fx.bcx.func.import_signature(sig2);
                fx.bcx.call_indirect(sig2, catch_fn, &[data, e]);
                result(fx, 1);
                match target {
                    Some(t) => fx.bcx.jump(t, &[]),
                    None => fx.bcx.trap(1),
                }
                fx.bcx.switch_to_block(ok);
            }
            // Without unwinding: just call `f(data)` and report "no panic".
            result(fx, 0);
        }
        sym::va_arg if crate::abi::has_pointer_varargs(fx.tcx) => {
            args!(fx, args => (list));
            let list = list.load_scalar(fx);
            let arg = ret.layout();
            let ptr = fx.ptr_ty();
            let mut next = fx.bcx.load(ptr, MemFlags::default(), list, 0);
            let align = arg.align.bytes() as i64;
            let win64 = crate::is_win64(&fx.tcx.sess.target);
            let min_slot = ptr.bytes() as u64;
            if !win64 && align > min_slot as i64 {
                let rounded = fx.bcx.iadd_imm(next, align - 1);
                next = fx.bcx.band_imm(rounded, -align);
            }
            let stride = if win64 { 8 } else { arg.size.bytes().next_multiple_of(min_slot) as i64 };
            let after = fx.bcx.iadd_imm(next, stride);
            if win64 && !matches!(arg.size.bytes(), 1 | 2 | 4 | 8) {
                next = fx.bcx.load(ptr, MemFlags::default(), next, 0);
            }
            fx.bcx.store(MemFlags::default(), after, list, 0);
            ret.write_cvalue(fx, CValue::by_ref(Pointer::new(next), arg));
        }
        sym::va_arg if crate::abi::va_list_kind(fx.tcx) == Some(crate::abi::VaListKind::SysV64) => {
            args!(fx, args => (list));
            let list = list.load_scalar(fx);
            let arg = ret.layout();
            let addr = crate::abi::sysv64_va_arg(fx, list, arg, source_info.span);
            ret.write_cvalue(fx, CValue::by_ref(Pointer::new(addr), arg));
        }
        // rustc supplies the native semantics for va_copy and va_end in
        // their ordinary Rust bodies (independent copy and no-op).
        sym::va_arg => {
            fx.tcx.dcx().span_fatal(
                source_info.span,
                format!("reading C-variadic arguments is not supported by rustc_codegen_forge for `{}`", fx.tcx.sess.target.llvm_target),
            );
        }
        _ => {
            let def = fx.tcx.intrinsic(instance.def_id()).unwrap();
            if def.must_be_overridden {
                fx.tcx.dcx().span_fatal(
                    source_info.span,
                    format!("intrinsic `{}` is not supported by rustc_codegen_forge yet", def.name),
                );
            }
            return Err(Instance::new_raw(instance.def_id(), instance.args));
        }
    }
    finish(fx, target);
    Ok(())
}

fn finish(fx: &mut FunctionCx<'_, '_, '_>, target: Option<Block>) {
    match target {
        Some(t) => fx.bcx.jump(t, &[]),
        None => fx.bcx.trap(1),
    }
}

/// Whether the `n` (at least 16) bytes at `l` and `r` are equal: compares
/// 16 at a time, the last block overlapping the one before.
fn vector_eq(bcx: &mut forge_ir::builder::FunctionBuilder<'_>, neon: bool, l: Value, r: Value, n: u64) -> Value {
    let mut equal = None;
    for at in (0..n.div_ceil(16)).map(|k| (16 * k).min(n - 16) as i32) {
        let a = bcx.load(Type::V128, MemFlags::NOTRAP, l, at);
        let b = bcx.load(Type::V128, MemFlags::NOTRAP, r, at);
        let eq = bcx.vicmp(IntCC::Eq, VecShape::I8x16, a, b);
        equal = Some(match equal {
            None => eq,
            Some(e) => bcx.vbinary(BinaryOp::Band, VecShape::I8x16, e, eq),
        });
    }
    let (all, ones) = if neon {
        (bcx.vreduce(BinaryOp::Umin, VecShape::I32x4, equal.unwrap()), 0xffff_ffff)
    } else {
        let mask = bcx.vbitmask(VecShape::I8x16, equal.unwrap());
        (bcx.int_cast(mask, Type::I32, false), 0xffff)
    };
    bcx.icmp_imm(IntCC::Eq, all, ones)
}

/// Whether a layout consists solely of naturally aligned `f32`/`f64` scalars
/// and/or 16-byte SIMD vectors (no integer/pointer fields or enum tag), so
/// reloading it in `v128` chunks keeps float/SIMD values in vector registers
/// without GPR round-trips.
fn is_float_or_v128_aggregate<'tcx>(
    fx: &FunctionCx<'_, '_, 'tcx>,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
) -> bool {
    is_float_or_v128_at(fx, layout, 0)
}

fn is_float_or_v128_at<'tcx>(
    fx: &FunctionCx<'_, '_, 'tcx>,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
    base_off: u64,
) -> bool {
    match layout.backend_repr {
        BackendRepr::Scalar(s) => {
            matches!(s.primitive(), Primitive::Float(Float::F32 | Float::F64))
                && base_off.is_multiple_of(layout.size.bytes())
        }
        BackendRepr::SimdVector { .. } => layout.size.bytes() == 16 && base_off.is_multiple_of(16),
        BackendRepr::ScalarPair { .. } | BackendRepr::Memory { sized: true } => {
            if !matches!(layout.variants, Variants::Single { .. }) {
                return false;
            }
            match layout.fields {
                FieldsShape::Primitive => false,
                FieldsShape::Array { stride, count } => {
                    if count == 0 {
                        return false;
                    }
                    let elem = layout.field(fx, 0);
                    let stride_b = stride.bytes();
                    stride_b == elem.size.bytes()
                        && stride_b.checked_mul(count) == Some(layout.size.bytes())
                        && (0..count.min(4)).all(|k| is_float_or_v128_at(fx, elem, base_off + k * stride_b))
                }
                FieldsShape::Union(_) => {
                    let mut saw_data = false;
                    for i in 0..layout.fields.count() {
                        let field = layout.field(fx, i);
                        if field.is_1zst() {
                            continue;
                        }
                        if !is_float_or_v128_at(fx, field, base_off) {
                            return false;
                        }
                        saw_data = true;
                    }
                    saw_data
                }
                FieldsShape::Arbitrary { .. } => {
                    let mut saw_data = false;
                    for i in layout.fields.index_by_increasing_offset() {
                        let field = layout.field(fx, i);
                        if field.is_1zst() {
                            continue;
                        }
                        let off = base_off + layout.fields.offset(i).bytes();
                        if !is_float_or_v128_at(fx, field, off) {
                            return false;
                        }
                        saw_data = true;
                    }
                    saw_data
                }
            }
        }
        _ => false,
    }
}

/// Reads `tmp` back through a volatile load so its contents are opaque.
fn escape_and_reload<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    tmp: CPlace<'tcx>,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
) -> CValue<'tcx> {
    let ptr = tmp.to_ptr();
    match layout.backend_repr {
        BackendRepr::Scalar(s) => {
            let ty = fx.scalar_ty(s);
            let a = ptr.get_addr(fx);
            let v = fx.bcx.load(ty, MemFlags::VOLATILE, a, 0);
            CValue::by_val(v, layout)
        }
        BackendRepr::ScalarPair { a, b, b_offset } => {
            let (ta, tb) = (fx.scalar_ty(a), fx.scalar_ty(b));
            let p = ptr.get_addr(fx);
            let va = fx.bcx.load(ta, MemFlags::VOLATILE, p, 0);
            let vb = fx.bcx.load(tb, MemFlags::VOLATILE, p, b_offset.bytes() as i32);
            CValue::by_val_pair(va, vb, layout)
        }
        BackendRepr::SimdVector { .. } if crate::place::simd_vector_copy_ok(fx, layout.size.bytes()) => {
            let ty = crate::simd::simd_copy_type(fx.tcx, layout);
            let a = ptr.get_addr(fx);
            let v = fx.bcx.load(ty, MemFlags::VOLATILE, a, 0);
            CValue::by_val(v, layout)
        }
        _ => {
            // Through a pointer that is itself opaque: it may name `tmp` or
            // any other memory.
            let a = ptr.get_addr(fx);
            CValue::by_ref(Pointer::new(opaque_pointer(fx, a)), layout)
        }
    }
}

fn opaque_pointer(fx: &mut FunctionCx<'_, '_, '_>, addr: Value) -> Value {
    let slot = fx.create_stack_slot(8, 8).get_addr(fx);
    fx.bcx.store(MemFlags::VOLATILE, addr, slot, 0);
    fx.bcx.load(fx.ptr_ty(), MemFlags::VOLATILE, slot, 0)
}

fn atomic_ty<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    intrinsic: rustc_span::Symbol,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
    source_info: mir::SourceInfo,
) -> Option<Type> {
    let (valid_kind, expected_desc) = match intrinsic {
        sym::atomic_max | sym::atomic_min => (matches!(layout.ty.kind(), ty::Int(_)), "basic integer type"),
        sym::atomic_umax | sym::atomic_umin => (matches!(layout.ty.kind(), ty::Uint(_)), "basic integer type"),
        _ => (
            match layout.ty.kind() {
                ty::Int(_) | ty::Uint(_) => true,
                ty::RawPtr(..) => matches!(layout.backend_repr, BackendRepr::Scalar(_)),
                _ => false,
            },
            "basic integer or pointer type",
        ),
    };
    if !valid_kind {
        emit_invalid_monomorphization(
            fx,
            source_info.span,
            intrinsic,
            format_args!("expected {expected_desc}, found `{}`", layout.ty),
        );
        return None;
    }
    match layout.backend_repr {
        BackendRepr::Scalar(s) => {
            let t = fx.scalar_ty(s);
            if t.is_float() || t == Type::V128 {
                fx.tcx.dcx().span_fatal(source_info.span, "float atomics are not supported by rustc_codegen_forge");
            }
            Some(t)
        }
        _ => {
            emit_invalid_monomorphization(
                fx,
                source_info.span,
                intrinsic,
                format_args!("expected {expected_desc}, found `{}`", layout.ty),
            );
            None
        }
    }
}

// 128-bit atomics go through the generic `__atomic_*` entry points of the
// platform's compiler runtime (libcompiler_rt in libSystem, libatomic or
// compiler-rt elsewhere): `core` instantiates them for `AtomicU128`'s
// `Debug`, so `-Zbuild-std` needs them, and almost no program runs them.

/// A stack slot for one 128-bit value; returns its address.
fn wide_slot(fx: &mut FunctionCx<'_, '_, '_>) -> Value {
    fx.create_stack_slot(16, 16).get_addr(fx)
}

/// `name(16, ptrs.., seq_cst)`.
fn wide_atomic_call(fx: &mut FunctionCx<'_, '_, '_>, name: &str, ptrs: &[Value]) {
    let mut tys = vec![Type::I32];
    let mut vals = vec![fx.bcx.iconst(Type::I32, 16)];
    let ptr = fx.ptr_ty();
    for &p in ptrs {
        tys.push(ptr);
        vals.push(p);
    }
    tys.push(Type::I32);
    vals.push(fx.bcx.iconst(Type::I32, 5));
    fx.lib_call(name, &tys, &[], &vals);
}

/// `*p == *expected ? (*p = *new, true) : (*expected = *p, false)`.
fn wide_atomic_cas(fx: &mut FunctionCx<'_, '_, '_>, p: Value, expected: Value, new: Value) -> Value {
    let size = fx.bcx.iconst(Type::I32, 16);
    let order = fx.bcx.iconst(Type::I32, 5);
    let ptr = fx.ptr_ty();
    let tys = [Type::I32, ptr, ptr, ptr, Type::I32, Type::I32];
    fx.lib_call("__atomic_compare_exchange", &tys, &[Type::I32], &[size, p, expected, new, order, order])[0]
}

/// These Rust AArch64 sysroots provide the outlined CAS. Neither Android's
/// NDK nor Microsoft's CRT supplies the generic libatomic calls.
fn outlined_atomics(fx: &FunctionCx<'_, '_, '_>) -> bool {
    use rustc_target::spec::{Arch, Os};
    let target = &fx.tcx.sess.target;
    crate::is_win64(target)
        || (target.arch == Arch::AArch64 && (matches!(target.os, Os::Linux | Os::Android) || (target.os == Os::Windows && target.is_like_msvc)))
}

/// Compute the value from an observation confirmed by a successful CAS.
/// On pre-LSE machines the builtin can return an LDXP pair on mismatch
/// without a successful STXP. Retry even loads and failed Rust CAS with
/// an unchanged pair, so neither can return halves from different stores.
fn outlined_update<'m, 'f, 'tcx>(
    fx: &mut FunctionCx<'m, 'f, 'tcx>,
    p: Value,
    update: impl FnOnce(&mut FunctionCx<'m, 'f, 'tcx>, Value) -> Value,
) -> Value {
    let retry = fx.bcx.create_block();
    let done = fx.bcx.create_block();
    let old = fx.bcx.append_block_param(retry, Type::I128);
    let zero = fx.bcx.iconst(Type::I128, 0);
    fx.bcx.jump(retry, &[zero]);
    fx.bcx.switch_to_block(retry);
    let new = update(fx, old);
    let observed = if crate::is_win64(&fx.tcx.sess.target) {
        let expected = wide_slot(fx);
        let desired = wide_slot(fx);
        fx.bcx.store(MemFlags::NOTRAP, old, expected, 0);
        fx.bcx.store(MemFlags::NOTRAP, new, desired, 0);
        crate::asm::win64_compare_exchange_128(fx, p, expected, desired);
        fx.bcx.load(Type::I128, MemFlags::NOTRAP, expected, 0)
    } else {
        fx.lib_call("__aarch64_cas16_acq_rel", &[Type::I128, Type::I128, Type::PTR], &[Type::I128], &[old, new, p])[0]
    };
    let ok = fx.bcx.icmp(IntCC::Eq, observed, old);
    fx.bcx.brif(ok, done, &[], retry, &[observed]);
    fx.bcx.seal_block(retry);
    fx.bcx.seal_block(done);
    fx.bcx.switch_to_block(done);
    old
}

/// Read-modify-write of a 128-bit value: exchange, or a compare-exchange loop.
fn wide_atomic_rmw(fx: &mut FunctionCx<'_, '_, '_>, intrinsic: rustc_span::Symbol, p: Value, v: Value) -> Value {
    if outlined_atomics(fx) {
        return outlined_update(fx, p, |fx, old| wide_rmw_value(fx, intrinsic, old, v));
    }
    let (old_slot, new_slot) = (wide_slot(fx), wide_slot(fx));
    if intrinsic == sym::atomic_xchg {
        fx.bcx.store(MemFlags::NOTRAP, v, new_slot, 0);
        wide_atomic_call(fx, "__atomic_exchange", &[p, new_slot, old_slot]);
        return fx.bcx.load(Type::I128, MemFlags::NOTRAP, old_slot, 0);
    }
    wide_atomic_call(fx, "__atomic_load", &[p, old_slot]);
    let (retry, done) = (fx.bcx.create_block(), fx.bcx.create_block());
    fx.bcx.jump(retry, &[]);
    fx.bcx.switch_to_block(retry);
    let old = fx.bcx.load(Type::I128, MemFlags::NOTRAP, old_slot, 0);
    let new = wide_rmw_value(fx, intrinsic, old, v);
    fx.bcx.store(MemFlags::NOTRAP, new, new_slot, 0);
    let ok = wide_atomic_cas(fx, p, old_slot, new_slot);
    let ok = fx.bcx.icmp_imm(IntCC::Ne, ok, 0);
    fx.bcx.brif(ok, done, &[], retry, &[]);
    fx.bcx.seal_block(retry);
    fx.bcx.seal_block(done);
    fx.bcx.switch_to_block(done);
    fx.bcx.load(Type::I128, MemFlags::NOTRAP, old_slot, 0)
}

fn wide_rmw_value(fx: &mut FunctionCx<'_, '_, '_>, intrinsic: rustc_span::Symbol, old: Value, v: Value) -> Value {
    let pick = |fx: &mut FunctionCx<'_, '_, '_>, cc: IntCC| {
        let c = fx.bcx.icmp(cc, old, v);
        fx.bcx.select(c, old, v)
    };
    match intrinsic {
        sym::atomic_xchg => v,
        sym::atomic_xadd => fx.bcx.binary(BinaryOp::Iadd, old, v),
        sym::atomic_xsub => fx.bcx.binary(BinaryOp::Isub, old, v),
        sym::atomic_and => fx.bcx.binary(BinaryOp::Band, old, v),
        sym::atomic_or => fx.bcx.binary(BinaryOp::Bor, old, v),
        sym::atomic_xor => fx.bcx.binary(BinaryOp::Bxor, old, v),
        sym::atomic_nand => {
            let a = fx.bcx.binary(BinaryOp::Band, old, v);
            let ones = fx.iconst_bits(Type::I128, u128::MAX);
            fx.bcx.binary(BinaryOp::Bxor, a, ones)
        }
        sym::atomic_max => pick(fx, IntCC::Sgt),
        sym::atomic_min => pick(fx, IntCC::Slt),
        sym::atomic_umax => pick(fx, IntCC::Ugt),
        _ => pick(fx, IntCC::Ult),
    }
}

/// Float intrinsics on `f128` (`Type::V128`).
fn quad_float_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: &str,
    args: &[Spanned<Operand<'tcx>>],
) -> Option<Value> {
    let win64 = crate::is_win64(&fx.tcx.sess.target);
    let libcall = |fx: &mut FunctionCx<'_, '_, 'tcx>, sym_name: &str, nargs: usize| -> Value {
        if win64 {
            let result = fx.create_stack_slot(16, 16);
            let out = result.get_addr(fx);
            let mut vals = vec![out];
            for a in &args[..nargs] {
                vals.push(codegen_operand(fx, &a.node).force_stack(fx).0.get_addr(fx));
            }
            fx.lib_call(sym_name, &vec![Type::PTR; nargs + 1], &[], &vals);
            fx.bcx.load(Type::V128, MemFlags::NOTRAP, out, 0)
        } else {
            let vals: Vec<Value> = args[..nargs].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            fx.lib_call(sym_name, &vec![Type::V128; nargs], &[Type::V128], &vals)[0]
        }
    };
    let minmax = |fx: &mut FunctionCx<'_, '_, 'tcx>, is_min: bool, propagate_nan: bool| -> Value {
        let av = codegen_operand(fx, &args[0].node);
        let bv = codegen_operand(fx, &args[1].node);
        let a = av.load_scalar(fx);
        let b = bv.load_scalar(fx);
        let a_bits = fx.bitcast_to(a, Type::I128);
        let b_bits = fx.bitcast_to(b, Type::I128);
        let abs_mask = fx.iconst_bits(Type::I128, u128::MAX >> 1);
        let inf = fx.iconst_bits(Type::I128, 0x7fffu128 << 112);
        let a_abs = fx.bcx.band(a_bits, abs_mask);
        let b_abs = fx.bcx.band(b_bits, abs_mask);
        let a_nan = fx.bcx.icmp(IntCC::Ugt, a_abs, inf);
        let b_nan = fx.bcx.icmp(IntCC::Ugt, b_abs, inf);
        let cmp = crate::num::quad_binop(fx, if is_min { BinOp::Lt } else { BinOp::Gt }, av, bv).load_scalar(fx);
        let zero = fx.iconst_bits(Type::I128, 0);
        let neg_zero = fx.iconst_bits(Type::I128, 1u128 << 127);
        let signed_zero_pick_a = if is_min {
            let a_nz = fx.bcx.icmp(IntCC::Eq, a_bits, neg_zero);
            let b_pz = fx.bcx.icmp(IntCC::Eq, b_bits, zero);
            fx.bcx.band(a_nz, b_pz)
        } else {
            let a_pz = fx.bcx.icmp(IntCC::Eq, a_bits, zero);
            let b_nz = fx.bcx.icmp(IntCC::Eq, b_bits, neg_zero);
            fx.bcx.band(a_pz, b_nz)
        };
        let pick_a = fx.bcx.bor(cmp, signed_zero_pick_a);
        let ordered = fx.bcx.select(pick_a, a_bits, b_bits);
        let res_bits = if propagate_nan {
            let any_nan = fx.bcx.bor(a_nan, b_nan);
            let qnan = fx.iconst_bits(Type::I128, 0x7fff_8000_0000_0000_0000_0000_0000_0000u128);
            fx.bcx.select(any_nan, qnan, ordered)
        } else {
            let not_b_nan = fx.bcx.select(b_nan, a_bits, ordered);
            fx.bcx.select(a_nan, b_bits, not_b_nan)
        };
        fx.bitcast_to(res_bits, Type::V128)
    };
    Some(match base {
        "fabs" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let bits = fx.bitcast_to(a, Type::I128);
            let mask = fx.iconst_bits(Type::I128, u128::MAX >> 1);
            let cleared = fx.bcx.band(bits, mask);
            fx.bitcast_to(cleared, Type::V128)
        }
        "copysign" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            let a_bits = fx.bitcast_to(a, Type::I128);
            let b_bits = fx.bitcast_to(b, Type::I128);
            let mag_mask = fx.iconst_bits(Type::I128, u128::MAX >> 1);
            let sign_mask = fx.iconst_bits(Type::I128, 1u128 << 127);
            let mag = fx.bcx.band(a_bits, mag_mask);
            let sign = fx.bcx.band(b_bits, sign_mask);
            let combined = fx.bcx.bor(mag, sign);
            fx.bitcast_to(combined, Type::V128)
        }
        "powi" => {
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            if win64 {
                let a = codegen_operand(fx, &args[0].node).force_stack(fx).0.get_addr(fx);
                let result = fx.create_stack_slot(16, 16);
                let out = result.get_addr(fx);
                fx.lib_call("__powitf2", &[Type::PTR, Type::PTR, Type::I32], &[], &[out, a, b]);
                fx.bcx.load(Type::V128, MemFlags::NOTRAP, out, 0)
            } else {
                let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
                fx.lib_call("__powitf2", &[Type::V128, Type::I32], &[Type::V128], &[a, b])[0]
            }
        }
        "minimum_number_nsz" | "minnum" => minmax(fx, true, false),
        "maximum_number_nsz" | "maxnum" => minmax(fx, false, false),
        "minimum" => minmax(fx, true, true),
        "maximum" => minmax(fx, false, true),
        "fmuladd" => {
            let a = codegen_operand(fx, &args[0].node);
            let b = codegen_operand(fx, &args[1].node);
            let c = codegen_operand(fx, &args[2].node);
            let prod = crate::num::quad_binop(fx, BinOp::Mul, a, b);
            crate::num::quad_binop(fx, BinOp::Add, prod, c).load_scalar(fx)
        }
        "fma" => libcall(fx, "fmaf128", 3),
        "sqrt" => libcall(fx, "sqrtf128", 1),
        "floor" => libcall(fx, "floorf128", 1),
        "ceil" => libcall(fx, "ceilf128", 1),
        "trunc" => libcall(fx, "truncf128", 1),
        "round" => libcall(fx, "roundf128", 1),
        "round_ties_even" => libcall(fx, "roundevenf128", 1),
        "rint" | "nearbyint" => libcall(fx, "rintf128", 1),
        _ => return None,
    })
}

/// Float intrinsics; returns `None` if `name` isn't one of them.
fn codegen_float_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    args: &[Spanned<Operand<'tcx>>],
) -> Option<Value> {
    const GENERIC: &[&str] = &[
        "fabs", "copysign", "exp", "exp2", "log", "log2", "log10", "sin", "cos", "sqrt", "powi", "powf", "fma", "fmuladd", "floor",
        "ceil", "trunc", "round_ties_even", "round", "minnum", "maxnum", "minimum", "maximum", "minimum_number_nsz", "maximum_number_nsz",
    ];
    let (base, ty) = if GENERIC.contains(&name) {
        let l = codegen_operand(fx, &args[0].node).layout();
        if matches!(l.ty.kind(), ty::Float(ty::FloatTy::F128)) {
            return quad_float_intrinsic(fx, name, args);
        }
        let t = match l.backend_repr {
            BackendRepr::Scalar(s) => fx.scalar_ty(s),
            _ => return None,
        };
        if !t.is_float() {
            return None;
        }
        (name, t)
    } else if let Some(b) = name.strip_suffix("f128") {
        return quad_float_intrinsic(fx, b.trim_end_matches('_'), args);
    } else if let Some(b) = name.strip_suffix("f16") {
        (b, Type::F16)
    } else if let Some(b) = name.strip_suffix("f32") {
        (b, Type::F32)
    } else {
        let b = name.strip_suffix("f64")?;
        (b, Type::F64)
    };
    let base = base.trim_end_matches('_');
    let f32 = ty == Type::F32;
    let unary = |fx: &mut FunctionCx<'_, '_, 'tcx>, op: UnaryOp| -> Value {
        let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
        fx.bcx.unary(op, ty, a)
    };
    let libcall = |fx: &mut FunctionCx<'_, '_, 'tcx>, n32: &str, n64: &str, nargs: usize| -> Value {
        let mut vals: Vec<Value> = args[..nargs].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
        if ty == Type::F16 {
            for v in &mut vals { *v = fx.bcx.unary(UnaryOp::FPromote, Type::F32, *v); }
            let v = fx.lib_call(n32, &vec![Type::F32; nargs], &[Type::F32], &vals)[0];
            return fx.bcx.unary(UnaryOp::FDemote, Type::F16, v);
        }
        let tys = vec![ty; nargs];
        fx.lib_call(if f32 { n32 } else { n64 }, &tys, &[ty], &vals)[0]
    };
    Some(match base {
        "sqrt" => unary(fx, UnaryOp::Sqrt),
        "floor" => unary(fx, UnaryOp::Floor),
        "ceil" => unary(fx, UnaryOp::Ceil),
        "trunc" => unary(fx, UnaryOp::FTrunc),
        "round" => unary(fx, UnaryOp::Round),
        "round_ties_even" | "rint" | "nearbyint" => unary(fx, UnaryOp::Nearest),
        "fabs" => unary(fx, UnaryOp::Fabs),
        "copysign" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            fx.bcx.binary(BinaryOp::Fcopysign, a, b)
        }
        "minimum_number_nsz" | "minnum" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            fx.bcx.binary(BinaryOp::Fmin, a, b)
        }
        "minimum" | "maximum" => {
            // IEEE 754-2019: NaN-propagating.
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            let op = if base == "minimum" { BinaryOp::Fmin } else { BinaryOp::Fmax };
            let mut m = fx.bcx.binary(op, a, b);
            if fx.mcx.module.decls.unordered_float_zeros {
                // These order the zeros: the bits of two equal operands
                // differ in the sign of a zero alone.
                let int = match ty {
                    Type::F16 => Type::I16,
                    Type::F32 => Type::I32,
                    _ => Type::I64,
                };
                let x = fx.bcx.unary(UnaryOp::Bitcast, int, a);
                let y = fx.bcx.unary(UnaryOp::Bitcast, int, b);
                let both = fx.bcx.binary(if base == "minimum" { BinaryOp::Bor } else { BinaryOp::Band }, x, y);
                let both = fx.bcx.unary(UnaryOp::Bitcast, ty, both);
                let equal = fx.bcx.fcmp(forge_ir::FloatCC::Eq, a, b);
                m = fx.bcx.select(equal, both, m);
            }
            let uno = fx.bcx.fcmp(forge_ir::FloatCC::Uno, a, b);
            let nan = fx.bcx.binary(BinaryOp::Fadd, a, b);
            fx.bcx.select(uno, nan, m)
        }
        "maximum_number_nsz" | "maxnum" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            fx.bcx.binary(BinaryOp::Fmax, a, b)
        }
        "powi" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            if ty == Type::F16 {
                let a = fx.bcx.unary(UnaryOp::FPromote, Type::F32, a);
                let v = fx.lib_call("__powisf2", &[Type::F32, Type::I32], &[Type::F32], &[a, b])[0];
                return Some(fx.bcx.unary(UnaryOp::FDemote, Type::F16, v));
            }
            let n = if f32 { "__powisf2" } else { "__powidf2" };
            fx.lib_call(n, &[ty, Type::I32], &[ty], &[a, b])[0]
        }
        "pow" | "powf" => libcall(fx, "powf", "pow", 2),
        "fma" | "fmuladd" if ty == Type::F16 => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            if fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64 {
                fx.lib_call("__forge_a64_fma16", &[ty; 3], &[ty], &vals)[0]
            } else {
                // In binary64 (53-bit significand), a*b of two binary16 inputs (22 bits)
                // is exact, and (a*b) + c followed by single-rounded demotion to binary16
                // has no double rounding for any finite, zero, inf, or NaN f16 triple.
                let a = fx.bcx.unary(UnaryOp::FPromote, Type::F64, vals[0]);
                let b = fx.bcx.unary(UnaryOp::FPromote, Type::F64, vals[1]);
                let c = fx.bcx.unary(UnaryOp::FPromote, Type::F64, vals[2]);
                let prod = fx.bcx.binary(BinaryOp::Fmul, a, b);
                let sum = fx.bcx.binary(BinaryOp::Fadd, prod, c);
                fx.bcx.unary(UnaryOp::FDemote, Type::F16, sum)
            }
        }
        "fma" | "fmuladd" if fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64 => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            // fmadd Rd, Rn, Rm, Ra
            let name = format!("__forge_a64_raw_{:08x}_Dnma_{ty}{ty}{ty}{ty}", if f32 { 0x1F00_0000 } else { 0x1F40_0000 });
            fx.lib_call(&name, &[ty; 3], &[ty], &vals)[0]
        }
        "fma" | "fmuladd" if crate::simd::has_x86_feature(fx, "fma") => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            let name = if f32 { "__forge_x86_vfmadd_ss" } else { "__forge_x86_vfmadd_sd" };
            fx.lib_call(name, &[ty; 3], &[ty], &vals)[0]
        }
        // Fusing is optional: a `fma` call costs more than both operations.
        "fmuladd" => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            let m = fx.bcx.binary(BinaryOp::Fmul, vals[0], vals[1]);
            fx.bcx.binary(BinaryOp::Fadd, m, vals[2])
        }
        "fma" => libcall(fx, "fmaf", "fma", 3),
        "exp" => libcall(fx, "expf", "exp", 1),
        "exp2" => libcall(fx, "exp2f", "exp2", 1),
        "log" => libcall(fx, "logf", "log", 1),
        "log2" => libcall(fx, "log2f", "log2", 1),
        "log10" => libcall(fx, "log10f", "log10", 1),
        "sin" => libcall(fx, "sinf", "sin", 1),
        "cos" => libcall(fx, "cosf", "cos", 1),
        _ => return None,
    })
}

#[cfg(forge_rustc_1_101)]
pub(crate) type GenericArgs<'tcx> = ty::GenericArgs<'tcx>;
#[cfg(not(forge_rustc_1_101))]
pub(crate) type GenericArgs<'tcx> = ty::GenericArgsRef<'tcx>;

/// Extracts the `const LOCALITY: i32` generic argument of a `prefetch_*`
/// intrinsic, returning `None` if it is not a concrete scalar `i32` value.
fn prefetch_const_locality<'tcx>(args: GenericArgs<'tcx>) -> Option<i32> {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_101)))]
    use rustc_middle::ty::consts::ConstExt;
    let c = args.get(1)?.as_const()?;
    let leaf = c.try_to_value()?.try_to_leaf()?;
    (leaf.size() == Size::from_bytes(4)).then(|| leaf.to_i32())
}

/// Lowers `core::intrinsics::prefetch_{read,write}_{data,instruction}`.
/// Always evaluates runtime arguments for side effects; lowers valid locality
/// hints (`0..=3`) to `__forge_x86_prefetch` on x86-64 and safely ignores
/// invalid, out-of-range, or non-constant locality hints as a no-op.
fn codegen_prefetch<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    generic_args: GenericArgs<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    write: i32,
    cache: i32,
) {
    let values: Vec<_> = args.iter().map(|a| codegen_operand(fx, &a.node)).collect();
    let Some(ptr_arg) = values.first() else {
        return;
    };
    let ptr = match ptr_arg.layout().backend_repr {
        BackendRepr::Scalar(_) => ptr_arg.load_scalar(fx),
        BackendRepr::ScalarPair { .. } => ptr_arg.load_scalar_pair(fx).0,
        _ => return,
    };
    let runtime_locality = values
        .get(1)
        .filter(|v| matches!(v.layout().backend_repr, BackendRepr::Scalar(_)))
        .map(|v| v.load_scalar(fx));
    let locality = if generic_args.get(1).and_then(|a| a.as_const()).is_some() {
        prefetch_const_locality(generic_args)
    } else {
        runtime_locality
            .and_then(|v| fx.bcx.func.iconst_value(v))
            .and_then(|k| i32::try_from(k).ok())
    };
    let Some(locality) = locality.filter(|&k| (0..=3).contains(&k)) else {
        return;
    };
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 {
        let write = fx.bcx.iconst(Type::I32, i64::from(write));
        let locality = fx.bcx.iconst(Type::I32, i64::from(locality));
        let cache = fx.bcx.iconst(Type::I32, i64::from(cache));
        fx.lib_call(
            "__forge_x86_prefetch",
            &[Type::PTR, Type::I32, Type::I32, Type::I32],
            &[],
            &[ptr, write, locality, cache],
        );
    }
}

/// The ordering an atomic intrinsic is instantiated with: its const generic
/// argument `idx`, a `core::intrinsics::AtomicOrdering`.
fn atomic_order<'tcx>(args: GenericArgs<'tcx>, idx: usize) -> AtomicOrdering {
    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_101)))]
    use rustc_middle::ty::consts::ConstExt;
    let discr = args.const_at(idx).to_value().to_branch()[0].to_leaf();
    match discr.to_atomic_ordering() {
        ty::AtomicOrdering::Relaxed => AtomicOrdering::Relaxed,
        ty::AtomicOrdering::Release => AtomicOrdering::Release,
        ty::AtomicOrdering::Acquire => AtomicOrdering::Acquire,
        ty::AtomicOrdering::AcqRel => AtomicOrdering::AcqRel,
        ty::AtomicOrdering::SeqCst => AtomicOrdering::SeqCst,
    }
}

/// One ordering for a compare-exchange that covers both of its own: the one
/// on success and the one on failure, which may be stronger
/// (`compare_exchange(.., Release, Acquire)` must still acquire when it
/// fails).
fn cas_order(success: AtomicOrdering, failure: AtomicOrdering) -> AtomicOrdering {
    use AtomicOrdering::*;
    match (success, failure) {
        (SeqCst, _) | (_, SeqCst) => SeqCst,
        (Relaxed, Acquire) => Acquire,
        (Release, Acquire) => AcqRel,
        (s, _) => s,
    }
}

/// Volatile bulk memory operations. `MemOp` has no volatile flag, so the
/// optimizer may delete, merge or forward one. These emit volatile loads and
/// stores instead, which every pass must keep: inline for a small constant
/// extent, a loop otherwise. Exactly `count * elem` bytes are accessed, each
/// once, and none when that is zero.
mod volatile {
    use forge_ir::builder::FunctionBuilder;
    use forge_ir::{IntCC, MemFlags, Type, Value};

    const WORD: u64 = 8;
    /// The largest constant extent accessed without a loop.
    pub(super) const INLINE_BYTES: u64 = 64;

    fn int_of(bytes: u64) -> Type {
        Type::int(bytes as u32 * 8).unwrap()
    }

    /// The extent in bytes, if constant.
    fn const_extent(bcx: &FunctionBuilder<'_>, count: Value, elem: u64) -> Option<u64> {
        if elem == 0 {
            return Some(0);
        }
        let n = (bcx.func.iconst_value(count)? as u64).checked_mul(elem)?;
        (n <= INLINE_BYTES).then_some(n)
    }

    /// `(offset, type)` of the accesses covering `n` bytes: words, then the
    /// tail by halves.
    fn pieces(n: u64) -> impl Iterator<Item = (i32, Type)> {
        let mut off = 0;
        std::iter::from_fn(move || {
            let left = n - off;
            let size = match left {
                0 => return None,
                WORD.. => WORD,
                _ => 1 << left.ilog2(),
            };
            let at = off as i32;
            off += size;
            Some((at, int_of(size)))
        })
    }

    /// The access sizes of the loops: words, then (unless the extent is a
    /// multiple of a word) units of the element's alignment, of which the
    /// extent is always a multiple.
    fn steps(count: Option<i64>, elem: u64, align: u64) -> impl Iterator<Item = u64> {
        let words = elem.wrapping_mul(count.unwrap_or(1) as u64).is_multiple_of(WORD);
        [WORD, align.min(WORD)].into_iter().take(if words { 1 } else { 2 })
    }

    /// Runs `access(offset)` for ascending offsets, `step` bytes apart, from
    /// `start` while a whole step fits below `end`. Returns the offset after
    /// the last one.
    fn ascending(
        bcx: &mut FunctionBuilder<'_>,
        start: Value,
        end: Value,
        step: u64,
        access: impl FnOnce(&mut FunctionBuilder<'_>, Value),
    ) -> Value {
        let (head, body, done) = (bcx.create_block(), bcx.create_block(), bcx.create_block());
        let off = bcx.append_block_param(head, bcx.func.ptr_ty());
        bcx.jump(head, &[start]);
        bcx.switch_to_block(head);
        let left = bcx.isub(end, off);
        let more = bcx.icmp_imm(IntCC::Uge, left, step as i64);
        bcx.brif(more, body, &[], done, &[]);
        bcx.seal_block(body);
        bcx.seal_block(done);
        bcx.switch_to_block(body);
        access(bcx, off);
        let next = bcx.iadd_imm(off, step as i64);
        bcx.jump(head, &[next]);
        bcx.seal_block(head);
        bcx.switch_to_block(done);
        off
    }

    /// Runs `access(offset)` for descending offsets: from `end` down while a
    /// whole step is left. Returns the bytes left.
    fn descending(
        bcx: &mut FunctionBuilder<'_>,
        end: Value,
        step: u64,
        access: impl FnOnce(&mut FunctionBuilder<'_>, Value),
    ) -> Value {
        let (head, body, done) = (bcx.create_block(), bcx.create_block(), bcx.create_block());
        let left = bcx.append_block_param(head, bcx.func.ptr_ty());
        bcx.jump(head, &[end]);
        bcx.switch_to_block(head);
        let more = bcx.icmp_imm(IntCC::Uge, left, step as i64);
        bcx.brif(more, body, &[], done, &[]);
        bcx.seal_block(body);
        bcx.seal_block(done);
        bcx.switch_to_block(body);
        let off = bcx.iadd_imm(left, -(step as i64));
        access(bcx, off);
        bcx.jump(head, &[off]);
        bcx.seal_block(head);
        bcx.switch_to_block(done);
        left
    }

    /// Read everything before writing anything, including for overlapping copies.
    pub(super) fn inline_copy(
        bcx: &mut FunctionBuilder<'_>,
        dst: Value,
        src: Value,
        n: u64,
        load_flags: MemFlags,
        store_flags: MemFlags,
    ) {
        debug_assert!(n <= INLINE_BYTES);
        let vals: Vec<_> = pieces(n).map(|(off, ty)| (off, bcx.load(ty, load_flags, src, off))).collect();
        for (off, v) in vals {
            bcx.store(store_flags, v, dst, off);
        }
    }

    /// Read all 16-byte `v128` chunks before writing any of them.
    pub(super) fn inline_copy_v128(
        bcx: &mut FunctionBuilder<'_>,
        dst: Value,
        src: Value,
        n: u64,
        load_flags: MemFlags,
        store_flags: MemFlags,
    ) {
        debug_assert!(n <= INLINE_BYTES && n.is_multiple_of(16));
        let vals: Vec<_> = (0..n).step_by(16).map(|off| (off as i32, bcx.load(Type::V128, load_flags, src, off as i32))).collect();
        for (off, v) in vals {
            bcx.store(store_flags, v, dst, off);
        }
    }

    /// Copies `count` elements of `elem` bytes; with `overlap`, like `memmove`.
    pub(super) fn copy(bcx: &mut FunctionBuilder<'_>, overlap: bool, dst: Value, src: Value, count: Value, elem: u64, align: u64) {
        copy_with(bcx, overlap, dst, src, count, elem, align, MemFlags::VOLATILE, MemFlags::VOLATILE);
    }

    pub(super) fn copy_with(
        bcx: &mut FunctionBuilder<'_>,
        overlap: bool,
        dst: Value,
        src: Value,
        count: Value,
        elem: u64,
        align: u64,
        load_flags: MemFlags,
        store_flags: MemFlags,
    ) {
        if let Some(n) = const_extent(bcx, count, elem) {
            return inline_copy(bcx, dst, src, n, load_flags, store_flags);
        }
        let bytes = bcx.imul_imm(count, elem as i64);
        let known = bcx.func.iconst_value(count);
        let access = |step: u64| {
            move |bcx: &mut FunctionBuilder<'_>, off: Value| {
                let (s, d) = (bcx.iadd(src, off), bcx.iadd(dst, off));
                let v = bcx.load(int_of(step), load_flags, s, 0);
                bcx.store(store_flags, v, d, 0);
            }
        };
        let forward = |bcx: &mut FunctionBuilder<'_>| {
            let ptr = bcx.func.ptr_ty();
            let mut off = bcx.iconst(ptr, 0);
            for step in steps(known, elem, align) {
                off = ascending(bcx, off, bytes, step, access(step));
            }
        };
        if !overlap {
            return forward(bcx);
        }
        // Ascending, every byte is read before it is overwritten unless
        // `dst` lies inside the source. Then descending does: words from
        // the end, the rest of the start last.
        let (up, down, done) = (bcx.create_block(), bcx.create_block(), bcx.create_block());
        let dist = bcx.isub(dst, src);
        let safe = bcx.icmp(IntCC::Uge, dist, bytes);
        bcx.brif(safe, up, &[], down, &[]);
        bcx.seal_block(up);
        bcx.seal_block(down);
        bcx.switch_to_block(up);
        forward(bcx);
        bcx.jump(done, &[]);
        bcx.switch_to_block(down);
        let mut left = bytes;
        for step in steps(known, elem, align) {
            left = descending(bcx, left, step, access(step));
        }
        bcx.jump(done, &[]);
        bcx.seal_block(done);
        bcx.switch_to_block(done);
    }

    /// Sets the bytes of `count` elements of `elem` bytes to `byte` (an i8).
    pub(super) fn set(bcx: &mut FunctionBuilder<'_>, dst: Value, byte: Value, count: Value, elem: u64, align: u64) {
        // The byte repeated in a word.
        let word = bcx.int_cast(byte, Type::I64, false);
        let word = bcx.imul_imm(word, 0x0101_0101_0101_0101);
        let fill = |bcx: &mut FunctionBuilder<'_>, ty: Type| if ty == Type::I8 { byte } else { bcx.int_cast(word, ty, false) };
        if let Some(n) = const_extent(bcx, count, elem) {
            for (off, ty) in pieces(n) {
                let v = fill(bcx, ty);
                bcx.store(MemFlags::VOLATILE, v, dst, off);
            }
            return;
        }
        let bytes = bcx.imul_imm(count, elem as i64);
        let known = bcx.func.iconst_value(count);
        let ptr = bcx.func.ptr_ty();
        let mut off = bcx.iconst(ptr, 0);
        for step in steps(known, elem, align) {
            let v = fill(bcx, int_of(step));
            off = ascending(bcx, off, bytes, step, |bcx, off| {
                let d = bcx.iadd(dst, off);
                bcx.store(MemFlags::VOLATILE, v, d, 0);
            });
        }
    }

    #[cfg(all(test, feature = "backend"))]
    mod tests {
        use super::*;
        use forge_ir::{Function, InstData, Linkage, MemOpKind, Module, Signature};

        #[derive(Debug, PartialEq)]
        struct Counts {
            loads: usize,
            stores: usize,
            memops: usize,
        }

        /// Optimizes a function that runs `op(bcx, dst, src, count)` on a
        /// `size`-byte local overwritten right after and never read, with
        /// the memory of a `noalias` argument as the other operand. Counts
        /// its volatile accesses and memory operations.
        fn optimized(size: u32, count: Option<i64>, op: impl Fn(&mut FunctionBuilder<'_>, Value, Value, Value)) -> Counts {
            let sig = Signature::new(&[Type::PTR, Type::PTR], &[]);
            let mut m = Module::new();
            let id = m.declare_func("f", sig.clone(), Linkage::Export);
            let mut f = Function::new("f", sig);
            let slot = f.create_stack_slot(size, 8);
            let mut ssa = forge_ir::builder::SsaState::default();
            let mut bcx = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = bcx.create_block();
            let src = bcx.append_block_param(entry, Type::PTR);
            let n = bcx.append_block_param(entry, Type::PTR);
            bcx.switch_to_block(entry);
            bcx.seal_block(entry);
            let dst = bcx.stack_addr(slot, 0);
            let n = count.map_or(n, |c| bcx.iconst(Type::PTR, c));
            op(&mut bcx, dst, src, n);
            let zero = bcx.iconst(Type::I8, 0);
            let len = bcx.iconst(Type::PTR, size.into());
            bcx.memop(MemOpKind::Set, dst, zero, len);
            bcx.ret(&[]);
            bcx.finalize();
            f.noalias_args = vec![0];
            m.define_func(id, f);
            forge_ir::verify::verify_module(&m).unwrap();
            forge::optimize_module(&mut m, forge::OptLevel::O3);
            forge_ir::verify::verify_module(&m).unwrap();
            let mut c = Counts { loads: 0, stores: 0, memops: 0 };
            for f in m.bodies.iter().flatten() {
                for &b in &f.layout {
                    for &i in f.block_insts(b) {
                        match *f.inst(i) {
                            InstData::Load { flags, .. } if flags.contains(MemFlags::VOLATILE) => c.loads += 1,
                            InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE) => c.stores += 1,
                            InstData::MemOp { .. } => c.memops += 1,
                            _ => {}
                        }
                    }
                }
            }
            c
        }

        #[test]
        fn dead_bulk_operations_survive_only_as_volatile() {
            // The optimizer does delete the ordinary operations.
            let plain = |kind| {
                optimized(64, Some(24), move |b, d, s, n| {
                    let s = if kind == MemOpKind::Set { b.iconst(Type::I8, 7) } else { s };
                    b.memop(kind, d, s, n);
                })
            };
            for kind in [MemOpKind::Copy, MemOpKind::Move, MemOpKind::Set] {
                assert_eq!(plain(kind), Counts { loads: 0, stores: 0, memops: 0 });
            }
            for overlap in [false, true] {
                let c = optimized(64, Some(27), |b, d, s, n| copy(b, overlap, d, s, n, 1, 1));
                assert_eq!(c, Counts { loads: 5, stores: 5, memops: 0 });
                let c = optimized(64, Some(3), |b, d, s, n| copy(b, overlap, d, s, n, 12, 4));
                assert_eq!(c, Counts { loads: 5, stores: 5, memops: 0 });
                // Runtime and large constant extents: loops. The overwriting
                // memset may stay after one, nothing else.
                for (elem, align) in [(1, 1), (4, 4), (12, 4), (16, 8)] {
                    for count in [None, Some(4096)] {
                        let c = optimized(1 << 16, count, |b, d, s, n| copy(b, overlap, d, s, n, elem, align));
                        assert!(c.loads >= 1 && c.loads == c.stores && c.memops <= 1, "{c:?}");
                    }
                }
            }
            let byte = |b: &mut FunctionBuilder<'_>| b.iconst(Type::I8, 7);
            let c = optimized(64, Some(27), |b, d, _, n| { let v = byte(b); set(b, d, v, n, 1, 1) });
            assert_eq!(c, Counts { loads: 0, stores: 5, memops: 0 });
            for count in [None, Some(4096)] {
                let c = optimized(1 << 16, count, |b, d, _, n| { let v = byte(b); set(b, d, v, n, 2, 2) });
                assert!(c.loads == 0 && c.stores >= 1 && c.memops <= 1, "{c:?}");
            }
        }

        #[test]
        fn empty_bulk_operations_access_nothing() {
            for (count, elem) in [(Some(0), 8), (None, 0), (Some(5), 0)] {
                let none = Counts { loads: 0, stores: 0, memops: 0 };
                assert_eq!(optimized(64, count, |b, d, s, n| copy(b, true, d, s, n, elem, 1)), none);
                assert_eq!(optimized(64, count, |b, d, s, n| copy(b, false, d, s, n, elem, 1)), none);
                assert_eq!(optimized(64, count, |b, d, _, n| { let v = b.iconst(Type::I8, 7); set(b, d, v, n, elem, 1) }), none);
            }
        }

        #[test]
        fn pieces_and_steps_cover_every_byte_once() {
            for n in 0..=INLINE_BYTES {
                let mut end = 0;
                for (off, ty) in pieces(n) {
                    assert_eq!(off as u64, end);
                    end += u64::from(ty.bytes());
                }
                assert_eq!(end, n);
            }
            for elem in 1..=40u64 {
                for align in [1, 2, 4, 8, 16].into_iter().filter(|a| elem.is_multiple_of(*a)) {
                    // What the last step leaves must be nothing.
                    assert!(elem.is_multiple_of(steps(None, elem, align).last().unwrap()));
                    for count in 0..40 {
                        assert!((elem * count).is_multiple_of(steps(Some(count as i64), elem, align).last().unwrap()));
                    }
                }
            }
        }

        #[test]
        fn asymmetric_volatile_flags_survive_when_the_other_side_is_dead() {
            for elem in [24u64, 80] {
                let read = optimized(80, Some(1), |b, d, s, n| {
                    copy_with(b, false, d, s, n, elem, 8, MemFlags::VOLATILE, MemFlags::default());
                });
                assert!(read.loads >= 1 && read.stores == 0 && read.memops == 0, "elem={elem}: {read:?}");
                let write = optimized(80, Some(1), |b, d, s, n| {
                    copy_with(b, false, s, d, n, elem, 8, MemFlags::default(), MemFlags::VOLATILE);
                });
                assert!(write.stores >= 1 && write.memops == 0, "elem={elem}: {write:?}");
            }
        }

        #[test]
        fn volatile_load_and_store_of_non_scalars_stay_volatile() {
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
            let dir = std::env::temp_dir().join(format!("forge-vol-nonscalar-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let rs = dir.join("probe.rs");
            let obj = dir.join("probe.o");
            std::fs::write(
                &rs,
                r#"
use std::ptr::{read_volatile, write_volatile};

#[unsafe(no_mangle)]
pub unsafe fn vol_read_pair(p: *const (u64, u64)) -> u64 {
    let _ = unsafe { read_volatile(p) };
    42
}

#[unsafe(no_mangle)]
pub unsafe fn vol_write_pair(p: *mut (u64, u64)) {
    unsafe {
        write_volatile(p, (10, 20));
        write_volatile(p, (30, 40));
    }
}

#[unsafe(no_mangle)]
pub unsafe fn vol_read_mem(p: *const [u64; 3]) -> u64 {
    let _ = unsafe { read_volatile(p) };
    42
}

#[unsafe(no_mangle)]
pub unsafe fn vol_write_mem(p: *mut [u64; 3]) {
    unsafe {
        write_volatile(p, [1, 2, 3]);
        write_volatile(p, [4, 5, 6]);
    }
}

#[unsafe(no_mangle)]
pub unsafe fn vol_read_large(p: *const [u8; 80]) -> u64 {
    let _ = unsafe { read_volatile(p) };
    42
}

#[unsafe(no_mangle)]
pub unsafe fn vol_write_large(p: *mut [u8; 80], v: &[u8; 80]) {
    unsafe { write_volatile(p, *v) };
}
"#,
            )
            .unwrap();
            let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
            let out = std::process::Command::new(&rustc)
                .env("FORGE_DUMP_MODULE", "1")
                .env("FORGE_EXPERIMENTAL_WINDOWS", "1")
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .args(["--crate-type=lib", "--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--emit=obj"])
                .arg(&rs)
                .arg("-o")
                .arg(&obj)
                .output()
                .unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "rustc failed:\n{stderr}");

            // Extract dumped module body and optimize at O3 so dead non-volatile
            // operations are eliminated just as in real builds.
            let banner = "; ===== module ";
            let ir = stderr
                .split_once(banner)
                .and_then(|(_, rest)| rest.split_once('\n'))
                .map(|(_, body)| body)
                .unwrap_or_else(|| panic!("missing module dump:\n{stderr}"));
            let mut m = forge_ir::parse::parse_module(ir).expect("dumped IR parses");
            forge::optimize_module(&mut m, forge::OptLevel::O3);

            let counts = |name: &str| {
                let id = m.decls.func_by_name(name).unwrap_or_else(|| panic!("missing {name}"));
                let f = m.bodies[id.index()].as_ref().unwrap();
                let (mut loads, mut stores) = (0usize, 0usize);
                for &b in &f.layout {
                    for &i in f.block_insts(b) {
                        match *f.inst(i) {
                            InstData::Load { flags, .. } if flags.contains(MemFlags::VOLATILE) => loads += 1,
                            InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE) => stores += 1,
                            _ => {}
                        }
                    }
                }
                (loads, stores)
            };

            assert_eq!(counts("vol_read_pair"), (2, 0));
            assert_eq!(counts("vol_write_pair"), (0, 4));
            assert_eq!(counts("vol_read_mem"), (3, 0));
            assert_eq!(counts("vol_write_mem"), (0, 6));
            let (l, s) = counts("vol_read_large");
            assert!(l >= 1 && s == 0, "vol_read_large: ({l}, {s})");
            let (l, s) = counts("vol_write_large");
            assert!(l == 0 && s >= 1, "vol_write_large: ({l}, {s})");
        }
    }
}
