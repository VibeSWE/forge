//! Values ([`CValue`]) and places ([`CPlace`]) during MIR lowering.
//!
//! A value is either held in SSA values (scalar / scalar pair layouts) or by
//! reference (pointer into memory). A place is either an SSA variable (or a
//! pair of them) for locals that are never address-taken, or memory.

use forge_ir::builder::Variable;
use forge_ir::{MemFlags, StackSlot, Type, UnaryOp, Value};
use rustc_abi::{Align, BackendRepr, FieldIdx, Size, VariantIdx};
use rustc_middle::ty::layout::TyAndLayout;
#[allow(unused_imports)]
use rustc_index::Idx;
use rustc_middle::ty::{self, Ty};
use rustc_target::spec::Arch;

use crate::base::FunctionCx;

#[derive(Copy, Clone, Debug)]
pub(crate) enum PointerBase {
    Addr(Value),
    Stack(StackSlot),
    Dangling(Align),
}

/// An address: base + constant byte offset.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Pointer {
    pub base: PointerBase,
    pub offset: i64,
    pub align: Align,
}

impl Pointer {
    pub fn new(addr: Value) -> Self {
        Pointer { base: PointerBase::Addr(addr), offset: 0, align: Align::ONE }
    }
    pub fn new_aligned(addr: Value, align: Align) -> Self {
        Pointer { base: PointerBase::Addr(addr), offset: 0, align }
    }
    pub fn stack_slot_aligned(ss: StackSlot, align: Align) -> Self {
        Pointer { base: PointerBase::Stack(ss), offset: 0, align }
    }
    pub fn dangling(align: Align) -> Self {
        Pointer { base: PointerBase::Dangling(align), offset: 0, align }
    }
    pub fn with_align(mut self, align: Align) -> Self {
        self.align = align;
        self
    }

    pub fn get_addr(self, fx: &mut FunctionCx<'_, '_, '_>) -> Value {
        match self.base {
            PointerBase::Addr(v) => fx.bcx.iadd_imm(v, self.offset),
            PointerBase::Stack(ss) => {
                if let Ok(off) = i32::try_from(self.offset) {
                    fx.bcx.stack_addr(ss, off)
                } else {
                    let a = fx.bcx.stack_addr(ss, 0);
                    fx.bcx.iadd_imm(a, self.offset)
                }
            }
            PointerBase::Dangling(align) => fx.bcx.iconst(fx.ptr_ty(), align.bytes() as i64 + self.offset),
        }
    }

    pub fn offset_i64(self, fx: &mut FunctionCx<'_, '_, '_>, extra: i64) -> Self {
        let align = self.align.restrict_for_offset(Size::from_bytes(extra.unsigned_abs()));
        match self.offset.checked_add(extra) {
            Some(o) if i32::try_from(o).is_ok() => Pointer { base: self.base, offset: o, align },
            _ => {
                let a = self.get_addr(fx);
                let a = fx.bcx.iadd_imm(a, extra);
                Pointer::new_aligned(a, align)
            }
        }
    }

    pub fn offset_value(self, fx: &mut FunctionCx<'_, '_, '_>, extra: Value) -> Self {
        match self.base {
            PointerBase::Addr(v) => {
                let a = fx.bcx.iadd(v, extra);
                Pointer { base: PointerBase::Addr(a), offset: self.offset, align: Align::ONE }
            }
            PointerBase::Stack(ss) => {
                let a = fx.bcx.stack_addr(ss, 0);
                let a = fx.bcx.iadd(a, extra);
                Pointer { base: PointerBase::Addr(a), offset: self.offset, align: Align::ONE }
            }
            PointerBase::Dangling(align) => {
                let a = fx.bcx.iconst(fx.ptr_ty(), align.bytes() as i64);
                let a = fx.bcx.iadd(a, extra);
                Pointer { base: PointerBase::Addr(a), offset: self.offset, align: Align::ONE }
            }
        }
    }

    fn addr_and_off(self, fx: &mut FunctionCx<'_, '_, '_>) -> (Value, i32, MemFlags) {
        match self.base {
            PointerBase::Addr(v) => match i32::try_from(self.offset) {
                Ok(o) => (v, o, MemFlags::NOTRAP),
                Err(_) => (fx.bcx.iadd_imm(v, self.offset), 0, MemFlags::NOTRAP),
            },
            PointerBase::Stack(ss) => {
                let a = fx.bcx.stack_addr(ss, 0);
                match i32::try_from(self.offset) {
                    Ok(o) => (a, o, MemFlags::NOTRAP.with(MemFlags::STACK)),
                    Err(_) => (fx.bcx.iadd_imm(a, self.offset), 0, MemFlags::NOTRAP.with(MemFlags::STACK)),
                }
            }
            PointerBase::Dangling(_) => (self.get_addr(fx), 0, MemFlags::NOTRAP),
        }
    }

    fn align_flags(self, ty: Type) -> MemFlags {
        let ab = self.align.bytes();
        let mut fl = MemFlags::default();
        if ab >= 16 {
            fl = fl.with(MemFlags::ALIGN16);
        }
        if ab >= u64::from(ty.bytes()) {
            fl = fl.with(MemFlags::ALIGNED);
        }
        fl
    }

    pub fn load(self, fx: &mut FunctionCx<'_, '_, '_>, ty: Type, flags: MemFlags) -> Value {
        let (a, o, f) = self.addr_and_off(fx);
        fx.bcx.load(ty, f.with(flags).with(self.align_flags(ty)), a, o)
    }

    pub fn store(self, fx: &mut FunctionCx<'_, '_, '_>, v: Value, flags: MemFlags) {
        let (a, o, f) = self.addr_and_off(fx);
        let ty = fx.bcx.ty(v);
        fx.bcx.store(f.with(flags).with(self.align_flags(ty)), v, a, o)
    }
}

#[derive(Copy, Clone, Debug)]
enum CValueInner {
    Ref(Pointer, Option<Value>),
    Scalar(Value),
    ScalarPair(Value, Value),
}

/// A read-only value.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CValue<'tcx>(CValueInner, TyAndLayout<'tcx>);

impl<'tcx> CValue<'tcx> {
    pub fn by_ref(ptr: Pointer, layout: TyAndLayout<'tcx>) -> Self {
        CValue(CValueInner::Ref(ptr, None), layout)
    }
    pub fn by_ref_unsized(ptr: Pointer, meta: Value, layout: TyAndLayout<'tcx>) -> Self {
        CValue(CValueInner::Ref(ptr, Some(meta)), layout)
    }
    pub fn by_val(v: Value, layout: TyAndLayout<'tcx>) -> Self {
        CValue(CValueInner::Scalar(v), layout)
    }
    pub fn by_val_pair(a: Value, b: Value, layout: TyAndLayout<'tcx>) -> Self {
        CValue(CValueInner::ScalarPair(a, b), layout)
    }
    pub fn zst(layout: TyAndLayout<'tcx>) -> Self {
        debug_assert!(layout.is_zst());
        CValue::by_ref(Pointer::dangling(crate::layout_align(layout)), layout)
    }
    #[inline]
    pub fn layout(&self) -> TyAndLayout<'tcx> {
        self.1
    }

    /// Reinterprets the value with another layout of the same size.
    pub fn transmute_layout(self, layout: TyAndLayout<'tcx>) -> Self {
        CValue(self.0, layout)
    }

    /// Ensures the value lives in memory and returns its address.
    pub fn force_stack(self, fx: &mut FunctionCx<'_, '_, 'tcx>) -> (Pointer, Option<Value>) {
        match self.0 {
            CValueInner::Ref(ptr, meta) => (ptr, meta),
            CValueInner::Scalar(_) | CValueInner::ScalarPair(..) => {
                let place = CPlace::new_stack_slot(fx, self.1);
                place.write_cvalue(fx, self);
                (place.to_ptr(), None)
            }
        }
    }

    pub fn try_to_ptr(self) -> Option<(Pointer, Option<Value>)> {
        match self.0 {
            CValueInner::Ref(p, m) => Some((p, m)),
            _ => None,
        }
    }

    pub fn try_scalar(self) -> Option<Value> {
        match self.0 {
            CValueInner::Scalar(v) => Some(v),
            _ => None,
        }
    }

    pub fn try_scalar_pair(self) -> Option<(Value, Value)> {
        match self.0 {
            CValueInner::ScalarPair(a, b) => Some((a, b)),
            _ => None,
        }
    }

    #[track_caller]
    pub fn load_scalar(self, fx: &mut FunctionCx<'_, '_, 'tcx>) -> Value {
        let layout = self.1;
        match self.0 {
            CValueInner::Scalar(v) => v,
            CValueInner::Ref(ptr, None) => {
                match layout.backend_repr {
                    BackendRepr::Scalar(s) => {
                        let ty = fx.scalar_ty(s);
                        let fl = fx.scalar_load_flags(s);
                        let v = ptr.load(fx, ty, fl);
                        fx.mark_nonnull(v, s)
                    }
                    BackendRepr::SimdVector { .. } => {
                        let ty = crate::simd::simd_copy_type(fx.tcx, layout);
                        ptr.load(fx, ty, MemFlags::default())
                    }
                    _ => bug(format_args!("load_scalar on non-scalar layout {:?}", layout.ty)),
                }
            }
            CValueInner::Ref(_, Some(_)) => bug(format_args!("load_scalar of unsized value")),
            CValueInner::ScalarPair(..) => bug(format_args!("load_scalar of a pair ({:?})", layout.ty)),
        }
    }

    #[track_caller]
    pub fn load_scalar_pair(self, fx: &mut FunctionCx<'_, '_, 'tcx>) -> (Value, Value) {
        let layout = self.1;
        match self.0 {
            CValueInner::ScalarPair(a, b) => (a, b),
            CValueInner::Ref(ptr, None) => {
                let BackendRepr::ScalarPair { a, b, b_offset } = layout.backend_repr else {
                    bug(format_args!("load_scalar_pair on non-pair layout {:?}", layout.ty))
                };
                let (ta, tb) = (fx.scalar_ty(a), fx.scalar_ty(b));
                let (fa, fb) = (fx.scalar_load_flags(a), fx.scalar_load_flags(b));
                let va = ptr.load(fx, ta, fa);
                let vb = ptr.offset_i64(fx, b_offset.bytes() as i64).load(fx, tb, fb);
                if fx.emit_nonnull
                    && ta == fx.ptr_ty()
                    && tb == fx.ptr_ty()
                    && matches!(fx.bcx.func.value_inst_data(va), Some(forge_ir::InstData::Load { .. }))
                    && matches!(fx.bcx.func.value_inst_data(vb), Some(forge_ir::InstData::Load { .. }))
                    && let Some(elem_bytes) = crate::abi::ro_slice_elem_bytes(fx.tcx, layout.ty)
                    && elem_bytes > 0
                {
                    fx.bcx.func.ro_slice_loads.push((va, vb, elem_bytes));
                }
                (fx.mark_nonnull(va, a), fx.mark_nonnull(vb, b))
            }
            _ => bug(format_args!("load_scalar_pair on {:?}", layout.ty)),
        }
    }

    pub fn value_field(self, fx: &mut FunctionCx<'_, '_, 'tcx>, field: FieldIdx) -> CValue<'tcx> {
        let layout = self.1;
        match self.0 {
            CValueInner::Scalar(v) => {
                let fl = layout.field(fx, field.index());
                if fl.is_zst() {
                    return CValue::zst(fl);
                }
                match fx.scalar_projection(layout, fl, layout.fields.offset(field.index())) {
                    Some(0) => CValue::by_val(fx.transmute_scalar(v, fl), fl),
                    _ => {
                        let (ptr, _) = self.force_stack(fx);
                        CValue::by_ref(ptr.offset_i64(fx, layout.fields.offset(field.index()).bytes() as i64), fl)
                    }
                }
            }
            CValueInner::ScalarPair(a, b) => {
                let fl = layout.field(fx, field.index());
                if fl.is_zst() {
                    return CValue::zst(fl);
                }
                match fx.scalar_projection(layout, fl, layout.fields.offset(field.index())) {
                    Some(0) => CValue::by_val(fx.transmute_scalar(a, fl), fl),
                    Some(1) => CValue::by_val(fx.transmute_scalar(b, fl), fl),
                    Some(2) => self.transmute_layout(fl),
                    _ => {
                        let (ptr, _) = self.force_stack(fx);
                        CValue::by_ref(ptr.offset_i64(fx, layout.fields.offset(field.index()).bytes() as i64), fl)
                    }
                }
            }
            CValueInner::Ref(ptr, None) => {
                let (fptr, fl) = codegen_field(fx, ptr, None, layout, field);
                CValue::by_ref(fptr, fl)
            }
            CValueInner::Ref(_, Some(_)) => bug(format_args!("value_field of unsized by-ref value")),
        }
    }

    /// Integer/bool/char/float/pointer constant.
    pub fn const_val(fx: &mut FunctionCx<'_, '_, 'tcx>, layout: TyAndLayout<'tcx>, bits: u128) -> Self {
        let v = fx.const_scalar_value(layout, bits);
        CValue::by_val(v, layout)
    }
}

#[derive(Copy, Clone, Debug)]
enum CPlaceInner {
    Var(Variable),
    VarPair(Variable, Variable),
    Addr(Pointer, Option<Value>),
}

/// A place that can be read from and written to.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CPlace<'tcx> {
    inner: CPlaceInner,
    layout: TyAndLayout<'tcx>,
}

impl<'tcx> CPlace<'tcx> {
    #[inline]
    pub fn layout(&self) -> TyAndLayout<'tcx> {
        self.layout
    }

    pub fn new_stack_slot(fx: &mut FunctionCx<'_, '_, 'tcx>, layout: TyAndLayout<'tcx>) -> Self {
        assert!(layout.is_sized());
        if layout.size.bytes() == 0 {
            return CPlace { inner: CPlaceInner::Addr(Pointer::dangling(crate::layout_align(layout)), None), layout };
        }
        if layout.size.bytes() > u32::MAX as u64 {
            fx.tcx.dcx().fatal(format!("values of type {} are too big to store on the stack", layout.ty));
        }
        let ptr = fx.create_stack_slot(layout.size.bytes() as u32, layout.align.bytes() as u32);
        CPlace { inner: CPlaceInner::Addr(ptr, None), layout }
    }

    pub fn new_var(fx: &mut FunctionCx<'_, '_, 'tcx>, layout: TyAndLayout<'tcx>) -> Self {
        let BackendRepr::Scalar(s) = layout.backend_repr else { bug(format_args!("new_var on non-scalar")) };
        let ty = fx.scalar_ty(s);
        let var = fx.bcx.declare_var(ty);
        CPlace { inner: CPlaceInner::Var(var), layout }
    }

    pub fn new_var_pair(fx: &mut FunctionCx<'_, '_, 'tcx>, layout: TyAndLayout<'tcx>) -> Self {
        let BackendRepr::ScalarPair { a, b, .. } = layout.backend_repr else {
            bug(format_args!("new_var_pair on non-pair"))
        };
        let (ta, tb) = (fx.scalar_ty(a), fx.scalar_ty(b));
        let va = fx.bcx.declare_var(ta);
        let vb = fx.bcx.declare_var(tb);
        CPlace { inner: CPlaceInner::VarPair(va, vb), layout }
    }

    pub fn for_ptr(ptr: Pointer, layout: TyAndLayout<'tcx>) -> Self {
        CPlace { inner: CPlaceInner::Addr(ptr, None), layout }
    }

    pub fn for_ptr_with_extra(ptr: Pointer, extra: Value, layout: TyAndLayout<'tcx>) -> Self {
        CPlace { inner: CPlaceInner::Addr(ptr, Some(extra)), layout }
    }

    pub fn to_cvalue(self, fx: &mut FunctionCx<'_, '_, 'tcx>) -> CValue<'tcx> {
        match self.inner {
            CPlaceInner::Var(var) => CValue::by_val(fx.bcx.use_var(var), self.layout),
            CPlaceInner::VarPair(a, b) => {
                let va = fx.bcx.use_var(a);
                let vb = fx.bcx.use_var(b);
                CValue::by_val_pair(va, vb, self.layout)
            }
            CPlaceInner::Addr(ptr, None) => CValue::by_ref(ptr, self.layout),
            CPlaceInner::Addr(ptr, Some(meta)) => CValue::by_ref_unsized(ptr, meta, self.layout),
        }
    }

    #[track_caller]
    pub fn to_ptr(self) -> Pointer {
        match self.inner {
            CPlaceInner::Addr(ptr, None) => ptr,
            _ => bug(format_args!("expected sized memory place, found {:?}", self.inner)),
        }
    }

    #[track_caller]
    pub fn to_ptr_unsized(self) -> (Pointer, Value) {
        match self.inner {
            CPlaceInner::Addr(ptr, Some(m)) => (ptr, m),
            _ => bug(format_args!("expected unsized place")),
        }
    }

    pub fn try_to_ptr(self) -> Option<Pointer> {
        match self.inner {
            CPlaceInner::Addr(ptr, None) => Some(ptr),
            _ => None,
        }
    }

    pub fn place_transmute_type(self, fx: &FunctionCx<'_, '_, 'tcx>, ty: Ty<'tcx>) -> Self {
        CPlace { inner: self.inner, layout: fx.layout_of(ty) }
    }

    pub fn write_cvalue(self, fx: &mut FunctionCx<'_, '_, 'tcx>, from: CValue<'tcx>) {
        self.write_cvalue_maybe_transmute(fx, from)
    }

    pub fn write_cvalue_transmute(self, fx: &mut FunctionCx<'_, '_, 'tcx>, from: CValue<'tcx>) {
        self.write_cvalue_maybe_transmute(fx, from)
    }

    fn write_cvalue_maybe_transmute(self, fx: &mut FunctionCx<'_, '_, 'tcx>, from: CValue<'tcx>) {
        let dst_layout = self.layout;
        if dst_layout.size != from.1.size {
            bug(format_args!("write_cvalue size mismatch: {:?} <- {:?}", dst_layout.ty, from.1.ty));
        }
        match self.inner {
            CPlaceInner::Var(var) => {
                let ty = fx.bcx.var_type(var);
                let dl = &fx.tcx.data_layout;
                let data = match (from.0, from.1.backend_repr) {
                    (CValueInner::Scalar(v), _) if fx.bcx.ty(v).bits() == ty.bits() => v,
                    (_, BackendRepr::Scalar(s)) if s.size(dl).bits() as u32 == ty.bits() => from.load_scalar(fx),
                    _ => {
                        let (ptr, _) = from.force_stack(fx);
                        CValue::by_ref(ptr, dst_layout).load_scalar(fx)
                    }
                };
                let data = fx.bitcast_to(data, ty);
                fx.bcx.def_var(var, data);
            }
            CPlaceInner::VarPair(va, vb) => {
                let (ta, tb) = (fx.bcx.var_type(va), fx.bcx.var_type(vb));
                let dl = &fx.tcx.data_layout;
                let dst_b_off = match dst_layout.backend_repr {
                    BackendRepr::ScalarPair { b_offset, .. } => Some(b_offset),
                    _ => None,
                };
                let (a, b) = match (from.0, from.1.backend_repr) {
                    (CValueInner::ScalarPair(a, b), BackendRepr::ScalarPair { b_offset, .. })
                        if Some(b_offset) == dst_b_off
                            && fx.bcx.ty(a).bits() == ta.bits()
                            && fx.bcx.ty(b).bits() == tb.bits() =>
                    {
                        (a, b)
                    }
                    (_, BackendRepr::ScalarPair { a, b, b_offset })
                        if Some(b_offset) == dst_b_off
                            && a.size(dl).bits() as u32 == ta.bits()
                            && b.size(dl).bits() as u32 == tb.bits() =>
                    {
                        from.load_scalar_pair(fx)
                    }
                    _ => {
                        let (ptr, _) = from.force_stack(fx);
                        CValue::by_ref(ptr, dst_layout).load_scalar_pair(fx)
                    }
                };
                let a = fx.bitcast_to(a, ta);
                let b = fx.bitcast_to(b, tb);
                fx.bcx.def_var(va, a);
                fx.bcx.def_var(vb, b);
            }
            CPlaceInner::Addr(_, Some(_)) => bug(format_args!("can't write to unsized place")),
            CPlaceInner::Addr(to_ptr, None) => {
                if dst_layout.size == Size::ZERO {
                    return;
                }
                match from.0 {
                    CValueInner::Scalar(v) => to_ptr.store(fx, v, MemFlags::default()),
                    CValueInner::ScalarPair(a, b) => {
                        let b_off = match from.1.backend_repr {
                            BackendRepr::ScalarPair { b_offset, .. } => b_offset,
                            _ => match dst_layout.backend_repr {
                                BackendRepr::ScalarPair { b_offset, .. } => b_offset,
                                _ => bug(format_args!("pair value without pair layout")),
                            },
                        };
                        to_ptr.store(fx, a, MemFlags::default());
                        to_ptr.offset_i64(fx, b_off.bytes() as i64).store(fx, b, MemFlags::default());
                    }
                    CValueInner::Ref(from_ptr, None) => {
                        match from.1.backend_repr {
                            BackendRepr::Scalar(_) => {
                                let v = from.load_scalar(fx);
                                to_ptr.store(fx, v, MemFlags::default());
                                return;
                            }
                            // SIMD vectors move as one register (`v128` / `v256` / `f64` / `i32` / `i16` / `i8`) so their
                            // stack slots see uniform accesses and SROA can promote them.
                            // On `wasm32` without `simd128`, 16-byte vectors fall through to
                            // scalar `emit_memcpy` so no `v128` (`0xfd`) instructions are emitted.
                            // On x86-64 without AVX (or with `FORGE_NO_V256=1`), 32-byte vectors
                            // fall through to `emit_memcpy` so no `v256` instructions are emitted;
                            // 64-byte ones likewise without AVX512F (or with `FORGE_NO_V512=1`).
                            BackendRepr::SimdVector { .. } if simd_vector_copy_ok(fx, dst_layout.size.bytes()) => {
                                let v = from.load_scalar(fx);
                                to_ptr.store(fx, v, MemFlags::default());
                                return;
                            }
                            _ if matches!(dst_layout.backend_repr, BackendRepr::SimdVector { .. })
                                && simd_vector_copy_ok(fx, dst_layout.size.bytes()) =>
                            {
                                let ty = crate::simd::simd_copy_type(fx.tcx, dst_layout);
                                let v = from_ptr.load(fx, ty, MemFlags::default());
                                to_ptr.store(fx, v, MemFlags::default());
                                return;
                            }
                            BackendRepr::ScalarPair { b_offset, .. } => {
                                let (a, b) = from.load_scalar_pair(fx);
                                to_ptr.store(fx, a, MemFlags::default());
                                to_ptr.offset_i64(fx, b_offset.bytes() as i64).store(fx, b, MemFlags::default());
                                return;
                            }
                            _ => {}
                        }
                        let align = dst_layout.align.bytes().min(from.1.align.bytes());
                        fx.emit_memcpy(to_ptr, from_ptr, dst_layout.size.bytes(), align);
                    }
                    CValueInner::Ref(_, Some(_)) => bug(format_args!("write of unsized by-ref value")),
                }
            }
        }
    }

    pub fn place_field(self, fx: &mut FunctionCx<'_, '_, 'tcx>, field: FieldIdx) -> CPlace<'tcx> {
        let layout = self.layout;
        match self.inner {
            CPlaceInner::Var(var) => {
                let fl = layout.field(fx, field.index());
                if fl.is_zst() {
                    return CPlace::for_ptr(Pointer::dangling(crate::layout_align(fl)), fl);
                }
                match fx.scalar_projection(layout, fl, layout.fields.offset(field.index())) {
                    Some(0) => CPlace { inner: CPlaceInner::Var(var), layout: fl },
                    _ => bug(format_args!("invalid field projection of SSA var {:?}.{:?}", layout.ty, field)),
                }
            }
            CPlaceInner::VarPair(a, b) => {
                let fl = layout.field(fx, field.index());
                if fl.is_zst() {
                    return CPlace::for_ptr(Pointer::dangling(crate::layout_align(fl)), fl);
                }
                match fx.scalar_projection(layout, fl, layout.fields.offset(field.index())) {
                    Some(0) => CPlace { inner: CPlaceInner::Var(a), layout: fl },
                    Some(1) => CPlace { inner: CPlaceInner::Var(b), layout: fl },
                    Some(2) => CPlace { inner: self.inner, layout: fl },
                    _ => bug(format_args!("invalid field projection of SSA pair {:?}.{:?}", layout.ty, field)),
                }
            }
            CPlaceInner::Addr(base, extra) => {
                let (fptr, fl) = codegen_field(fx, base, extra, layout, field);
                if fl.is_unsized() && fx.type_has_metadata(fl.ty) {
                    CPlace::for_ptr_with_extra(fptr, extra.unwrap(), fl)
                } else {
                    CPlace::for_ptr(fptr, fl)
                }
            }
        }
    }

    fn indexed_base(self, fx: &FunctionCx<'_, '_, 'tcx>) -> (TyAndLayout<'tcx>, Pointer) {
        match self.layout.ty.kind() {
            ty::Array(elem_ty, _) => (fx.layout_of(*elem_ty), self.to_ptr()),
            ty::Slice(elem_ty) => (fx.layout_of(*elem_ty), self.to_ptr_unsized().0),
            ty::Str => (fx.layout_of(fx.tcx.types.u8), self.to_ptr_unsized().0),
            _ => bug(format_args!("place_index on {:?}", self.layout.ty)),
        }
    }

    pub fn place_constant_index(self, fx: &mut FunctionCx<'_, '_, 'tcx>, index: u64) -> CPlace<'tcx> {
        let (elem_layout, ptr) = self.indexed_base(fx);
        let offset = index.wrapping_mul(elem_layout.size.bytes());
        CPlace::for_ptr(ptr.offset_i64(fx, offset as i64), elem_layout)
    }

    pub fn place_index(self, fx: &mut FunctionCx<'_, '_, 'tcx>, index: Value) -> CPlace<'tcx> {
        if let Some(c) = fx.bcx.func.iconst_value(index) {
            return self.place_constant_index(fx, c as u64);
        }
        let (elem_layout, ptr) = self.indexed_base(fx);
        let size = elem_layout.size.bytes() as i64;
        if size == 0 {
            // A reference to a ZST element still observes the base address.
            return CPlace::for_ptr(ptr, elem_layout);
        }
        let off = fx.bcx.imul_imm(index, size);
        let align = ptr.align.restrict_for_offset(elem_layout.size);
        CPlace::for_ptr(ptr.offset_value(fx, off).with_align(align), elem_layout)
    }

    pub fn place_deref(self, fx: &mut FunctionCx<'_, '_, 'tcx>) -> CPlace<'tcx> {
        let inner_layout = fx.layout_of(self.layout.ty.builtin_deref(true).unwrap());
        if inner_layout.is_unsized() && fx.type_has_metadata(inner_layout.ty) {
            let (addr, extra) = self.to_cvalue(fx).load_scalar_pair(fx);
            let align = match inner_layout.ty.kind() {
                ty::Slice(elem) => crate::layout_align(fx.layout_of(*elem)),
                _ => Align::ONE,
            };
            CPlace::for_ptr_with_extra(Pointer::new_aligned(addr, align), extra, inner_layout)
        } else {
            let addr = self.to_cvalue(fx).load_scalar(fx);
            CPlace::for_ptr(Pointer::new_aligned(addr, crate::layout_align(inner_layout)), inner_layout)
        }
    }

    pub fn place_ref(self, fx: &mut FunctionCx<'_, '_, 'tcx>, layout: TyAndLayout<'tcx>) -> CValue<'tcx> {
        let v = if self.layout.is_unsized() && fx.type_has_metadata(self.layout.ty) {
            let (ptr, extra) = self.to_ptr_unsized();
            CValue::by_val_pair(ptr.get_addr(fx), extra, layout)
        } else {
            CValue::by_val(self.to_ptr().get_addr(fx), layout)
        };
        // `&place` is never null.
        fx.mark_value(v)
    }

    pub fn downcast_variant(self, fx: &FunctionCx<'_, '_, 'tcx>, variant: VariantIdx) -> Self {
        let layout = self.layout.for_variant(fx, variant);
        CPlace { inner: self.inner, layout }
    }
}

/// Address and layout of a field of a memory value.
pub(crate) fn codegen_field<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    base: Pointer,
    extra: Option<Value>,
    layout: TyAndLayout<'tcx>,
    field: FieldIdx,
) -> (Pointer, TyAndLayout<'tcx>) {
    let field_offset = layout.fields.offset(field.index());
    let field_layout = layout.field(&*fx, field.index());
    // An alignment known here, or offset 0, which any alignment leaves alone
    // (the field of a newtype of an extern type, whose alignment nobody knows).
    if field_layout.is_sized() || matches!(field_layout.ty.kind(), ty::Slice(..) | ty::Str) || field_offset.bytes() == 0 {
        return (base.offset_i64(fx, field_offset.bytes() as i64), field_layout);
    }
    // Unsized tail (dyn Trait): align the offset dynamically.
    let unaligned_offset = field_offset.bytes();
    let (_, mut unsized_align) = crate::base::size_and_align_of(fx, field_layout, extra);
    let ptr = fx.ptr_ty();
    if let ty::Adt(def, _) = layout.ty.kind()
        && let Some(packed) = def.repr().pack
    {
        let packed = fx.bcx.iconst(ptr, packed.bytes() as i64);
        let cmp = fx.bcx.icmp(forge_ir::IntCC::Ult, unsized_align, packed);
        unsized_align = fx.bcx.select(cmp, unsized_align, packed);
    }
    let one = fx.bcx.iconst(ptr, 1);
    let align_sub_1 = fx.bcx.isub(unsized_align, one);
    let and_lhs = fx.bcx.iadd_imm(align_sub_1, unaligned_offset as i64);
    let zero = fx.bcx.iconst(ptr, 0);
    let and_rhs = fx.bcx.isub(zero, unsized_align);
    let offset = fx.bcx.band(and_lhs, and_rhs);
    (base.offset_value(fx, offset), field_layout)
}

#[track_caller]
pub(crate) fn bug(args: std::fmt::Arguments<'_>) -> ! {
    panic!("rustc_codegen_forge internal error: {}", args)
}

impl<'tcx> FunctionCx<'_, '_, 'tcx> {
    /// Converts `v` to IR type `ty` of the same size (bitcast for int<->float).
    pub fn bitcast_to(&mut self, v: Value, ty: Type) -> Value {
        let from = self.bcx.ty(v);
        if from == ty {
            return v;
        }
        assert_eq!(from.bits(), ty.bits(), "bitcast between differently sized types {from} -> {ty}");
        if from.is_float() != ty.is_float() || from.is_vector() != ty.is_vector() {
            self.bcx.unary(UnaryOp::Bitcast, ty, v)
        } else {
            v
        }
    }

    /// Reinterprets a scalar as the scalar type of `layout` (same size).
    pub fn transmute_scalar(&mut self, v: Value, layout: TyAndLayout<'tcx>) -> Value {
        match layout.backend_repr {
            BackendRepr::Scalar(s) => {
                let ty = self.scalar_ty(s);
                self.bitcast_to(v, ty)
            }
            _ => v,
        }
    }
}

#[inline]
fn allow_simd_vector_copy(
    is_wasm32: bool,
    module_wasm_simd: bool,
    fn_has_simd128: bool,
    fn_has_v256: bool,
    fn_has_v512: bool,
    size_bytes: u64,
) -> bool {
    match size_bytes {
        1 | 2 | 4 | 8 => true,
        16 => !is_wasm32 || module_wasm_simd || fn_has_simd128,
        32 => fn_has_v256,
        64 => fn_has_v512,
        _ => false,
    }
}

pub(crate) fn simd_vector_copy_ok(fx: &FunctionCx<'_, '_, '_>, size_bytes: u64) -> bool {
    allow_simd_vector_copy(
        fx.tcx.sess.target.arch == Arch::Wasm32,
        fx.mcx.module.decls.wasm_simd(),
        fx.tcx.asm_target_features(fx.instance.def_id()).iter().any(|f| f.as_str() == "simd128"),
        crate::simd::v256_enabled(fx),
        crate::simd::v512_enabled(fx),
        size_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::allow_simd_vector_copy;

    #[test]
    fn simd_vector_copy_respects_wasm32_simd128() {
        // 1-, 2-, 4-, and 8-byte SIMD vectors use scalar carriers (`i8`/`i16`/`i32`/`f64`)
        // and are always safe on wasm32.
        for size in [1, 2, 4, 8] {
            assert!(allow_simd_vector_copy(true, false, false, false, false, size));
            assert!(allow_simd_vector_copy(false, false, false, false, false, size));
        }

        // 16-byte SIMD vectors require `simd128` on wasm32 (either module-wide
        // via `-Ctarget-feature=+simd128` or per-function via `#[target_feature]`).
        assert!(!allow_simd_vector_copy(true, false, false, false, false, 16));
        assert!(allow_simd_vector_copy(true, true, false, false, false, 16));
        assert!(allow_simd_vector_copy(true, false, true, false, false, 16));
        assert!(allow_simd_vector_copy(true, true, true, false, false, 16));

        // Non-wasm32 targets always allow 16-byte single-register copies.
        assert!(allow_simd_vector_copy(false, false, false, false, false, 16));

        // 32-byte SIMD vectors require `fn_has_v256` (x86-64 with AVX enabled and V256 allowed).
        assert!(!allow_simd_vector_copy(false, false, false, false, false, 32));
        assert!(allow_simd_vector_copy(false, false, false, true, false, 32));

        // 64-byte SIMD vectors require `fn_has_v512` (x86-64 with AVX512F enabled and V512 allowed).
        assert!(!allow_simd_vector_copy(false, false, false, true, false, 64));
        assert!(allow_simd_vector_copy(false, false, false, true, true, 64));
        assert!(!allow_simd_vector_copy(false, false, false, false, true, 32));

        // Other vector widths always fall back to `emit_memcpy`.
        for size in [0, 48, 128] {
            assert!(!allow_simd_vector_copy(false, true, true, true, true, size));
            assert!(!allow_simd_vector_copy(true, true, true, false, false, size));
        }
    }
}
