//! Calling convention: rustc `FnAbi` -> Forge signatures, function prelude,
//! calls, returns and drops.

use forge_ir::{AbiParam, ArgExt, Block, IntCC, MemFlags, Signature, Symbol as IrSym, Type, Value, VecShape};
use rustc_abi::{BackendRepr, CanonAbi, ExternAbi, FieldIdx, Float, Primitive, Reg, RegKind, Scalar, Size};
use rustc_index::IndexVec;
use rustc_middle::mir::{self, BasicBlock, Local, Operand, Place, RETURN_PLACE, StatementKind};
use rustc_middle::ty::layout::{FnAbiOf, HasTypingEnv, TyAndLayout};
use rustc_index::Idx;
use rustc_middle::ty::{self, Instance, InstanceKind, ShimKind, Ty, TyCtxt};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_span::Spanned;
#[cfg(forge_rustc_1_100)]
use rustc_target::callconv::{ArgAbi, ArgAttribute, ArgAttributes, ArgExtension, CastTarget, FnAbi, IndirectMode, PassMode};
#[cfg(not(forge_rustc_1_100))]
use rustc_target::callconv::{ArgAbi, ArgAttribute, ArgAttributes, ArgExtension, CastTarget, FnAbi, PassMode};
use smallvec::{SmallVec, smallvec};

use crate::base::{FunctionCx, LocalInfo, codegen_operand, codegen_place, ptr_ty, scalar_to_ir};
use crate::place::{CPlace, CValue, Pointer, bug};

fn reg_type(reg: Reg) -> Type {
    match (reg.kind, reg.size.bytes()) {
        (RegKind::Integer, 1) => Type::I8,
        (RegKind::Integer, 2) => Type::I16,
        (RegKind::Integer, 3..=4) => Type::I32,
        (RegKind::Integer, 5..=8) => Type::I64,
        (RegKind::Integer, 9..=16) => Type::I128,
        (RegKind::Float, 2) | (RegKind::Vector { .. }, 2) => Type::F16,
        (RegKind::Float, 4) | (RegKind::Vector { .. }, 4) => Type::F32,
        // Short vector members use the same FP-register carriers as a
        // standalone SIMD argument. No floating-point conversion takes place.
        (RegKind::Float, 8) | (RegKind::Vector { .. }, 8) => Type::F64,
        (RegKind::Float, 16) | (RegKind::Vector { .. }, 16) => Type::V128,
        (RegKind::Float, 32) | (RegKind::Vector { .. }, 32) => Type::V256,
        (RegKind::Float, 64) | (RegKind::Vector { .. }, 64) => Type::V512,
        _ => panic!("rustc_codegen_forge: unsupported ABI register {reg:?}"),
    }
}

fn ext_of(attrs: ArgAttributes) -> ArgExt {
    match attrs.arg_ext {
        ArgExtension::None => ArgExt::None,
        ArgExtension::Zext => ArgExt::Zext,
        ArgExtension::Sext => ArgExt::Sext,
    }
}

/// An ABI `bool` lane is an `i1`: only bit 0 is defined, the rest of the
/// register is unspecified (a callee may leave any value there). Forge
/// carries the lane as an `i8`, so mask it back to the two valid values.
fn abi_bool(fx: &mut FunctionCx<'_, '_, '_>, v: Value, scalar: Scalar) -> Value {
    if scalar.is_bool() {
        fx.bcx.band_imm(v, 1)
    } else {
        v
    }
}

/// `(offset, type)` of each register a cast value is split into.
fn cast_target_to_params(cast: &CastTarget) -> SmallVec<[(Size, Type); 4]> {
    if let Some(offset_from_start) = cast.rest_offset {
        assert_eq!(cast.prefix.len(), 1);
        let first = reg_type(cast.prefix[0]);
        let second = reg_type(cast.rest.unit);
        return smallvec![(Size::ZERO, first), (offset_from_start, second)];
    }
    let (rest_count, rem_bytes) = if cast.rest.unit.size.bytes() == 0 {
        (0, 0)
    } else {
        (cast.rest.total.bytes() / cast.rest.unit.size.bytes(), cast.rest.total.bytes() % cast.rest.unit.size.bytes())
    };
    let mut res = SmallVec::new();
    let mut offset = Size::ZERO;
    let units = cast.prefix.iter().copied().chain((0..rest_count).map(|_| cast.rest.unit));
    for reg in units {
        let ty = reg_type(reg);
        res.push((offset, ty));
        offset += Size::from_bytes(ty.bytes());
    }
    if rem_bytes != 0 {
        assert_eq!(cast.rest.unit.kind, RegKind::Integer);
        res.push((offset, reg_type(Reg { kind: RegKind::Integer, size: Size::from_bytes(rem_bytes) })));
    }
    res
}

pub(crate) fn arg_param_count(mode: &PassMode) -> usize {
    match mode {
        PassMode::Ignore => 0,
        #[cfg(forge_rustc_1_101)]
        PassMode::Direct(_) | PassMode::Indirect { .. } => 1,
        #[cfg(forge_rustc_1_101)]
        PassMode::Pair(..) | PassMode::IndirectUnsized { .. } => 2,
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Direct(_) | PassMode::Indirect { meta_attrs: None, .. } => 1,
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Pair(..) | PassMode::Indirect { meta_attrs: Some(_), .. } => 2,
        #[cfg(forge_rustc_1_100)]
        PassMode::Cast { cast, pad_i32_count } => *pad_i32_count as usize + cast_target_to_params(cast).len(),
        #[cfg(not(forge_rustc_1_100))]
        PassMode::Cast { cast, pad_i32 } => usize::from(*pad_i32) + cast_target_to_params(cast).len(),
    }
}

#[cfg(test)]
#[test]
fn cast_arguments_keep_padding_and_register_offsets() {
    use rustc_target::callconv::Uniform;
    let cases = [
        (CastTarget::from(Uniform::new(Reg::i64(), Size::from_bytes(19))), vec![(0, Type::I64), (8, Type::I64), (16, Type::I32)]),
        (CastTarget::offset_pair(Reg::i32(), Size::from_bytes(16), Reg::f64()), vec![(0, Type::I32), (16, Type::F64)]),
    ];
    for (cast, expected) in cases {
        let parts: Vec<_> = cast_target_to_params(&cast).iter().map(|(offset, ty)| (offset.bytes(), *ty)).collect();
        assert_eq!(parts, expected);
        #[cfg(forge_rustc_1_100)]
        let (mode, pad_count) = (PassMode::Cast { cast: Box::new(cast), pad_i32_count: 2 }, 2);
        #[cfg(not(forge_rustc_1_100))]
        let (mode, pad_count) = (PassMode::Cast { cast: Box::new(cast), pad_i32: true }, 1);
        assert_eq!(arg_param_count(&mode), pad_count + expected.len());
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SimdElemKind {
    Int,
    F16,
    F32,
    Other,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DirectSimdPlan {
    /// Pass/return as a single IR value of the exact layout size.
    Direct(Type),
    /// AArch64: pass/return in a 64-bit `d` register (`Type::F64`, 8-byte stack
    /// slot on Darwin, Linux, and Windows), with `count` lanes of `elem_bytes`
    /// zero-extended to `lane_stride`-byte lanes.
    AArch64D64 { count: u8, elem_bytes: u8, lane_stride: u8 },
    /// x86-64 (SysV and Win64) and wasm32 (`+simd128`): pass/return in a `v128`
    /// carrier with `packed_bytes` (`1`, `2`, or `4`) packed in the low bytes.
    V128Packed { packed_bytes: u8 },
    /// `<3 x i8>` / `<3 x u8>`: scalarized to 3 `i32` GPR parameters/returns
    /// (matching LLVM on AArch64 Darwin/Linux/Windows and x86-64 SysV/Win64).
    SplitI8x3,
}

impl DirectSimdPlan {
    fn param_count(self) -> usize {
        match self {
            DirectSimdPlan::SplitI8x3 => 3,
            _ => 1,
        }
    }

    fn abi_params(self) -> SmallVec<[AbiParam; 4]> {
        match self {
            DirectSimdPlan::Direct(ty) => smallvec![AbiParam::new(ty)],
            DirectSimdPlan::AArch64D64 { .. } => smallvec![AbiParam::new(Type::F64)],
            DirectSimdPlan::V128Packed { .. } => smallvec![AbiParam::new(Type::V128)],
            DirectSimdPlan::SplitI8x3 => {
                smallvec![AbiParam::new(Type::I32), AbiParam::new(Type::I32), AbiParam::new(Type::I32)]
            }
        }
    }
}

fn direct_simd_plan_for_shape(
    arch: &rustc_target::spec::Arch,
    wasm_simd: bool,
    size_bytes: u64,
    count: u64,
    elem_kind: SimdElemKind,
    elem_bytes: u64,
) -> Option<DirectSimdPlan> {
    use rustc_target::spec::Arch;
    match size_bytes {
        8 => return Some(DirectSimdPlan::Direct(Type::F64)),
        16 => return Some(DirectSimdPlan::Direct(Type::V128)),
        32 if matches!(arch, Arch::X86_64) => return Some(DirectSimdPlan::Direct(Type::V256)),
        // `__m512` in `zmm` (SysV) or by reference (Win64), which the
        // backend decides; a function without `avx512f` is its error.
        64 if matches!(arch, Arch::X86_64) => return Some(DirectSimdPlan::Direct(Type::V512)),
        n if n >= 8 => return None,
        _ => {}
    }
    match arch {
        Arch::AArch64 => match (count, elem_kind, elem_bytes, size_bytes) {
            (1, SimdElemKind::Int, 1, 1) => Some(DirectSimdPlan::AArch64D64 { count: 1, elem_bytes: 1, lane_stride: 8 }),
            (1, SimdElemKind::Int, 2, 2) => Some(DirectSimdPlan::AArch64D64 { count: 1, elem_bytes: 2, lane_stride: 8 }),
            (1, SimdElemKind::Int | SimdElemKind::F32, 4, 4) => {
                Some(DirectSimdPlan::AArch64D64 { count: 1, elem_bytes: 4, lane_stride: 8 })
            }
            (1, SimdElemKind::F16, 2, 2) => Some(DirectSimdPlan::Direct(Type::F16)),
            // `<2 x half>` is widened to `v4f16` (low 32 bits packed in a `d` reg).
            (2, SimdElemKind::F16, 2, 4) => {
                Some(DirectSimdPlan::AArch64D64 { count: 1, elem_bytes: 4, lane_stride: 8 })
            }
            (2, SimdElemKind::Int, 1, 2) => Some(DirectSimdPlan::AArch64D64 { count: 2, elem_bytes: 1, lane_stride: 4 }),
            (2, SimdElemKind::Int, 2, 4) => Some(DirectSimdPlan::AArch64D64 { count: 2, elem_bytes: 2, lane_stride: 4 }),
            (4, SimdElemKind::Int, 1, 4) => Some(DirectSimdPlan::AArch64D64 { count: 4, elem_bytes: 1, lane_stride: 2 }),
            (3, SimdElemKind::Int, 1, 4) => Some(DirectSimdPlan::SplitI8x3),
            _ => None,
        },
        Arch::X86_64 => match (count, elem_kind, elem_bytes, size_bytes) {
            (1, SimdElemKind::Int, 1, 1) => Some(DirectSimdPlan::Direct(Type::I8)),
            (1, SimdElemKind::Int, 2, 2) => Some(DirectSimdPlan::Direct(Type::I16)),
            (1, SimdElemKind::Int, 4, 4) => Some(DirectSimdPlan::Direct(Type::I32)),
            (1, SimdElemKind::F32, 4, 4) => Some(DirectSimdPlan::Direct(Type::F32)),
            (1, SimdElemKind::F16, 2, 2) | (2, SimdElemKind::Int, 1, 2) => {
                Some(DirectSimdPlan::V128Packed { packed_bytes: 2 })
            }
            (2, SimdElemKind::F16, 2, 4) | (4, SimdElemKind::Int, 1, 4) | (2, SimdElemKind::Int, 2, 4) => {
                Some(DirectSimdPlan::V128Packed { packed_bytes: 4 })
            }
            (3, SimdElemKind::Int, 1, 4) => Some(DirectSimdPlan::SplitI8x3),
            _ => None,
        },
        Arch::Wasm32 if wasm_simd => match (count, elem_kind, elem_bytes, size_bytes) {
            (1, SimdElemKind::F16, 2, 2) => Some(DirectSimdPlan::Direct(Type::F16)),
            (1, SimdElemKind::Int, 1, 1) => Some(DirectSimdPlan::V128Packed { packed_bytes: 1 }),
            (2, SimdElemKind::Int, 1, 2) | (1, SimdElemKind::Int, 2, 2) => {
                Some(DirectSimdPlan::V128Packed { packed_bytes: 2 })
            }
            (4, SimdElemKind::Int, 1, 4)
            | (2, SimdElemKind::Int, 2, 4)
            | (1, SimdElemKind::Int | SimdElemKind::F32, 4, 4) => Some(DirectSimdPlan::V128Packed { packed_bytes: 4 }),
            _ => None,
        },
        _ => None,
    }
}

fn direct_simd_plan<'tcx>(tcx: TyCtxt<'tcx>, layout: TyAndLayout<'tcx>) -> DirectSimdPlan {
    let BackendRepr::SimdVector { element, count } = layout.backend_repr else {
        bug(format_args!("direct_simd_plan on non-SIMD layout {:?}", layout.ty));
    };
    let count = count.as_u64();
    let elem_kind = match element.primitive() {
        Primitive::Int(..) | Primitive::Pointer(..) => SimdElemKind::Int,
        Primitive::Float(Float::F16) => SimdElemKind::F16,
        Primitive::Float(Float::F32) => SimdElemKind::F32,
        Primitive::Float(_) => SimdElemKind::Other,
    };
    let elem_bytes = element.size(&tcx.data_layout).bytes();
    let size = layout.size.bytes();
    let wasm_simd = tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 && crate::wasm_simd_enabled(tcx.sess);
    direct_simd_plan_for_shape(&tcx.sess.target.arch, wasm_simd, size, count, elem_kind, elem_bytes).unwrap_or_else(|| {
        tcx.dcx().fatal(format!(
            "rustc_codegen_forge: direct {size}-byte SIMD vector ({}) is not supported on {}",
            layout.ty, tcx.sess.target.llvm_target
        ))
    })
}

fn arg_abi_param_count<'tcx>(tcx: TyCtxt<'tcx>, arg: &ArgAbi<'tcx, Ty<'tcx>>) -> usize {
    match arg.mode {
        PassMode::Direct(_) if matches!(arg.layout.backend_repr, BackendRepr::SimdVector { .. }) => {
            direct_simd_plan(tcx, arg.layout).param_count()
        }
        _ => arg_param_count(&arg.mode),
    }
}

fn pack_direct_simd<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, arg: CValue<'tcx>) -> SmallVec<[Value; 4]> {
    let layout = arg.layout();
    match direct_simd_plan(fx.tcx, layout) {
        DirectSimdPlan::Direct(ty) => {
            let v = match arg.try_scalar() {
                Some(v) => fx.bitcast_to(v, ty),
                None => {
                    let (ptr, meta) = arg.force_stack(fx);
                    assert!(meta.is_none());
                    ptr.load(fx, ty, MemFlags::default())
                }
            };
            smallvec![v]
        }
        DirectSimdPlan::AArch64D64 { count, elem_bytes, lane_stride } => {
            let raw = arg.load_scalar(fx);
            let raw_ty = fx.bcx.ty(raw);
            let raw_int = fx.bitcast_to(raw, raw_ty.as_int());
            let raw64 = fx.bcx.int_cast(raw_int, Type::I64, false);
            let bits = if count == 1 {
                raw64
            } else {
                let lane_mask = (1i64 << (elem_bytes * 8)) - 1;
                let mut acc = fx.bcx.band_imm(raw64, lane_mask);
                for i in 1..count {
                    let src_sh = fx.bcx.iconst(Type::I64, i64::from(i * elem_bytes * 8));
                    let lane = fx.bcx.ushr(raw64, src_sh);
                    let lane = fx.bcx.band_imm(lane, lane_mask);
                    let dst_sh = fx.bcx.iconst(Type::I64, i64::from(i * lane_stride * 8));
                    let lane = fx.bcx.ishl(lane, dst_sh);
                    acc = fx.bcx.bor(acc, lane);
                }
                acc
            };
            smallvec![fx.bitcast_to(bits, Type::F64)]
        }
        DirectSimdPlan::V128Packed { .. } => {
            let raw = arg.load_scalar(fx);
            let raw_ty = fx.bcx.ty(raw);
            let raw_int = fx.bitcast_to(raw, raw_ty.as_int());
            let low32 = if fx.bcx.ty(raw_int) == Type::I32 {
                raw_int
            } else {
                fx.bcx.int_cast(raw_int, Type::I32, false)
            };
            smallvec![fx.bcx.splat(VecShape::I32x4, low32)]
        }
        DirectSimdPlan::SplitI8x3 => {
            if let Some(raw) = arg.try_scalar() {
                let raw32 = fx.bitcast_to(raw, Type::I32);
                let b0 = fx.bcx.band_imm(raw32, 0xff);
                let sh8 = fx.bcx.iconst(Type::I32, 8);
                let s1 = fx.bcx.ushr(raw32, sh8);
                let b1 = fx.bcx.band_imm(s1, 0xff);
                let sh16 = fx.bcx.iconst(Type::I32, 16);
                let s2 = fx.bcx.ushr(raw32, sh16);
                let b2 = fx.bcx.band_imm(s2, 0xff);
                smallvec![b0, b1, b2]
            } else {
                let (ptr, meta) = arg.force_stack(fx);
                assert!(meta.is_none());
                let raw0 = ptr.load(fx, Type::I8, MemFlags::default());
                let b0 = fx.bcx.int_cast(raw0, Type::I32, false);
                let p1 = ptr.offset_i64(fx, 1);
                let raw1 = p1.load(fx, Type::I8, MemFlags::default());
                let b1 = fx.bcx.int_cast(raw1, Type::I32, false);
                let p2 = ptr.offset_i64(fx, 2);
                let raw2 = p2.load(fx, Type::I8, MemFlags::default());
                let b2 = fx.bcx.int_cast(raw2, Type::I32, false);
                smallvec![b0, b1, b2]
            }
        }
    }
}

fn unpack_direct_simd<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    layout: TyAndLayout<'tcx>,
    vals: &[Value],
) -> CValue<'tcx> {
    match direct_simd_plan(fx.tcx, layout) {
        DirectSimdPlan::Direct(_) => CValue::by_val(vals[0], layout),
        DirectSimdPlan::AArch64D64 { count, elem_bytes, lane_stride } => {
            let w = fx.bitcast_to(vals[0], Type::I64);
            let dst_ty = crate::simd::simd_copy_type(fx.tcx, layout);
            let packed = if count == 1 {
                fx.bcx.int_cast(w, dst_ty, false)
            } else {
                let lane_mask = (1i64 << (elem_bytes * 8)) - 1;
                let mut acc = fx.bcx.band_imm(w, lane_mask);
                for i in 1..count {
                    let src_sh = fx.bcx.iconst(Type::I64, i64::from(i * lane_stride * 8));
                    let lane = fx.bcx.ushr(w, src_sh);
                    let lane = fx.bcx.band_imm(lane, lane_mask);
                    let dst_sh = fx.bcx.iconst(Type::I64, i64::from(i * elem_bytes * 8));
                    let lane = fx.bcx.ishl(lane, dst_sh);
                    acc = fx.bcx.bor(acc, lane);
                }
                fx.bcx.int_cast(acc, dst_ty, false)
            };
            CValue::by_val(packed, layout)
        }
        DirectSimdPlan::V128Packed { packed_bytes } => {
            let low32 = fx.bcx.extract_lane(VecShape::I32x4, vals[0], 0);
            let packed = match packed_bytes {
                1 => fx.bcx.int_cast(low32, Type::I8, false),
                2 => fx.bcx.int_cast(low32, Type::I16, false),
                4 => low32,
                _ => unreachable!("unexpected packed_bytes {packed_bytes}"),
            };
            CValue::by_val(packed, layout)
        }
        DirectSimdPlan::SplitI8x3 => {
            let b0 = fx.bcx.band_imm(vals[0], 0xff);
            let b1 = fx.bcx.band_imm(vals[1], 0xff);
            let sh8 = fx.bcx.iconst(Type::I32, 8);
            let b1 = fx.bcx.ishl(b1, sh8);
            let b2 = fx.bcx.band_imm(vals[2], 0xff);
            let sh16 = fx.bcx.iconst(Type::I32, 16);
            let b2 = fx.bcx.ishl(b2, sh16);
            let b01 = fx.bcx.bor(b0, b1);
            let packed = fx.bcx.bor(b01, b2);
            CValue::by_val(packed, layout)
        }
    }
}

fn arg_abi_params<'tcx>(tcx: TyCtxt<'tcx>, arg: &ArgAbi<'tcx, Ty<'tcx>>) -> SmallVec<[AbiParam; 4]> {
    match arg.mode {
        PassMode::Ignore => smallvec![],
        PassMode::Direct(attrs) => match arg.layout.backend_repr {
            BackendRepr::Scalar(s) => smallvec![AbiParam::ext(scalar_to_ir(tcx, s), ext_of(attrs))],
            BackendRepr::SimdVector { .. } => direct_simd_plan(tcx, arg.layout).abi_params(),
            _ => tcx.dcx().fatal(format!("rustc_codegen_forge: unsupported direct argument {:?}", arg.layout.ty)),
        },
        PassMode::Pair(a_attrs, b_attrs) => match arg.layout.backend_repr {
            BackendRepr::ScalarPair { a, b, .. } => smallvec![
                AbiParam::ext(scalar_to_ir(tcx, a), ext_of(a_attrs)),
                AbiParam::ext(scalar_to_ir(tcx, b), ext_of(b_attrs)),
            ],
            _ => bug(format_args!("pair pass mode on {:?}", arg.layout.ty)),
        },
        #[cfg(forge_rustc_1_100)]
        PassMode::Cast { ref cast, pad_i32_count } => {
            let mut v: SmallVec<[AbiParam; 4]> = (0..pad_i32_count).map(|_| AbiParam::new(Type::I32)).collect();
            v.extend(cast_target_to_params(cast).into_iter().map(|(_, t)| AbiParam::new(t)));
            v
        }
        #[cfg(not(forge_rustc_1_100))]
        PassMode::Cast { ref cast, pad_i32 } => {
            let mut v: SmallVec<[AbiParam; 4]> = if pad_i32 { smallvec![AbiParam::new(Type::I32)] } else { smallvec![] };
            v.extend(cast_target_to_params(cast).into_iter().map(|(_, t)| AbiParam::new(t)));
            v
        }
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => {
            let ptr = ptr_ty(tcx);
            smallvec![AbiParam::new(ptr), AbiParam::new(ptr)]
        }
        #[cfg(forge_rustc_1_100)]
        PassMode::Indirect { attrs, mode, .. } => {
            let ptr = ptr_ty(tcx);
            if mode == IndirectMode::OnStack {
                if tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 || tcx.sess.target.is_like_windows {
                    tcx.dcx().fatal("rustc_codegen_forge: byval arguments require a SysV x86-64 target");
                }
                let size = u32::try_from(arg.layout.size.bytes()).unwrap_or_else(|_| tcx.dcx().fatal("byval argument too large"));
                let align = attrs.pointee_align.unwrap_or(crate::layout_align(arg.layout)).bytes() as u32;
                return smallvec![AbiParam { ty: ptr, ext: ArgExt::None, purpose: forge_ir::ArgPurpose::ByVal { size, align } }];
            }
            // rustc: the callee "can capture the address of the argument,
            // but not the provenance".
            let purpose = if attrs.regular.contains(rustc_target::callconv::ArgAttribute::CapturesAddress) {
                forge_ir::ArgPurpose::ByRef
            } else {
                forge_ir::ArgPurpose::Normal
            };
            smallvec![AbiParam { ty: ptr, ext: ext_of(attrs), purpose }]
        }
        #[cfg(not(forge_rustc_1_100))]
        PassMode::Indirect { attrs, on_stack, .. } => {
            let ptr = ptr_ty(tcx);
            if on_stack {
                if tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 || tcx.sess.target.is_like_windows {
                    tcx.dcx().fatal("rustc_codegen_forge: byval arguments require a SysV x86-64 target");
                }
                let size = u32::try_from(arg.layout.size.bytes()).unwrap_or_else(|_| tcx.dcx().fatal("byval argument too large"));
                let align = attrs.pointee_align.unwrap_or(crate::layout_align(arg.layout)).bytes() as u32;
                return smallvec![AbiParam { ty: ptr, ext: ArgExt::None, purpose: forge_ir::ArgPurpose::ByVal { size, align } }];
            }
            // rustc: the callee "can capture the address of the argument,
            // but not the provenance".
            let purpose = if attrs.regular.contains(rustc_target::callconv::ArgAttribute::CapturesAddress) {
                forge_ir::ArgPurpose::ByRef
            } else {
                forge_ir::ArgPurpose::Normal
            };
            smallvec![AbiParam { ty: ptr, ext: ext_of(attrs), purpose }]
        }
        #[cfg(forge_rustc_1_101)]
        PassMode::IndirectUnsized { .. } => {
            let ptr = ptr_ty(tcx);
            smallvec![AbiParam::new(ptr), AbiParam::new(ptr)]
        }
    }
}

fn ret_abi_params<'tcx>(tcx: TyCtxt<'tcx>, ret: &ArgAbi<'tcx, Ty<'tcx>>) -> (Option<AbiParam>, Vec<AbiParam>) {
    match ret.mode {
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => bug(format_args!("unsized return value")),
        PassMode::Indirect { .. } => (Some(AbiParam::sret_for(ptr_ty(tcx))), vec![]),
        #[cfg(forge_rustc_1_101)]
        PassMode::IndirectUnsized { .. } => bug(format_args!("unsized return value")),
        _ => (None, arg_abi_params(tcx, ret).into_vec()),
    }
}

/// What holds for the memory behind a pointer parameter while the function
/// runs.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct PointerFacts {
    /// Memory accessed through it is accessed through no other pointer, if
    /// something writes that memory.
    pub noalias: bool,
    /// The bytes that stay readable until the function returns.
    pub dereferenceable: u32,
    /// Nothing changes those bytes.
    pub readonly: bool,
}

impl PointerFacts {
    /// `pointee_size` alone is a promise about function entry: a `Box` can
    /// be freed (and its memory unmapped) by the function. Only with
    /// `NoFree` do the bytes stay valid wherever a load of them is placed.
    /// Without `NonNull` (`Option<&T>`) the promise needs a null check.
    fn new(attrs: &ArgAttributes) -> Self {
        let has = |a| attrs.regular.contains(a);
        let stays = has(ArgAttribute::NonNull | ArgAttribute::NoFree);
        PointerFacts {
            noalias: has(ArgAttribute::NoAlias),
            dereferenceable: if stays { u32::try_from(attrs.pointee_size.bytes()).unwrap_or(u32::MAX) } else { 0 },
            readonly: stays && has(ArgAttribute::NoAlias | ArgAttribute::ReadOnly),
        }
    }
}

/// The facts of each parameter `mode` takes, one per
/// [`arg_param_count`]. Nothing is known about the parts of a cast value.
fn mode_facts(mode: &PassMode) -> SmallVec<[PointerFacts; 2]> {
    match mode {
        PassMode::Ignore => smallvec![],
        #[cfg(forge_rustc_1_101)]
        PassMode::Direct(attrs) | PassMode::Indirect { attrs, .. } => smallvec![PointerFacts::new(attrs)],
        #[cfg(forge_rustc_1_101)]
        PassMode::Pair(a, b) | PassMode::IndirectUnsized { attrs: a, meta_attrs: b } => {
            smallvec![PointerFacts::new(a), PointerFacts::new(b)]
        }
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Direct(attrs) | PassMode::Indirect { attrs, meta_attrs: None, .. } => smallvec![PointerFacts::new(attrs)],
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Pair(a, b) | PassMode::Indirect { attrs: a, meta_attrs: Some(b), .. } => {
            smallvec![PointerFacts::new(a), PointerFacts::new(b)]
        }
        PassMode::Cast { .. } => smallvec![PointerFacts::default(); arg_param_count(mode)],
    }
}

/// The facts of every parameter of a (non-variadic) function, in the order
/// of [`sig_from_fn_abi`]: the return slot first.
pub(crate) fn for_each_pointer_fact<'tcx>(
    tcx: TyCtxt<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    limit: usize,
    mut f: impl FnMut(u32, PointerFacts),
) {
    let mut idx = 0usize;
    if matches!(fn_abi.ret.mode, PassMode::Indirect { .. }) {
        if idx >= limit {
            return;
        }
        let sret = PointerFacts {
            // It starts out uninitialized: there is nothing to preserve.
            readonly: false,
            ..mode_facts(&fn_abi.ret.mode)[0]
        };
        f(idx as u32, sret);
        idx += 1;
    }
    for arg in &fn_abi.args {
        if matches!(arg.mode, PassMode::Direct(_)) && matches!(arg.layout.backend_repr, BackendRepr::SimdVector { .. }) {
            for _ in 0..arg_abi_param_count(tcx, arg) {
                if idx >= limit {
                    return;
                }
                f(idx as u32, PointerFacts::default());
                idx += 1;
            }
            continue;
        }
        for facts in mode_facts(&arg.mode) {
            if idx >= limit {
                return;
            }
            f(idx as u32, facts);
            idx += 1;
        }
    }
}

/// Element byte size of an immutable, initialized, `Freeze`, nonzero primitive
/// slice element (`&str` or `&[T]` where `T` is a primitive integer, `bool`,
/// or `char`). Excludes `UnsafeCell`, `MaybeUninit`, ZSTs, raw slices, and
/// arbitrary structs so speculative SIMD reads within `[ptr, ptr + len * elem)`
/// are always in-bounds, initialized, and race-free.
pub(crate) fn ro_slice_elem_bytes<'tcx>(tcx: TyCtxt<'tcx>, arg_ty: Ty<'tcx>) -> Option<u32> {
    let ty::Ref(_, inner, rustc_middle::mir::Mutability::Not) = *arg_ty.kind() else {
        return None;
    };
    let ptr_bytes = tcx.data_layout.pointer_size().bytes() as u32;
    match *inner.kind() {
        ty::Str => Some(1),
        ty::Slice(elem) => match *elem.kind() {
            ty::Bool => Some(1),
            ty::Char => Some(4),
            ty::Int(i) => Some(match i {
                ty::IntTy::I8 => 1,
                ty::IntTy::I16 => 2,
                ty::IntTy::I32 => 4,
                ty::IntTy::I64 => 8,
                ty::IntTy::I128 => 16,
                ty::IntTy::Isize => ptr_bytes,
            }),
            ty::Uint(u) => Some(match u {
                ty::UintTy::U8 => 1,
                ty::UintTy::U16 => 2,
                ty::UintTy::U32 => 4,
                ty::UintTy::U64 => 8,
                ty::UintTy::U128 => 16,
                ty::UintTy::Usize => ptr_bytes,
            }),
            ty::Float(f) => match f {
                ty::FloatTy::F32 => Some(4),
                ty::FloatTy::F64 => Some(8),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// Records immutable primitive slice parameters (`&[T]`, `&str`) passed as
/// `PassMode::Pair` with `NonNull | NoFree | NoAlias | ReadOnly` on the data
/// pointer, following the exact physical parameter indexing of
/// [`for_each_pointer_fact`].
pub(crate) fn for_each_ro_slice<'tcx>(
    tcx: TyCtxt<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    limit: usize,
    mut f: impl FnMut(u32, u32, u32),
) {
    let mut idx = 0usize;
    if matches!(fn_abi.ret.mode, PassMode::Indirect { .. }) {
        if idx >= limit {
            return;
        }
        idx += 1;
    }
    let ptr_bytes = tcx.data_layout.pointer_size().bytes();
    for arg in &fn_abi.args {
        if matches!(arg.mode, PassMode::Direct(_)) && matches!(arg.layout.backend_repr, BackendRepr::SimdVector { .. }) {
            let count = arg_abi_param_count(tcx, arg);
            if idx + count > limit {
                return;
            }
            idx += count;
            continue;
        }
        let facts = mode_facts(&arg.mode);
        let start = idx;
        if start + facts.len() > limit {
            return;
        }
        if facts.len() == 2
            && matches!(arg.mode, PassMode::Pair(_, _))
            && let BackendRepr::ScalarPair { a, b, .. } = arg.layout.backend_repr
            && a.primitive() == Primitive::Pointer(rustc_abi::AddressSpace::ZERO)
            && matches!(b.primitive(), Primitive::Int(i, false) if i.size().bytes() == ptr_bytes)
            && facts[0].readonly
            && let Some(elem_bytes) = ro_slice_elem_bytes(tcx, arg.layout.ty)
            && elem_bytes > 0
        {
            f(start as u32, (start + 1) as u32, elem_bytes);
        }
        idx += facts.len();
    }
}

#[cfg(test)]
#[test]
fn pointer_facts_follow_rustc_lane_by_lane() {
    use rustc_target::callconv::Uniform;
    let attrs = |regular, size| {
        let mut a = ArgAttributes::new();
        a.regular = regular;
        a.pointee_size = Size::from_bytes(size);
        a
    };
    use ArgAttribute as A;
    let shared = attrs(A::NoAlias | A::ReadOnly | A::NonNull | A::NoFree | A::NoUndef, 24);
    let unique = attrs(A::NoAlias | A::NonNull | A::NoFree | A::NoUndef, 16);
    let boxed = attrs(A::NoAlias | A::NonNull | A::NoUndef, 16);
    let optional = attrs(A::NoAlias | A::ReadOnly | A::NoFree, 24);
    let cell = attrs(A::NonNull | A::NoUndef, 0);
    let int = ArgAttributes::new();
    let huge = attrs(A::NonNull | A::NoFree, 1u64 << 40);
    let facts = |noalias, dereferenceable, readonly| PointerFacts { noalias, dereferenceable, readonly };
    let (fs, fu) = (facts(true, 24, true), facts(true, 16, false));
    let none = PointerFacts::default();
    let cases = [
        (shared, fs),
        (unique, fu),
        // Freed by the function, or null: no load may move past the check.
        (boxed, facts(true, 0, false)),
        (optional, facts(true, 0, false)),
        (cell, none),
        (int, none),
        (huge, facts(false, u32::MAX, false)),
        // Readable and not written through it, but not known unaliased.
        (attrs(A::ReadOnly | A::NonNull | A::NoFree, 8), facts(false, 8, false)),
    ];
    for (a, expected) in cases {
        let facts = PointerFacts::new(&a);
        assert_eq!((facts.noalias, facts.dereferenceable, facts.readonly && facts.dereferenceable > 0),
            (expected.noalias, expected.dereferenceable, expected.readonly), "{a:?}");
        // Each lane of a pair has its own.
        assert_eq!(mode_facts(&PassMode::Pair(int, a))[..], [none, facts]);
        assert_eq!(mode_facts(&PassMode::Pair(a, unique))[..], [facts, fu]);
        #[cfg(forge_rustc_1_101)]
        let (unsized_indirect, indirect) = (
            PassMode::IndirectUnsized { attrs: a, meta_attrs: shared },
            PassMode::Indirect { attrs: a, address_space: None, mode: IndirectMode::Pointer },
        );
        #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_101)))]
        let (unsized_indirect, indirect) = (
            PassMode::Indirect { attrs: a, meta_attrs: Some(shared), address_space: None, mode: IndirectMode::Pointer },
            PassMode::Indirect { attrs: a, meta_attrs: None, address_space: None, mode: IndirectMode::Pointer },
        );
        #[cfg(not(forge_rustc_1_100))]
        let (unsized_indirect, indirect) = (
            PassMode::Indirect { attrs: a, meta_attrs: Some(shared), on_stack: false },
            PassMode::Indirect { attrs: a, meta_attrs: None, on_stack: false },
        );
        assert_eq!(mode_facts(&unsized_indirect)[..], [facts, fs]);
        assert_eq!(mode_facts(&indirect)[..], [facts]);
    }
    #[cfg(forge_rustc_1_100)]
    let cast = PassMode::Cast { cast: Box::new(CastTarget::from(Uniform::new(Reg::i64(), Size::from_bytes(16)))), pad_i32_count: 1 };
    #[cfg(not(forge_rustc_1_100))]
    let cast = PassMode::Cast { cast: Box::new(CastTarget::from(Uniform::new(Reg::i64(), Size::from_bytes(16)))), pad_i32: true };
    for mode in [PassMode::Ignore, PassMode::Direct(shared), PassMode::Pair(int, shared), cast] {
        assert_eq!(mode_facts(&mode).len(), arg_param_count(&mode));
    }
}

/// Windows variadic functions have no HFA/HVA argument class. A named
/// or unnamed aggregate occupies whole integer words, or is passed by
/// pointer above 16 bytes.
fn call_arg_abi<'a, 'tcx>(
    tcx: TyCtxt<'tcx>,
    c_variadic: bool,
    arg: &'a ArgAbi<'tcx, Ty<'tcx>>,
) -> std::borrow::Cow<'a, ArgAbi<'tcx, Ty<'tcx>>> {
    use rustc_target::callconv::Uniform;
    if !c_variadic || !tcx.sess.target.is_like_windows || tcx.sess.target.arch != rustc_target::spec::Arch::AArch64 {
        return std::borrow::Cow::Borrowed(arg);
    }
    let PassMode::Cast { ref cast, .. } = arg.mode else { return std::borrow::Cow::Borrowed(arg) };
    if !cast.rest.is_consecutive {
        return std::borrow::Cow::Borrowed(arg);
    }
    let mut adjusted = ArgAbi::new(arg.layout, |_, _| ArgAttributes::new());
    if arg.layout.size.bytes() > 16 {
        adjusted.make_indirect();
    } else {
        let unit = if arg.layout.align.bytes() >= 16 { Reg::i128() } else { Reg::i64() };
        adjusted.cast_to(Uniform::new(unit, arg.layout.size));
    }
    std::borrow::Cow::Owned(adjusted)
}

/// LLVM legalizes a direct fp128 in the Rust ABI to a Win64 pointer (sret
/// for results). rustc already makes the same adjustment for extern "C".
pub(crate) fn native_fn_abi<'tcx>(tcx: TyCtxt<'tcx>, abi: &'tcx FnAbi<'tcx, Ty<'tcx>>) -> &'tcx FnAbi<'tcx, Ty<'tcx>> {
    if !crate::is_win64(&tcx.sess.target) {
        return abi;
    }
    let direct_quad = |a: &ArgAbi<'tcx, Ty<'tcx>>| matches!(a.mode, PassMode::Direct(_))
        && matches!(a.layout.backend_repr, BackendRepr::Scalar(s) if matches!(s.primitive(), rustc_abi::Primitive::Float(rustc_abi::Float::F128)));
    if !std::iter::once(&abi.ret).chain(abi.args.iter()).any(direct_quad) {
        return abi;
    }
    if matches!(abi.conv, CanonAbi::X86(rustc_abi::X86Call::SysV64)) {
        tcx.dcx().fatal("rustc_codegen_forge: direct SysV64 f128 is not supported");
    }
    let mut abi = abi.clone();
    for arg in std::iter::once(&mut abi.ret).chain(abi.args.iter_mut()) {
        if direct_quad(arg) { arg.make_indirect(); }
    }
    tcx.arena.alloc(abi)
}

pub(crate) fn sig_from_fn_abi<'tcx>(tcx: TyCtxt<'tcx>, fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> Signature {
    let call_conv = match fn_abi.conv {
        CanonAbi::Rust | CanonAbi::RustCold | CanonAbi::C | CanonAbi::Custom => forge_ir::CallConv::Default,
        CanonAbi::X86(rustc_abi::X86Call::SysV64) if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 => {
            if tcx.sess.target.is_like_windows { forge_ir::CallConv::SysV64 } else { forge_ir::CallConv::Default }
        }
        CanonAbi::X86(rustc_abi::X86Call::Win64) if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 => {
            if tcx.sess.target.is_like_windows { forge_ir::CallConv::Default } else { forge_ir::CallConv::Win64 }
        }
        c => tcx.dcx().fatal(format!("rustc_codegen_forge: calling convention {c:?} is not supported")),
    };
    if fn_abi.c_variadic {
        for arg in std::iter::once(&fn_abi.ret).chain(fn_abi.args.iter()) {
            if matches!(arg.mode, PassMode::Direct(_))
                && matches!(arg.layout.backend_repr, BackendRepr::SimdVector { .. })
                && arg.layout.size.bytes() < 8
            {
                tcx.dcx().fatal(format!(
                    "rustc_codegen_forge: direct sub-8-byte SIMD vector ({}) in C-variadic signature is not supported",
                    arg.layout.ty
                ));
            }
        }
    }
    let (ret_ptr, returns) = ret_abi_params(tcx, &fn_abi.ret);
    let mut params: Vec<AbiParam> = ret_ptr.into_iter().collect();
    let groups = tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
        && !(tcx.sess.target.is_like_windows && fn_abi.c_variadic);
    let mut args = fn_abi.args.iter().map(|arg| {
        let arg = call_arg_abi(tcx, fn_abi.c_variadic, arg);
        let mut parts = arg_abi_params(tcx, &arg);
        #[cfg(forge_rustc_1_100)]
        let unpadded_cast = match arg.mode {
            PassMode::Cast { ref cast, pad_i32_count: 0 } => Some(cast),
            _ => None,
        };
        #[cfg(not(forge_rustc_1_100))]
        let unpadded_cast = match arg.mode {
            PassMode::Cast { ref cast, pad_i32: false } => Some(cast),
            _ => None,
        };
        if groups
            && let Some(cast) = unpadded_cast
            && cast.prefix.is_empty()
            && !parts.is_empty()
        {
            let stride = cast.rest.unit.size.bytes() as u8;
            if parts.len() > 1 || parts[0].ty.bytes() < u32::from(stride) {
                parts[0].purpose = forge_ir::ArgPurpose::Aggregate { members: parts.len() as u8, stride };
            }
        }
        parts
    });
    for fixed in args.by_ref().take(fn_abi.fixed_count as usize) {
        params.extend(fixed);
    }
    // The calling convention still applies to named arguments when the
    // caller supplies no optional arguments (notably floats on WinARM64).
    let variadic_from = fn_abi.c_variadic.then_some(params.len() as u16);
    for rest in args {
        params.extend(rest);
    }
    Signature { params, returns, call_conv, variadic_from }
}

// --------------------------------------------------------------- prelude

fn make_local_place<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    local: Local,
    info: LocalInfo<'tcx>,
    force_stack: bool,
) -> CPlace<'tcx> {
    let layout = info.layout;
    if layout.is_unsized() {
        fx.tcx.dcx().span_fatal(fx.mir.local_decls[local].source_info.span, "unsized locals are not supported");
    }
    if !force_stack && !info.needs_address {
        match layout.backend_repr {
            BackendRepr::Scalar(_) => return CPlace::new_var(fx, layout),
            BackendRepr::ScalarPair { .. } => return CPlace::new_var_pair(fx, layout),
            _ => {}
        }
    }
    CPlace::new_stack_slot(fx, layout)
}

fn cvalue_for_param<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    arg_abi: &ArgAbi<'tcx, Ty<'tcx>>,
    params: &mut &[Value],
) -> Option<CValue<'tcx>> {
    let (vals, rest) = params.split_at(arg_abi_param_count(fx.tcx, arg_abi));
    *params = rest;
    Some(match arg_abi.mode {
        PassMode::Ignore => return None,
        PassMode::Direct(_) => match arg_abi.layout.backend_repr {
            BackendRepr::Scalar(s) => {
                let v = abi_bool(fx, vals[0], s);
                fx.mark_value(CValue::by_val(v, arg_abi.layout))
            }
            BackendRepr::SimdVector { .. } => unpack_direct_simd(fx, arg_abi.layout, vals),
            _ => fx.mark_value(CValue::by_val(vals[0], arg_abi.layout)),
        },
        PassMode::Pair(..) => {
            let (a, b) = match arg_abi.layout.backend_repr {
                BackendRepr::ScalarPair { a, b, .. } => (abi_bool(fx, vals[0], a), abi_bool(fx, vals[1], b)),
                _ => (vals[0], vals[1]),
            };
            fx.mark_value(CValue::by_val_pair(a, b, arg_abi.layout))
        }
        #[cfg(forge_rustc_1_100)]
        PassMode::Cast { ref cast, pad_i32_count } => {
            from_casted_value(fx, &vals[pad_i32_count as usize..], arg_abi.layout, &cast_target_to_params(cast))
        }
        #[cfg(not(forge_rustc_1_100))]
        PassMode::Cast { ref cast, pad_i32 } => {
            from_casted_value(fx, &vals[usize::from(pad_i32)..], arg_abi.layout, &cast_target_to_params(cast))
        }
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => CValue::by_ref_unsized(Pointer::new(vals[0]), vals[1], arg_abi.layout),
        PassMode::Indirect { .. } => CValue::by_ref(Pointer::new_aligned(vals[0], crate::layout_align(arg_abi.layout)), arg_abi.layout),
        #[cfg(forge_rustc_1_101)]
        PassMode::IndirectUnsized { .. } => CValue::by_ref_unsized(Pointer::new(vals[0]), vals[1], arg_abi.layout),
    })
}

pub(crate) fn has_pointer_varargs(tcx: TyCtxt<'_>) -> bool {
    (tcx.sess.target.is_like_darwin || tcx.sess.target.is_like_windows) && tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
        || crate::is_win64(&tcx.sess.target)
        || tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
}

/// How the target's `VaList` reaches the anonymous arguments of a
/// C-variadic definition.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum VaListKind {
    /// A pointer that walks the caller's argument slots.
    Pointer,
    /// The System V x86-64 `__va_list_tag`: two register save area offsets,
    /// the stack argument pointer and the register save area pointer.
    SysV64,
}

/// `None`: Forge cannot define C-variadic functions for the target yet.
pub(crate) fn va_list_kind(tcx: TyCtxt<'_>) -> Option<VaListKind> {
    if has_pointer_varargs(tcx) {
        Some(VaListKind::Pointer)
    } else if tcx.sess.target.arch == rustc_target::spec::Arch::X86_64 && tcx.data_layout.pointer_size().bytes() == 8 {
        Some(VaListKind::SysV64)
    } else {
        None
    }
}

/// Size of the System V x86-64 `__va_list_tag`.
const SYSV64_VA_LIST_SIZE: u64 = 24;
/// End of the integer part of the System V x86-64 register save area
/// (`rdi`..`r9`), and of the whole area (then `xmm0`..`xmm7`).
const SYSV64_GP_END: i64 = 48;
const SYSV64_FP_END: i64 = 176;

/// `va_arg` on a System V x86-64 `__va_list_tag` (AMD64 ABI 3.5.7):
/// returns the address of the next argument, of `layout`, and steps `list`
/// past it. Every `VaArgSafe` type is one scalar: an integer or pointer in
/// one or two general-purpose registers, or a float in one vector register.
pub(crate) fn sysv64_va_arg<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, list: Value, layout: TyAndLayout<'tcx>, span: rustc_span::Span) -> Value {
    let BackendRepr::Scalar(scalar) = layout.backend_repr else {
        fx.tcx.dcx().span_fatal(span, format!("rustc_codegen_forge: `va_arg` of non-scalar type `{}` is not supported", layout.ty));
    };
    let size = layout.size.bytes();
    // The offset field to step, its distance from one register to the
    // next, and the end of that part of the register save area.
    let (field, step, end) = match scalar.primitive() {
        rustc_abi::Primitive::Float(_) => (4, size.next_multiple_of(16) as i64, SYSV64_FP_END),
        rustc_abi::Primitive::Int(..) | rustc_abi::Primitive::Pointer(_) => (0, size.next_multiple_of(8) as i64, SYSV64_GP_END),
    };
    let ptr = fx.ptr_ty();
    let flags = MemFlags::default();
    let in_reg = fx.bcx.create_block();
    let in_mem = fx.bcx.create_block();
    let done = fx.bcx.create_block();
    let addr = fx.bcx.append_block_param(done, ptr);

    let offset = fx.bcx.load(Type::I32, flags, list, field);
    let fits = fx.bcx.icmp_imm(IntCC::Ule, offset, end - step);
    fx.bcx.brif(fits, in_reg, &[], in_mem, &[]);
    fx.bcx.seal_block(in_reg);
    fx.bcx.seal_block(in_mem);

    fx.bcx.switch_to_block(in_reg);
    let save_area = fx.bcx.load(ptr, flags, list, 16);
    let wide = fx.bcx.int_cast(offset, ptr, false);
    let reg_addr = fx.bcx.iadd(save_area, wide);
    let next = fx.bcx.iadd_imm(offset, step);
    fx.bcx.store(flags, next, list, field);
    fx.bcx.jump(done, &[reg_addr]);

    // A stack argument takes whole eightbytes; one aligned to more than
    // eight bytes (`i128`, `f128`) starts at a multiple of its alignment.
    fx.bcx.switch_to_block(in_mem);
    let mut mem_addr = fx.bcx.load(ptr, flags, list, 8);
    let align = layout.align.bytes() as i64;
    if align > 8 {
        let rounded = fx.bcx.iadd_imm(mem_addr, align - 1);
        mem_addr = fx.bcx.band_imm(rounded, -align);
    }
    let after = fx.bcx.iadd_imm(mem_addr, size.next_multiple_of(8) as i64);
    fx.bcx.store(flags, after, list, 8);
    fx.bcx.jump(done, &[mem_addr]);

    fx.bcx.seal_block(done);
    fx.bcx.switch_to_block(done);
    addr
}

pub(crate) fn codegen_fn_prelude<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, start_block: Block, locals: IndexVec<Local, LocalInfo<'tcx>>) {
    let block_params: SmallVec<[Value; 8]> = SmallVec::from_slice(fx.bcx.func.block_params(start_block));
    let mut params = block_params.as_slice();

    let debug_pinned = if fx.debug_locals && !fx.mir.var_debug_info.is_empty() {
        let mut set = rustc_index::bit_set::DenseBitSet::new_empty(fx.mir.local_decls.len());
        for var in &fx.mir.var_debug_info {
            if let rustc_middle::mir::VarDebugInfoContents::Place(p) = &var.value
                && p.projection.is_empty()
            {
                set.insert(p.local);
            }
        }
        Some(set)
    } else {
        None
    };
    let is_debug_pinned = |local: Local| debug_pinned.as_ref().is_some_and(|s| s.contains(local));

    let ret_layout = fx.fn_abi.ret.layout;
    let ret_place = match fx.fn_abi.ret.mode {
        PassMode::Indirect { .. } => CPlace::for_ptr(Pointer::new_aligned(*params.split_off_first().unwrap(), crate::layout_align(ret_layout)), ret_layout),
        _ => make_local_place(fx, RETURN_PLACE, locals[RETURN_PLACE], is_debug_pinned(RETURN_PLACE)),
    };
    assert_eq!(fx.local_map.push(ret_place), RETURN_PLACE);

    let fn_abi = fx.fn_abi;
    let va_list = fn_abi.c_variadic.then(|| {
        let Some(kind) = va_list_kind(fx.tcx) else {
            fx.tcx.dcx().span_fatal(
                fx.mir.span,
                format!(
                    "defining C-variadic functions is not supported by rustc_codegen_forge for `{}`",
                    fx.tcx.sess.target.llvm_target
                ),
            );
        };
        // `VaList` has the layout of the target's C ABI: the arguments of
        // another calling convention (`win64` off Windows, `sysv64` on it)
        // do not fit it.
        if fx.bcx.func.sig.call_conv != forge_ir::CallConv::Default {
            fx.tcx.dcx().span_fatal(
                fx.mir.span,
                format!("defining C-variadic functions with the {:?} ABI is not supported by rustc_codegen_forge", fn_abi.conv),
            );
        }
        kind
    });

    let mut arg_abis = fn_abi.args.iter();
    for local in fx.mir.args_iter() {
        let info = locals[local];
        let place = if fn_abi.c_variadic && local.index() == fn_abi.args.len() + 1 {
            let layout = info.layout;
            let slot = fx.create_stack_slot(layout.size.bytes() as u32, layout.align.bytes() as u32);
            let start = fx.bcx.variadic_start();
            match va_list.unwrap() {
                // The address of the first anonymous argument.
                VaListKind::Pointer => slot.store(fx, start, MemFlags::default()),
                // The address of the `__va_list_tag` the backend built.
                VaListKind::SysV64 => {
                    assert_eq!(layout.size.bytes(), SYSV64_VA_LIST_SIZE, "unexpected System V `VaList` layout");
                    for offset in [0, 8, 16] {
                        let word = fx.bcx.load(Type::I64, MemFlags::default(), start, offset);
                        slot.offset_i64(fx, i64::from(offset)).store(fx, word, MemFlags::default());
                    }
                }
            }
            CPlace::for_ptr(slot, layout)
        } else if Some(local) == fx.mir.spread_arg {
            let ty::Tuple(tys) = info.layout.ty.kind() else { bug(format_args!("spread arg isn't a tuple")) };
            let place = make_local_place(fx, local, info, is_debug_pinned(local));
            for i in 0..tys.len() {
                if let Some(v) = cvalue_for_param(fx, arg_abis.next().unwrap(), &mut params) {
                    let field = place.place_field(fx, FieldIdx::new(i));
                    field.write_cvalue(fx, v);
                }
            }
            place
        } else {
            let arg_abi = call_arg_abi(fx.tcx, fn_abi.c_variadic, arg_abis.next().unwrap());
            let value = cvalue_for_param(fx, &arg_abi, &mut params);
            // An indirect argument already lives in the caller's storage.
            if let Some(v) = value && let Some((addr, meta)) = v.try_to_ptr() {
                match meta {
                    Some(meta) => CPlace::for_ptr_with_extra(addr, meta, v.layout()),
                    None => CPlace::for_ptr(addr, v.layout()),
                }
            } else {
                let place = make_local_place(fx, local, info, is_debug_pinned(local));
                if let Some(v) = value {
                    place.write_cvalue(fx, v);
                }
                place
            }
        };
        assert_eq!(fx.local_map.push(place), local);
    }
    if fx.instance.def.requires_caller_location(fx.tcx) {
        let arg_abi = arg_abis.next().unwrap();
        fx.caller_location = cvalue_for_param(fx, arg_abi, &mut params);
        assert!(arg_abis.next().is_none(), "ArgAbi left behind");
    } else {
        // Compiler-generated shims such as `FutureDropPoll` for sync `gen`
        // coroutines can have trailing ABI arguments that MIR does not bind.
        for arg_abi in arg_abis {
            let (_, rest) = params.split_at(arg_abi_param_count(fx.tcx, arg_abi));
            params = rest;
        }
    }
    assert!(params.is_empty(), "param left behind");

    // A local that MIR allocates with `StorageLive` and frees with
    // `StorageDead` gets lifetime markers on the slot made for it alone,
    // when that slot is not small.
    let scoped = scoped_locals(fx);
    for local in fx.mir.vars_and_temps_iter() {
        let first_slot = fx.bcx.func.slots.len();
        let place = make_local_place(fx, local, locals[local], is_debug_pinned(local));
        assert_eq!(fx.local_map.push(place), local);
        if scoped.as_ref().is_some_and(|s| s.contains(local))
            && fx.bcx.func.slots.len() == first_slot + 1
            && fx.bcx.func.slots[first_slot].size >= forge_ir::SCOPED_SLOT_MIN_BYTES
        {
            fx.storage_slots.ensure_contains_elem(local, || None);
            fx.storage_slots[local] = Some(forge_ir::StackSlot::new(first_slot));
        }
    }
}

/// The locals with a `StorageLive` statement, when optimizing (debug
/// builds keep one slot per local, as LLVM does) and unless
/// `FORGE_NO_LIFETIMES=1`.
fn scoped_locals(fx: &FunctionCx<'_, '_, '_>) -> Option<rustc_index::bit_set::DenseBitSet<Local>> {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if fx.tcx.sess.opts.optimize == rustc_session::config::OptLevel::No
        || *OFF.get_or_init(|| crate::env_flag("FORGE_NO_LIFETIMES"))
    {
        return None;
    }
    let mut scoped = rustc_index::bit_set::DenseBitSet::new_empty(fx.mir.local_decls.len());
    for bb in fx.mir.basic_blocks.iter() {
        for stmt in &bb.statements {
            if let StatementKind::StorageLive(local) = stmt.kind {
                scoped.insert(local);
            }
        }
    }
    Some(scoped)
}

// ----------------------------------------------------- casts across the ABI

/// A register-to-register bitcast suffices when the ABI carriers cover
/// exactly the same bytes as the scalar(s) in the Rust value.
fn cast_scalar_types(tcx: TyCtxt<'_>, layout: TyAndLayout<'_>, parts: &[(Size, Type)]) -> Option<(Type, Option<Type>)> {
    let component = |s, carrier: Type| crate::base::try_scalar_to_ir(tcx, s).filter(|ty| ty.bytes() == carrier.bytes());
    match (layout.backend_repr, parts) {
        (BackendRepr::Scalar(s), [(Size::ZERO, t)]) => Some((component(s, *t)?, None)),
        (BackendRepr::ScalarPair { a, b, b_offset }, [(Size::ZERO, ta), (off, tb)]) if *off == b_offset => {
            Some((component(a, *ta)?, Some(component(b, *tb)?)))
        }
        _ => None,
    }
}

/// Disjoint accesses for the last, partially occupied ABI register. The
/// supported ABIs put the first byte in the low bits of the register.
fn partial_reg_chunks(bytes: u64) -> impl Iterator<Item = (i64, Type)> {
    debug_assert!(bytes < 16);
    let mut offset = 0;
    [Type::I64, Type::I32, Type::I16, Type::I8]
        .into_iter()
        .filter(move |&ty| bytes & u64::from(ty.bytes()) != 0)
        .map(move |ty| {
            let start = offset;
            offset += i64::from(ty.bytes());
            (start, ty)
        })
}

#[test]
fn partial_registers_cover_exactly_the_available_bytes() {
    for n in 0..16u64 {
        let mut end = 0;
        let mut accesses = 0;
        for (offset, ty) in partial_reg_chunks(n) {
            assert_eq!(offset, end);
            end += i64::from(ty.bytes());
            accesses += 1;
        }
        assert_eq!(end, n as i64);
        assert_eq!(accesses, n.count_ones());
    }
}

fn to_casted_value<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, arg: CValue<'tcx>, cast: &CastTarget) -> SmallVec<[Value; 2]> {
    let parts = cast_target_to_params(cast);
    if let Some((a, b)) = arg.try_scalar_pair()
        && let Some((_, Some(_))) = cast_scalar_types(fx.tcx, arg.layout(), &parts)
    {
        return smallvec![fx.bitcast_to(a, parts[0].1), fx.bitcast_to(b, parts[1].1)];
    }
    if let Some(v) = arg.try_scalar() && let [(Size::ZERO, ty)] = parts.as_slice()
        && fx.bcx.ty(v).bytes() == ty.bytes() && arg.layout().size.bytes() == u64::from(ty.bytes())
    {
        return smallvec![fx.bitcast_to(v, *ty)];
    }
    let (ptr, meta) = arg.force_stack(fx);
    assert!(meta.is_none());
    let size = arg.layout().size.bytes();
    parts.into_iter()
        .map(|(offset, ty)| {
            let addr = ptr.offset_i64(fx, offset.bytes() as i64);
            let available = size.saturating_sub(offset.bytes());
            if available >= u64::from(ty.bytes()) {
                return addr.load(fx, ty, MemFlags::default());
            }
            let int_ty = ty.as_int();
            let mut acc = None;
            for (off, chunk) in partial_reg_chunks(available) {
                let v = addr.offset_i64(fx, off).load(fx, chunk, MemFlags::default());
                let v = fx.bcx.int_cast(v, int_ty, false);
                acc = Some(if let Some(lo) = acc {
                    let sh = fx.bcx.iconst(int_ty, off * 8);
                    let hi = fx.bcx.ishl(v, sh);
                    fx.bcx.bor(lo, hi)
                } else {
                    v
                });
            }
            let bits = acc.unwrap_or_else(|| fx.bcx.iconst(int_ty, 0));
            fx.bitcast_to(bits, ty)
        })
        .collect()
}

fn store_casted_value(fx: &mut FunctionCx<'_, '_, '_>, ptr: Pointer, size: Size, parts: &[(Size, Type)], vals: &[Value]) {
    for (&(offset, ty), &v) in parts.iter().zip(vals) {
        let addr = ptr.offset_i64(fx, offset.bytes() as i64);
        let available = size.bytes().saturating_sub(offset.bytes());
        if available >= u64::from(ty.bytes()) {
            addr.store(fx, v, MemFlags::default());
        } else {
            // The destination can be a packed field immediately followed
            // by live data. Only store the bytes belonging to the field.
            let bits = fx.bitcast_to(v, ty.as_int());
            for (off, chunk) in partial_reg_chunks(available) {
                let piece = if off == 0 {
                    bits
                } else {
                    let sh = fx.bcx.iconst(ty.as_int(), off * 8);
                    fx.bcx.ushr(bits, sh)
                };
                let piece = fx.bcx.int_cast(piece, chunk, false);
                addr.offset_i64(fx, off).store(fx, piece, MemFlags::default());
            }
        }
    }
}

fn from_casted_value<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    vals: &[Value],
    layout: TyAndLayout<'tcx>,
    parts: &[(Size, Type)],
) -> CValue<'tcx> {
    if let Some((ta, tb)) = cast_scalar_types(fx.tcx, layout, parts) {
        let a = fx.bitcast_to(vals[0], ta);
        let value = match tb {
            Some(tb) => CValue::by_val_pair(a, fx.bitcast_to(vals[1], tb), layout),
            None => CValue::by_val(a, layout),
        };
        return fx.mark_value(value);
    }
    // This private copy can be padded to fit the final register, e.g.
    // store a single i64 when taking the address of a seven-byte argument.
    let abi_size = parts.iter().map(|(o, ty)| o.bytes() + u64::from(ty.bytes())).max().unwrap_or(0);
    let size = abi_size.max(layout.size.bytes());
    let size = u32::try_from(size).unwrap_or_else(|_| fx.tcx.dcx().fatal("rustc_codegen_forge: ABI temporary too large"));
    let ptr = fx.create_stack_slot(size, layout.align.bytes().max(8) as u32);
    for (&(offset, _), &v) in parts.iter().zip(vals) {
        ptr.offset_i64(fx, offset.bytes() as i64).store(fx, v, MemFlags::default());
    }
    CValue::by_ref(ptr, layout)
}

/// Values to pass for one argument.
fn adjust_arg_for_abi<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    arg: CValue<'tcx>,
    arg_abi: &ArgAbi<'tcx, Ty<'tcx>>,
    is_owned: bool,
) -> SmallVec<[Value; 4]> {
    match arg_abi.mode {
        PassMode::Ignore => smallvec![],
        PassMode::Direct(_) => {
            if matches!(arg_abi.layout.backend_repr, BackendRepr::SimdVector { .. }) {
                return pack_direct_simd(fx, arg);
            }
            let v = arg.load_scalar(fx);
            let want = arg_abi_params(fx.tcx, arg_abi)[0].ty;
            smallvec![fx.bitcast_to(v, want)]
        }
        PassMode::Pair(..) => {
            let (a, b) = arg.load_scalar_pair(fx);
            smallvec![a, b]
        }
        #[cfg(forge_rustc_1_100)]
        PassMode::Cast { ref cast, pad_i32_count } => {
            let mut v: SmallVec<[Value; 4]> = (0..pad_i32_count).map(|_| fx.bcx.iconst(Type::I32, 0)).collect();
            v.extend(to_casted_value(fx, arg, cast));
            v
        }
        #[cfg(not(forge_rustc_1_100))]
        PassMode::Cast { ref cast, pad_i32 } => {
            let mut v: SmallVec<[Value; 4]> = if pad_i32 { smallvec![fx.bcx.iconst(Type::I32, 0)] } else { smallvec![] };
            v.extend(to_casted_value(fx, arg, cast));
            v
        }
        #[cfg(forge_rustc_1_100)]
        PassMode::Indirect { mode: IndirectMode::OnStack, .. } => {
            // The native caller copies these bytes to its outgoing frame.
            let (ptr, _) = arg.force_stack(fx);
            smallvec![ptr.get_addr(fx)]
        }
        #[cfg(not(forge_rustc_1_100))]
        PassMode::Indirect { on_stack: true, .. } => {
            // The native caller copies these bytes to its outgoing frame.
            let (ptr, _) = arg.force_stack(fx);
            smallvec![ptr.get_addr(fx)]
        }
        #[cfg(forge_rustc_1_101)]
        PassMode::Indirect { .. } | PassMode::IndirectUnsized { .. } => {
            if is_owned {
                match arg.force_stack(fx) {
                    (ptr, None) => smallvec![ptr.get_addr(fx)],
                    (ptr, Some(meta)) => smallvec![ptr.get_addr(fx), meta],
                }
            } else {
                // The callee owns the argument storage: pass a copy.
                let place = CPlace::new_stack_slot(fx, arg.layout());
                place.write_cvalue(fx, arg);
                smallvec![place.to_ptr().get_addr(fx)]
            }
        }
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Indirect { .. } => {
            if is_owned {
                match arg.force_stack(fx) {
                    (ptr, None) => smallvec![ptr.get_addr(fx)],
                    (ptr, Some(meta)) => smallvec![ptr.get_addr(fx), meta],
                }
            } else {
                // The callee owns the argument storage: pass a copy.
                let place = CPlace::new_stack_slot(fx, arg.layout());
                place.write_cvalue(fx, arg);
                smallvec![place.to_ptr().get_addr(fx)]
            }
        }
    }
}

// ----------------------------------------------------------------- calls

#[derive(Copy, Clone)]
enum CallTarget {
    Direct(forge_ir::FuncId),
    Indirect(Value),
}

fn emit_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    target: CallTarget,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    args: &[Value],
) -> SmallVec<[Value; 4]> {
    let inst = match target {
        CallTarget::Direct(id) if !fn_abi.c_variadic => {
            let want = sig_from_fn_abi(fx.tcx, fn_abi);
            if fx.mcx.module.decls.func(id).sig == want {
                let rets: SmallVec<[Type; 4]> = want.returns.iter().map(|r| r.ty).collect();
                fx.bcx.call(id, args, &rets)
            } else {
                // The symbol was first declared with another signature (two
                // clashing extern declarations in one CGU): call it through
                // its address, with this call site signature.
                let sig = fx.bcx.func.import_signature(want);
                let addr = fx.symbol_addr(IrSym::Func(id));
                fx.bcx.call_indirect(sig, addr, args)
            }
        }
        CallTarget::Direct(id) => {
            let sig = sig_from_fn_abi(fx.tcx, fn_abi);
            let sig = fx.bcx.func.import_signature(sig);
            let addr = fx.symbol_addr(IrSym::Func(id));
            fx.bcx.call_indirect(sig, addr, args)
        }
        CallTarget::Indirect(callee) => {
            let sig = sig_from_fn_abi(fx.tcx, fn_abi);
            let sig = fx.bcx.func.import_signature(sig);
            fx.bcx.call_indirect(sig, callee, args)
        }
    };
    let results = fx.bcx.func.inst_results(inst).collect();
    crate::base::invoke_after_call(fx, fn_abi.can_unwind);
    results
}

/// Calls `f` with the sret pointer (if any), then stores the call results into `ret_place`.
fn with_call_return_arg<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    ret_abi: &ArgAbi<'tcx, Ty<'tcx>>,
    ret_place: CPlace<'tcx>,
    f: impl FnOnce(&mut FunctionCx<'_, '_, 'tcx>, Option<Value>) -> SmallVec<[Value; 4]>,
) {
    let (tmp_place, ret_ptr) = match ret_abi.mode {
        PassMode::Indirect { .. } => match ret_place.try_to_ptr() {
            Some(p) => (None, Some(p.get_addr(fx))),
            None => {
                let place = CPlace::new_stack_slot(fx, ret_abi.layout);
                let a = place.to_ptr().get_addr(fx);
                (Some(place), Some(a))
            }
        },
        _ => (None, None),
    };
    let results = f(fx, ret_ptr);
    match ret_abi.mode {
        PassMode::Ignore => {}
        PassMode::Direct(_) => {
            let v = match ret_abi.layout.backend_repr {
                BackendRepr::Scalar(s) => {
                    let v = abi_bool(fx, results[0], s);
                    fx.mark_value(CValue::by_val(v, ret_abi.layout))
                }
                BackendRepr::SimdVector { .. } => unpack_direct_simd(fx, ret_abi.layout, &results),
                _ => fx.mark_value(CValue::by_val(results[0], ret_abi.layout)),
            };
            ret_place.write_cvalue(fx, v)
        }
        PassMode::Pair(..) => {
            let (a, b) = match ret_abi.layout.backend_repr {
                BackendRepr::ScalarPair { a, b, .. } => (abi_bool(fx, results[0], a), abi_bool(fx, results[1], b)),
                _ => (results[0], results[1]),
            };
            let v = fx.mark_value(CValue::by_val_pair(a, b, ret_abi.layout));
            ret_place.write_cvalue(fx, v)
        }
        PassMode::Cast { ref cast, .. } => {
            let parts = cast_target_to_params(cast);
            if let Some(dst) = ret_place.try_to_ptr() {
                store_casted_value(fx, dst, ret_place.layout().size, &parts, &results);
            } else {
                let v = from_casted_value(fx, &results, ret_place.layout(), &parts);
                ret_place.write_cvalue(fx, v);
            }
        }
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => bug(format_args!("unsized return")),
        PassMode::Indirect { .. } => {
            if let Some(tmp) = tmp_place {
                let v = tmp.to_cvalue(fx);
                ret_place.write_cvalue(fx, v);
            }
        }
        #[cfg(forge_rustc_1_101)]
        PassMode::IndirectUnsized { .. } => bug(format_args!("unsized return")),
    }
}

/// What follows a call once its result is in the destination.
#[derive(Copy, Clone)]
pub(crate) enum CallExit {
    /// Continue at this block. `None`: the call does not return.
    Jump(Option<Block>),
    /// `become`: return from the function.
    Return,
}

impl CallExit {
    pub(crate) fn finish(self, fx: &mut FunctionCx<'_, '_, '_>) {
        match self {
            CallExit::Jump(Some(t)) => fx.bcx.jump(t, &[]),
            CallExit::Jump(None) => fx.bcx.trap(1),
            CallExit::Return => codegen_return(fx),
        }
    }
}

pub(crate) fn codegen_terminator_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    func: &Operand<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    destination: Place<'tcx>,
    target: Option<BasicBlock>,
) {
    let target = target.map(|t| fx.get_block(t));
    codegen_call(fx, source_info, func, args, destination, CallExit::Jump(target))
}

/// `become func(args)`: the callee returns for this function. On wasm32 it
/// is a tail call the backend guarantees ([`emit_guaranteed_tail_call`]).
pub(crate) fn codegen_tail_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    func: &Operand<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
) {
    codegen_call(fx, source_info, func, args, Place::return_place(), CallExit::Return)
}

/// A call's argument, before the ABI splits it.
struct CallArg<'tcx> {
    value: CValue<'tcx>,
    is_owned: bool,
}

/// `become` on wasm32, where `return_call` frees the caller's frame before
/// the callee runs:
///
/// ```text
/// p = call @__forge_wasm_musttail(callee)
/// results = call_indirect sig, p(args)
/// return results
/// ```
/// The marker returns the address it is given, so the call cannot be
/// inlined, given another signature or taken for another call, and
/// `forge-wasm` lowers the pair to `return_call callee`
/// (`return_call_indirect` for a function pointer or a method), or refuses
/// the function when the call is no longer in tail position.
///
/// rustc gives the callee the caller's signature, so each argument has the
/// caller's own incoming parameter to go in:
///
/// * the return pointer is the caller's;
/// * an argument passed by reference would point into the frame that is
///   about to go, so it is copied to a temporary, then (all arguments
///   read) into the memory the caller's own parameter points to, which
///   the caller's caller owns, and that pointer is passed. This is what
///   rustc does for LLVM.
fn emit_guaranteed_tail_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    span: rustc_span::Span,
    target: CallTarget,
    first_arg_override: Option<Value>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    call_args: SmallVec<[CallArg<'tcx>; 4]>,
) {
    let unsupported = |fx: &FunctionCx<'_, '_, 'tcx>, what: &str| -> ! {
        fx.tcx.dcx().span_fatal(span, format!("rustc_codegen_forge: an explicit tail call {what} is not supported on wasm32"))
    };
    let caller = fx.fn_abi;
    if fn_abi.c_variadic || caller.c_variadic {
        unsupported(fx, "of or from a C-variadic function");
    }
    let indirect = |mode: &PassMode| matches!(mode, PassMode::Indirect { .. });
    if !returns_like_caller(fx, fn_abi) || fn_abi.args.len() != caller.args.len() {
        unsupported(fx, "with another signature than its caller's");
    }
    let entry = fx.bcx.func.entry_block().expect("a function being lowered has an entry block");
    let incoming: SmallVec<[Value; 8]> = SmallVec::from_slice(fx.bcx.func.block_params(entry));
    let mut next = 0;
    let mut vals: SmallVec<[Value; 8]> = SmallVec::new();
    if indirect(&fn_abi.ret.mode) {
        vals.push(incoming[0]);
        next = 1;
    }
    // Every argument is read before any of the caller's parameters is
    // written: `become f(b, a)` swaps them.
    let mut by_ref: SmallVec<[(CPlace<'tcx>, Value); 2]> = SmallVec::new();
    for (i, a) in call_args.into_iter().enumerate() {
        let arg_abi = &fn_abi.args[i];
        let mine = &caller.args[i];
        let at = next;
        next += arg_abi_param_count(fx.tcx, mine);
        if i == 0 && let Some(receiver) = first_arg_override {
            vals.push(receiver);
        } else if arg_abi.layout.is_unsized() {
            unsupported(fx, "with an unsized argument");
        } else if indirect(&arg_abi.mode) {
            if !indirect(&mine.mode) || mine.layout.is_unsized() || mine.layout.size != arg_abi.layout.size {
                unsupported(fx, "with another signature than its caller's");
            }
            let tmp = CPlace::new_stack_slot(fx, arg_abi.layout);
            tmp.write_cvalue(fx, a.value);
            by_ref.push((tmp, incoming[at]));
            vals.push(incoming[at]);
        } else {
            vals.extend(adjust_arg_for_abi(fx, a.value, arg_abi, a.is_owned));
        }
    }
    for (tmp, dst) in by_ref {
        let v = tmp.to_cvalue(fx);
        CPlace::for_ptr(Pointer::new(dst), v.layout()).write_cvalue(fx, v);
    }
    let callee = match target {
        CallTarget::Direct(id) => fx.symbol_addr(IrSym::Func(id)),
        CallTarget::Indirect(v) => v,
    };
    let ptr = fx.ptr_ty();
    let marker = fx.mcx.lib_func(forge_ir::wasm_intrinsic::MUSTTAIL, &[ptr], &[ptr]);
    let marked = fx.bcx.call(marker, &[callee], &[ptr]);
    let marked = fx.bcx.func.first_result(marked);
    let sig = fx.bcx.func.import_signature(sig_from_fn_abi(fx.tcx, fn_abi));
    let call = fx.bcx.call_indirect(sig, marked, &vals);
    let results: SmallVec<[Value; 4]> = fx.bcx.func.inst_results(call).collect();
    fx.bcx.ret(&results);
}

fn codegen_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    func: &Operand<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    destination: Place<'tcx>,
    exit: CallExit,
) {
    let func = codegen_operand(fx, func);
    let fn_sig = func.layout().ty.fn_sig(fx.tcx);
    let ret_place = codegen_place(fx, destination);

    let instance = if let ty::FnDef(def_id, fn_args) = *func.layout().ty.kind() {
        let instance =
            Instance::expect_resolve(fx.tcx, fx.typing_env(), def_id, fn_args.no_bound_vars().unwrap(), source_info.span);
        if rustc_codegen_ssa::base::is_call_from_compiler_builtins_to_upstream_monomorphization(fx.tcx, instance) {
            fx.bcx.trap(2);
            return;
        }
        match instance.def {
            InstanceKind::Intrinsic(_) => {
                // rustc rejects `become` on an intrinsic.
                let CallExit::Jump(target) = exit else { bug(format_args!("tail call of the intrinsic {instance:?}")) };
                match crate::intrinsics::codegen_intrinsic_call(fx, instance, args, ret_place, target, source_info) {
                    Ok(()) => return,
                    Err(instance) => Some(instance),
                }
            }
            InstanceKind::LlvmIntrinsic(_) => {
                let name = fx.tcx.symbol_name(instance).name;
                crate::simd::codegen_llvm_intrinsic_call(fx, name, args, ret_place, source_info.span);
                exit.finish(fx);
                return;
            }
            InstanceKind::Shim(ShimKind::DropGlue(_, None)) => {
                exit.finish(fx);
                return;
            }
            InstanceKind::Item(_) => {
                if crate::simd::codegen_x86_std_detect_call(fx, instance, args, ret_place, exit)
                    || crate::simd::codegen_x86_avx2_helper_call(fx, instance, args, ret_place, exit)
                    || crate::simd::codegen_a64_neon_ldst_call(fx, instance, args, ret_place, exit)
                {
                    return;
                }
                Some(instance)
            }
            _ => Some(instance),
        }
    } else {
        None
    };

    let extra_args = &args[fn_sig.inputs().skip_binder().len()..];
    let extra_args = fx
        .tcx
        .mk_type_list_from_iter(extra_args.iter().map(|a| fx.monomorphize(a.node.ty(fx.mir, fx.tcx))));
    let fn_abi = match instance {
        Some(inst) => fx.fn_abi_of_instance(inst, extra_args),
        None => fx.fn_abi_of_fn_ptr(fn_sig, extra_args),
    };

    let fn_abi = native_fn_abi(fx.tcx, fn_abi);
    let is_cold = fn_sig.abi() == ExternAbi::RustCold
        || instance.is_some_and(|i| fx.tcx.codegen_instance_attrs(i.def).flags.contains(CodegenFnAttrFlags::COLD));
    if is_cold {
        let b = fx.bcx.current_block().unwrap();
        fx.bcx.set_cold(b);
    }

    // Untuple the "rust-call" argument pack.
    let mut call_args: SmallVec<[CallArg<'tcx>; 4]> = if fn_sig.abi() == ExternAbi::RustCall {
        let (self_arg, pack) = match args {
            [pack] => (None, pack),
            [self_arg, pack] => (Some(self_arg), pack),
            _ => bug(format_args!("rust-call abi requires one or two arguments")),
        };
        let mut v = SmallVec::new();
        if let Some(s) = self_arg {
            v.push(CallArg { value: codegen_operand(fx, &s.node), is_owned: matches!(s.node, Operand::Move(_)) });
        }
        let pack_v = codegen_operand(fx, &pack.node);
        let ty::Tuple(tys) = pack_v.layout().ty.kind() else { bug(format_args!("rust-call pack isn't a tuple")) };
        for i in 0..tys.len() {
            v.push(CallArg { value: pack_v.value_field(fx, FieldIdx::new(i)), is_owned: matches!(pack.node, Operand::Move(_)) });
        }
        v
    } else {
        args.iter()
            .map(|a| CallArg { value: codegen_operand(fx, &a.node), is_owned: matches!(a.node, Operand::Move(_)) })
            .collect()
    };

    if instance.is_some_and(|i| i.def.requires_caller_location(fx.tcx)) {
        let loc = fx.get_caller_location(source_info);
        call_args.push(CallArg { value: loc, is_owned: false });
    }
    assert_eq!(fn_abi.args.len(), call_args.len(), "argument count mismatch for {:?}", instance);

    let (call_target, first_arg_override) = match instance {
        Some(Instance { def: InstanceKind::Virtual(_, idx), .. }) => {
            let (ptr, method) = get_ptr_and_method_ref(fx, call_args[0].value, idx);
            (CallTarget::Indirect(method), Some(ptr.get_addr(fx)))
        }
        Some(instance) => (CallTarget::Direct(fx.mcx.get_func(instance)), None),
        None => {
            let f = func.load_scalar(fx);
            (CallTarget::Indirect(f), None)
        }
    };

    // wasm32: a call followed by a return keeps the caller's frame unless
    // the backend is told to make it a tail call, so `become` is marked for
    // `forge-wasm` to guarantee, or refused.
    if let CallExit::Return = exit
        && fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32
    {
        emit_guaranteed_tail_call(fx, source_info.span, call_target, first_arg_override, fn_abi, call_args);
        return;
    }

    let call = |fx: &mut FunctionCx<'_, '_, 'tcx>, ret_ptr: Option<Value>| {
        let mut vals: SmallVec<[Value; 8]> = ret_ptr.into_iter().collect();
        vals.extend(first_arg_override);
        let skip = usize::from(first_arg_override.is_some());
        for (i, a) in call_args.into_iter().enumerate().skip(skip) {
            let arg_abi = call_arg_abi(fx.tcx, fn_abi.c_variadic, &fn_abi.args[i]);
            vals.extend(adjust_arg_for_abi(fx, a.value, &arg_abi, a.is_owned));
        }
        // `sysv64` and `win64` take variable arguments like the C ABI of
        // their platform; `sig_from_fn_abi` selects the convention.
        if fn_abi.c_variadic
            && !matches!(fn_abi.conv, CanonAbi::C | CanonAbi::X86(rustc_abi::X86Call::SysV64 | rustc_abi::X86Call::Win64))
        {
            fx.tcx.dcx().span_fatal(source_info.span, format!("variadic call for the {:?} ABI is not supported by rustc_codegen_forge", fn_abi.conv));
        }
        emit_call(fx, call_target, fn_abi, &vals)
    };

    // `become`: the callee's results are this function's, register for
    // register, and its return slot is this function's. The return follows
    // the call with nothing in between (no copy through the return place, no
    // `bool` mask): the shape the backends turn into a jump, at every
    // optimization level.
    if let CallExit::Return = exit
        && returns_like_caller(fx, fn_abi)
    {
        let ret_ptr = match fn_abi.ret.mode {
            PassMode::Indirect { .. } => Some(ret_place.to_ptr().get_addr(fx)),
            _ => None,
        };
        let results = call(fx, ret_ptr);
        fx.bcx.ret(&results);
        return;
    }

    with_call_return_arg(fx, &fn_abi.ret, ret_place, call);
    exit.finish(fx);
}

/// Whether a callee with `fn_abi` hands its result back the way the function
/// being compiled does: in the same registers, or in a return slot of the
/// same size.
fn returns_like_caller<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> bool {
    let indirect = |abi: &FnAbi<'tcx, Ty<'tcx>>| matches!(abi.ret.mode, PassMode::Indirect { .. });
    indirect(fn_abi) == indirect(fx.fn_abi)
        && fn_abi.ret.layout.size == fx.fn_abi.ret.layout.size
        && sig_from_fn_abi(fx.tcx, fn_abi).returns == fx.bcx.func.sig.returns
}

/// Splits a `dyn Trait` receiver into `(data pointer, method pointer)`.
fn get_ptr_and_method_ref<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, mut arg: CValue<'tcx>, idx: usize) -> (Pointer, Value) {
    if let BackendRepr::Scalar(_) = arg.layout().backend_repr {
        while !arg.layout().ty.is_raw_ptr() && !arg.layout().ty.is_ref() {
            let (idx, _) = arg.layout().non_1zst_field(fx).expect("DispatchFromDyn type with more than one field");
            arg = arg.value_field(fx, idx);
        }
    }
    let (ptr, vtable) = if let BackendRepr::ScalarPair { .. } = arg.layout().backend_repr {
        let (p, v) = arg.load_scalar_pair(fx);
        (Pointer::new(p), v)
    } else {
        let (p, v) = arg.try_to_ptr().unwrap();
        (p, v.unwrap())
    };
    let method = crate::base::vtable_entry(fx, vtable, idx);
    (ptr, method)
}

pub(crate) fn codegen_drop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    source_info: mir::SourceInfo,
    drop_place: CPlace<'tcx>,
    target: BasicBlock,
) {
    let ty = drop_place.layout().ty;
    let drop_instance = Instance::resolve_drop_glue(fx.tcx, ty);
    let ret_block = fx.get_block(target);
    if let InstanceKind::Shim(ShimKind::DropGlue(_, None)) = drop_instance.def {
        fx.bcx.jump(ret_block, &[]);
        return;
    }
    match ty.kind() {
        ty::Dynamic(..) => {
            let (ptr, vtable) = drop_place.to_ptr_unsized();
            let ptr = ptr.get_addr(fx);
            let drop_fn = crate::base::vtable_entry(fx, vtable, ty::COMMON_VTABLE_ENTRIES_DROPINPLACE);
            let is_null = fx.bcx.icmp_imm(IntCC::Eq, drop_fn, 0);
            let cont = fx.bcx.create_block();
            fx.bcx.brif(is_null, ret_block, &[], cont, &[]);
            fx.bcx.switch_to_block(cont);
            fx.bcx.seal_block(cont);
            let virtual_drop =
                Instance { def: InstanceKind::Virtual(drop_instance.def_id(), 0), args: drop_instance.args };
            let fn_abi = fx.fn_abi_of_instance(virtual_drop, ty::List::empty());
            emit_call(fx, CallTarget::Indirect(drop_fn), fn_abi, &[ptr]);
            fx.bcx.jump(ret_block, &[]);
        }
        _ => {
            let fn_abi = fx.fn_abi_of_instance(drop_instance, ty::List::empty());
            let arg_value = drop_place.place_ref(fx, fx.layout_of(Ty::new_mut_ref(fx.tcx, fx.tcx.lifetimes.re_erased, ty)));
            let mut args = adjust_arg_for_abi(fx, arg_value, &fn_abi.args[0], true);
            if drop_instance.def.requires_caller_location(fx.tcx) {
                let loc = fx.get_caller_location(source_info);
                args.extend(adjust_arg_for_abi(fx, loc, &fn_abi.args[1], false));
            }
            let id = fx.mcx.get_func(drop_instance);
            emit_call(fx, CallTarget::Direct(id), fn_abi, &args);
            fx.bcx.jump(ret_block, &[]);
        }
    }
}

pub(crate) fn codegen_return(fx: &mut FunctionCx<'_, '_, '_>) {
    let fn_abi = fx.fn_abi;
    match fn_abi.ret.mode {
        #[cfg(not(forge_rustc_1_101))]
        PassMode::Indirect { meta_attrs: Some(_), .. } => bug(format_args!("unsized return")),
        PassMode::Ignore | PassMode::Indirect { .. } => fx.bcx.ret(&[]),
        #[cfg(forge_rustc_1_101)]
        PassMode::IndirectUnsized { .. } => bug(format_args!("unsized return")),
        PassMode::Direct(_) => {
            let place = fx.get_local_place(RETURN_PLACE);
            let val = place.to_cvalue(fx);
            if matches!(fn_abi.ret.layout.backend_repr, BackendRepr::SimdVector { .. }) {
                let vals = pack_direct_simd(fx, val);
                fx.bcx.ret(&vals);
            } else {
                let v = val.load_scalar(fx);
                let want = fx.bcx.func.sig.returns[0].ty;
                let v = fx.bitcast_to(v, want);
                fx.bcx.ret(&[v]);
            }
        }
        PassMode::Pair(..) => {
            let place = fx.get_local_place(RETURN_PLACE);
            let (a, b) = place.to_cvalue(fx).load_scalar_pair(fx);
            fx.bcx.ret(&[a, b]);
        }
        PassMode::Cast { ref cast, .. } => {
            let place = fx.get_local_place(RETURN_PLACE);
            let v = place.to_cvalue(fx);
            let vals = to_casted_value(fx, v, cast);
            fx.bcx.ret(&vals);
        }
    }
}

#[allow(dead_code)]
pub(crate) fn instance_is_cold(tcx: TyCtxt<'_>, instance: Instance<'_>) -> bool {
    tcx.codegen_instance_attrs(instance.def).flags.contains(CodegenFnAttrFlags::COLD)
}

#[cfg(test)]
#[test]
fn direct_simd_plan_matches_llvm_across_targets() {
    use rustc_target::spec::Arch;
    use DirectSimdPlan as P;
    use SimdElemKind as E;

    // 8-byte and 16-byte vectors continue to use the pre-existing F64/V128 carrier paths (unchanged by sub-8-byte SIMD lowering);
    // 32-byte vectors use V256 and 64-byte vectors V512 on x86-64.
    for arch in [Arch::AArch64, Arch::X86_64, Arch::Wasm32] {
        assert_eq!(direct_simd_plan_for_shape(&arch, false, 8, 8, E::Int, 1), Some(P::Direct(Type::F64)));
        assert_eq!(direct_simd_plan_for_shape(&arch, false, 16, 16, E::Int, 1), Some(P::Direct(Type::V128)));
        let expected_32 = if arch == Arch::X86_64 { Some(P::Direct(Type::V256)) } else { None };
        assert_eq!(direct_simd_plan_for_shape(&arch, false, 32, 8, E::Int, 4), expected_32);
        let expected_64 = if arch == Arch::X86_64 { Some(P::Direct(Type::V512)) } else { None };
        assert_eq!(direct_simd_plan_for_shape(&arch, false, 64, 16, E::Int, 4), expected_64);
        assert_eq!(direct_simd_plan_for_shape(&arch, false, 64, 16, E::F32, 4), expected_64);
    }

    // AArch64 (Darwin, Linux, Windows): all 10 sub-8-byte SIMD shapes.
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 1, 1, E::Int, 1),
        Some(P::AArch64D64 { count: 1, elem_bytes: 1, lane_stride: 8 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 2, 1, E::Int, 2),
        Some(P::AArch64D64 { count: 1, elem_bytes: 2, lane_stride: 8 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 4, 1, E::Int, 4),
        Some(P::AArch64D64 { count: 1, elem_bytes: 4, lane_stride: 8 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 4, 1, E::F32, 4),
        Some(P::AArch64D64 { count: 1, elem_bytes: 4, lane_stride: 8 })
    );
    assert_eq!(direct_simd_plan_for_shape(&Arch::AArch64, false, 2, 1, E::F16, 2), Some(P::Direct(Type::F16)));
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 4, 2, E::F16, 2),
        Some(P::AArch64D64 { count: 1, elem_bytes: 4, lane_stride: 8 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 2, 2, E::Int, 1),
        Some(P::AArch64D64 { count: 2, elem_bytes: 1, lane_stride: 4 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 4, 2, E::Int, 2),
        Some(P::AArch64D64 { count: 2, elem_bytes: 2, lane_stride: 4 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::AArch64, false, 4, 4, E::Int, 1),
        Some(P::AArch64D64 { count: 4, elem_bytes: 1, lane_stride: 2 })
    );
    assert_eq!(direct_simd_plan_for_shape(&Arch::AArch64, false, 4, 3, E::Int, 1), Some(P::SplitI8x3));
    assert_eq!(P::SplitI8x3.param_count(), 3);
    assert_eq!(P::SplitI8x3.abi_params().len(), 3);

    // x86-64 (SysV and Win64): all 10 sub-8-byte SIMD shapes.
    assert_eq!(direct_simd_plan_for_shape(&Arch::X86_64, false, 1, 1, E::Int, 1), Some(P::Direct(Type::I8)));
    assert_eq!(direct_simd_plan_for_shape(&Arch::X86_64, false, 2, 1, E::Int, 2), Some(P::Direct(Type::I16)));
    assert_eq!(direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 1, E::Int, 4), Some(P::Direct(Type::I32)));
    assert_eq!(direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 1, E::F32, 4), Some(P::Direct(Type::F32)));
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::X86_64, false, 2, 1, E::F16, 2),
        Some(P::V128Packed { packed_bytes: 2 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 2, E::F16, 2),
        Some(P::V128Packed { packed_bytes: 4 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::X86_64, false, 2, 2, E::Int, 1),
        Some(P::V128Packed { packed_bytes: 2 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 4, E::Int, 1),
        Some(P::V128Packed { packed_bytes: 4 })
    );
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 2, E::Int, 2),
        Some(P::V128Packed { packed_bytes: 4 })
    );
    assert_eq!(direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 3, E::Int, 1), Some(P::SplitI8x3));

    // wasm32: direct sub-8-byte SIMD requires simd128 and rejects sret-packed shapes.
    assert_eq!(direct_simd_plan_for_shape(&Arch::Wasm32, false, 4, 4, E::Int, 1), None);
    assert_eq!(direct_simd_plan_for_shape(&Arch::Wasm32, true, 2, 1, E::F16, 2), Some(P::Direct(Type::F16)));
    assert_eq!(
        direct_simd_plan_for_shape(&Arch::Wasm32, true, 4, 4, E::Int, 1),
        Some(P::V128Packed { packed_bytes: 4 })
    );
    assert_eq!(direct_simd_plan_for_shape(&Arch::Wasm32, true, 4, 3, E::Int, 1), None);
    assert_eq!(direct_simd_plan_for_shape(&Arch::Wasm32, true, 4, 2, E::F16, 2), None);

    // Unsupported architectures or shapes fall back cleanly (`None` -> fatal).
    assert_eq!(direct_simd_plan_for_shape(&Arch::RiscV64, false, 4, 4, E::Int, 1), None);
    assert_eq!(direct_simd_plan_for_shape(&Arch::AArch64, false, 3, 3, E::Int, 1), None);
    assert_eq!(direct_simd_plan_for_shape(&Arch::X86_64, false, 4, 4, E::Other, 1), None);
}

#[allow(dead_code)]
fn _assert_layout_helpers<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, t: Ty<'tcx>) -> TyAndLayout<'tcx> {
    fx.layout_of(t)
}
