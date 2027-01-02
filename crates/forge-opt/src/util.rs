//! Shared helpers for the passes: constants, edges, use counts, CFG utilities.

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;

use forge_ir::analysis::{Cfg, DomTree, LoopInfo, reverse_postorder};
use forge_ir::*;
use smallvec::SmallVec;

/// Combines `(opt_cap, opt_size, opt_speed)` across source functions for a shared helper
/// or canonical merged body.
///
/// Picks the least size-restricted `opt_size` (`None < Size < MinSize`) and
/// the highest optimization level (`0` = uncapped, otherwise `max(opt_cap)`),
/// so a helper shared only by `-Oz` callers stays `-Oz` while a helper shared
/// with an `-O2`/`-O3` caller is not degraded to size optimization.
pub(crate) fn combine_opt_meta<'a>(funcs: impl IntoIterator<Item = &'a Function>) -> (u8, OptSize, bool) {
    let mut speed = false;
    let mut cap: Option<u8> = None;
    let mut size: Option<OptSize> = None;
    for f in funcs {
        speed |= f.opt_speed;
        cap = Some(match cap {
            None => f.opt_cap,
            Some(0) => 0,
            Some(_) if f.opt_cap == 0 => 0,
            Some(c) => c.max(f.opt_cap),
        });
        size = Some(match size {
            None => f.opt_size,
            Some(s) => s.min(f.opt_size),
        });
    }
    (cap.unwrap_or(0), size.unwrap_or(OptSize::None), speed)
}

/// Whether `callee` is an in-place x86-64 inline assembly call
/// (`forge_ir::x86_intrinsic::X86_ASM_PREFIX`), which can depend on its
/// frame/`[rip]` position and requires literal `SymbolAddr` operands for `sym`
/// relocations, or the AArch64 pseudo-op that stores the registers of its
/// function ([`forge_ir::a64_intrinsic::A64_SAVE_REGISTERS`]).
#[inline]
pub(crate) fn is_inline_asm_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    let name = &decls.func(callee).name;
    name.starts_with(forge_ir::x86_intrinsic::X86_ASM_PREFIX) || name == forge_ir::a64_intrinsic::A64_SAVE_REGISTERS
}

/// Whether `id` reads its return address or frame. Only a `noinline`
/// function can do so. Keep its original caller and frame intact.
pub(crate) fn reads_return_address(m: &Module, id: FuncId) -> bool {
    m.decls.func(id).inline == InlineHint::Never && m.body(id).is_some_and(|f| f.reads_frame(m.decls.frame_address()))
}

/// Whether `i` is half of a guaranteed WebAssembly tail call (Rust's
/// `become`): the call of the `__forge_wasm_musttail` marker
/// (`forge_ir::wasm_intrinsic::MUSTTAIL`), or the `call_indirect` of its
/// result. The backend needs the two as the frontend left them: the marker's
/// operand a literal `symbol_addr` where the callee is named (a
/// `return_call`, the only tail call there is between some return
/// conventions), its result read by that one call, and the call followed by
/// the `return` of its results.
///
/// A call of Swift's `swifttailcc` ([`forge_ir::CallConv::SwiftTail`]) is one
/// on every target: the `return` follows it.
pub(crate) fn is_musttail_call(f: &Function, decls: &ModuleDecls, i: Inst) -> bool {
    let marker = |callee: FuncId| {
        let d = decls.func(callee);
        d.linkage == Linkage::Import && d.name == forge_ir::wasm_intrinsic::MUSTTAIL
    };
    match *f.inst(i) {
        InstData::Call { callee, .. } => marker(callee) || decls.func(callee).sig.is_swift_tail(),
        InstData::CallIndirect { sig, .. } if f.sigs[sig.index()].is_swift_tail() => true,
        InstData::CallIndirect { callee, .. } => {
            matches!(f.value_inst_data(f.resolve(callee)), Some(&InstData::Call { callee, .. }) if marker(callee))
        }
        _ => false,
    }
}

/// Whether a call of `callee` belongs to the Swift asynchronous function it is
/// in, whose frame it ends or writes in: no other function may hold it.
pub(crate) fn is_swift_async_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    let d = decls.func(callee);
    d.sig.is_swift_tail() || d.name == forge_ir::SWIFT_ASYNC_CONTEXT
}

/// Whether `d` is a pure register-to-register backend instruction intrinsic
/// (lowered in place to a single target instruction without memory effects,
/// control flow, or call-clobber overhead).
#[inline]
pub(crate) fn is_pure_backend_intrinsic(d: &FuncDecl) -> bool {
    d.linkage == Linkage::Import
        && (forge_ir::x86_intrinsic::is_pure_x86_intrinsic(&d.name)
            || forge_ir::wasm_intrinsic::is_pure(&d.name)
            || forge_ir::a64_intrinsic::is_pure(&d.name))
}

/// A prefetch can stay in the instruction stream without reading, writing
/// or capturing any memory visible to the program.
#[inline]
pub(crate) fn is_prefetch_hint(d: &FuncDecl) -> bool {
    d.linkage == Linkage::Import
        && matches!(
            d.name.as_str(),
            "__forge_a64_prefetch" | "__forge_x86_prefetch"
        )
        && d.sig.returns.is_empty()
        && d.sig
            .params
            .iter()
            .map(|p| p.ty)
            .eq([Type::PTR, Type::I32, Type::I32, Type::I32])
}

/// A call that can leave memory and floating-point facts intact. Unlike a
/// pure intrinsic, a hardware hint should neither move nor disappear.
#[inline]
pub(crate) fn preserves_memory(d: &FuncDecl) -> bool {
    is_pure_backend_intrinsic(d) || is_prefetch_hint(d)
}

/// Whether `callee` is a standard C99/libm deterministic floating-point math
/// function with exact matching signature, imported and `nounwind`.
///
/// Such functions depend only on their scalar arguments (and the ambient FP
/// rounding mode), read no addressable memory, and write no addressable memory
/// (some libc implementations may set TLS `errno` on domain/range errors, so
/// callers that CSE or hoist them must preserve `errno` / FP-environment
/// observability by clearing across any non-math call, atomic, or fence, and
/// opting out when the function accesses `errno` or `fenv`).
pub(crate) fn is_pure_math_libcall(decls: &ModuleDecls, callee: FuncId) -> bool {
    let d = decls.func(callee);
    if d.linkage != Linkage::Import || !d.nounwind || decls.may_unwind(callee) {
        return false;
    }
    let params = &d.sig.params;
    let rets = &d.sig.returns;
    if rets.len() != 1 {
        return false;
    }
    let rty = rets[0].ty;
    match (params.as_slice(), rty) {
        ([AbiParam { ty: Type::F32, .. }], Type::F32) => matches!(
            d.name.as_str(),
            "sinf"
                | "cosf"
                | "tanf"
                | "asinf"
                | "acosf"
                | "atanf"
                | "sinhf"
                | "coshf"
                | "tanhf"
                | "asinhf"
                | "acoshf"
                | "atanhf"
                | "expf"
                | "exp2f"
                | "expm1f"
                | "logf"
                | "log2f"
                | "log10f"
                | "log1pf"
                | "sqrtf"
                | "cbrtf"
                | "erff"
                | "erfcf"
                | "ceilf"
                | "floorf"
                | "truncf"
                | "roundf"
                | "rintf"
                | "nearbyintf"
                | "fabsf"
        ),
        ([AbiParam { ty: Type::F64, .. }], Type::F64) => matches!(
            d.name.as_str(),
            "sin"
                | "cos"
                | "tan"
                | "asin"
                | "acos"
                | "atan"
                | "sinh"
                | "cosh"
                | "tanh"
                | "asinh"
                | "acosh"
                | "atanh"
                | "exp"
                | "exp2"
                | "expm1"
                | "log"
                | "log2"
                | "log10"
                | "log1p"
                | "sqrt"
                | "cbrt"
                | "erf"
                | "erfc"
                | "ceil"
                | "floor"
                | "trunc"
                | "round"
                | "rint"
                | "nearbyint"
                | "fabs"
        ),
        ([AbiParam { ty: Type::F32, .. }, AbiParam { ty: Type::F32, .. }], Type::F32) => matches!(
            d.name.as_str(),
            "atan2f" | "powf" | "hypotf" | "fmodf" | "remainderf" | "copysignf"
        ),
        ([AbiParam { ty: Type::F64, .. }, AbiParam { ty: Type::F64, .. }], Type::F64) => matches!(
            d.name.as_str(),
            "atan2" | "pow" | "hypot" | "fmod" | "remainder" | "copysign"
        ),
        ([AbiParam { ty: Type::F32, .. }, AbiParam { ty: Type::I32, .. }], Type::F32) => d.name == "__powisf2",
        ([AbiParam { ty: Type::F64, .. }, AbiParam { ty: Type::I32, .. }], Type::F64) => d.name == "__powidf2",
        ([AbiParam { ty: Type::F32, .. }, AbiParam { ty: Type::F32, .. }, AbiParam { ty: Type::F32, .. }], Type::F32) => {
            d.name == "fmaf"
        }
        ([AbiParam { ty: Type::F64, .. }, AbiParam { ty: Type::F64, .. }, AbiParam { ty: Type::F64, .. }], Type::F64) => {
            d.name == "fma"
        }
        _ => false,
    }
}

/// Whether `callee` may inspect or mutate thread-local `errno` or the floating-
/// point environment (rounding mode / exception flags).
#[inline]
pub(crate) fn is_fp_env_or_errno_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    matches!(
        decls.func(callee).name.as_str(),
        "__errno_location"
            | "__error"
            | "_errno"
            | "___errno"
            | "__errno"
            | "fesetround"
            | "fegetround"
            | "feclearexcept"
            | "fetestexcept"
            | "feraiseexcept"
            | "fegetenv"
            | "fesetenv"
            | "feupdateenv"
            | "feholdexcept"
    )
}

/// Whether `d` is an in-place backend instruction intrinsic (including
/// memory-accessing single-instruction intrinsics such as `vbroadcastf128`,
/// `vmaskmovps`, and `prefetch`, excluding fixed-ABI `RawCall` ops like
/// `cpuid`/`xgetbv`).
#[inline]
pub(crate) fn is_backend_intrinsic(d: &FuncDecl) -> bool {
    d.linkage == Linkage::Import
        && (forge_ir::x86_intrinsic::lookup_x86_intrinsic(&d.name)
            .is_some_and(|(s, _)| s.kind != forge_ir::x86_intrinsic::X86IntrinsicKind::RawCall)
            || forge_ir::wasm_intrinsic::is_pure(&d.name)
            || forge_ir::a64_intrinsic::is_intrinsic(&d.name))
}

thread_local! {
    /// When `true` on the current worker thread, early per-function passes
    /// (`sroa`, `slotfwd`, `cse`, `tagphi`) leave stack slots of size `>= 32`
    /// bytes intact so generic SIMD helpers retaining feature-blocked calls do
    /// not prematurely split `__m256*` values into scalar `i64` phis/copies
    /// before being inlined into a feature-unlocking (`avx`/`avx2`/`fma`) caller.
    static DEFER_WIDE_SLOTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub(crate) fn defer_wide_slots() -> bool {
    DEFER_WIDE_SLOTS.with(|c| c.get())
}

pub(crate) struct DeferWideSlotsGuard(bool);

impl DeferWideSlotsGuard {
    #[inline]
    pub(crate) fn enter(defer: bool) -> Self {
        let prev = DEFER_WIDE_SLOTS.with(|c| c.replace(defer));
        Self(prev)
    }
}

impl Drop for DeferWideSlotsGuard {
    #[inline]
    fn drop(&mut self) {
        DEFER_WIDE_SLOTS.with(|c| c.set(self.0));
    }
}

/// Whether every use of a slot address in this block (or outlined suffix)
/// stays in the region. All of the slot's `StackAddr`s must be in `insts`, and
/// `outside` marks values with uses the scan cannot see.
pub(crate) fn stack_addr_stays_local(
    f: &Function,
    block: Block,
    insts: &[Inst],
    slot: StackSlot,
    outside: &[bool],
    decls: &ModuleDecls,
    summary: impl Fn(FuncId) -> Option<crate::fnattr::Summary>,
) -> bool {
    let mut derived = SmallVec::<[Value; 8]>::new();
    let invoking = f.invoking_call(block);
    let is_unmodified = |mut v: Value| -> bool {
        v = f.resolve(v);
        for _ in 0..8 {
            match f.value_inst_data(v) {
                Some(&InstData::StackAddr { slot: s, offset }) => return s == slot && offset == 0,
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
                _ => return false,
            }
        }
        false
    };
    for &i in insts {
        let local = |v| derived.contains(&f.resolve(v));
        match *f.inst(i) {
            InstData::StackAddr { slot: s, .. } if s == slot => {}
            _ if derived.is_empty() || !f.inst_args(i).into_iter().any(local) => continue,
            InstData::Load { .. } => continue,
            InstData::Store { value, .. } if !local(value) => continue,
            InstData::MemOp { kind, args: [_, src, len] }
                if !local(len) && (kind != MemOpKind::Set || !local(src)) => continue,
            InstData::Unary { op: UnaryOp::NonNull, .. } => {}
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if !(local(a) && local(b)) => {}
            InstData::Binary { op: BinaryOp::Isub, args: [_, b] } if !local(b) => {}
            InstData::Select { cond, .. } if !local(cond) => {}
            InstData::Call { callee, args } => {
                let d = decls.func(callee);
                let terminal = d.noreturn && d.nounwind && invoking != Some(i);
                if !terminal {
                    let s = summary(callee);
                    if f.list(args).iter().enumerate().any(|(k, &a)| {
                        local(a) && !s.is_some_and(|s| s.arg_nocapture(k) && (!s.arg_null_tested(k) || is_unmodified(a)))
                    }) {
                        return false;
                    }
                }
                continue;
            }
            _ => return false,
        }
        let v = f.first_result(i);
        if outside[v.index()] {
            return false;
        }
        derived.push(v);
    }
    true
}

// ------------------------------------------------------------------ constants

#[inline]
pub fn mask(ty: Type, bits: u128) -> u128 {
    let w = ty.bits();
    if w >= 128 { bits } else { bits & ((1u128 << w) - 1) }
}

#[inline]
pub fn sext(ty: Type, bits: u128) -> i128 {
    let s = 128 - ty.bits();
    ((bits << s) as i128) >> s
}

/// Canonical bits of an `iconst` / `fconst` instruction.
pub fn inst_const_bits(d: &InstData) -> Option<(Type, u128)> {
    match *d {
        InstData::Iconst { ty, imm } => Some((ty, mask(ty, imm as i128 as u128))),
        InstData::Fconst { ty, bits } => {
            Some((ty, if ty == Type::F32 { bits as u32 as u128 } else { bits as u128 }))
        }
        _ => None,
    }
}

/// [`known_nonzero`] for a fold that makes a use of `v` run where it did
/// not: true only if `v` is nonzero wherever it is computed. A `nonnull` is
/// no proof of that. It is pure, so `licm`, `hoist` and `jump_thread` move
/// it above the check that guards it, and `cse` reuses the moved value;
/// only its operand counts. Neither is a sum that a load's `bool` range
/// keeps from wrapping, for the same reason.
pub fn nonzero_anywhere(f: &Function, decls: &ModuleDecls, v: Value) -> bool {
    fn go(f: &Function, decls: &ModuleDecls, v: Value, d: u32) -> bool {
        let v = f.resolve(v);
        if let ValueDef::Param(b, idx) = f.values[v.index()].def {
            return f.entry_block() == Some(b) && f.deref_args.iter().chain(&f.ro_args).any(|&(i, _)| i == u32::from(idx));
        }
        match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Uext | UnaryOp::Sext, arg, .. }) => d < 4 && go(f, decls, arg, d + 1),
            Some(&InstData::Select { args: [a, b], .. }) => d < 4 && go(f, decls, a, d + 1) && go(f, decls, b, d + 1),
            Some(&InstData::Binary { op: BinaryOp::Bor, args: [a, b] }) => d < 4 && (go(f, decls, a, d + 1) || go(f, decls, b, d + 1)),
            Some(InstData::Iconst { .. } | InstData::StackAddr { .. } | InstData::TlsAddr { .. } | InstData::SymbolAddr { .. }) => known_nonzero(f, decls, v),
            _ => false,
        }
    }
    go(f, decls, v, 0)
}

/// True if `v` is provably nonzero (`nonnull` markers, stack/symbol
/// addresses with strong references, nonzero constants, and selects/extensions of those).
pub fn known_nonzero(f: &Function, decls: &ModuleDecls, v: Value) -> bool {
    fn go(f: &Function, decls: &ModuleDecls, v: Value, d: u32) -> bool {
        let v = f.resolve(v);
        if let ValueDef::Param(b, idx) = f.values[v.index()].def {
            return f.entry_block() == Some(b)
                && f.deref_args.iter().chain(&f.ro_args).any(|&(i, n)| i == u32::from(idx) && n > 0);
        }
        match f.value_inst_data(v) {
            Some(&InstData::Iconst { ty, imm }) => mask(ty, imm as i128 as u128) != 0,
            Some(InstData::Unary { op: UnaryOp::NonNull, .. })
            | Some(InstData::StackAddr { .. })
            | Some(InstData::TlsAddr { .. }) => true,
            Some(&InstData::SymbolAddr { sym, .. }) => {
                let linkage = match sym {
                    Symbol::Func(id) => decls.func(id).linkage,
                    Symbol::Data(id) => decls.data(id).linkage,
                };
                linkage != Linkage::WeakImport
            }
            Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) if d < 4 => go(f, decls, arg, d + 1),
            Some(&InstData::Select { args: [a, b], .. }) if d < 4 => go(f, decls, a, d + 1) && go(f, decls, b, d + 1),
            // x + k with k != 0 that cannot wrap (niche-encoded enum
            // discriminants: `uext(tag - base) + 1`).
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => {
                let ty = f.value_type(v);
                let full = mask(ty, u128::MAX);
                let no_wrap = |x: Value, k: Value| {
                    iconst_of(f, k).is_some_and(|(_, k)| k != 0 && crate::instcombine::umax_of(f, x, 0).checked_add(k).is_some_and(|s| s <= full))
                };
                no_wrap(a, b) || no_wrap(b, a)
            }
            Some(&InstData::Binary { op: BinaryOp::Bor, args: [a, b] }) if d < 4 => go(f, decls, a, d + 1) || go(f, decls, b, d + 1),
            _ => false,
        }
    }
    go(f, decls, v, 0)
}

/// `0 <= off <= size(slot)`: the address `off` bytes into `slot` lies between
/// the start of the slot and one past its end. A slot lies inside the frame,
/// which neither starts at address 0 nor wraps around the address space, so
/// such an address is nonzero wherever the frame and the slot are placed
/// (Lean `stackAddr_ne_zero`, `W28SroaPromote.saOK`;
/// `stackAddr_out_of_range_can_be_null` and
/// `W28SroaPromote.sroa_needs_bound` show why the bound is needed: past it,
/// a null test can depend on where the slot lands).
pub fn in_slot_bounds(f: &Function, slot: StackSlot, off: i64) -> bool {
    u32::try_from(off).is_ok_and(|off| f.slots.get(slot.index()).is_some_and(|s| off <= s.size))
}

/// A stack address that is never null: `stack_addr ss+off` with
/// `0 <= off <= size(ss)` ([`in_slot_bounds`]).
pub fn nonnull_stack_addr(f: &Function, v: Value) -> bool {
    match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::StackAddr { slot, offset }) => in_slot_bounds(f, slot, i64::from(offset)),
        _ => false,
    }
}

/// Calls `g` for every operand of `inst` that is read for more than its
/// truthiness (`!= 0`). The truthiness positions are a `brif` condition, a
/// `select` condition, and the operand an `icmp eq`/`icmp ne` compares with
/// the constant zero (Lean `rhsOK`/`termOK` in `wave28_sroa_select_null_escape`):
/// replacing an operand there by any value of the same truthiness leaves
/// what the instruction does unchanged (Lean `evalOp_truth`, `inst_rel`).
/// Operands are passed unresolved.
pub fn for_each_non_truth_arg(f: &Function, inst: Inst, mut g: impl FnMut(Value)) {
    match *f.inst(inst) {
        InstData::Brif { then_dest, else_dest, .. } => {
            for &v in f.list(then_dest.args).iter().chain(f.list(else_dest.args)) {
                g(v);
            }
        }
        InstData::Select { args: [x, y], .. } => {
            g(x);
            g(y);
        }
        InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } => {
            let zero = |v: Value| iconst_of(f, f.resolve(v)).is_some_and(|(_, k)| k == 0);
            if zero(y) {
                g(y);
            } else if zero(x) {
                g(x);
            } else {
                g(x);
                g(y);
            }
        }
        _ => f.for_each_arg(inst, g),
    }
}

/// If `v` is an integer constant, its type and (masked) bits.
#[inline(always)]
pub fn iconst_of(f: &Function, v: Value) -> Option<(Type, u128)> {
    match f.value_inst_data(v)? {
        &InstData::Iconst { ty, imm } => Some((ty, mask(ty, imm as i128 as u128))),
        _ => None,
    }
}

/// An integer constant of at most 64 bits as a signed value of its type:
/// an `i32` pointer offset of `0xffff_fffc` is -4.
#[inline]
pub fn iconst_sext(f: &Function, v: Value) -> Option<i64> {
    match *f.value_inst_data(v)? {
        InstData::Iconst { ty, imm } if ty.is_int() && ty.bits() <= 64 => {
            let sh = 64 - ty.bits();
            Some((imm << sh) >> sh)
        }
        _ => None,
    }
}

/// Integer or float constant bits.
#[inline]
pub fn const_of(f: &Function, v: Value) -> Option<(Type, u128)> {
    inst_const_bits(f.value_inst_data(v)?)
}

/// The `InstData` materializing a constant, or `None` if an i128 value does
/// not fit the sign-extended 64-bit immediate.
pub fn const_data(ty: Type, bits: u128) -> Option<InstData> {
    match ty {
        Type::F16 => Some(InstData::Fconst { ty, bits: bits as u16 as u64 }),
        Type::F32 => Some(InstData::Fconst { ty, bits: bits as u32 as u64 }),
        Type::F64 => Some(InstData::Fconst { ty, bits: bits as u64 }),
        Type::F128 => u64::try_from(bits).ok().map(|bits| InstData::Fconst { ty, bits }),
        Type::I128 => {
            let imm = bits as u64 as i64;
            (imm as i128 as u128 == bits).then_some(InstData::Iconst { ty, imm })
        }
        Type::I64 => Some(InstData::Iconst { ty, imm: bits as u64 as i64 }),
        Type::I8 | Type::I16 | Type::I32 => Some(InstData::Iconst { ty, imm: mask(ty, bits) as i64 }),
        Type::V128 | Type::V256 | Type::V512 => None,
    }
}

/// Bits of a `vconst` (lane 0 in the low bits).
#[inline]
pub fn vconst_of(f: &Function, v: Value) -> Option<u128> {
    match f.value_inst_data(v)? {
        InstData::Vconst { bits } => Some(bits[0] as u128 | (bits[1] as u128) << 64),
        _ => None,
    }
}

/// `InstData` of a 128-bit vector constant.
#[inline]
pub fn vconst_data(bits: u128) -> InstData {
    InstData::Vconst { bits: [bits as u64, (bits >> 64) as u64] }
}

/// Creates (but does not place) a `vconst`.
pub fn make_vconst(f: &mut Function, bits: u128) -> (Inst, Value) {
    make1(f, vconst_data(bits), Type::V128)
}

/// Creates (but does not place) a constant instruction.
pub fn make_const(f: &mut Function, ty: Type, bits: u128) -> Option<(Inst, Value)> {
    let d = const_data(ty, bits)?;
    let i = f.make_inst(d, &[ty]);
    Some((i, f.first_result(i)))
}

/// Creates (but does not place) a one-result instruction.
pub fn make1(f: &mut Function, d: InstData, ty: Type) -> (Inst, Value) {
    let i = f.make_inst(d, &[ty]);
    (i, f.first_result(i))
}

// ---------------------------------------------------------------------- edges

/// The `idx`-th successor edge of terminator `term`.
#[inline]
pub fn edge(f: &Function, term: Inst, idx: usize) -> BlockCall {
    match f.insts[term.index()] {
        InstData::Jump { dest } => dest,
        InstData::Brif { then_dest, else_dest, .. } => {
            if idx == 0 {
                then_dest
            } else {
                else_dest
            }
        }
        InstData::Switch { table, .. } => {
            let t = &f.switches[table.index()];
            if idx < t.cases.len() { t.cases[idx].1 } else { t.default }
        }
        InstData::Invoke { normal, unwind, .. } => {
            if idx == 0 {
                normal
            } else {
                unwind
            }
        }
        _ => unreachable!("not a branch"),
    }
}

/// Returns a mutable reference to `term`'s switch table, cloning it first if
/// any other live `Switch` terminator in `f.layout` shares the same `SwitchRef`.
///
/// Copy-on-write here (and through [`edge_mut`]) ensures mutating one switch's
/// edges or cases can never corrupt a sibling switch sharing the table.
pub fn switch_mut(f: &mut Function, term: Inst) -> &mut SwitchData {
    let InstData::Switch { arg, table } = f.insts[term.index()] else {
        unreachable!("not a switch");
    };
    let table = if cfg!(debug_assertions) || crate::options().verify_each {
        let shared = f.layout.iter().any(|&b| {
            f.terminator(b).is_some_and(|t| {
                t != term && matches!(f.insts[t.index()], InstData::Switch { table: tr, .. } if tr == table)
            })
        });
        if shared {
            // A deep copy: the edges' argument lists are private too (pool
            // ownership, `forge_ir::verify::check_pool_ownership`).
            let new_table = f.copy_switch(table);
            f.insts[term.index()] = InstData::Switch { arg, table: new_table };
            new_table
        } else {
            table
        }
    } else {
        table
    };
    &mut f.switches[table.index()]
}

#[inline]
pub fn edge_mut(f: &mut Function, term: Inst, idx: usize) -> &mut BlockCall {
    if matches!(f.insts[term.index()], InstData::Switch { .. }) {
        let t = switch_mut(f, term);
        let n = t.cases.len();
        return if idx < n { &mut t.cases[idx].1 } else { &mut t.default };
    }
    match &mut f.insts[term.index()] {
        InstData::Jump { dest } => dest,
        InstData::Brif { then_dest, else_dest, .. } => {
            if idx == 0 {
                then_dest
            } else {
                else_dest
            }
        }
        InstData::Invoke { normal, unwind, .. } => {
            if idx == 0 {
                normal
            } else {
                unwind
            }
        }
        _ => unreachable!("not a branch"),
    }
}

/// Gives instruction `i` private `ValueList`s (and a private `SwitchRef` for
/// `Switch`, via [`edge_mut`] / [`switch_mut`]) before in-place operand
/// rewriting (`resolve_args` / `map_args`), so shared pool slices or switch
/// tables used by other instructions are never mutated.
pub(crate) fn clone_lists(f: &mut Function, i: Inst) {
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Call { callee, args };
        }
        InstData::CallIndirect { sig, callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::CallIndirect { sig, callee, args };
        }
        InstData::Return { args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Return { args };
        }
        _ => {
            for e in 0..num_edges(f, i) {
                let bc = edge(f, i, e);
                let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                edge_mut(f, i, e).args = f.make_list(&v);
            }
        }
    }
}

#[inline]
pub fn num_edges(f: &Function, term: Inst) -> usize {
    match f.insts[term.index()] {
        InstData::Jump { .. } => 1,
        InstData::Brif { .. } | InstData::Invoke { .. } => 2,
        InstData::Switch { table, .. } => f.switches[table.index()].cases.len() + 1,
        _ => 0,
    }
}

/// Incoming edges of every block, `(terminator, edge index)`, stored flat:
/// `edges[b.index()]` is the list of block `b`.
#[derive(Default)]
pub struct IncomingEdges {
    start: SmallVec<[u32; 10]>,
    data: SmallVec<[(Inst, u32); 8]>,
    pending: SmallVec<[(Block, Inst, u32); 8]>,
}

impl IncomingEdges {
    pub(crate) fn capacity(&self) -> usize {
        self.start.capacity().max(self.data.capacity()).max(self.pending.capacity())
    }
}

impl std::ops::Index<usize> for IncomingEdges {
    type Output = [(Inst, u32)];
    #[inline]
    fn index(&self, i: usize) -> &[(Inst, u32)] {
        &self.data[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Incoming edges of every block: `(terminator, edge index)`, in layout
/// order of the source blocks.
pub fn incoming_edges(f: &Function) -> IncomingEdges {
    let mut edges = IncomingEdges::default();
    incoming_edges_into(f, &mut edges);
    edges
}

/// Fills `edges` with the incoming edges of every block, reusing its buffers.
pub fn incoming_edges_into(f: &Function, edges: &mut IncomingEdges) {
    let _ = collect_incoming::<false>(f, edges);
}

/// Like [`incoming_edges_into`], but only records edges carrying arguments
/// (i.e. targeting blocks with parameters), skipping the 90%+ parameterless edges.
pub fn incoming_edges_with_args_into(f: &Function, edges: &mut IncomingEdges) {
    let _ = collect_incoming::<true>(f, edges);
}

#[inline]
fn mix_edge_sig(sig: u64, b: Block, t: Inst, edge_idx: u32, dst: Block) -> u64 {
    let mut h = sig.wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^= (u64::from(b.0) << 32) | u64::from(t.0);
    h = h.wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^= (u64::from(edge_idx) << 32) | u64::from(dst.0);
    h
}

/// Fast fingerprint of every block's terminator ID and edge destination list,
/// used to validate cached [`IncomingEdges`] when the fast-path is inactive.
fn incoming_edges_sig(f: &Function) -> u64 {
    let mut sig = (f.layout.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &b in &f.layout {
        let Some(&t) = f.block_insts(b).last() else { continue };
        let mut i = 0u32;
        f.for_each_dest(t, |bc| {
            sig = mix_edge_sig(sig, b, t, i, bc.block);
            i += 1;
        });
    }
    sig
}

fn collect_incoming<const WITH_ARGS: bool>(f: &Function, edges: &mut IncomingEdges) -> u64 {
    let n = f.blocks.len();
    edges.start.clear();
    edges.start.resize(n + 2, 0);
    // Keep each qualifying edge in source order while counting. The
    // scatter then reads a dense list instead of the whole graph again.
    let pending = &mut edges.pending;
    pending.clear();
    if !WITH_ARGS {
        pending.reserve(f.layout.len());
    }
    let mut sig = (f.layout.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &b in &f.layout {
        let Some(&t) = f.block_insts(b).last() else { continue };
        let mut i = 0u32;
        f.for_each_dest(t, |bc| {
            if !WITH_ARGS {
                sig = mix_edge_sig(sig, b, t, i, bc.block);
            }
            if !WITH_ARGS || !bc.args.is_empty() {
                edges.start[bc.block.index() + 2] += 1;
                pending.push((bc.block, t, i));
            }
            i += 1;
        });
    }
    edges.data.clear();
    if !pending.is_empty() {
        // After the prefix sum start[b + 1] is the fill cursor of b.
        for i in 1..n + 2 {
            edges.start[i] += edges.start[i - 1];
        }
        edges.data.resize(pending.len(), (Inst::INVALID, 0));
        for &(b, t, i) in pending.iter() {
            let at = &mut edges.start[b.index() + 1];
            edges.data[*at as usize] = (t, i);
            *at += 1;
        }
    }
    edges.start.pop();
    sig
}

/// Removes the block params of `b` where `keep[i]` is false and drops the
/// corresponding arguments on all incoming edges.
pub fn remove_block_params(f: &mut Function, b: Block, keep: &[bool], incoming: &[(Inst, u32)]) {
    if keep.iter().all(|&k| k) {
        return;
    }
    f.retain_block_params(b, keep);
    let mut buf: SmallVec<[Value; 8]> = SmallVec::new();
    for &(t, e) in incoming {
        let bc = edge(f, t, e as usize);
        debug_assert_eq!(bc.block, b);
        buf.clear();
        buf.extend(f.list(bc.args).iter().zip(keep).filter(|&(_, &k)| k).map(|(&v, _)| v));
        let l = f.make_list(&buf);
        edge_mut(f, t, e as usize).args = l;
    }
}

/// Appends `vals` to the args of edge `(term, idx)`.
pub fn append_edge_args(f: &mut Function, term: Inst, idx: usize, vals: &[Value]) {
    if vals.is_empty() {
        return;
    }
    let bc = edge(f, term, idx);
    let mut buf: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
    buf.extend_from_slice(vals);
    let l = f.make_list(&buf);
    edge_mut(f, term, idx).args = l;
}

// ----------------------------------------------------------------- analyses

/// Block containing each placed instruction (`INVALID` for unplaced ones).
pub fn inst_blocks(f: &Function) -> Vec<Block> {
    let mut m = vec![Block::INVALID; f.insts.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            m[i.index()] = b;
        }
    }
    m
}

/// Number of uses of every (resolved) value among placed instructions.
pub fn use_counts(f: &Function) -> Vec<u32> {
    let mut c = Vec::new();
    use_counts_into(f, &mut c);
    c
}

/// Fills `c` with the number of uses of every (resolved) value among placed instructions.
pub fn use_counts_into(f: &Function, c: &mut Vec<u32>) {
    c.clear();
    if f.values.is_empty() {
        return;
    }
    c.resize(f.values.len(), 0);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::EhTypeId { .. }
                | InstData::Fence { .. }
                | InstData::VariadicStart
                | InstData::ReturnAddress => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => {
                    c[f.resolve(arg).index()] += 1;
                }
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    c[f.resolve(a).index()] += 1;
                    c[f.resolve(b2).index()] += 1;
                }
                InstData::Select { cond, args: [a, b2] } => {
                    c[f.resolve(cond).index()] += 1;
                    c[f.resolve(a).index()] += 1;
                    c[f.resolve(b2).index()] += 1;
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        c[f.resolve(v).index()] += 1;
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    c[f.resolve(cond).index()] += 1;
                    for &v in f.list(then_dest.args) {
                        c[f.resolve(v).index()] += 1;
                    }
                    for &v in f.list(else_dest.args) {
                        c[f.resolve(v).index()] += 1;
                    }
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        c[f.resolve(v).index()] += 1;
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| c[f.resolve(v).index()] += 1);
                }
            }
        }
    }
}

#[derive(Default)]
struct UnreachScratch {
    seen: Vec<u64>,
    stack: Vec<Block>,
}

thread_local! {
    static UNREACH_SCRATCH: RefCell<UnreachScratch> = const { RefCell::new(UnreachScratch { seen: Vec::new(), stack: Vec::new() }) };
}

/// Removes blocks not reachable from the entry. Returns true if any was removed.
pub fn remove_unreachable_blocks(f: &mut Function) -> bool {
    if f.layout.len() <= 1 {
        return false;
    }
    let fptr = f as *const Function as usize;
    let fast_skip = PIPE_FAST
        .try_with(|c| {
            let mut st = c.get();
            if st.func_ptr == fptr && st.reachable_fast {
                if !st.cfg_preserving {
                    st.reachable_fast = false;
                    c.set(st);
                }
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    if fast_skip {
        if crate::options().verify_each {
            let mut copy = f.layout.clone();
            let actually_changed = remove_unreachable_blocks_impl(f);
            assert!(
                !actually_changed,
                "forge-opt: stale reachable_fast skipped unreachable block removal in {}",
                f.name
            );
            debug_assert_eq!(f.layout, copy);
            copy.clear();
        }
        return false;
    }
    let changed = remove_unreachable_blocks_impl(f);
    let _ = PIPE_FAST.try_with(|c| {
        let mut st = c.get();
        if st.func_ptr == fptr {
            st.reachable_clean = true;
            st.reachable_fast = st.cfg_preserving;
            c.set(st);
        }
    });
    changed
}

fn remove_unreachable_blocks_impl(f: &mut Function) -> bool {
    if f.layout.len() <= 1 {
        return false;
    }
    let entry = f.layout[0];
    let nb = f.blocks.len();
    let words = nb.div_ceil(64);
    let remove = |f: &mut Function, sc: &mut UnreachScratch| {
        sc.seen.clear();
        sc.seen.resize(words, 0);
        sc.stack.clear();
        let UnreachScratch { seen, stack } = sc;
        let e = entry.index();
        seen[e >> 6] |= 1u64 << (e & 63);
        stack.push(entry);
        let mut seen_count = 1usize;
        macro_rules! visit {
            ($blk:expr) => {{
                let idx = $blk.index();
                let w = &mut seen[idx >> 6];
                let bit = 1u64 << (idx & 63);
                if *w & bit == 0 {
                    *w |= bit;
                    seen_count += 1;
                    stack.push($blk);
                }
            }};
        }
        while let Some(b) = stack.pop() {
            if let Some(t) = f.terminator(b) {
                match *f.inst(t) {
                    InstData::Jump { dest } => visit!(dest.block),
                    InstData::Brif { then_dest, else_dest, .. } => {
                        visit!(then_dest.block);
                        visit!(else_dest.block);
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        visit!(normal.block);
                        visit!(unwind.block);
                    }
                    InstData::Switch { table, .. } => {
                        let sw = &f.switches[table.index()];
                        for &(_, bc) in &sw.cases {
                            visit!(bc.block);
                        }
                        visit!(sw.default.block);
                    }
                    _ => {}
                }
            }
        }
        let before = f.layout.len();
        if before == nb && seen_count == before {
            return false;
        }
        f.layout.retain(|b| {
            let idx = b.index();
            seen[idx >> 6] & (1u64 << (idx & 63)) != 0
        });
        let changed = f.layout.len() != before;
        if changed {
            pipe_fast_mark_cfg_dirty();
        }
        changed
    };
    UNREACH_SCRATCH.try_with(|s| {
        let mut sc = s.borrow_mut();
        let changed = remove(f, &mut sc);
        if sc.seen.capacity() > 1024 || sc.stack.capacity() > 1 << 16 {
            *sc = UnreachScratch::default();
        }
        changed
    }).unwrap_or_else(|_| remove(f, &mut UnreachScratch::default()))
}

/// The analyses of one control-flow graph, shared by the passes that run on
/// it ([`analyses`], [`analyses_dom`], [`analyses_loops`], [`analyses_incoming`]).
pub struct Analyses {
    /// What the analyses depend on besides the edges.
    nblocks: usize,
    entry: Option<Block>,
    pub cfg: Cfg,
    /// Reverse post-order, when asked for without the dominator tree
    /// (which holds the same order).
    rpo: OnceCell<Vec<Block>>,
    dt: OnceCell<DomTree>,
    li: OnceCell<LoopInfo>,
    incoming: OnceCell<IncomingEdges>,
    incoming_sig: std::cell::Cell<u64>,
    /// The dominator tree of the graph these analyses replaced in the
    /// cache, for its vectors.
    old_dt: std::cell::Cell<Option<DomTree>>,
    /// The incoming-edges table of the graph these analyses replaced in the
    /// cache, for its buffers.
    old_incoming: std::cell::Cell<Option<IncomingEdges>>,
}

impl Analyses {
    /// The dominator tree (of [`analyses_dom`] and [`analyses_loops`]).
    #[inline]
    pub fn dt(&self) -> &DomTree {
        self.dt.get().expect("analyses fetched without the dominator tree")
    }
    /// The dominator tree for `f`, computed on first use.
    pub fn dom(&self, f: &Function) -> &DomTree {
        self.dt.get_or_init(|| {
            let old = self.old_dt.take().unwrap_or_default();
            // The block order of `analyses_rpo`, if a pass asked for it, is
            // the one the tree is built on.
            match self.rpo.get() {
                Some(rpo) => DomTree::compute_in_from_rpo(f, &self.cfg, rpo, old),
                None => DomTree::compute_in(f, &self.cfg, old),
            }
        })
    }
    /// The reachable blocks in reverse post-order (of [`analyses_rpo`], or
    /// with the dominator tree).
    #[inline]
    pub fn rpo(&self) -> &[Block] {
        match self.dt.get() {
            Some(dt) => &dt.rpo,
            None => self.rpo.get().expect("analyses fetched without the block order"),
        }
    }
    /// The incoming edges table for `f`, computed lazily and cached on this
    /// [`Analyses`] across CFG-preserving passes.
    #[inline]
    pub fn incoming(&self, f: &Function) -> &IncomingEdges {
        self.incoming.get_or_init(|| {
            let mut edges = self.old_incoming.take().unwrap_or_default();
            let sig = collect_incoming::<false>(f, &mut edges);
            self.incoming_sig.set(sig);
            edges
        })
    }
    /// `FORGE_VERIFY_EACH_PASS`: what the cache hands out for `f` is what
    /// a fresh computation returns.
    fn verify(&self, f: &Function) {
        let cfg = Cfg::compute(f);
        for b in (0..f.blocks.len()).map(Block::new) {
            assert!(
                self.cfg.succs(b) == cfg.succs(b) && self.cfg.preds(b) == cfg.preds(b),
                "forge-opt: stale cached CFG at {b} of {}",
                f.name
            );
        }
        if let Some(rpo) = self.rpo.get() {
            assert!(*rpo == reverse_postorder(f, &cfg), "forge-opt: stale cached block order of {}", f.name);
        }
        if let Some(dt) = self.dt.get() {
            let fresh = DomTree::compute(f, &cfg);
            assert!(*dt == fresh, "forge-opt: stale cached dominator tree of {}", f.name);
            if let Some(li) = self.li.get() {
                assert!(*li == LoopInfo::compute(f, &cfg, &fresh), "forge-opt: stale cached loops of {}", f.name);
            }
        }
        if let Some(inc) = self.incoming.get() {
            let fresh = incoming_edges(f);
            assert!(
                inc.start == fresh.start && inc.data == fresh.data,
                "forge-opt: stale cached incoming edges of {}",
                f.name
            );
        }
    }
    /// The loops (of [`analyses_loops`]).
    #[inline]
    pub fn li(&self) -> &LoopInfo {
        self.li.get().expect("analyses fetched without the loops")
    }
}

/// Pipeline-scoped fast-path state for the function currently being optimized
/// on this thread.
#[derive(Clone, Copy, Default)]
struct PipeFast {
    /// Address of `f` (`0` outside a pipeline).
    func_ptr: usize,
    /// `true` once `ANALYSES` was computed/verified for `f`.
    cfg_cached: bool,
    /// `true` when `ANALYSES` is known current for `f` without re-walking
    /// terminators (`Cfg::is_current`).
    cfg_fast: bool,
    /// `true` when every block in `f.layout` is known reachable from entry.
    reachable_clean: bool,
    /// `true` when `remove_unreachable_blocks(f)` can return `false` in O(1).
    reachable_fast: bool,
    /// `true` while a pass that cannot mutate the CFG runs.
    cfg_preserving: bool,
    /// `true` while a pass body is actively executing in the pipeline.
    in_pass: bool,
    /// `true` when placed operands are guaranteed alias-free.
    operands_resolved: bool,
}

thread_local! {
    /// The analyses of the last control-flow graph asked about on this
    /// thread. Most passes rewrite instructions and leave the blocks and
    /// edges alone, so the next pass asks about the same graph.
    static ANALYSES: RefCell<Option<Rc<Analyses>>> = const { RefCell::new(None) };
    static PIPE_FAST: std::cell::Cell<PipeFast> = const { std::cell::Cell::new(PipeFast {
        func_ptr: 0,
        cfg_cached: false,
        cfg_fast: false,
        reachable_clean: false,
        reachable_fast: false,
        cfg_preserving: false,
        in_pass: false,
        operands_resolved: false,
    }) };
}

pub(crate) struct PipeFastGuard(PipeFast);

impl Drop for PipeFastGuard {
    fn drop(&mut self) {
        let mut prev = self.0;
        if prev.func_ptr != 0 {
            // A nested pipeline may have mutated the outer function or replaced
            // the thread-local `ANALYSES` with another function's CFG.
            prev.cfg_cached = false;
            prev.cfg_fast = false;
            prev.reachable_clean = false;
            prev.reachable_fast = false;
        }
        let _ = PIPE_FAST.try_with(|c| c.set(prev));
    }
}

#[inline]
pub(crate) fn pipe_fast_enter(f: &Function, operands_resolved: bool) -> PipeFastGuard {
    let prev = PIPE_FAST
        .try_with(|c| {
            c.replace(PipeFast {
                func_ptr: f as *const Function as usize,
                operands_resolved,
                ..Default::default()
            })
        })
        .unwrap_or_default();
    PipeFastGuard(prev)
}

#[inline]
pub(crate) fn pipe_fast_before_pass(f: &Function, cfg_preserving: bool, cfg_read_first: bool) {
    let fptr = f as *const Function as usize;
    let _ = PIPE_FAST.try_with(|c| {
        let mut st = c.get();
        if st.func_ptr == fptr {
            let allow_fast = cfg_preserving || cfg_read_first;
            st.cfg_fast = st.cfg_cached && allow_fast;
            st.reachable_fast = st.reachable_clean && allow_fast;
            st.cfg_preserving = cfg_preserving;
            st.in_pass = true;
            c.set(st);
        }
    });
}

#[inline]
pub(crate) fn pipe_fast_after_pass(
    f: &Function,
    pass_name: &str,
    changed: bool,
    cfg_preserving: bool,
    is_compact: bool,
) {
    let _ = PIPE_FAST.try_with(|c| {
        let mut st = c.get();
        if st.func_ptr == f as *const Function as usize {
            if is_compact {
                st.cfg_cached = false;
                st.cfg_fast = false;
                st.reachable_clean = false;
                st.reachable_fast = false;
            } else if !changed {
                st.cfg_fast = st.cfg_cached;
                st.reachable_fast = st.reachable_clean;
            } else if cfg_preserving {
                // `cfg_cached` / `cfg_fast` / `reachable_clean` / `reachable_fast`
                // remain as left by the pass (still cleared if the pass invoked
                // `pipe_fast_mark_cfg_dirty()`).
            } else {
                st.cfg_cached = false;
                st.cfg_fast = false;
                st.reachable_clean = false;
                st.reachable_fast = false;
            }
            st.cfg_preserving = false;
            st.in_pass = false;
            st.operands_resolved |= is_compact;
            c.set(st);
            if (cfg!(debug_assertions) || crate::options().verify_each) && st.cfg_cached {
                ANALYSES.with(|a| {
                    if let Some(a) = &*a.borrow() {
                        assert!(
                            a.nblocks == f.blocks.len() && a.entry == f.entry_block() && a.cfg.is_current(f),
                            "forge-opt: pass `{pass_name}` (cfg_preserving={cfg_preserving}, changed={changed}) mutated CFG without marking it dirty in {}",
                            f.name,
                        );
                    }
                });
            }
        }
    });
}

pub(crate) struct StandalonePassState {
    nested: bool,
    outer_cfg_preserving: bool,
    outer_in_pass: bool,
}

#[inline]
pub(crate) fn pipe_fast_before_standalone_pass(
    f: &Function,
    cfg_preserving: bool,
    cfg_read_first: bool,
) -> StandalonePassState {
    let fptr = f as *const Function as usize;
    PIPE_FAST
        .try_with(|c| {
            let mut st = c.get();
            if st.func_ptr != fptr {
                return StandalonePassState {
                    nested: false,
                    outer_cfg_preserving: false,
                    outer_in_pass: false,
                };
            }
            let nested = st.in_pass;
            let outer_cfg_preserving = st.cfg_preserving;
            let outer_in_pass = st.in_pass;
            if nested && !outer_cfg_preserving {
                // A non-CFG-preserving outer pass may have already mutated the
                // CFG before invoking a nested helper pass.
                st.cfg_cached = false;
                st.cfg_fast = false;
                st.reachable_clean = false;
                st.reachable_fast = false;
            }
            let allow_fast = cfg_preserving || cfg_read_first;
            st.cfg_fast = st.cfg_cached && allow_fast;
            st.reachable_fast = st.reachable_clean && allow_fast;
            st.cfg_preserving = cfg_preserving;
            st.in_pass = true;
            c.set(st);
            StandalonePassState {
                nested,
                outer_cfg_preserving,
                outer_in_pass,
            }
        })
        .unwrap_or(StandalonePassState {
            nested: false,
            outer_cfg_preserving: false,
            outer_in_pass: false,
        })
}

#[inline]
pub(crate) fn pipe_fast_after_standalone_pass(
    f: &Function,
    pass_name: &str,
    changed: bool,
    cfg_preserving: bool,
    is_compact: bool,
    saved: StandalonePassState,
) {
    pipe_fast_after_pass(f, pass_name, changed, cfg_preserving, is_compact);
    if saved.nested {
        let fptr = f as *const Function as usize;
        let _ = PIPE_FAST.try_with(|c| {
            let mut st = c.get();
            if st.func_ptr == fptr {
                st.cfg_preserving = saved.outer_cfg_preserving;
                st.in_pass = saved.outer_in_pass;
                if !saved.outer_cfg_preserving {
                    // A non-CFG-preserving outer pass may mutate the CFG again
                    // after this helper returns, so do not leave fast-skip active.
                    st.cfg_fast = false;
                    st.reachable_fast = false;
                }
                c.set(st);
            }
        });
    }
}

#[inline]
pub(crate) fn pipe_fast_mark_cfg_dirty() {
    let _ = PIPE_FAST.try_with(|c| {
        let mut st = c.get();
        st.cfg_cached = false;
        st.cfg_fast = false;
        st.reachable_clean = false;
        st.reachable_fast = false;
        c.set(st);
    });
}

#[inline]
pub(crate) fn pipe_operands_resolved(f: &Function) -> bool {
    PIPE_FAST
        .try_with(|c| {
            let st = c.get();
            st.operands_resolved && st.func_ptr == f as *const Function as usize
        })
        .unwrap_or(false)
}

#[inline]
fn note_rpo_reachability(f: &Function, rpo_len: usize) {
    if rpo_len == f.layout.len() {
        let fptr = f as *const Function as usize;
        let _ = PIPE_FAST.try_with(|p| {
            let mut st = p.get();
            if st.func_ptr == fptr && st.cfg_cached {
                st.reachable_clean = true;
                if st.cfg_preserving {
                    st.reachable_fast = true;
                }
                p.set(st);
            }
        });
    }
}

/// The CFG of `f`, from the cache if the blocks, the entry and the edges of
/// `f` are still those it was computed for. The check is one walk over the
/// terminators ([`Cfg::is_current`]), so a pass need not say what it
/// changed, and the result is always what a fresh computation returns: the
/// `Cfg`, `DomTree` and `LoopInfo` are functions of exactly those inputs.
pub fn analyses(f: &Function) -> Rc<Analyses> {
    let fptr = f as *const Function as usize;
    let fast_hit = PIPE_FAST
        .try_with(|c| {
            let mut st = c.get();
            if st.func_ptr == fptr && st.cfg_fast {
                if !st.cfg_preserving {
                    // A non-CFG-preserving pass may mutate the CFG before asking again.
                    st.cfg_fast = false;
                    st.reachable_fast = false;
                    c.set(st);
                }
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    ANALYSES.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(a) = &*c
            && a.nblocks == f.blocks.len()
            && a.entry == f.entry_block()
            && (fast_hit
                || (a.cfg.is_current(f)
                    && (a.incoming.get().is_none() || incoming_edges_sig(f) == a.incoming_sig.get())))
        {
            if crate::options().verify_each {
                a.verify(f);
            } else if cfg!(debug_assertions) && fast_hit {
                assert!(
                    a.cfg.is_current(f) && (a.incoming.get().is_none() || incoming_edges_sig(f) == a.incoming_sig.get()),
                    "forge-opt: a pass changed the edges of {} before it asked for the cached analyses",
                    f.name,
                );
            }
            if !fast_hit {
                let _ = PIPE_FAST.try_with(|p| {
                    let mut st = p.get();
                    if st.func_ptr == fptr {
                        st.cfg_cached = true;
                        st.cfg_fast = st.cfg_preserving;
                        p.set(st);
                    } else if st.func_ptr != 0 {
                        // Another function queried (and may lazily populate) the
                        // shared thread-local `ANALYSES`; do not trust `cfg_fast`
                        // for the outer pipeline's function without re-checking.
                        st.cfg_cached = false;
                        st.cfg_fast = false;
                        p.set(st);
                    }
                });
            }
            return a.clone();
        }
        // The analyses of the graph as it was are computed again in their
        // own vectors, if no pass still holds them.
        let (old_cfg, old_dt, old_incoming) = match c.take().map(Rc::try_unwrap) {
            Some(Ok(old)) => (
                old.cfg,
                old.dt.into_inner().or(old.old_dt.into_inner()),
                old.incoming.into_inner().or(old.old_incoming.into_inner()),
            ),
            _ => (Cfg::default(), None, None),
        };
        let a = Rc::new(Analyses {
            nblocks: f.blocks.len(),
            entry: f.entry_block(),
            cfg: Cfg::compute_in(f, old_cfg),
            rpo: OnceCell::new(),
            dt: OnceCell::new(),
            li: OnceCell::new(),
            incoming: OnceCell::new(),
            incoming_sig: std::cell::Cell::new(0),
            old_dt: std::cell::Cell::new(old_dt),
            old_incoming: std::cell::Cell::new(old_incoming),
        });
        *c = Some(a.clone());
        let _ = PIPE_FAST.try_with(|p| {
            let mut st = p.get();
            if st.func_ptr == fptr {
                st.cfg_cached = true;
                st.cfg_fast = st.cfg_preserving;
                p.set(st);
            } else if st.func_ptr != 0 {
                st.cfg_cached = false;
                st.cfg_fast = false;
                p.set(st);
            }
        });
        a
    })
}

/// [`analyses`] with the reverse post-order of the reachable blocks
/// (`forge_ir::analysis::reverse_postorder`).
pub fn analyses_rpo(f: &Function) -> Rc<Analyses> {
    let a = analyses(f);
    let len = if let Some(dt) = a.dt.get() {
        dt.rpo.len()
    } else {
        a.rpo.get_or_init(|| reverse_postorder(f, &a.cfg)).len()
    };
    note_rpo_reachability(f, len);
    a
}

/// [`analyses`] with the dominator tree.
pub fn analyses_dom(f: &Function) -> Rc<Analyses> {
    let a = analyses(f);
    let dt = a.dom(f);
    note_rpo_reachability(f, dt.rpo.len());
    a
}

/// [`analyses`] with the dominator tree and the loops.
pub fn analyses_loops(f: &Function) -> Rc<Analyses> {
    let a = analyses_dom(f);
    a.li.get_or_init(|| LoopInfo::compute(f, &a.cfg, a.dt()));
    a
}

/// [`analyses`] with the cached [`IncomingEdges`] table.
pub fn analyses_incoming(f: &Function) -> Rc<Analyses> {
    let a = analyses(f);
    let _ = a.incoming(f);
    a
}

#[inline(always)]
fn res_in_place(values: &[ValueData], v: &mut Value) {
    if let ValueDef::Alias(mut t) = values[v.index()].def {
        while let ValueDef::Alias(next) = values[t.index()].def {
            t = next;
        }
        *v = t;
    }
}

#[inline(always)]
fn res_in_place_bloom(values: &[ValueData], v: &mut Value, bloom: u64) {
    if (bloom >> (v.0 & 63)) & 1 != 0
        && let ValueDef::Alias(mut t) = values[v.index()].def
    {
        while let ValueDef::Alias(next) = values[t.index()].def {
            t = next;
        }
        *v = t;
    }
}

#[inline]
fn res_list(values: &[ValueData], pool: &mut [Value], l: ValueList) {
    for v in &mut pool[l.start as usize..(l.start + l.len) as usize] {
        res_in_place(values, v);
    }
}

#[inline]
fn res_list_bloom(values: &[ValueData], pool: &mut [Value], l: ValueList, bloom: u64) {
    for v in &mut pool[l.start as usize..(l.start + l.len) as usize] {
        res_in_place_bloom(values, v, bloom);
    }
}

/// Resolves the operands of `inst` in place (no allocation).
pub fn resolve_args(f: &mut Function, inst: Inst) {
    let Function { insts, values, pool, switches, .. } = f;
    let r = |v: &mut Value| res_in_place(values, v);
    match &mut insts[inst.index()] {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::VariadicStart
        | InstData::ReturnAddress
        | InstData::StackAddr { .. }
        | InstData::Lifetime { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::Vconst { .. }
        | InstData::LandingPad
        | InstData::EhTypeId { .. }
        | InstData::Trap { .. } => {}
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
        | InstData::VBitmask { arg, .. }
        | InstData::VHalf { arg, .. } => r(arg),
        InstData::Fma { args } | InstData::VFma { args, .. } | InstData::VSelect { args } => {
            for a in args.iter_mut() {
                r(a);
            }
        }
        InstData::Binary { args, .. }
        | InstData::Overflow { args, .. }
        | InstData::Icmp { args, .. }
        | InstData::Fcmp { args, .. }
        | InstData::InsertLane { args, .. }
        | InstData::VBinary { args, .. }
        | InstData::VIcmp { args, .. }
        | InstData::VFcmp { args, .. }
        | InstData::Shuffle { args, .. }
        | InstData::VConcat { args } => {
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Select { cond, args } => {
            r(cond);
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => r(addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            r(value);
            r(addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            r(addr);
            r(value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            r(addr);
            r(expected);
            r(replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                r(a);
            }
        }
        InstData::Call { args, .. } => res_list(values, pool, *args),
        InstData::CallIndirect { callee, args, .. } => {
            r(callee);
            res_list(values, pool, *args);
        }
        InstData::Jump { dest } => res_list(values, pool, dest.args),
        InstData::Brif { cond, then_dest, else_dest } => {
            r(cond);
            res_list(values, pool, then_dest.args);
            res_list(values, pool, else_dest.args);
        }
        InstData::Switch { arg, table } => {
            r(arg);
            let t = &switches[table.index()];
            for (_, bc) in &t.cases {
                res_list(values, pool, bc.args);
            }
            res_list(values, pool, t.default.args);
        }
        InstData::Return { args } => res_list(values, pool, *args),
        InstData::Invoke { normal, unwind, .. } => {
            res_list(values, pool, normal.args);
            res_list(values, pool, unwind.args);
        }
    }
}

/// Resolves the operands of `inst` in place, skipping `f.values` lookups
/// for values whose low 6-bit hash is absent from `bloom`.
#[inline]
pub fn resolve_args_bloom(f: &mut Function, inst: Inst, bloom: u64) {
    if bloom == 0 {
        return;
    }
    let Function { insts, values, pool, switches, .. } = f;
    let r = |v: &mut Value| res_in_place_bloom(values, v, bloom);
    match &mut insts[inst.index()] {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::VariadicStart
        | InstData::ReturnAddress
        | InstData::StackAddr { .. }
        | InstData::Lifetime { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::Vconst { .. }
        | InstData::LandingPad
        | InstData::EhTypeId { .. }
        | InstData::Trap { .. } => {}
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
        | InstData::VBitmask { arg, .. }
        | InstData::VHalf { arg, .. } => r(arg),
        InstData::Fma { args } | InstData::VFma { args, .. } | InstData::VSelect { args } => {
            for a in args.iter_mut() {
                r(a);
            }
        }
        InstData::Binary { args, .. }
        | InstData::Overflow { args, .. }
        | InstData::Icmp { args, .. }
        | InstData::Fcmp { args, .. }
        | InstData::InsertLane { args, .. }
        | InstData::VBinary { args, .. }
        | InstData::VIcmp { args, .. }
        | InstData::VFcmp { args, .. }
        | InstData::Shuffle { args, .. }
        | InstData::VConcat { args } => {
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Select { cond, args } => {
            r(cond);
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => r(addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            r(value);
            r(addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            r(addr);
            r(value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            r(addr);
            r(expected);
            r(replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                r(a);
            }
        }
        InstData::Call { args, .. } => res_list_bloom(values, pool, *args, bloom),
        InstData::CallIndirect { callee, args, .. } => {
            r(callee);
            res_list_bloom(values, pool, *args, bloom);
        }
        InstData::Jump { dest } => res_list_bloom(values, pool, dest.args, bloom),
        InstData::Brif { cond, then_dest, else_dest } => {
            r(cond);
            res_list_bloom(values, pool, then_dest.args, bloom);
            res_list_bloom(values, pool, else_dest.args, bloom);
        }
        InstData::Switch { arg, table } => {
            r(arg);
            let t = &switches[table.index()];
            for (_, bc) in &t.cases {
                res_list_bloom(values, pool, bc.args, bloom);
            }
            res_list_bloom(values, pool, t.default.args, bloom);
        }
        InstData::Return { args } => res_list_bloom(values, pool, *args, bloom),
        InstData::Invoke { normal, unwind, .. } => {
            res_list_bloom(values, pool, normal.args, bloom);
            res_list_bloom(values, pool, unwind.args, bloom);
        }
    }
}

/// The invariant every pass maintains: no placed instruction has an
/// aliased operand (passes rely on it to skip resolution). Returns the first
/// offending instruction.
pub fn find_aliased_operand(f: &Function) -> Option<(Block, Inst, Value)> {
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let mut bad = None;
            f.for_each_arg(i, |v| {
                if bad.is_none() && matches!(f.values[v.index()].def, ValueDef::Alias(_)) {
                    bad = Some(v);
                }
            });
            if let Some(v) = bad {
                return Some((b, i, v));
            }
        }
    }
    None
}

/// Resolves every operand of every placed instruction whose low 6-bit hash is
/// present in `bloom` (skipping `f.values` lookups for all other operands).
pub fn resolve_aliases_bloom(f: &mut Function, bloom: u64) {
    if bloom == 0 {
        return;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            resolve_args_bloom(f, i, bloom);
        }
    }
}

/// Resolves every operand of every placed instruction (cheaper than
/// `Function::resolve_all_aliases`: ignores dead instructions and lists).
pub fn resolve_aliases(f: &mut Function) {
    // The definitions are contiguous, unlike the placed instructions. Bound
    // the probe so sparse bodies with many dead values don't pay for it.
    if f.values.len() <= 64 && !f.values.iter().any(|v| matches!(v.def, ValueDef::Alias(_))) {
        return;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            resolve_args(f, i);
        }
    }
}

/// Pre-order traversal of the dominator tree (iterative).
pub fn dom_preorder(dt: &DomTree) -> Vec<Block> {
    let mut out = Vec::with_capacity(dt.rpo.len());
    let Some(&entry) = dt.rpo.first() else { return out };
    let mut stack = SmallVec::<[Block; 16]>::new();
    stack.push(entry);
    while let Some(b) = stack.pop() {
        out.push(b);
        for &c in dt.children[b.index()].iter().rev() {
            stack.push(c);
        }
    }
    out
}

/// True if the CFG has a cycle. Exact, and independent of layout order:
/// the layout is ordered for the code, not for the graph, so an acyclic
/// function can still jump from a later block to an earlier one.
pub fn may_have_loops(f: &Function) -> bool {
    // A cycle among the placed blocks, not a back edge in layout order: the
    // layout is ordered for the code (hot fallthrough first, cold arms and
    // shared returns after), so an acyclic function can jump from a later
    // block to an earlier one, and reading that as a loop kept loop-free
    // helpers (a UTF-8 decode, `String::push`) out of the O1 leaf inlining
    // budget. Kahn's algorithm: the blocks a cycle keeps never lose their
    // last incoming edge. Blocks outside the layout are unreachable and keep
    // whatever the transforms left in them, as before.
    //
    // Most layouts are already a topological order: when every edge between
    // placed blocks goes to a later one (and no block is placed twice), there
    // is no cycle, without the walk of Kahn's algorithm.
    const UNPLACED: u32 = u32::MAX;
    let mut pos: SmallVec<[u32; 64]> = smallvec::smallvec![UNPLACED; f.blocks.len()];
    let pos = pos.as_mut_slice();
    let mut once = true;
    for (k, &b) in f.layout.iter().enumerate() {
        once &= std::mem::replace(&mut pos[b.index()], k as u32) == UNPLACED;
    }
    if once {
        // The positions of the target and of the source of the first edge
        // that goes back.
        let mut back = None;
        for (k, &b) in f.layout.iter().enumerate() {
            let Some(t) = f.terminator(b) else { continue };
            f.for_each_dest(t, |d| {
                let p = pos[d.block.index()];
                if p <= k as u32 {
                    back = back.max(Some((p as usize, k)));
                }
            });
            if back.is_some() {
                break;
            }
        }
        let Some((target, source)) = back else { return false };
        // Many loops are laid out as they run: each block between the two
        // goes to the next one.
        let goes_on = |k: usize| {
            let mut next = false;
            if let Some(t) = f.terminator(f.layout[k]) {
                f.for_each_dest(t, |d| next |= pos[d.block.index()] == k as u32 + 1);
            }
            next
        };
        if (target..source).all(goes_on) {
            return true;
        }
    }
    let mut indegree = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| indegree[d.block.index()] += 1);
        }
    }
    let mut ready: Vec<Block> = f.layout.iter().copied().filter(|&b| indegree[b.index()] == 0).collect();
    let mut left = f.layout.len();
    while let Some(b) = ready.pop() {
        left -= 1;
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |d| {
                if pos[d.block.index()] == UNPLACED {
                    return;
                }
                let e = &mut indegree[d.block.index()];
                *e -= 1;
                if *e == 0 {
                    ready.push(d.block);
                }
            });
        }
    }
    left != 0
}

/// Deletes the [`InstData::Lifetime`] markers of the slots no `stack_addr`
/// names any more (nothing can reach them). Returns true if any went.
pub fn drop_unreferenced_lifetimes(f: &mut Function) -> bool {
    let mut referenced = vec![false; f.slots.len()];
    let mut any = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::StackAddr { slot, .. } => referenced[slot.index()] = true,
                InstData::Lifetime { .. } => any = true,
                _ => {}
            }
        }
    }
    any && drop_lifetimes_where(f, |s| !referenced[s.index()])
}

/// Deletes the [`InstData::Lifetime`] markers of the slots smaller than
/// [`SCOPED_SLOT_MIN_BYTES`](forge_ir::SCOPED_SLOT_MIN_BYTES). Returns true if
/// any went.
pub fn drop_small_lifetimes(f: &mut Function) -> bool {
    let small: Vec<bool> = f.slots.iter().map(|s| s.size < forge_ir::SCOPED_SLOT_MIN_BYTES).collect();
    small.contains(&true) && drop_lifetimes_where(f, |s| small[s.index()])
}

/// Deletes every [`InstData::Lifetime`] marker of the slots `drop` picks:
/// they then live as long as the frame, which is always sound (unlike
/// dropping some of a slot's starts). Returns true if any went.
pub fn drop_lifetimes_where(f: &mut Function, drop: impl Fn(StackSlot) -> bool) -> bool {
    let mut changed = false;
    let Function { layout, blocks, insts, .. } = f;
    for &b in layout.iter() {
        let list = &mut blocks[b.index()].insts;
        let n = list.len();
        list.retain(|&i| !insts[i.index()].lifetime_slot().is_some_and(&drop));
        changed |= list.len() != n;
    }
    changed
}

/// The slots that may be live where one of `targets` is entered: started
/// by a marker on some path from the entry and not ended since. (A scoped
/// slot is dead where the function starts.)
pub fn slots_live_entering(f: &Function, targets: &[Block]) -> Vec<StackSlot> {
    let scoped = scoped_slots(f);
    if scoped.is_empty() || targets.is_empty() {
        return Vec::new();
    }
    let words = f.slots.len().div_ceil(64);
    let nb = f.blocks.len();
    let mut gens = vec![0u64; nb * words];
    let mut kills = vec![0u64; nb * words];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let InstData::Lifetime { kind, slot } = *f.inst(i) {
                let (w, bit) = (b.index() * words + slot.index() / 64, 1u64 << (slot.index() % 64));
                match kind {
                    LifetimeKind::Start => {
                        gens[w] |= bit;
                        kills[w] &= !bit;
                    }
                    LifetimeKind::End => {
                        kills[w] |= bit;
                        gens[w] &= !bit;
                    }
                }
            }
        }
    }
    let ana = analyses_rpo(f);
    let mut live_in = vec![0u64; nb * words];
    let mut live_out = vec![0u64; nb * words];
    loop {
        let mut changed = false;
        for &b in ana.rpo() {
            let at = b.index() * words;
            for w in 0..words {
                let mut x = 0;
                for &p in ana.cfg.preds(b) {
                    x |= live_out[p.index() * words + w];
                }
                live_in[at + w] = x;
                let o = gens[at + w] | (x & !kills[at + w]);
                if o != live_out[at + w] {
                    live_out[at + w] = o;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (0..f.slots.len())
        .filter(|&s| targets.iter().any(|t| live_in[t.index() * words + s / 64] >> (s % 64) & 1 != 0))
        .map(StackSlot::new)
        .collect()
}

/// The slots of `f` with [`InstData::Lifetime`] markers (empty if none).
pub fn scoped_slots(f: &Function) -> Vec<bool> {
    let mut scoped = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let InstData::Lifetime { slot, .. } = *f.inst(i) {
                if scoped.is_empty() {
                    scoped.resize(f.slots.len(), false);
                }
                scoped[slot.index()] = true;
            }
        }
    }
    scoped
}

/// True if a block's instructions contain anything that writes memory.
pub fn block_writes_memory(f: &Function, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| f.inst(i).writes_memory())
}

/// Flags loads through [`Function::ro_args`] (in bounds) `readonly notrap
/// scoped`, including loads that inlining brought in. Returns true if any
/// flag changed.
pub fn mark_ro_arg_loads(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    if f.ro_args.is_empty() {
        return false;
    }
    let params = f.block_params(entry);
    let ro: SmallVec<[(Value, i64); 4]> =
        f.ro_args.iter().filter_map(|&(i, n)| params.get(i as usize).map(|&p| (p, n as i64))).collect();
    if ro.is_empty() {
        return false;
    }
    let want = MemFlags::READONLY.with(MemFlags::NOTRAP).with(MemFlags::SCOPED);
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { continue };
            if flags.contains(MemFlags::VOLATILE) || flags.contains(want) {
                continue;
            }
            let (base, off) = crate::alias::decompose(f, addr, offset as i64);
            let crate::alias::Base::Val(v) = base else { continue };
            if let Some(&(_, n)) = ro.iter().find(|(p, _)| *p == v)
                && off >= 0
                && off.checked_add(ty.bytes() as i64).is_some_and(|end| end <= n)
            {
                *f.inst_mut(i) = InstData::Load { ty, flags: flags.with(want), addr, offset };
                changed = true;
            }
        }
    }
    changed
}

/// Loads that now run on paths where they did not (hoisted out of a branch
/// or out of a loop that may not reach them): a `bool` load only promises
/// 0 or 1 where the program read a `bool`, and `align16` may only hold under
/// the skipped branch condition, so both promises go.
pub(crate) fn drop_speculation_unsafe_flags(f: &mut Function, insts: &[Inst]) {
    for &i in insts {
        if let InstData::Load { flags, .. } = &mut f.insts[i.index()] {
            *flags = flags.without(MemFlags::BOOL).without(MemFlags::ALIGN16);
        }
    }
    drop_ro_slice_loads(f, insts);
}

/// `insts` now run on paths that promise less than the ones they came from
/// (hoisted, or standing in for equal code of another branch): forget what
/// `ro_slice_loads` promises of the values they define.
pub(crate) fn drop_ro_slice_loads(f: &mut Function, insts: &[Inst]) {
    if !f.ro_slice_loads.is_empty() {
        let mut kept = std::mem::take(&mut f.ro_slice_loads);
        kept.retain(|&(p, l, _)| {
            let dead = |v: Value| {
                let rv = f.resolve(v);
                matches!(f.values[rv.index()].def, ValueDef::Result(i, 0) if insts.contains(&i))
            };
            !dead(p) && !dead(l)
        });
        f.ro_slice_loads = kept;
    }
}

/// Give `inst` private copies of any pooled `ValueList`s and `SwitchData`
/// before in-place `map_args`, so branch-local or block-local operand
/// substitutions never leak across instructions or edges sharing a pool slice
/// (Wave 30, Lean T28).
pub(crate) fn unshare_inst_lists(f: &mut Function, inst: Inst) {
    match f.insts[inst.index()] {
        InstData::Call { callee, args } => {
            if args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(args).into();
                let fresh = f.make_list(&copy);
                f.insts[inst.index()] = InstData::Call { callee, args: fresh };
            }
        }
        InstData::CallIndirect { callee, sig, args } => {
            if args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(args).into();
                let fresh = f.make_list(&copy);
                f.insts[inst.index()] = InstData::CallIndirect { callee, sig, args: fresh };
            }
        }
        InstData::Return { args } => {
            if args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 4]> = f.list(args).into();
                let fresh = f.make_list(&copy);
                f.insts[inst.index()] = InstData::Return { args: fresh };
            }
        }
        InstData::Jump { dest } => {
            if dest.args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(dest.args).into();
                let fresh = f.make_list(&copy);
                f.insts[inst.index()] = InstData::Jump { dest: BlockCall { block: dest.block, args: fresh } };
            }
        }
        InstData::Brif { cond, then_dest, else_dest } => {
            let td = if then_dest.args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(then_dest.args).into();
                BlockCall { block: then_dest.block, args: f.make_list(&copy) }
            } else {
                then_dest
            };
            let ed = if else_dest.args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(else_dest.args).into();
                BlockCall { block: else_dest.block, args: f.make_list(&copy) }
            } else {
                else_dest
            };
            f.insts[inst.index()] = InstData::Brif { cond, then_dest: td, else_dest: ed };
        }
        InstData::Invoke { normal, unwind, action } => {
            let nd = if normal.args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(normal.args).into();
                BlockCall { block: normal.block, args: f.make_list(&copy) }
            } else {
                normal
            };
            let ud = if unwind.args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(unwind.args).into();
                BlockCall { block: unwind.block, args: f.make_list(&copy) }
            } else {
                unwind
            };
            f.insts[inst.index()] = InstData::Invoke { normal: nd, unwind: ud, action };
        }
        InstData::Switch { arg, table } => {
            let orig = f.switches[table.index()].clone();
            let mut cases = Vec::with_capacity(orig.cases.len());
            for (k, bc) in orig.cases {
                let args = if bc.args.len > 0 {
                    let copy: smallvec::SmallVec<[Value; 8]> = f.list(bc.args).into();
                    f.make_list(&copy)
                } else {
                    bc.args
                };
                cases.push((k, BlockCall { block: bc.block, args }));
            }
            let def_args = if orig.default.args.len > 0 {
                let copy: smallvec::SmallVec<[Value; 8]> = f.list(orig.default.args).into();
                f.make_list(&copy)
            } else {
                orig.default.args
            };
            let fresh_table = f.create_switch(SwitchData { cases, default: BlockCall { block: orig.default.block, args: def_args } });
            f.insts[inst.index()] = InstData::Switch { arg, table: fresh_table };
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OptLevel, PassCtx, Requirement};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::{verify_function, verify_module};

    const LOOP: &str = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = iadd v3, v1
  v5 = icmp ult v4, v0
  brif v5, block1(v4), block2
block2:
  v6 = select v5, v4, v0
  return v6
}
"#;

    /// Makes `block1` leave its loop, as a pass that changes the control flow might.
    fn leave_loop(f: &mut Function) {
        let (b1, b2) = (f.layout[1], f.layout[2]);
        let t = f.terminator(b1).unwrap();
        *f.inst_mut(t) = InstData::Jump { dest: BlockCall { block: b2, args: ValueList::EMPTY } };
    }

    /// `ifconv` and others run passes themselves. Neither an edge they changed
    /// before nor one they change after may be missing from the analyses.
    #[test]
    fn a_pass_run_by_a_pass_does_not_vouch_for_the_control_flow() {
        for before in [true, false] {
            let mut m = parse_module(LOOP).unwrap();
            let decls = m.decls.clone();
            let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[0].as_mut().unwrap();
            let _guard = pipe_fast_enter(f, false);
            assert_eq!(analyses_loops(f).li().loops.len(), 1);
            pipe_fast_before_pass(f, false, false);
            if before {
                leave_loop(f);
                assert!(!crate::run_pass("dce", f, &cx));
            } else {
                assert!(!crate::run_pass("licm", f, &cx));
                leave_loop(f);
            }
            let ana = analyses_loops(f);
            assert_eq!(ana.cfg.succs(f.layout[1]), [f.layout[2]], "changed before: {before}");
            assert!(ana.li().loops.is_empty(), "changed before: {before}");
        }
    }

    #[test]
    #[should_panic(expected = "pass `quiet` (cfg_preserving=true, changed=true) mutated CFG without marking it dirty")]
    fn a_pass_that_hides_a_changed_edge_is_reported() {
        let mut m = parse_module(LOOP).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let _guard = pipe_fast_enter(f, false);
        let _ = analyses(f);
        pipe_fast_before_pass(f, true, false);
        leave_loop(f);
        pipe_fast_after_pass(f, "quiet", true, true, false);
    }

    #[test]
    fn incoming_edges_keep_arm_numbers_and_source_order_across_reuse() {
        let mut f = Function::default();
        let [a, b, c, d, x, y] = std::array::from_fn(|_| f.append_block());
        let cond = f.append_block_param(a, Type::I32);
        let empty = f.block_call(x, &[]);
        let arg = f.block_call(y, &[cond]);
        f.switches.push(SwitchData { cases: vec![(1, empty), (2, arg), (3, arg)], default: arg });
        let terms = [
            InstData::Brif { cond, then_dest: empty, else_dest: arg },
            InstData::Switch { arg: cond, table: SwitchRef(0) },
            InstData::Invoke { normal: empty, unwind: arg, action: ACTION_CLEANUP },
            InstData::Jump { dest: arg },
        ];
        let [br, sw, inv, jump] = terms.map(|term| f.make_inst(term, &[]));
        for (block, inst) in [(a, br), (b, sw), (c, inv), (d, jump)] {
            f.append_inst(block, inst);
        }
        let mut edges = IncomingEdges::default();
        for _ in 0..2 {
            incoming_edges_into(&f, &mut edges);
            assert_eq!(edges[x.index()], [(br, 0), (sw, 0), (inv, 0)]);
            let expected = [(br, 1), (sw, 1), (sw, 2), (sw, 3), (inv, 1), (jump, 0)];
            assert_eq!(edges[y.index()], expected);
            incoming_edges_with_args_into(&f, &mut edges);
            assert!(edges[x.index()].is_empty());
            assert_eq!(edges[y.index()], expected);
            incoming_edges_with_args_into(&Function::default(), &mut edges);
            assert!(edges.data.is_empty());
            assert_eq!(edges.start.as_slice(), [0]);
        }
    }
    const SHAPES: &str = r#"
func @single(i8, i64, i64) -> i64 export {
block0(v0: i8, v1: i64, v2: i64):
  v3 = select v0, v1, v2
  v4 = select v0, v2, v1
  v5 = load.i64 notrap v3
  v6 = load.i64 notrap v4
  v7 = isub v5, v6
  return v7
}
func @slot(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store notrap stack v0, v1
  v2 = load.i64 notrap stack v1
  return v2
}
func @acyclic(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = iadd v0, v1
  jump block1(v0, v2)
block1(v3: i64, v4: i64):
  v5 = iadd v3, v4
  jump block2(v5)
block2(v6: i64):
  return v6
}
func @loopy(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  jump block1(v1)
block1(v3: i64):
  v4 = icmp ult v3, v0
  brif v4, block2, block3
block2:
  v5 = iadd v3, v2
  jump block1(v5)
block3:
  return v3
}
"#;

    fn function<'a>(m: &'a Module, name: &str) -> &'a Function {
        m.body(m.decls.func_by_name(name).unwrap()).unwrap()
    }

    fn compare_pipelines(f: &Function, decls: &ModuleDecls) {
        let opts = crate::options();
        let unguarded = opts.steps.map(|mut step| {
            step.requirement = Requirement::None;
            step
        });
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let cx = PassCtx { decls, level, attrs: None };
            let (early, late) = crate::pipeline_indices(level);
            let mut actual = f.clone();
            let mut expected = f.clone();
            crate::optimize_function(&mut actual, decls, level);
            crate::run_pipeline(early.iter().chain(late).copied(), &mut expected, &cx, opts, &unguarded, 0);
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{} at {level:?}", f.name);
        }
    }

    #[test]
    fn pipeline_guards_preserve_function_tables() {
        let m = parse_module(SHAPES).unwrap();
        verify_module(&m).unwrap();
        for (_, f) in m.defined_funcs() {
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let flags = Some(crate::FuncFlags::compute(f, &cx));
            for pass in crate::PASSES.iter().filter(|p| !Requirement::for_pass(p.name).met(f, &cx, flags)) {
                let mut reference = f.clone();
                assert!(!(pass.run)(&mut reference, &cx), "{} on {}", pass.name, f.name);
                assert_eq!(format!("{reference:?}"), format!("{f:?}"), "{} on {}", pass.name, f.name);
            }
            compare_pipelines(f, &m.decls);
        }

        let cx_empty = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let mut single = function(&m, "single").clone();
        single.emit_order.clone_from(&single.layout);
        assert!(Requirement::for_pass("layout").met(&single, &cx_empty, Some(crate::FuncFlags::compute(&single, &cx_empty))));
        compare_pipelines(&single, &m.decls);

        let mut acyclic = function(&m, "acyclic").clone();
        assert!(!may_have_loops(&acyclic));
        assert!(Requirement::for_pass("coiv").met(&acyclic, &cx_empty, Some(crate::FuncFlags::compute(&acyclic, &cx_empty))));
        // Reordering the layout does not make a cycle: the check is on the CFG.
        acyclic.layout.swap(1, 2);
        assert!(!may_have_loops(&acyclic));
        assert!(analyses_loops(&acyclic).li().loops.is_empty());
        compare_pipelines(&acyclic, &m.decls);
        assert!(may_have_loops(function(&m, "loopy")));
    }

    /// Against the paths of small random graphs, whatever the layout, with
    /// blocks out of it.
    #[test]
    fn may_have_loops_is_exact_in_any_layout() {
        use forge_interp::progen::Rng;
        let mut loops = 0;
        for seed in 0..2000 {
            let mut r = Rng::new(seed);
            let n = 1 + r.below(7) as usize;
            let mut f = Function::default();
            let mut layout: Vec<Block> = (0..n).map(|_| f.create_block()).collect();
            let cond = f.append_block_param(layout[0], Type::I8);
            let mut reach = vec![vec![false; n]; n];
            for (a, reach) in reach.iter_mut().enumerate() {
                let kind = if a + 1 == n { 0 } else { r.below(6) };
                // Mostly forward: about half of the graphs have no cycle.
                let mut dest = |f: &mut Function| {
                    let b = if r.chance(1, 4) { r.below(n as u64) as usize } else { (a + 1 + r.below(2) as usize).min(n - 1) };
                    reach[b] = true;
                    f.block_call(Block::new(b), &[])
                };
                let data = match kind {
                    0 => InstData::Return { args: ValueList::EMPTY },
                    1 => InstData::Jump { dest: dest(&mut f) },
                    _ => InstData::Brif { cond, then_dest: dest(&mut f), else_dest: dest(&mut f) },
                };
                let t = f.make_inst(data, &[]);
                f.append_inst(Block::new(a), t);
            }
            for k in (1..n).rev() {
                layout.swap(k, r.below(k as u64 + 1) as usize);
            }
            layout.truncate(n - r.below(2) as usize * (n / 3));
            let placed = |b: usize| layout.contains(&Block::new(b));
            for k in (0..n).filter(|&k| placed(k)) {
                for a in 0..n {
                    for b in 0..n {
                        reach[a][b] |= reach[a][k] && reach[k][b];
                    }
                }
            }
            let expected = (0..n).any(|b| placed(b) && reach[b][b]);
            f.layout = layout;
            assert_eq!(may_have_loops(&f), expected, "{seed}: {f}");
            loops += usize::from(expected);
        }
        assert!((400..1600).contains(&loops), "{loops} graphs with a cycle");
    }

    #[test]
    fn pipeline_guards_preserve_generated_ir() {
        use forge_interp::progen::{GenConfig, generate};

        for seed in 0..32 {
            let cfg = GenConfig { loops: seed % 2 == 0, memory: seed % 3 != 0, ..GenConfig::default() };
            let m = generate(seed, &cfg).module;
            for (_, f) in m.defined_funcs() {
                compare_pipelines(f, &m.decls);
            }
        }
    }

    #[test]
    fn skipped_body_still_normalizes_invoke_tails() {
        let m = parse_module(r#"
unwind
decl @may_throw() import
func @f(i64) -> i64 export {
block0(v0: i64):
  call @may_throw()
  invoke block1, unwind block2
block1:
  return v0
block2: cold
  v1 = landingpad
  trap 1
}
"#).unwrap();
        let mut f = function(&m, "f").clone();
        let entry = f.layout[0];
        let (i, _) = make_const(&mut f, Type::I64, 1).unwrap();
        f.blocks[entry.index()].insts.insert(1, i);
        assert!(forge_ir::unwind::has_invoke_tail(&f));
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let idx = crate::pass_index("sroa");
        let opts = crate::options();
        let requirement = opts.steps[idx].requirement;
        let flags = Some(crate::FuncFlags::compute(&f, &cx));
        assert!(!requirement.met(&f, &cx, flags));
        let mut unguarded = f.clone();
        assert!(crate::run_pass_at(idx, &mut unguarded, &cx, opts, Some(crate::PASSES[idx].run), true, true, false));
        crate::run_passes(&["sroa"], &mut f, &cx);
        assert!(!forge_ir::unwind::has_invoke_tail(&f));
        assert_eq!(format!("{f:?}"), format!("{unguarded:?}"));
    }

    #[test]
    fn analyses_reuse_graph_after_operand_change_and_refresh_after_edge_change() {
        let m = parse_module(SHAPES).unwrap();
        let mut f = function(&m, "acyclic").clone();
        let [entry, middle, end] = *f.layout else { unreachable!() };
        let cached = analyses_loops(&f);
        let args = edge(&f, f.terminator(entry).unwrap(), 0).args;
        f.list_mut(args)[1] = f.block_params(entry)[0];
        assert!(Rc::ptr_eq(&cached, &analyses_loops(&f)));

        let param = f.block_params(end)[0];
        let dest = f.block_call(middle, &[param, param]);
        let term = f.terminator(end).unwrap();
        *f.inst_mut(term) = InstData::Jump { dest };
        verify_function(&f, Some(&m.decls)).unwrap();
        let updated = analyses_loops(&f);
        assert!(!Rc::ptr_eq(&cached, &updated));
        assert_eq!(updated.cfg.succs(end), [middle]);
        assert_eq!(updated.li().loops[0].header, middle);
    }

    #[test]
    fn reachability_preserves_order_with_detached_and_unreachable_blocks() {
        let m = parse_module(SHAPES).unwrap();
        let mut f = function(&m, "acyclic").clone();
        let order = f.layout.clone();
        assert!(!remove_unreachable_blocks(&mut f));
        f.create_block();
        let dead = f.append_block();
        let trap = f.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
        f.append_inst(dead, trap);
        assert!(remove_unreachable_blocks(&mut f));
        assert_eq!(f.layout, order);
        assert!(!remove_unreachable_blocks(&mut f));
    }

    #[test]
    fn cfg_preserving_passes_reuse_analyses_incoming_and_reachability() {
        let m = parse_module(SHAPES).unwrap();
        let mut f = function(&m, "acyclic").clone();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let _guard = pipe_fast_enter(&f, true);

        // Prime cached CFG, RPO, DomTree, LoopInfo, and IncomingEdges.
        let initial = analyses_loops(&f);
        let inc_before = initial.incoming(&f)[f.layout[1].index()].to_vec();
        assert!(!inc_before.is_empty());
        assert!(PIPE_FAST.with(|c| c.get().reachable_clean));

        // Running CFG-preserving passes keeps the exact same `Rc<Analyses>`
        // and keeps `reachable_fast` active for `remove_unreachable_blocks`.
        for pass in ["muldiv", "instcombine", "cse", "dce", "dse", "select_flags", "packed_flags", "late_sink"] {
            let _ = crate::run_pass(pass, &mut f, &cx);
            assert!(
                Rc::ptr_eq(&initial, &analyses_loops(&f)),
                "pass `{pass}` unexpectedly invalidated cached CFG analyses"
            );
            assert!(!remove_unreachable_blocks(&mut f));
        }

        // Replacing a terminator with a brand-new `Inst` that keeps identical
        // successors must still invalidate cached `IncomingEdges` when checked.
        pipe_fast_mark_cfg_dirty();
        let [entry, middle, _end] = *f.layout else { unreachable!() };
        let old_term = f.terminator(entry).unwrap();
        let data = *f.inst(old_term);
        let new_term = f.make_inst(data, &[]);
        *f.blocks[entry.index()].insts.last_mut().unwrap() = new_term;
        let refreshed = analyses_incoming(&f);
        assert!(!Rc::ptr_eq(&initial, &refreshed));
        assert_eq!(refreshed.incoming(&f)[middle.index()][0].0, new_term);
    }

    #[test]
    fn nested_multi_entry_cycles_refresh_cached_cfg_after_countdown_latch_swap() {
        use forge_interp::{Val, check_refines, run_outcome};

        // Nested outer loop with an inner two-entry even/odd cycle whose
        // folded latch test uses `icmp eq`, causing `countdown` to swap the
        // `brif` targets immediately before `promote` queries `analyses_loops`.
        const WALK: &str = r#"
func @walk(i32, i32, i32) -> i32 export {
block0(n: i32, x: i32, seed0: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  three = iconst.i32 3
  five = iconst.i32 5
  c31 = iconst.i32 31
  jump block1(zero, seed0)
block1(j: i32, s: i32):
  jlt = icmp ult j, five
  brif jlt, block2, block8(s)
block2:
  brif n, block3, block7(s)
block3:
  jx = bxor j, x
  bit = band jx, one
  brif bit, block5(s, n), block4(s, n)
block4(se: i32, ie: i32):
  t0 = imul se, c31
  se1 = iadd t0, ie
  ie1 = isub ie, one
  ez = icmp eq ie1, zero
  brif ez, block7(se1), block5(se1, ie1)
block5(so: i32, io: i32):
  t1 = ishl so, three
  so1 = bxor t1, io
  io1 = isub io, one
  brif io1, block4(so1, io1), block7(so1)
block7(s_next: i32):
  j1 = iadd j, one
  jump block1(j1, s_next)
block8(ret: i32):
  return ret
}
"#;
        let orig = parse_module(WALK).unwrap();
        verify_module(&orig).unwrap();
        let orig_id = orig.decls.func_by_name("walk").unwrap();

        for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            for level in [OptLevel::O2, OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module_hooked_for_target(
                    &mut m,
                    level,
                    None,
                    triple,
                    crate::InlinePolicy::Default,
                );
                verify_module(&m).unwrap();
                let opt_id = m.decls.func_by_name("walk").unwrap();
                for n in 0..=8u32 {
                    for x in [0u32, 1] {
                        let seed = if x == 0 { !n } else { n };
                        let args = [Val::i32(n as i32), Val::i32(x as i32), Val::i32(seed as i32)];
                        let expected = run_outcome(&orig, orig_id, &args, 1_000_000);
                        let actual = run_outcome(&m, opt_id, &args, 1_000_000);
                        check_refines(&expected, &actual)
                            .unwrap_or_else(|e| panic!("{triple} {level:?} n={n} x={x}: {e}"));
                    }
                }
            }
        }

        // Explicitly verify cached CFG invalidation when `countdown` swaps
        // `brif` edges even without `FORGE_VERIFY_EACH_PASS=1` in the env.
        const SWAP_LATCH: &str = r#"
func @swap_latch(i32, i32) -> i32 export {
block0(n: i32, seed: i32):
  one = iconst.i32 1
  two = iconst.i32 2
  m2 = iconst.i32 -2
  jump block1(seed, n)
block1(acc: i32, i: i32):
  next_acc = iadd acc, i
  next_i = iadd i, m2
  done = icmp eq i, two
  brif done, block2(next_acc), block1(next_acc, next_i)
block2(res: i32):
  return res
}
"#;
        let mut m = parse_module(SWAP_LATCH).unwrap();
        m.decls.x86_64 = true;
        let mut f = function(&m, "swap_latch").clone();
        let cx = crate::PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let _guard = pipe_fast_enter(&f, true);
        let before = analyses_loops(&f);
        assert!(crate::run_pass("countdown", &mut f, &cx));
        // Emulate the immediately following `cfg_read_first` pass (`promote`).
        pipe_fast_before_pass(&f, false, true);
        let after = analyses_loops(&f);
        after.verify(&f);
        assert!(!Rc::ptr_eq(&before, &after));
        pipe_fast_after_pass(&f, "test", false, false, false);

        // Querying `analyses` on another `Function` (e.g. a speculative clone)
        // must clear `cfg_cached`/`cfg_fast` for the outer pipeline function.
        let mut clone = f.clone();
        let _ = analyses(&clone);
        assert!(!PIPE_FAST.with(|c| c.get().cfg_cached || c.get().cfg_fast));
        let _ = crate::run_pass("dce", &mut clone, &cx);
        assert!(!PIPE_FAST.with(|c| c.get().in_pass));
    }

    #[test]
    fn counts_and_resolves_pooled_alias_chains() {
        let mut f = Function::new("aliases", Signature::new(&[Type::I64], &[Type::I64]));
        let b = f.append_block();
        let p = f.append_block_param(b, Type::I64);
        let a = f.make_value(Type::I64, ValueDef::Alias(p));
        let c = f.make_value(Type::I64, ValueDef::Alias(a));
        let args = f.make_list(&[c]);
        let ret = f.make_inst(InstData::Return { args }, &[]);
        f.append_inst(b, ret);
        assert_eq!(use_counts(&f), [1, 0, 0]);
        resolve_aliases(&mut f);
        assert_eq!(f.list(args), [p]);
        assert_eq!(f.values[c.index()].def, ValueDef::Alias(a));
        assert!(find_aliased_operand(&f).is_none());
    }

    #[test]
    fn pure_backend_intrinsic_agrees_with_x86_registry() {
        use forge_ir::x86_intrinsic::{X86ImmKind, X86_INTRINSICS, X86_INTRINSIC_PREFIX};

        for entry in X86_INTRINSICS {
            let sym = match entry.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", entry.name),
                X86ImmKind::U8 | X86ImmKind::U8Below(_) => format!("{X86_INTRINSIC_PREFIX}{}_0", entry.name),
            };
            let mut decls = ModuleDecls::default();
            let id = decls.declare_func(&sym, Signature::new(&[], &[]), Linkage::Import);
            assert_eq!(
                is_pure_backend_intrinsic(decls.func(id)),
                entry.pure,
                "purity mismatch for `{sym}`"
            );

            let local_id = decls.declare_func(&format!("{sym}_local"), Signature::new(&[], &[]), Linkage::Local);
            assert!(!is_pure_backend_intrinsic(decls.func(local_id)));
        }

        // Local/exported definitions with the exact same name are not backend intrinsics.
        let mut decls = ModuleDecls::default();
        let exported = decls.declare_func("__forge_x86_pshufb", Signature::new(&[], &[]), Linkage::Export);
        assert!(!is_pure_backend_intrinsic(decls.func(exported)));

        // Inline asm and out-of-range immediates must never be classified as pure.
        for sym in ["__forge_x86_asm_90", "__forge_x86_cmpps_8", "__forge_x86_sha1rnds4_4", "__forge_x86_avx2_bogus"] {
            let id = decls.declare_func(sym, Signature::new(&[], &[]), Linkage::Import);
            assert!(!is_pure_backend_intrinsic(decls.func(id)), "`{sym}` must not be pure");
        }
    }

    #[test]
    fn pure_backend_intrinsic_agrees_with_wasm_registry() {
        use forge_ir::wasm_intrinsic::{WASM_INTRINSIC_PREFIX, WASM_INTRINSICS};

        let mut relaxed = 0;
        for entry in WASM_INTRINSICS {
            let sym = format!("{WASM_INTRINSIC_PREFIX}{}", entry.name);
            let mut decls = ModuleDecls::default();
            let id = decls.declare_func(&sym, Signature::new(&[], &[]), Linkage::Import);
            assert_eq!(is_pure_backend_intrinsic(decls.func(id)), entry.pure, "purity mismatch for `{sym}`");
            // Only the pure ones count as one instruction for the inliner:
            // `memory.size`/`memory.grow` keep the cost of the calls they were.
            assert_eq!(is_backend_intrinsic(decls.func(id)), entry.pure, "`{sym}`");
            relaxed += usize::from(entry.name.starts_with("relaxed_") && entry.pure);

            // A definition with the same name is not the instruction.
            let local_id = decls.declare_func(&format!("{sym}_local"), Signature::new(&[], &[]), Linkage::Local);
            assert!(!is_pure_backend_intrinsic(decls.func(local_id)));
        }
        assert_eq!(relaxed, 20, "the relaxed SIMD instructions are pure");

        let mut decls = ModuleDecls::default();
        let exported = decls.declare_func("__forge_wasm_relaxed_swizzle", Signature::new(&[], &[]), Linkage::Export);
        assert!(!is_pure_backend_intrinsic(decls.func(exported)) && !is_backend_intrinsic(decls.func(exported)));
        for sym in ["__forge_wasm_memory_grow", "__forge_wasm_relaxed_bogus", "__forge_wasm_"] {
            let id = decls.declare_func(sym, Signature::new(&[], &[]), Linkage::Import);
            assert!(!is_pure_backend_intrinsic(decls.func(id)), "`{sym}` must not be pure");
        }
    }

    #[test]
    fn pure_backend_intrinsic_agrees_with_a64_registry() {
        use forge_ir::a64_intrinsic::{A64_INTRINSIC_PREFIX, A64_INTRINSICS};

        let mut decls = ModuleDecls::default();
        for entry in A64_INTRINSICS {
            let sym = format!("{A64_INTRINSIC_PREFIX}{}", entry.name);
            let id = decls.declare_func(&sym, Signature::new(&[], &[]), Linkage::Import);
            assert_eq!(is_pure_backend_intrinsic(decls.func(id)), entry.pure, "purity mismatch for `{sym}`");
            assert!(is_backend_intrinsic(decls.func(id)), "`{sym}`");
            let local_id = decls.declare_func(&format!("{sym}_local"), Signature::new(&[], &[]), Linkage::Local);
            assert!(!is_pure_backend_intrinsic(decls.func(local_id)));
        }
        let exported = decls.declare_func("__forge_a64_sha256h", Signature::new(&[], &[]), Linkage::Export);
        assert!(!is_pure_backend_intrinsic(decls.func(exported)) && !is_backend_intrinsic(decls.func(exported)));

        for (sym, pure) in [
            ("__forge_a64_xar_13", true),
            ("__forge_a64_raw_1f000000_dnma_f32f32f32f32", true),
            ("__forge_a64_raw_4e200c00_dnm_v128v128v128", true),
            ("__forge_a64_raw_7f415400_dnt_f64f64f64", true),
            ("__forge_a64_raw_6e408400_dnmt_v128v128v128v128", true),
            ("__forge_a64_ldst_4c407000", false),
            ("__forge_a64_raw_f9400000_dn", false),
            ("__forge_a64_raw_d503201f_x", false),
            ("__forge_a64_raw_d53b4200_dn", false),
        ] {
            let id = decls.declare_func(sym, Signature::new(&[], &[]), Linkage::Import);
            assert_eq!(is_pure_backend_intrinsic(decls.func(id)), pure, "`{sym}`");
            assert!(is_backend_intrinsic(decls.func(id)), "`{sym}` is a backend intrinsic");
        }

        for sym in [
            "__forge_a64_asm_1f000000_dnma_f32f32f32f32",
            "__forge_a64_xar_00",
            "__forge_a64_xar_64",
            "__forge_a64_raw_1f000000",
            "__forge_a64_ldst_4c40000",
            "__forge_a64_unknown",
        ] {
            let id = decls.declare_func(sym, Signature::new(&[], &[]), Linkage::Import);
            assert!(!is_pure_backend_intrinsic(decls.func(id)), "`{sym}`");
            assert!(!is_backend_intrinsic(decls.func(id)), "`{sym}`");
        }
    }

    #[test]
    fn adaptive_pipeline_preserves_semantics_on_generated_ir() {
        use forge_interp::progen::{GenConfig, generate};
        use forge_interp::{check_refines, run_outcome};

        for seed in 0..16 {
            let cfg = GenConfig { loops: seed % 2 == 0, memory: seed % 3 != 0, ..GenConfig::default() };
            let prog = generate(seed, &cfg);
            let mut m = prog.module.clone();
            crate::optimize_module(&mut m, OptLevel::O3);
            verify_module(&m).unwrap();
            for &(func, ref args) in &prog.cases {
                let expected = run_outcome(&prog.module, func, args, 2_000_000);
                let actual = run_outcome(&m, func, args, 2_000_000);
                check_refines(&expected, &actual).unwrap_or_else(|e| panic!("seed {seed} ({func}): {e}"));
            }
        }
    }

    #[test]
    fn mark_ro_arg_loads_rejects_overflowing_offset() {
        let m = parse_module(r#"
func @ro_overflow(i64) -> i64 export {
  ro_args 0 16
block0(v0: i64):
  v1 = load.i64 v0 + 8
  v2 = iconst.i64 9223372036854775800
  v3 = iadd v0, v2
  v4 = load.i64 v3
  v5 = load.i64 v0 + 12
  v6 = iadd v1, v4
  v7 = iadd v6, v5
  return v7
}
"#).unwrap();
        verify_module(&m).unwrap();
        let mut f = function(&m, "ro_overflow").clone();
        assert!(mark_ro_arg_loads(&mut f));
        assert!(!mark_ro_arg_loads(&mut f));
        verify_function(&f, Some(&m.decls)).unwrap();

        let loads: Vec<MemFlags> = f
            .block_insts(f.entry_block().unwrap())
            .iter()
            .filter_map(|&i| match *f.inst(i) {
                InstData::Load { flags, .. } => Some(flags),
                _ => None,
            })
            .collect();
        let want = MemFlags::READONLY.with(MemFlags::NOTRAP).with(MemFlags::SCOPED);
        assert_eq!(loads.len(), 3);
        assert_eq!(loads[0], want, "in-bounds load at offset 8 must be marked");
        assert!(
            !loads[1].contains(MemFlags::READONLY)
                && !loads[1].contains(MemFlags::NOTRAP)
                && !loads[1].contains(MemFlags::SCOPED),
            "overflowing load at i64::MAX - 7 must not be marked: {:?}",
            loads[1]
        );
        assert!(
            !loads[2].contains(MemFlags::READONLY)
                && !loads[2].contains(MemFlags::NOTRAP)
                && !loads[2].contains(MemFlags::SCOPED),
            "out-of-bounds load at offset 12 must not be marked: {:?}",
            loads[2]
        );
    }
}
