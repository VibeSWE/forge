use std::fmt;

/// Value types. Pointers are plain integers of the target pointer width
/// (`I32` on wasm32 and `I64` on the other currently supported targets).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Type {
    I8,
    I16,
    I32,
    I64,
    I128,
    F32,
    F64,
    /// 128 bits held in a SIMD register (q register on AArch64, xmm on x86-64).
    /// Moved by load/store, block params, call args/returns and `bitcast` to/from
    /// `i128`; the lane-wise vector instructions (`VBinary`, `Splat`, ...)
    /// give it a lane layout per instruction (`VecShape`).
    V128,
    F16,
    /// 256 bits held in a wide SIMD register (ymm on x86-64). Moved by
    /// load/store, block params, call args/returns, `vconcat`/`vhalf`, and
    /// wide lane-wise vector instructions (`VecShape`).
    V256,
    /// 512 bits held in a full-width SIMD register (zmm on x86-64 with
    /// AVX-512). Moved like `V256`; `vconcat` builds it from two `v256`
    /// halves and `vhalf` splits it back.
    V512,
}

impl Type {
    pub const PTR: Type = Type::I64;
    pub const COUNT: usize = Type::V512 as usize + 1;

    #[inline]
    pub fn bits(self) -> u32 {
        match self {
            Type::I8 => 8,
            Type::I16 | Type::F16 => 16,
            Type::I32 | Type::F32 => 32,
            Type::I64 | Type::F64 => 64,
            Type::I128 | Type::V128 => 128,
            Type::V256 => 256,
            Type::V512 => 512,
        }
    }
    #[inline]
    pub fn bytes(self) -> u32 {
        self.bits() / 8
    }
    #[inline]
    pub fn is_int(self) -> bool {
        matches!(self, Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::I128)
    }
    #[inline]
    pub fn is_vector(self) -> bool {
        matches!(self, Type::V128 | Type::V256 | Type::V512)
    }
    /// Lives in the floating-point/SIMD register file.
    #[inline]
    pub fn uses_fp_regs(self) -> bool {
        self.is_float() || self.is_vector()
    }
    #[inline]
    pub fn is_float(self) -> bool {
        matches!(self, Type::F16 | Type::F32 | Type::F64)
    }
    pub fn int(bits: u32) -> Option<Type> {
        Some(match bits {
            8 => Type::I8,
            16 => Type::I16,
            32 => Type::I32,
            64 => Type::I64,
            128 => Type::I128,
            _ => return None,
        })
    }
    pub fn float(bits: u32) -> Option<Type> {
        Some(match bits {
            16 => Type::F16,
            32 => Type::F32,
            64 => Type::F64,
            _ => return None,
        })
    }
    /// The vector type twice as wide (`v128` to `v256`, `v256` to `v512`).
    pub fn double_vector(self) -> Option<Type> {
        match self {
            Type::V128 => Some(Type::V256),
            Type::V256 => Some(Type::V512),
            _ => None,
        }
    }
    /// The vector type half as wide (`v512` to `v256`, `v256` to `v128`).
    pub fn half_vector(self) -> Option<Type> {
        match self {
            Type::V256 => Some(Type::V128),
            Type::V512 => Some(Type::V256),
            _ => None,
        }
    }
    /// The integer type with the same width (identity for integers).
    pub fn as_int(self) -> Type {
        match self {
            Type::F16 => Type::I16,
            Type::F32 => Type::I32,
            Type::F64 => Type::I64,
            Type::V128 => Type::I128,
            Type::V256 | Type::V512 => panic!("{self} has no matching scalar integer type"),
            Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::I128 => self,
        }
    }
    /// Mask of the significant bits of an integer of this type (stored in u64).
    #[inline]
    pub fn mask(self) -> u64 {
        if self.bits() >= 64 { u64::MAX } else { (1u64 << self.bits()) - 1 }
    }
    pub fn name(self) -> &'static str {
        match self {
            Type::I8 => "i8",
            Type::I16 => "i16",
            Type::I32 => "i32",
            Type::I64 => "i64",
            Type::I128 => "i128",
            Type::F16 => "f16",
            Type::F32 => "f32",
            Type::F64 => "f64",
            Type::V128 => "v128",
            Type::V256 => "v256",
            Type::V512 => "v512",
        }
    }
    pub fn from_name(s: &str) -> Option<Type> {
        Some(match s {
            "i8" => Type::I8,
            "i16" => Type::I16,
            "i32" => Type::I32,
            "i64" | "ptr" => Type::I64,
            "i128" => Type::I128,
            "f16" => Type::F16,
            "f32" => Type::F32,
            "f64" => Type::F64,
            "v128" => Type::V128,
            "v256" => Type::V256,
            "v512" => Type::V512,
            _ => return None,
        })
    }
}

/// Forge fmin/fmax ignore a single NaN, quiet the first of two NaNs, and
/// order negative zero before positive zero. Preserve the selected payload.
pub fn float_minmax_bits(ty: Type, a: u128, b: u128, maximum: bool) -> u128 {
    let (infinity, quiet) = match ty {
        Type::F16 => (0x7c00, 0x200),
        Type::F32 => (f32::INFINITY.to_bits() as u128, 1 << 22),
        Type::F64 => (f64::INFINITY.to_bits() as u128, 1 << 51),
        _ => unreachable!("floating-point min/max requires f16, f32 or f64"),
    };
    let sign = 1 << (ty.bits() - 1);
    let mask = sign * 2 - 1;
    let (a, b) = (a & mask, b & mask);
    match (a & (sign - 1) > infinity, b & (sign - 1) > infinity) {
        (true, true) => a | quiet,
        (true, false) => b,
        (false, true) => a,
        (false, false) => {
            let ordered = |x| if x & sign == 0 { x | sign } else { x ^ mask };
            if (ordered(a) > ordered(b)) == maximum { a } else { b }
        }
    }
}

impl fmt::Debug for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// How a narrow integer argument is extended to register width by the caller.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum ArgExt {
    #[default]
    None,
    Zext,
    Sext,
}

/// Special roles a parameter can have in the machine calling convention.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum ArgPurpose {
    #[default]
    Normal,
    /// Pointer to caller-allocated return storage (x8 on AArch64, first arg on x86-64 SysV).
    ///
    /// The contract the optimizer relies on (`sret_promote`, `memcpyopt`):
    /// the storage is at least as large as the returned value and does not
    /// alias any other argument or memory the callee reaches; the callee
    /// keeps no usable pointer to it after returning (as for `ByRef`); and
    /// it may write any byte of the value on some path. A byte that no path
    /// of the callee writes (padding, a hole between fields) keeps what the
    /// caller had there, so a rewrite must never store over it.
    ///
    /// The storage is also dead if the callee unwinds (or leaves without
    /// returning): no caller reads it after an unwind, as with LLVM's
    /// `dead_on_unwind`. `memcpyopt::merge_sret_slots` writes the result into
    /// it before calls that may unwind, so a pass must never pass, as sret,
    /// memory that is still read after the call unwinds.
    StructReturn,
    /// The first register-sized piece of an AArch64 by-value composite.
    /// All pieces travel in consecutive registers or in one stack slot.
    Aggregate { members: u8, stride: u8 },
    /// Pointer to a value passed by reference under the ABI (too large for
    /// registers): the callee may read and write it during the call but
    /// keeps no usable pointer to it (rustc's `captures(address)` on
    /// indirect arguments; the same holds for `StructReturn`). An ordinary
    /// pointer argument for the backends.
    ByRef,
    /// Pointer to a value copied into an aligned outgoing stack slot. The
    /// callee receives the address of that private, by-value copy.
    ByVal { size: u32, align: u32 },
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct AbiParam {
    pub ty: Type,
    pub ext: ArgExt,
    pub purpose: ArgPurpose,
}

impl AbiParam {
    pub fn new(ty: Type) -> Self {
        AbiParam { ty, ext: ArgExt::None, purpose: ArgPurpose::Normal }
    }
    pub fn ext(ty: Type, ext: ArgExt) -> Self {
        AbiParam { ty, ext, purpose: ArgPurpose::Normal }
    }
    pub fn sret() -> Self {
        AbiParam { ty: Type::PTR, ext: ArgExt::None, purpose: ArgPurpose::StructReturn }
    }
    pub fn sret_for(ptr_ty: Type) -> Self {
        AbiParam { ty: ptr_ty, ext: ArgExt::None, purpose: ArgPurpose::StructReturn }
    }
}

/// Calling convention. `Default` is the platform C convention, which is also
/// what Rust-ABI functions use once rustc has applied its `FnAbi` adjustments.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum CallConv {
    #[default]
    Default,
    /// Internal-only functions: the backend may pick any convention. Currently
    /// identical to `Default`.
    Fast,
    Cold,
    /// Explicit System V AMD64 convention on a Windows target.
    SysV64,
    /// Explicit Microsoft x64 convention, including on non-Windows hosts.
    Win64,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Signature {
    pub params: Vec<AbiParam>,
    pub returns: Vec<AbiParam>,
    pub call_conv: CallConv,
    /// For C-variadic calls: index of the first variadic parameter.
    pub variadic_from: Option<u16>,
}

impl Signature {
    pub fn new(params: &[Type], returns: &[Type]) -> Self {
        Signature {
            params: params.iter().map(|&t| AbiParam::new(t)).collect(),
            returns: returns.iter().map(|&t| AbiParam::new(t)).collect(),
            call_conv: CallConv::Default,
            variadic_from: None,
        }
    }

    pub fn uses_v256(&self) -> bool {
        self.params.iter().any(|p| p.ty == Type::V256) || self.returns.iter().any(|r| r.ty == Type::V256)
    }

    pub fn uses_v512(&self) -> bool {
        self.params.iter().any(|p| p.ty == Type::V512) || self.returns.iter().any(|r| r.ty == Type::V512)
    }
}

#[cfg(test)]
mod half_tests {
    use super::*;
    #[test]
    fn half_type_and_minmax() {
        assert_eq!(Type::float(16), Some(Type::F16));
        assert_eq!(Type::from_name("f16"), Some(Type::F16));
        assert_eq!(Type::F16.bytes(), 2);
        assert_eq!(Type::F16.as_int(), Type::I16);
        assert!(Type::F16.uses_fp_regs());
        assert_eq!(float_minmax_bits(Type::F16, 0, 0x8000, false), 0x8000);
        assert_eq!(float_minmax_bits(Type::F16, 0x7c01, 0x3c00, true), 0x3c00);
    }
}
