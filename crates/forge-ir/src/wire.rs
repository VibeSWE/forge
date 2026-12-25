//! Compact binary codec for Forge IR (`forge-lto 9` sidecars, also 7 and 8; module digests,
//! and `FunctionCache`).
//!
//! Uses a 1-byte-fast-path prefix varint (`0..250` in 1 byte, `251` + u16,
//! `252` + u32, `253` + u64) with zero bit-shifting, delta encoding for
//! monotonic ID sequences, and cursor-based `Results`/`ValueData` encoding.
//! Avoids Serde/bincode's double-pass `SizeChecker` and `IoReader` dispatch
//! while producing smaller payloads than `forge-lto 3` for faster LZ4
//! compression and decompression. Every decode strictly bounds allocations by
//! the remaining input slice and a decoded-size budget.

use std::io;

use smallvec::SmallVec;

use crate::{
    AbiParam, ArgExt, ArgPurpose, AtomicOrdering, AtomicRmwOp, BinaryOp, Block, BlockCall,
    BlockData, CallConv, DataAlias, DataDecl, DataId, DataKind, DataReloc, DebugFunc, DebugInfo, DebugLevel,
    DebugTypeKind, DebugVar, FloatCC,
    FuncDecl, FuncId, Function, InlineHint, Inst, InstData, IntCC, LifetimeKind, Linkage, MemFlags, MemOpKind,
    ModuleDecls, OverflowOp, PgoTrust, Results, SigRef, Signature, StackSlot, StackSlotData, SwitchData,
    SwitchRef, Symbol, TrapCode, Type, UnaryOp, Value, ValueData, ValueDef, ValueList, VecShape, WasmFeatures,
};

#[inline]
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Forge IR binary data")
}

#[cold]
fn budget_exceeded(required: usize, limit: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Forge IR decode budget exceeded: {required} bytes required, limit {limit} bytes"),
    )
}

/// Index of each symbol in a function's own symbol table (see
/// [`Writer::positional`]).
pub(crate) type SymbolPositions = rustc_hash::FxHashMap<Symbol, u32>;

pub(crate) struct Writer<'a, const COUNT: bool = false> {
    buf: &'a mut Vec<u8>,
    len: usize,
    /// When set, symbols are written as their index in this table instead
    /// of their module ID.
    positions: Option<&'a SymbolPositions>,
}

impl<'a> Writer<'a> {
    #[inline]
    pub(crate) fn new(buf: &'a mut Vec<u8>) -> Self {
        Self { buf, len: 0, positions: None }
    }

    /// Writes each function and data symbol as its index in `positions`
    /// (`u32::MAX` for one the table lacks), so that the bytes do not
    /// depend on where the symbols sit in the module.
    #[inline]
    pub(crate) fn positional(buf: &'a mut Vec<u8>, positions: &'a SymbolPositions) -> Self {
        Self { buf, len: 0, positions: Some(positions) }
    }
}

impl<'a> Writer<'a, true> {
    pub(crate) fn counting(buf: &'a mut Vec<u8>) -> Self {
        Self { buf, len: 0, positions: None }
    }

    pub(crate) fn encoded_len(&self) -> usize {
        self.len
    }
}

impl<const COUNT: bool> Writer<'_, COUNT> {
    #[inline(always)]
    fn symbol_index(&self, sym: Symbol) -> u32 {
        match self.positions {
            None => match sym {
                Symbol::Func(id) => id.0,
                Symbol::Data(id) => id.0,
            },
            Some(positions) => positions.get(&sym).copied().unwrap_or(u32::MAX),
        }
    }

    #[inline(always)]
    fn extend(&mut self, data: &[u8]) {
        if COUNT {
            self.len = self.len.saturating_add(data.len());
        } else {
            self.buf.extend_from_slice(data);
        }
    }

    #[inline]
    fn reserve(&mut self, additional: usize) {
        if !COUNT {
            self.buf.reserve(additional);
        }
    }

    #[inline(always)]
    pub(crate) fn u8(&mut self, v: u8) {
        if COUNT {
            self.len = self.len.saturating_add(1);
        } else {
            self.buf.push(v);
        }
    }

    #[inline(always)]
    pub(crate) fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }

    #[inline(always)]
    pub(crate) fn varu16(&mut self, v: u16) {
        if v < 251 {
            self.u8(v as u8);
        } else {
            let b = v.to_le_bytes();
            self.extend(&[251, b[0], b[1]]);
        }
    }

    #[inline(always)]
    pub(crate) fn varu32(&mut self, v: u32) {
        if v < 251 {
            self.u8(v as u8);
        } else if v <= u16::MAX as u32 {
            let b = (v as u16).to_le_bytes();
            self.extend(&[251, b[0], b[1]]);
        } else {
            let b = v.to_le_bytes();
            self.extend(&[252, b[0], b[1], b[2], b[3]]);
        }
    }

    #[inline(always)]
    pub(crate) fn vars32(&mut self, v: i32) {
        let zz = ((v << 1) ^ (v >> 31)) as u32;
        self.varu32(zz);
    }

    #[inline(always)]
    pub(crate) fn varu64(&mut self, v: u64) {
        if v < 251 {
            self.u8(v as u8);
        } else if v <= u16::MAX as u64 {
            let b = (v as u16).to_le_bytes();
            self.extend(&[251, b[0], b[1]]);
        } else if v <= u32::MAX as u64 {
            let b = (v as u32).to_le_bytes();
            self.extend(&[252, b[0], b[1], b[2], b[3]]);
        } else {
            let b = v.to_le_bytes();
            self.extend(&[253, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        }
    }

    #[inline(always)]
    pub(crate) fn vars64(&mut self, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        self.varu64(zz);
    }

    #[inline(always)]
    pub(crate) fn u64(&mut self, v: u64) {
        self.extend(&v.to_le_bytes());
    }

    #[inline(always)]
    pub(crate) fn len(&mut self, n: usize) {
        self.varu32(u32::try_from(n).expect("Forge IR vector exceeds u32::MAX"));
    }

    #[inline]
    pub(crate) fn bytes(&mut self, data: &[u8]) {
        self.len(data.len());
        self.extend(data);
    }

    #[inline]
    pub(crate) fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    #[inline]
    pub(crate) fn u32_slice(&mut self, vals: &[u32]) {
        self.len(vals.len());
        self.reserve(vals.len());
        for &v in vals {
            self.varu32(v);
        }
    }
}

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    allocated: usize,
    budget: usize,
}

// Fixed budget for one body and baseline for the wire index. Keep eager
// reservations small even when decoding a large index.
pub(crate) const MAX_DECODE_BYTES: usize = 512 << 20;
const MAX_INITIAL_RESERVE: usize = 1 << 20;

#[cfg(test)]
thread_local! {
    /// A smaller per-reader budget than [`MAX_DECODE_BYTES`], for tests of
    /// what happens when a body does not fit.
    pub(crate) static TEST_DECODE_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

impl<'a> Reader<'a> {
    #[inline]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        #[cfg(test)]
        let budget = TEST_DECODE_BUDGET.with(|b| b.get()).unwrap_or(MAX_DECODE_BYTES);
        #[cfg(not(test))]
        let budget = MAX_DECODE_BYTES;
        Self::with_budget(data, budget)
    }

    pub(crate) fn with_budget(data: &'a [u8], budget: usize) -> Self {
        Self {
            data,
            allocated: 0,
            budget,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Bytes this reader may still allocate: what is left of
    /// its budget after what it decoded. Work done on the decoded
    /// body before it is accepted (pool unsharing) draws on the same budget.
    #[inline]
    pub(crate) fn allocation_left(&self) -> usize {
        self.budget - self.allocated
    }

    #[inline(always)]
    pub(crate) fn u8(&mut self) -> io::Result<u8> {
        let (&b, rest) = self.data.split_first().ok_or_else(invalid)?;
        self.data = rest;
        Ok(b)
    }

    #[inline(always)]
    pub(crate) fn bool(&mut self) -> io::Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }

    #[inline(always)]
    pub(crate) fn varu16(&mut self) -> io::Result<u16> {
        let b = self.u8()?;
        if b < 251 {
            return Ok(b as u16);
        }
        if b == 251 {
            let (&raw, rest) = self.data.split_first_chunk::<2>().ok_or_else(invalid)?;
            self.data = rest;
            return Ok(u16::from_le_bytes(raw));
        }
        Err(invalid())
    }

    #[inline(always)]
    pub(crate) fn varu32(&mut self) -> io::Result<u32> {
        let b = self.u8()?;
        if b < 251 {
            return Ok(b as u32);
        }
        self.varu32_slow(b)
    }

    #[cold]
    fn varu32_slow(&mut self, tag: u8) -> io::Result<u32> {
        match tag {
            251 => {
                let (&raw, rest) = self.data.split_first_chunk::<2>().ok_or_else(invalid)?;
                self.data = rest;
                Ok(u16::from_le_bytes(raw) as u32)
            }
            252 => {
                let (&raw, rest) = self.data.split_first_chunk::<4>().ok_or_else(invalid)?;
                self.data = rest;
                Ok(u32::from_le_bytes(raw))
            }
            _ => Err(invalid()),
        }
    }

    #[inline(always)]
    pub(crate) fn vars32(&mut self) -> io::Result<i32> {
        let zz = self.varu32()?;
        Ok(((zz >> 1) as i32) ^ -((zz & 1) as i32))
    }

    #[inline(always)]
    pub(crate) fn varu64(&mut self) -> io::Result<u64> {
        let b = self.u8()?;
        if b < 251 {
            return Ok(b as u64);
        }
        self.varu64_slow(b)
    }

    #[cold]
    fn varu64_slow(&mut self, tag: u8) -> io::Result<u64> {
        match tag {
            251 => {
                let (&raw, rest) = self.data.split_first_chunk::<2>().ok_or_else(invalid)?;
                self.data = rest;
                Ok(u16::from_le_bytes(raw) as u64)
            }
            252 => {
                let (&raw, rest) = self.data.split_first_chunk::<4>().ok_or_else(invalid)?;
                self.data = rest;
                Ok(u32::from_le_bytes(raw) as u64)
            }
            253 => {
                let (&raw, rest) = self.data.split_first_chunk::<8>().ok_or_else(invalid)?;
                self.data = rest;
                Ok(u64::from_le_bytes(raw))
            }
            _ => Err(invalid()),
        }
    }

    #[inline(always)]
    pub(crate) fn vars64(&mut self) -> io::Result<i64> {
        let zz = self.varu64()?;
        Ok(((zz >> 1) as i64) ^ -((zz & 1) as i64))
    }

    #[inline(always)]
    pub(crate) fn u64(&mut self) -> io::Result<u64> {
        let (&b, rest) = self.data.split_first_chunk::<8>().ok_or_else(invalid)?;
        self.data = rest;
        Ok(u64::from_le_bytes(b))
    }

    #[inline]
    pub(crate) fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let (head, rest) = self.data.split_at_checked(n).ok_or_else(invalid)?;
        self.data = rest;
        Ok(head)
    }

    #[inline]
    fn charged_len<T>(&mut self, min_item_bytes: usize) -> io::Result<usize> {
        let n = self.varu32()? as usize;
        let bytes = n
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(invalid)?;
        let total = self.allocated.checked_add(bytes).ok_or_else(invalid)?;
        if total > self.budget {
            return Err(budget_exceeded(total, self.budget));
        }
        if n > self.data.len() / min_item_bytes {
            return Err(invalid());
        }
        self.allocated = total;
        Ok(n)
    }

    #[inline]
    fn collection_len<T>(&mut self, min_item_bytes: usize) -> io::Result<(usize, usize)> {
        let n = self.charged_len::<T>(min_item_bytes)?;
        let item_size = std::mem::size_of::<T>();
        Ok((n, n.min(MAX_INITIAL_RESERVE / item_size.max(1))))
    }

    #[inline]
    pub(crate) fn vec<T>(&mut self, min_item_bytes: usize) -> io::Result<(usize, Vec<T>)> {
        let (n, initial) = self.collection_len::<T>(min_item_bytes)?;
        Ok((n, Vec::with_capacity(initial)))
    }

    #[inline]
    pub(crate) fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let n = self.charged_len::<u8>(1)?;
        Ok(self.take(n)?.to_vec())
    }

    #[inline]
    pub(crate) fn string(&mut self) -> io::Result<String> {
        let n = self.charged_len::<u8>(1)?;
        let s = std::str::from_utf8(self.take(n)?).map_err(|_| invalid())?;
        Ok(s.to_owned())
    }

    #[inline]
    pub(crate) fn u32_vec(&mut self) -> io::Result<Vec<u32>> {
        let (n, mut out) = self.vec(1)?;
        for _ in 0..n {
            out.push(self.varu32()?);
        }
        Ok(out)
    }
}

// ---- enum conversions ----

#[inline(always)]
fn enc_type(t: Type) -> u8 {
    match t {
        Type::I8 => 0,
        Type::I16 => 1,
        Type::I32 => 2,
        Type::I64 => 3,
        Type::I128 => 4,
        Type::F32 => 5,
        Type::F64 => 6,
        Type::V128 => 7,
        Type::F16 => 8,
        Type::V256 => 9,
        Type::V512 => 10,
    }
}

#[inline(always)]
fn dec_type(b: u8) -> io::Result<Type> {
    Ok(match b {
        0 => Type::I8,
        1 => Type::I16,
        2 => Type::I32,
        3 => Type::I64,
        4 => Type::I128,
        5 => Type::F32,
        6 => Type::F64,
        7 => Type::V128,
        8 => Type::F16,
        9 => Type::V256,
        10 => Type::V512,
        _ => return Err(invalid()),
    })
}

#[inline]
fn enc_unary(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Ineg => 0,
        UnaryOp::Bnot => 1,
        UnaryOp::Clz => 2,
        UnaryOp::Ctz => 3,
        UnaryOp::Popcnt => 4,
        UnaryOp::Bswap => 5,
        UnaryOp::Bitrev => 6,
        UnaryOp::Sext => 7,
        UnaryOp::Uext => 8,
        UnaryOp::Trunc => 9,
        UnaryOp::Fneg => 10,
        UnaryOp::Fabs => 11,
        UnaryOp::Sqrt => 12,
        UnaryOp::Floor => 13,
        UnaryOp::Ceil => 14,
        UnaryOp::FTrunc => 15,
        UnaryOp::Nearest => 16,
        UnaryOp::Round => 17,
        UnaryOp::SToF => 18,
        UnaryOp::UToF => 19,
        UnaryOp::FToSSat => 20,
        UnaryOp::FToUSat => 21,
        UnaryOp::FPromote => 22,
        UnaryOp::FDemote => 23,
        UnaryOp::Bitcast => 24,
        UnaryOp::NonNull => 25,
    }
}

#[inline]
fn dec_unary(b: u8) -> io::Result<UnaryOp> {
    UnaryOp::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_binary(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Iadd => 0,
        BinaryOp::Isub => 1,
        BinaryOp::Imul => 2,
        BinaryOp::Smulhi => 3,
        BinaryOp::Umulhi => 4,
        BinaryOp::Sdiv => 5,
        BinaryOp::Udiv => 6,
        BinaryOp::Srem => 7,
        BinaryOp::Urem => 8,
        BinaryOp::Band => 9,
        BinaryOp::Bor => 10,
        BinaryOp::Bxor => 11,
        BinaryOp::Ishl => 12,
        BinaryOp::Ushr => 13,
        BinaryOp::Sshr => 14,
        BinaryOp::Rotl => 15,
        BinaryOp::Rotr => 16,
        BinaryOp::Smin => 17,
        BinaryOp::Smax => 18,
        BinaryOp::Umin => 19,
        BinaryOp::Umax => 20,
        BinaryOp::Fadd => 21,
        BinaryOp::Fsub => 22,
        BinaryOp::Fmul => 23,
        BinaryOp::Fdiv => 24,
        BinaryOp::Fmin => 25,
        BinaryOp::Fmax => 26,
        BinaryOp::Fcopysign => 27,
        BinaryOp::Sqdmulh => 28,
        BinaryOp::Sqrdmulh => 29,
        BinaryOp::Swizzle => 30,
    }
}

#[inline]
fn dec_binary(b: u8) -> io::Result<BinaryOp> {
    BinaryOp::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_overflow(op: OverflowOp) -> u8 {
    match op {
        OverflowOp::Uadd => 0,
        OverflowOp::Sadd => 1,
        OverflowOp::Usub => 2,
        OverflowOp::Ssub => 3,
        OverflowOp::Umul => 4,
        OverflowOp::Smul => 5,
    }
}

#[inline]
fn dec_overflow(b: u8) -> io::Result<OverflowOp> {
    OverflowOp::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_intcc(cc: IntCC) -> u8 {
    match cc {
        IntCC::Eq => 0,
        IntCC::Ne => 1,
        IntCC::Slt => 2,
        IntCC::Sle => 3,
        IntCC::Sgt => 4,
        IntCC::Sge => 5,
        IntCC::Ult => 6,
        IntCC::Ule => 7,
        IntCC::Ugt => 8,
        IntCC::Uge => 9,
    }
}

#[inline]
fn dec_intcc(b: u8) -> io::Result<IntCC> {
    IntCC::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_floatcc(cc: FloatCC) -> u8 {
    match cc {
        FloatCC::Eq => 0,
        FloatCC::Ne => 1,
        FloatCC::Lt => 2,
        FloatCC::Le => 3,
        FloatCC::Gt => 4,
        FloatCC::Ge => 5,
        FloatCC::Ord => 6,
        FloatCC::Uno => 7,
    }
}

#[inline]
fn dec_floatcc(b: u8) -> io::Result<FloatCC> {
    FloatCC::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_vecshape(s: VecShape) -> u8 {
    match s {
        VecShape::I8x16 => 0,
        VecShape::I16x8 => 1,
        VecShape::I32x4 => 2,
        VecShape::I64x2 => 3,
        VecShape::F32x4 => 4,
        VecShape::F64x2 => 5,
        VecShape::I8x32 => 6,
        VecShape::I16x16 => 7,
        VecShape::I32x8 => 8,
        VecShape::I64x4 => 9,
        VecShape::F32x8 => 10,
        VecShape::F64x4 => 11,
        VecShape::I8x64 => 12,
        VecShape::I16x32 => 13,
        VecShape::I32x16 => 14,
        VecShape::I64x8 => 15,
        VecShape::F32x16 => 16,
        VecShape::F64x8 => 17,
    }
}

#[inline]
fn dec_vecshape(b: u8) -> io::Result<VecShape> {
    VecShape::WIRE.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_ordering(o: AtomicOrdering) -> u8 {
    match o {
        AtomicOrdering::Relaxed => 0,
        AtomicOrdering::Acquire => 1,
        AtomicOrdering::Release => 2,
        AtomicOrdering::AcqRel => 3,
        AtomicOrdering::SeqCst => 4,
    }
}

#[inline]
fn dec_ordering(b: u8) -> io::Result<AtomicOrdering> {
    AtomicOrdering::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_rmw(op: AtomicRmwOp) -> u8 {
    match op {
        AtomicRmwOp::Xchg => 0,
        AtomicRmwOp::Add => 1,
        AtomicRmwOp::Sub => 2,
        AtomicRmwOp::And => 3,
        AtomicRmwOp::Nand => 4,
        AtomicRmwOp::Or => 5,
        AtomicRmwOp::Xor => 6,
        AtomicRmwOp::Smin => 7,
        AtomicRmwOp::Smax => 8,
        AtomicRmwOp::Umin => 9,
        AtomicRmwOp::Umax => 10,
    }
}

#[inline]
fn dec_rmw(b: u8) -> io::Result<AtomicRmwOp> {
    AtomicRmwOp::ALL.get(b as usize).copied().ok_or_else(invalid)
}

#[inline]
fn enc_memop(k: MemOpKind) -> u8 {
    match k {
        MemOpKind::Copy => 0,
        MemOpKind::Move => 1,
        MemOpKind::Set => 2,
    }
}

#[inline]
fn dec_memop(b: u8) -> io::Result<MemOpKind> {
    Ok(match b {
        0 => MemOpKind::Copy,
        1 => MemOpKind::Move,
        2 => MemOpKind::Set,
        _ => return Err(invalid()),
    })
}

#[inline]
fn enc_linkage(l: Linkage) -> u8 {
    match l {
        Linkage::Import => 0,
        Linkage::WeakImport => 1,
        Linkage::Export => 2,
        Linkage::Hidden => 3,
        Linkage::Local => 4,
        Linkage::Weak => 5,
    }
}

#[inline]
fn dec_linkage(b: u8) -> io::Result<Linkage> {
    Ok(match b {
        0 => Linkage::Import,
        1 => Linkage::WeakImport,
        2 => Linkage::Export,
        3 => Linkage::Hidden,
        4 => Linkage::Local,
        5 => Linkage::Weak,
        _ => return Err(invalid()),
    })
}

#[inline]
fn enc_inline(h: InlineHint) -> u8 {
    match h {
        InlineHint::None => 0,
        InlineHint::Hint => 1,
        InlineHint::Always => 2,
        InlineHint::Never => 3,
    }
}

#[inline]
fn dec_inline(b: u8) -> io::Result<InlineHint> {
    Ok(match b {
        0 => InlineHint::None,
        1 => InlineHint::Hint,
        2 => InlineHint::Always,
        3 => InlineHint::Never,
        _ => return Err(invalid()),
    })
}

#[inline]
fn enc_data_kind(k: DataKind) -> u8 {
    match k {
        DataKind::ReadOnly => 0,
        DataKind::Writable => 1,
        DataKind::Zeroed => 2,
        DataKind::MachOInitFuncs => 3,
        DataKind::MachOConstInitFuncs => 4,
        DataKind::ThreadLocal => 5,
    }
}

#[inline]
fn dec_data_kind(b: u8) -> io::Result<DataKind> {
    Ok(match b {
        0 => DataKind::ReadOnly,
        1 => DataKind::Writable,
        2 => DataKind::Zeroed,
        3 => DataKind::MachOInitFuncs,
        4 => DataKind::MachOConstInitFuncs,
        5 => DataKind::ThreadLocal,
        _ => return Err(invalid()),
    })
}

#[inline]
fn enc_symbol<const COUNT: bool>(w: &mut Writer<'_, COUNT>, sym: Symbol) {
    w.u8(match sym {
        Symbol::Func(_) => 0,
        Symbol::Data(_) => 1,
    });
    w.varu32(w.symbol_index(sym));
}

#[inline]
fn dec_symbol(r: &mut Reader<'_>) -> io::Result<Symbol> {
    match r.u8()? {
        0 => Ok(Symbol::Func(FuncId(r.varu32()?))),
        1 => Ok(Symbol::Data(DataId(r.varu32()?))),
        _ => Err(invalid()),
    }
}

#[inline]
fn enc_abiparam<const COUNT: bool>(w: &mut Writer<'_, COUNT>, p: AbiParam) {
    let ext = match p.ext {
        ArgExt::None => 0u8,
        ArgExt::Zext => 1,
        ArgExt::Sext => 2,
    };
    let base = enc_type(p.ty) | (ext << 4);
    match p.purpose {
        ArgPurpose::Normal => w.u8(base),
        ArgPurpose::StructReturn => {
            w.u8(base | 0x80);
            w.u8(1);
        }
        ArgPurpose::Aggregate { members, stride } => {
            w.u8(base | 0x80);
            w.u8(2);
            w.u8(members);
            w.u8(stride);
        }
        ArgPurpose::ByRef => {
            w.u8(base | 0x80);
            w.u8(3);
        }
        ArgPurpose::ByVal { size, align } => {
            w.u8(base | 0x80);
            w.u8(4);
            w.varu32(size);
            w.varu32(align);
        }
    }
}

#[inline]
fn dec_abiparam(r: &mut Reader<'_>) -> io::Result<AbiParam> {
    let tb = r.u8()?;
    let ty = dec_type(tb & 0x0f)?;
    let ext = match (tb >> 4) & 0x07 {
        0 => ArgExt::None,
        1 => ArgExt::Zext,
        2 => ArgExt::Sext,
        _ => return Err(invalid()),
    };
    let purpose = if tb & 0x80 == 0 {
        ArgPurpose::Normal
    } else {
        match r.u8()? {
            1 => ArgPurpose::StructReturn,
            2 => ArgPurpose::Aggregate { members: r.u8()?, stride: r.u8()? },
            3 => ArgPurpose::ByRef,
            4 => ArgPurpose::ByVal { size: r.varu32()?, align: r.varu32()? },
            _ => return Err(invalid()),
        }
    };
    Ok(AbiParam { ty, ext, purpose })
}

pub(crate) fn write_signature<const COUNT: bool>(w: &mut Writer<'_, COUNT>, sig: &Signature) {
    w.len(sig.params.len());
    for &p in &sig.params {
        enc_abiparam(w, p);
    }
    w.len(sig.returns.len());
    for &p in &sig.returns {
        enc_abiparam(w, p);
    }
    let cc = match sig.call_conv {
        CallConv::Default => 0u8,
        CallConv::Fast => 1,
        CallConv::Cold => 2,
        CallConv::SysV64 => 3,
        CallConv::Win64 => 4,
    };
    match sig.variadic_from {
        None => w.u8(cc),
        Some(v) => {
            w.u8(cc | 0x80);
            w.varu16(v);
        }
    }
}

pub(crate) fn read_signature(r: &mut Reader<'_>) -> io::Result<Signature> {
    let (np, mut params) = r.vec(1)?;
    for _ in 0..np {
        params.push(dec_abiparam(r)?);
    }
    let (nr, mut returns) = r.vec(1)?;
    for _ in 0..nr {
        returns.push(dec_abiparam(r)?);
    }
    let cc_byte = r.u8()?;
    let call_conv = match cc_byte & 0x7f {
        0 => CallConv::Default,
        1 => CallConv::Fast,
        2 => CallConv::Cold,
        3 => CallConv::SysV64,
        4 => CallConv::Win64,
        _ => return Err(invalid()),
    };
    let variadic_from = if cc_byte & 0x80 != 0 { Some(r.varu16()?) } else { None };
    Ok(Signature { params, returns, call_conv, variadic_from })
}

#[inline]
fn enc_block_call(w: &mut Writer<'_>, bc: BlockCall) {
    w.varu32(bc.block.0);
    if bc.args.len == 0 && bc.args.start == 0 {
        w.u8(0);
    } else if bc.args.len == 0 {
        w.u8(255);
        w.varu32(bc.args.start);
    } else {
        w.varu32(bc.args.len);
        w.varu32(bc.args.start);
    }
}

#[inline]
fn dec_block_call(r: &mut Reader<'_>) -> io::Result<BlockCall> {
    let block = Block(r.varu32()?);
    let b = r.u8()?;
    let args = if b == 0 {
        ValueList { start: 0, len: 0 }
    } else if b == 255 {
        ValueList { start: r.varu32()?, len: 0 }
    } else {
        let len = if b < 251 { b as u32 } else { r.varu32_slow(b)? };
        ValueList { start: r.varu32()?, len }
    };
    Ok(BlockCall { block, args })
}

#[inline]
fn dec_value_list_tagged(r: &mut Reader<'_>) -> io::Result<ValueList> {
    let len = r.varu32()?;
    let start = r.varu32()?;
    Ok(ValueList { start, len })
}

#[inline]
fn enc_value_list_exact(w: &mut Writer<'_>, vl: ValueList) {
    w.varu32(vl.len);
    w.varu32(vl.start);
}

#[inline]
fn enc_inst(w: &mut Writer<'_>, inst: &InstData) {
    match *inst {
        InstData::Iconst { ty, imm } => {
            w.u8(0);
            w.u8(enc_type(ty));
            w.vars64(imm);
        }
        InstData::Fconst { ty, bits } => {
            w.u8(1);
            w.u8(enc_type(ty));
            w.varu64(bits);
        }
        InstData::Unary { op, ty, arg } => {
            w.u8(2);
            w.u8(enc_unary(op));
            w.u8(enc_type(ty));
            w.varu32(arg.0);
        }
        InstData::Binary { op, args } => {
            w.u8(3);
            w.u8(enc_binary(op));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::Overflow { op, args } => {
            w.u8(4);
            w.u8(enc_overflow(op));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::Icmp { cc, args } => {
            w.u8(5);
            w.u8(enc_intcc(cc));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::Fcmp { cc, args } => {
            w.u8(6);
            w.u8(enc_floatcc(cc));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::Select { cond, args } => {
            w.u8(7);
            w.varu32(cond.0);
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::Load { ty, flags, addr, offset } => {
            w.u8(8);
            w.u8(enc_type(ty));
            w.u8(flags.0);
            w.varu32(addr.0);
            w.vars32(offset);
        }
        InstData::Store { flags, value, addr, offset } => {
            w.u8(9);
            w.u8(flags.0);
            w.varu32(value.0);
            w.varu32(addr.0);
            w.vars32(offset);
        }
        InstData::StackAddr { slot, offset } => {
            w.u8(10);
            w.varu32(slot.0);
            w.vars32(offset);
        }
        InstData::VariadicStart => w.u8(11),
        InstData::SymbolAddr { sym, offset } => {
            w.u8(12);
            enc_symbol(w, sym);
            w.vars32(offset);
        }
        InstData::TlsAddr { data } => {
            w.u8(13);
            w.varu32(w.symbol_index(Symbol::Data(data)));
        }
        InstData::Call { callee, args } => {
            w.u8(14);
            w.varu32(w.symbol_index(Symbol::Func(callee)));
            enc_value_list_exact(w, args);
        }
        InstData::CallIndirect { sig, callee, args } => {
            w.u8(15);
            w.varu32(sig.0);
            w.varu32(callee.0);
            enc_value_list_exact(w, args);
        }
        InstData::MemOp { kind, args } => {
            w.u8(16);
            w.u8(enc_memop(kind));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
            w.varu32(args[2].0);
        }
        InstData::AtomicLoad { ty, order, addr } => {
            w.u8(17);
            w.u8(enc_type(ty));
            w.u8(enc_ordering(order));
            w.varu32(addr.0);
        }
        InstData::AtomicStore { order, value, addr } => {
            w.u8(18);
            w.u8(enc_ordering(order));
            w.varu32(value.0);
            w.varu32(addr.0);
        }
        InstData::AtomicRmw { op, ty, order, addr, value } => {
            w.u8(19);
            w.u8(enc_rmw(op));
            w.u8(enc_type(ty));
            w.u8(enc_ordering(order));
            w.varu32(addr.0);
            w.varu32(value.0);
        }
        InstData::AtomicCas { ty, order, addr, expected, replacement } => {
            w.u8(20);
            w.u8(enc_type(ty));
            w.u8(enc_ordering(order));
            w.varu32(addr.0);
            w.varu32(expected.0);
            w.varu32(replacement.0);
        }
        InstData::Fence { order } => {
            w.u8(21);
            w.u8(enc_ordering(order));
        }
        InstData::Vconst { bits } => {
            w.u8(22);
            w.u64(bits[0]);
            w.u64(bits[1]);
        }
        InstData::Splat { shape, arg } => {
            w.u8(23);
            w.u8(enc_vecshape(shape));
            w.varu32(arg.0);
        }
        InstData::ExtractLane { shape, lane, arg } => {
            w.u8(24);
            w.u8(enc_vecshape(shape));
            w.u8(lane);
            w.varu32(arg.0);
        }
        InstData::InsertLane { shape, lane, args } => {
            w.u8(25);
            w.u8(enc_vecshape(shape));
            w.u8(lane);
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::VUnary { op, shape, arg } => {
            w.u8(26);
            w.u8(enc_unary(op));
            w.u8(enc_vecshape(shape));
            w.varu32(arg.0);
        }
        InstData::VBinary { op, shape, args } => {
            w.u8(27);
            w.u8(enc_binary(op));
            w.u8(enc_vecshape(shape));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::VIcmp { cc, shape, args } => {
            w.u8(28);
            w.u8(enc_intcc(cc));
            w.u8(enc_vecshape(shape));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::VFcmp { cc, shape, args } => {
            w.u8(29);
            w.u8(enc_floatcc(cc));
            w.u8(enc_vecshape(shape));
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::VSelect { args } => {
            w.u8(30);
            w.varu32(args[0].0);
            w.varu32(args[1].0);
            w.varu32(args[2].0);
        }
        InstData::Shuffle { args, idx } => {
            w.u8(31);
            w.varu32(args[0].0);
            w.varu32(args[1].0);
            w.buf.extend_from_slice(&idx);
        }
        InstData::VReduce { op, shape, arg } => {
            w.u8(32);
            w.u8(enc_binary(op));
            w.u8(enc_vecshape(shape));
            w.varu32(arg.0);
        }
        InstData::VBitmask { shape, arg } => {
            w.u8(33);
            w.u8(enc_vecshape(shape));
            w.varu32(arg.0);
        }
        InstData::LandingPad => w.u8(34),
        InstData::Jump { dest } => {
            w.u8(35);
            enc_block_call(w, dest);
        }
        InstData::Brif { cond, then_dest, else_dest } => {
            w.u8(36);
            w.varu32(cond.0);
            enc_block_call(w, then_dest);
            enc_block_call(w, else_dest);
        }
        InstData::Switch { arg, table } => {
            w.u8(37);
            w.varu32(arg.0);
            w.varu32(table.0);
        }
        InstData::Return { args } => {
            w.u8(38);
            enc_value_list_exact(w, args);
        }
        InstData::Trap { code } => {
            w.u8(39);
            w.varu16(code.0);
        }
        InstData::Invoke { normal, unwind, catch } => {
            w.u8(40);
            enc_block_call(w, normal);
            enc_block_call(w, unwind);
            w.bool(catch);
        }
        InstData::VConcat { args } => {
            w.u8(41);
            w.varu32(args[0].0);
            w.varu32(args[1].0);
        }
        InstData::VHalf { hi, arg } => {
            w.u8(42);
            w.bool(hi);
            w.varu32(arg.0);
        }
        InstData::Lifetime { kind, slot } => {
            w.u8(match kind {
                LifetimeKind::Start => 43,
                LifetimeKind::End => 44,
            });
            w.varu32(slot.0);
        }
    }
}

#[inline]
fn dec_inst(r: &mut Reader<'_>) -> io::Result<InstData> {
    Ok(match r.u8()? {
        0 => InstData::Iconst { ty: dec_type(r.u8()?)?, imm: r.vars64()? },
        1 => InstData::Fconst { ty: dec_type(r.u8()?)?, bits: r.varu64()? },
        2 => InstData::Unary { op: dec_unary(r.u8()?)?, ty: dec_type(r.u8()?)?, arg: Value(r.varu32()?) },
        3 => InstData::Binary { op: dec_binary(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        4 => InstData::Overflow { op: dec_overflow(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        5 => InstData::Icmp { cc: dec_intcc(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        6 => InstData::Fcmp { cc: dec_floatcc(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        7 => InstData::Select { cond: Value(r.varu32()?), args: [Value(r.varu32()?), Value(r.varu32()?)] },
        8 => InstData::Load { ty: dec_type(r.u8()?)?, flags: MemFlags(r.u8()?), addr: Value(r.varu32()?), offset: r.vars32()? },
        9 => InstData::Store { flags: MemFlags(r.u8()?), value: Value(r.varu32()?), addr: Value(r.varu32()?), offset: r.vars32()? },
        10 => InstData::StackAddr { slot: StackSlot(r.varu32()?), offset: r.vars32()? },
        11 => InstData::VariadicStart,
        12 => InstData::SymbolAddr { sym: dec_symbol(r)?, offset: r.vars32()? },
        13 => InstData::TlsAddr { data: DataId(r.varu32()?) },
        14 => InstData::Call { callee: FuncId(r.varu32()?), args: dec_value_list_tagged(r)? },
        15 => InstData::CallIndirect { sig: SigRef(r.varu32()?), callee: Value(r.varu32()?), args: dec_value_list_tagged(r)? },
        16 => InstData::MemOp { kind: dec_memop(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?), Value(r.varu32()?)] },
        17 => InstData::AtomicLoad { ty: dec_type(r.u8()?)?, order: dec_ordering(r.u8()?)?, addr: Value(r.varu32()?) },
        18 => InstData::AtomicStore { order: dec_ordering(r.u8()?)?, value: Value(r.varu32()?), addr: Value(r.varu32()?) },
        19 => InstData::AtomicRmw {
            op: dec_rmw(r.u8()?)?,
            ty: dec_type(r.u8()?)?,
            order: dec_ordering(r.u8()?)?,
            addr: Value(r.varu32()?),
            value: Value(r.varu32()?),
        },
        20 => InstData::AtomicCas {
            ty: dec_type(r.u8()?)?,
            order: dec_ordering(r.u8()?)?,
            addr: Value(r.varu32()?),
            expected: Value(r.varu32()?),
            replacement: Value(r.varu32()?),
        },
        21 => InstData::Fence { order: dec_ordering(r.u8()?)? },
        22 => InstData::Vconst { bits: [r.u64()?, r.u64()?] },
        23 => InstData::Splat { shape: dec_vecshape(r.u8()?)?, arg: Value(r.varu32()?) },
        24 => InstData::ExtractLane { shape: dec_vecshape(r.u8()?)?, lane: r.u8()?, arg: Value(r.varu32()?) },
        25 => InstData::InsertLane { shape: dec_vecshape(r.u8()?)?, lane: r.u8()?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        26 => InstData::VUnary { op: dec_unary(r.u8()?)?, shape: dec_vecshape(r.u8()?)?, arg: Value(r.varu32()?) },
        27 => InstData::VBinary { op: dec_binary(r.u8()?)?, shape: dec_vecshape(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        28 => InstData::VIcmp { cc: dec_intcc(r.u8()?)?, shape: dec_vecshape(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        29 => InstData::VFcmp { cc: dec_floatcc(r.u8()?)?, shape: dec_vecshape(r.u8()?)?, args: [Value(r.varu32()?), Value(r.varu32()?)] },
        30 => InstData::VSelect { args: [Value(r.varu32()?), Value(r.varu32()?), Value(r.varu32()?)] },
        31 => {
            let a = Value(r.varu32()?);
            let b = Value(r.varu32()?);
            let idx: [u8; 16] = r.take(16)?.try_into().unwrap();
            InstData::Shuffle { args: [a, b], idx }
        }
        32 => InstData::VReduce { op: dec_binary(r.u8()?)?, shape: dec_vecshape(r.u8()?)?, arg: Value(r.varu32()?) },
        33 => InstData::VBitmask { shape: dec_vecshape(r.u8()?)?, arg: Value(r.varu32()?) },
        34 => InstData::LandingPad,
        35 => InstData::Jump { dest: dec_block_call(r)? },
        36 => InstData::Brif { cond: Value(r.varu32()?), then_dest: dec_block_call(r)?, else_dest: dec_block_call(r)? },
        37 => InstData::Switch { arg: Value(r.varu32()?), table: SwitchRef(r.varu32()?) },
        38 => InstData::Return { args: dec_value_list_tagged(r)? },
        39 => InstData::Trap { code: TrapCode(r.varu16()?) },
        40 => InstData::Invoke { normal: dec_block_call(r)?, unwind: dec_block_call(r)?, catch: r.bool()? },
        41 => InstData::VConcat { args: [Value(r.varu32()?), Value(r.varu32()?)] },
        42 => InstData::VHalf { hi: r.bool()?, arg: Value(r.varu32()?) },
        43 => InstData::Lifetime { kind: LifetimeKind::Start, slot: StackSlot(r.varu32()?) },
        44 => InstData::Lifetime { kind: LifetimeKind::End, slot: StackSlot(r.varu32()?) },
        _ => return Err(invalid()),
    })
}

pub(crate) fn write_func_decl<const COUNT: bool>(w: &mut Writer<'_, COUNT>, d: &FuncDecl) {
    w.str(&d.name);
    write_signature(w, &d.sig);
    // Bit 6 of the linkage byte marks explicit per-function `#[target_feature]`;
    // bit 7 marks an explicit non-zero function alignment (encoded as a trailing
    // u32 after the flags/metadata fields).
    w.u8(
        enc_linkage(d.linkage)
            | ((d.explicit_target_features as u8) << 6)
            | (((d.align != 0) as u8) << 7),
    );
    let flags = enc_inline(d.inline)
        | ((d.cold as u8) << 2)
        | ((d.noreturn as u8) << 3)
        | ((d.nounwind as u8) << 4)
        | ((d.drop_glue as u8) << 5)
        | ((d.target_features.is_some() as u8) << 6)
        | ((d.wasm_import.is_some() as u8) << 7);
    w.u8(flags);
    if let Some(tf) = &d.target_features {
        let feats = tf.as_slice();
        w.len(feats.len());
        for feat in feats {
            w.str(feat);
        }
    }
    if let Some(import) = &d.wasm_import {
        w.str(&import.module);
        w.str(&import.name);
    }
    if d.align != 0 {
        w.varu32(d.align);
    }
}

pub(crate) fn read_func_decl(r: &mut Reader<'_>) -> io::Result<FuncDecl> {
    let name = r.string()?;
    let sig = read_signature(r)?;
    let raw_linkage = r.u8()?;
    let has_align = (raw_linkage & 0x80) != 0;
    let explicit_target_features = (raw_linkage & 0x40) != 0;
    let linkage = dec_linkage(raw_linkage & 0x3f)?;
    let flags = r.u8()?;
    let target_features = if flags & 0x40 != 0 {
        let (n, mut feats) = r.vec(2)?;
        if n == 0 {
            return Err(invalid());
        }
        for _ in 0..n {
            let feat = r.string()?;
            if !crate::TargetFeatures::is_valid_name(&feat)
                || feats.last().is_some_and(|prev: &String| prev.as_str() >= feat.as_str())
            {
                return Err(invalid());
            }
            feats.push(feat);
        }
        Some(crate::TargetFeatures::from_sorted_unique(feats))
    } else {
        None
    };
    if explicit_target_features && target_features.is_none() {
        return Err(invalid());
    }
    let wasm_import = if flags & 0x80 != 0 {
        Some(Box::new(crate::WasmImport { module: r.string()?, name: r.string()? }))
    } else {
        None
    };
    let align = if has_align {
        let a = r.varu32()?;
        if a == 0 || !a.is_power_of_two() || a > (1 << 29) {
            return Err(invalid());
        }
        a
    } else {
        0
    };
    Ok(FuncDecl {
        name,
        sig,
        linkage,
        inline: dec_inline(flags & 0x03)?,
        cold: (flags & 0x04) != 0,
        noreturn: (flags & 0x08) != 0,
        nounwind: (flags & 0x10) != 0,
        drop_glue: (flags & 0x20) != 0,
        nocapture: 0,
        wasm_import,
        target_features,
        explicit_target_features,
        align,
    })
}

pub(crate) fn write_data_decl<const COUNT: bool>(w: &mut Writer<'_, COUNT>, d: &DataDecl) {
    w.str(&d.name);
    w.u8(enc_linkage(d.linkage));
    w.u8(enc_data_kind(d.kind));
    w.varu32(d.align);
    w.bytes(&d.bytes);
    w.len(d.relocs.len());
    for rel in &d.relocs {
        w.varu32(rel.offset);
        enc_symbol(w, rel.target);
        w.vars64(rel.addend);
    }
    match &d.section {
        Some(s) => {
            w.u8(1);
            w.str(s);
        }
        None => w.u8(0),
    }
    let used_flags = (d.used as u8) | ((d.compiler_used as u8) << 1);
    w.u8(used_flags);
}

pub(crate) fn read_data_decl(r: &mut Reader<'_>) -> io::Result<DataDecl> {
    let name = r.string()?;
    let linkage = dec_linkage(r.u8()?)?;
    let kind = dec_data_kind(r.u8()?)?;
    let align = r.varu32()?;
    let bytes = r.bytes()?;
    let (nr, mut relocs) = r.vec(4)?;
    for _ in 0..nr {
        let offset = r.varu32()?;
        let target = dec_symbol(r)?;
        let addend = r.vars64()?;
        relocs.push(DataReloc { offset, target, addend });
    }
    let section = match r.u8()? {
        0 => None,
        1 => Some(r.string()?),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid data section flag")),
    };
    let used_flags = r.u8()?;
    if used_flags & !0x03 != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid data used flag"));
    }
    let used = (used_flags & 0x01) != 0;
    let compiler_used = (used_flags & 0x02) != 0;
    Ok(DataDecl { name, linkage, kind, align, bytes, relocs, used, compiler_used, section })
}

pub(crate) fn write_module_decls<const COUNT: bool>(w: &mut Writer<'_, COUNT>, decls: &ModuleDecls) {
    w.len(decls.funcs.len());
    for f in &decls.funcs {
        write_func_decl(w, f);
    }
    w.len(decls.datas.len());
    for d in &decls.datas {
        write_data_decl(w, d);
    }
    let flags = (decls.unwind as u8)
        | ((decls.no_trap_after_noreturn as u8) << 1)
        | ((decls.unreachable_traps as u8) << 2)
        | ((decls.whole_program as u8) << 3)
        | ((decls.personality.is_some() as u8) << 4)
        | ((decls.debug.is_some() as u8) << 5)
        | ((decls.ptr_32 as u8) << 6)
        | ((decls.wasm_simd() as u8) << 7);
    w.u8(flags);
    // `simd128` is bit 7 above, as it was before the other wasm features
    // existed: a module without them encodes as it always did.
    let wasm_ext = decls.wasm_features.bits() & !WasmFeatures::SIMD128.bits();
    let has_debug_vars = decls.debug.as_ref().is_some_and(|d| !d.vars.is_empty());
    let has_debug_level = decls.debug.as_ref().is_some_and(|d| d.level != DebugLevel::default());
    let flags2 = (decls.commute_float_nans as u8)
        | ((!decls.data_aliases.is_empty() as u8) << 1)
        | (((wasm_ext != 0) as u8) << 2)
        | ((has_debug_vars as u8) << 3)
        | ((has_debug_level as u8) << 4)
        | ((decls.no_builtins as u8) << 5)
        | ((decls.unordered_float_zeros as u8) << 6);
    w.u8(flags2);
    if wasm_ext != 0 {
        w.u8(wasm_ext);
    }
    if !decls.data_aliases.is_empty() {
        w.len(decls.data_aliases.len());
        for a in &decls.data_aliases {
            w.str(&a.name);
            w.u8(enc_linkage(a.linkage));
            w.varu32(a.target.0);
        }
    }
    if let Some(p) = decls.personality {
        w.varu32(p.0);
    }
    w.u32_slice(&decls.home);
    if let Some(dbg) = &decls.debug {
        w.str(&dbg.producer);
        w.str(&dbg.name);
        w.str(&dbg.comp_dir);
        w.len(dbg.files.len());
        for f in &dbg.files {
            w.str(f);
        }
        w.len(dbg.funcs.len());
        for df in &dbg.funcs {
            w.varu32(df.func.0);
            w.str(&df.name);
            w.str(&df.linkage_name);
            w.varu32(df.file);
            w.varu32(df.line);
        }
        if has_debug_vars {
            w.len(dbg.vars.len());
            for dv in &dbg.vars {
                w.varu32(dv.func.0);
                w.str(&dv.name);
                w.str(&dv.type_name);
                w.varu32(dv.type_size);
                w.u8(dv.type_kind as u8);
                w.varu32(dv.file);
                w.varu32(dv.line);
                let var_flags = (dv.arg as u8) | ((dv.slot.is_some() as u8) << 1);
                w.u8(var_flags);
                if let Some(slot) = dv.slot {
                    w.varu32(slot);
                }
                w.vars64(dv.offset);
            }
        }
        if has_debug_level {
            w.u8(dbg.level as u8);
        }
    }
}

pub(crate) fn read_module_decls(r: &mut Reader<'_>) -> io::Result<ModuleDecls> {
    let (nf, mut funcs) = r.vec(6)?;
    for _ in 0..nf {
        funcs.push(read_func_decl(r)?);
    }
    let (nd, mut datas) = r.vec(6)?;
    for _ in 0..nd {
        datas.push(read_data_decl(r)?);
    }
    // Every bit is a flag (0x80: `wasm_simd`).
    let flags = r.u8()?;
    let flags2 = r.u8()?;
    if flags2 & !0x7f != 0 {
        return Err(invalid());
    }
    let has_debug_vars = (flags2 & 0x08) != 0;
    let has_debug_level = (flags2 & 0x10) != 0;
    if (has_debug_vars || has_debug_level) && (flags & 0x20) == 0 {
        return Err(invalid());
    }
    // 0x04: a byte of the wasm features other than `simd128` follows
    // ([`WasmFeatures::bits`]). It is written only when one is set, so it
    // is never zero, and `simd128` stays in `flags`.
    let mut wasm_features = if (flags2 & 0x04) != 0 {
        let ext = r.u8()?;
        if ext == 0 || ext & WasmFeatures::SIMD128.bits() != 0 {
            return Err(invalid());
        }
        WasmFeatures::from_bits(ext).ok_or_else(invalid)?
    } else {
        WasmFeatures::empty()
    };
    wasm_features.set(WasmFeatures::SIMD128, (flags & 0x80) != 0);
    let data_aliases = if (flags2 & 0x02) != 0 {
        let (na, mut aliases) = r.vec(3)?;
        for _ in 0..na {
            let name = r.string()?;
            let linkage = dec_linkage(r.u8()?)?;
            let target = DataId(r.varu32()?);
            aliases.push(DataAlias { name, target, linkage });
        }
        aliases
    } else {
        Vec::new()
    };
    let personality = if (flags & 0x10) != 0 { Some(FuncId(r.varu32()?)) } else { None };
    let home = r.u32_vec()?;
    let debug = if (flags & 0x20) != 0 {
        let producer = r.string()?;
        let name = r.string()?;
        let comp_dir = r.string()?;
        let (nfiles, mut files) = r.vec(1)?;
        for _ in 0..nfiles {
            files.push(r.string()?);
        }
        let (nfuncs, mut dfuncs) = r.vec(5)?;
        for _ in 0..nfuncs {
            let func = FuncId(r.varu32()?);
            let name = r.string()?;
            let linkage_name = r.string()?;
            let file = r.varu32()?;
            let line = r.varu32()?;
            dfuncs.push(DebugFunc { func, name, linkage_name, file, line });
        }
        let dvars = if has_debug_vars {
            let (nvars, mut dvars) = r.vec(9)?;
            for _ in 0..nvars {
                let func = FuncId(r.varu32()?);
                if func.index() >= funcs.len() {
                    return Err(invalid());
                }
                let name = r.string()?;
                let type_name = r.string()?;
                let type_size = r.varu32()?;
                let type_kind = DebugTypeKind::from_u8(r.u8()?).ok_or_else(invalid)?;
                let file = r.varu32()?;
                let line = r.varu32()?;
                let var_flags = r.u8()?;
                if var_flags & !0x03 != 0 {
                    return Err(invalid());
                }
                let arg = (var_flags & 0x01) != 0;
                let slot = if (var_flags & 0x02) != 0 { Some(r.varu32()?) } else { None };
                let offset = r.vars64()?;
                dvars.push(DebugVar { func, name, type_name, type_size, type_kind, file, line, arg, slot, offset });
            }
            if !dvars.is_sorted_by_key(|v| v.func) {
                dvars.sort_by_key(|v| v.func);
            }
            dvars
        } else {
            Vec::new()
        };
        let level = if has_debug_level {
            DebugLevel::from_u8(r.u8()?).ok_or_else(invalid)?
        } else {
            DebugLevel::default()
        };
        Some(Box::new(DebugInfo { producer, name, comp_dir, files, funcs: dfuncs, vars: dvars, level }))
    } else {
        None
    };
    let mut decls = ModuleDecls::default();
    decls.funcs = funcs;
    decls.datas = datas;
    decls.data_aliases = data_aliases;
    decls.unwind = (flags & 0x01) != 0;
    decls.no_trap_after_noreturn = (flags & 0x02) != 0;
    decls.unreachable_traps = (flags & 0x04) != 0;
    decls.personality = personality;
    decls.whole_program = (flags & 0x08) != 0;
    decls.ptr_32 = (flags & 0x40) != 0;
    decls.wasm_features = wasm_features;
    decls.commute_float_nans = (flags2 & 0x01) != 0;
    decls.no_builtins = (flags2 & 0x20) != 0;
    decls.unordered_float_zeros = (flags2 & 0x40) != 0;
    decls.home = home;
    decls.debug = debug;
    Ok(decls)
}

/// Function flag: the source locations are 64 bits wide (file, line and
/// column, see [`pack_loc`](crate::pack_loc)), each written as its
/// difference (xor) with the one before. Without it they are the 32-bit
/// locations of before columns ([`legacy_loc`](crate::legacy_loc)), one
/// `varu32` each: such a body is still read, and a reader of that format
/// rejects the flag.
pub(crate) const LOCS_COLUMNS: u8 = 0x80;

/// Encode a `Function`. When `include_header` is false (e.g. sidecar bodies
/// where `name` and `sig` are already in `decls.funcs[entry.id]`), omit `name`
/// and `sig` to avoid duplicate bytes and string allocations on decode.
pub(crate) fn write_function(w: &mut Writer<'_>, f: &Function, include_header: bool) {
    write_function_mapped(w, f, include_header, &NoMap);
}

/// Renames the module-level ids a body references while it is encoded by
/// [`write_function_mapped`]: `FuncId`s (`call`, `symbol_addr`), `DataId`s
/// (`symbol_addr`, `tls_addr`) and the debug file index of every nonzero
/// packed location. `FunctionCache` keys and stores bodies with the ids
/// replaced by local symbol-table indices, so the bytes do not depend on
/// where the module put each symbol.
pub(crate) trait IdMap {
    /// The identity map: [`write_function_mapped`] is [`write_function`].
    const IDENTITY: bool = false;
    fn func(&self, id: FuncId) -> FuncId;
    fn data(&self, id: DataId) -> DataId;
    /// A nonzero packed location ([`pack_loc`](crate::pack_loc)).
    fn loc(&self, loc: u64) -> u64;
}

struct NoMap;

impl IdMap for NoMap {
    const IDENTITY: bool = true;
    #[inline(always)]
    fn func(&self, id: FuncId) -> FuncId {
        id
    }
    #[inline(always)]
    fn data(&self, id: DataId) -> DataId {
        id
    }
    #[inline(always)]
    fn loc(&self, loc: u64) -> u64 {
        loc
    }
}

#[inline(always)]
fn enc_inst_mapped<M: IdMap>(w: &mut Writer<'_>, inst: &InstData, map: &M) {
    if M::IDENTITY {
        return enc_inst(w, inst);
    }
    match *inst {
        InstData::SymbolAddr { sym, offset } => {
            let sym = match sym {
                Symbol::Func(id) => Symbol::Func(map.func(id)),
                Symbol::Data(id) => Symbol::Data(map.data(id)),
            };
            enc_inst(w, &InstData::SymbolAddr { sym, offset });
        }
        InstData::TlsAddr { data } => enc_inst(w, &InstData::TlsAddr { data: map.data(data) }),
        InstData::Call { callee, args } => enc_inst(w, &InstData::Call { callee: map.func(callee), args }),
        _ => enc_inst(w, inst),
    }
}

/// [`write_function`] with every module-level id renamed by `map` (see
/// [`IdMap`]); the identity map writes the same bytes.
pub(crate) fn write_function_mapped<M: IdMap>(w: &mut Writer<'_>, f: &Function, include_header: bool, map: &M) {
    // Pre-reserve a conservative estimate for the body to avoid repeated
    // reallocations across instructions, results, values, pool, and blocks.
    w.reserve(
        f.insts.len() * 6
            + f.results.len()
            + f.values.len()
            + f.pool.len()
            + f.blocks.len() * 4
            + 16,
    );
    if include_header {
        w.str(&f.name);
        write_signature(w, &f.sig);
    }
    let fp16 = match f.aarch64_fp16 {
        None => 0u8,
        Some(false) => 1,
        Some(true) => 2,
    };
    let has_tail = !f.slots.is_empty()
        || !f.sigs.is_empty()
        || !f.switches.is_empty()
        || !f.ro_args.is_empty()
        || !f.noalias_args.is_empty()
        || !f.deref_args.is_empty()
        || !f.ro_slices.is_empty()
        || !f.ro_slice_loads.is_empty()
        || !f.emit_order.is_empty()
        || !f.locs.is_empty()
        || f.heap_promoted != 0;
    // Bits 5-6: the stack protector mode (zero, `none`, in data written
    // before it existed). (Bit 7: the locations have a column, see
    // `LOCS_COLUMNS`. Set with locations only: a body without debug info is
    // the bytes it was.)
    let locs_flag = if f.locs.is_empty() { 0 } else { LOCS_COLUMNS };
    w.u8(fp16 | ((f.pre_opt as u8) << 2) | ((has_tail as u8) << 3) | ((f.ptr_32 as u8) << 4) | (f.stack_protector.bits() << 5) | locs_flag);
    debug_assert!(f.opt_cap <= 3, "opt_cap {} exceeds 2-bit wire range", f.opt_cap);
    let has_ro_slices = !f.ro_slices.is_empty();
    let has_ro_slice_loads = !f.ro_slice_loads.is_empty();
    w.u8(
        (f.opt_cap & 0x03)
            | ((has_ro_slices as u8) << 2)
            | ((has_ro_slice_loads as u8) << 3)
            | ((f.opt_size.bits() & 0x03) << 4),
    );

    w.len(f.insts.len());
    for inst in &f.insts {
        enc_inst_mapped(w, inst, map);
    }

    // Compact cursor-coded `results`: 1 byte for every sequential instruction.
    w.len(f.results.len());
    w.buf.reserve(f.results.len());
    let mut cursor = 0u32;
    for res in &f.results {
        if res.len == 0 && res.first == 0 {
            w.u8(0);
        } else if res.len == 1 && res.first == cursor {
            w.u8(1);
            cursor = cursor.wrapping_add(1);
        } else if res.len == 2 && res.first == cursor {
            w.u8(2);
            cursor = cursor.wrapping_add(2);
        } else if res.len == 0 && res.first == cursor {
            w.u8(3);
        } else {
            w.u8(4);
            w.varu32(res.first);
            w.varu16(res.len);
            cursor = res.first.wrapping_add(res.len as u32);
        }
    }

    // Compact cursor-coded `values`: 1 byte for sequential `Result(inst, 0)`
    // values (including skipping 1..3 zero-result instructions).
    w.len(f.values.len());
    w.buf.reserve(f.values.len());
    let mut next_inst = 0u32;
    for v in &f.values {
        let ty = enc_type(v.ty);
        match v.def {
            ValueDef::Result(inst, 0) => {
                let delta = inst.0.wrapping_sub(next_inst);
                if delta <= 3 {
                    w.u8(ty | ((delta as u8) << 4));
                } else {
                    w.u8(ty | 0x40);
                    w.varu32(inst.0);
                }
                next_inst = inst.0.wrapping_add(1);
            }
            ValueDef::Result(inst, idx) => {
                w.u8(ty | 0x50);
                w.varu32(inst.0);
                w.varu16(idx);
                next_inst = inst.0.wrapping_add(1);
            }
            ValueDef::Param(block, idx) => {
                if idx == 0 {
                    w.u8(ty | 0x60);
                    w.varu32(block.0);
                } else {
                    w.u8(ty | 0x70);
                    w.varu32(block.0);
                    w.varu16(idx);
                }
            }
            ValueDef::Alias(val) => {
                w.u8(ty | 0x80);
                w.varu32(val.0);
            }
        }
    }

    w.len(f.pool.len());
    w.buf.reserve(f.pool.len());
    for v in &f.pool {
        w.varu32(v.0);
    }

    w.len(f.blocks.len());
    for b in &f.blocks {
        w.u8(b.cold as u8 | (b.aside as u8) << 1);
        w.len(b.params.len());
        for p in &b.params {
            w.varu32(p.0);
        }
        w.len(b.insts.len());
        w.buf.reserve(b.insts.len());
        let mut prev = 0u32;
        for i in &b.insts {
            w.vars32(i.0.wrapping_sub(prev) as i32);
            prev = i.0.wrapping_add(1);
        }
    }

    w.len(f.layout.len());
    w.buf.reserve(f.layout.len());
    let mut prev_b = 0u32;
    for b in &f.layout {
        w.vars32(b.0.wrapping_sub(prev_b) as i32);
        prev_b = b.0.wrapping_add(1);
    }

    if has_tail {
        w.varu32(f.heap_promoted);

        w.len(f.slots.len());
        for s in &f.slots {
            w.varu32(s.size);
            w.varu32(s.align);
        }

        w.len(f.sigs.len());
        for sig in &f.sigs {
            write_signature(w, sig);
        }

        w.len(f.switches.len());
        for sw in &f.switches {
            w.len(sw.cases.len());
            for &(val, bc) in &sw.cases {
                w.varu64(val);
                enc_block_call(w, bc);
            }
            enc_block_call(w, sw.default);
        }

        w.len(f.ro_args.len());
        for &(a, b) in &f.ro_args {
            w.varu32(a);
            w.varu32(b);
        }
        w.u32_slice(&f.noalias_args);
        w.len(f.deref_args.len());
        for &(a, b) in &f.deref_args {
            w.varu32(a);
            w.varu32(b);
        }

        w.len(f.emit_order.len());
        let mut prev_e = 0u32;
        for b in &f.emit_order {
            w.vars32(b.0.wrapping_sub(prev_e) as i32);
            prev_e = b.0.wrapping_add(1);
        }
        // Most instructions have the location of the one before them: the
        // difference is one byte.
        w.len(f.locs.len());
        let mut prev_l = 0u64;
        for &l in &f.locs {
            let l = if M::IDENTITY || l == 0 { l } else { map.loc(l) };
            w.varu64(l ^ prev_l);
            prev_l = l;
        }
        if has_ro_slices {
            w.len(f.ro_slices.len());
            for &(p, l, e) in &f.ro_slices {
                w.varu32(p);
                w.varu32(l);
                w.varu32(e);
            }
        }
        if has_ro_slice_loads {
            w.len(f.ro_slice_loads.len());
            for &(p, l, e) in &f.ro_slice_loads {
                w.varu32(p.0);
                w.varu32(l.0);
                w.varu32(e);
            }
        }
    }
}

pub(crate) fn read_function(
    r: &mut Reader<'_>,
    header: Option<(String, Signature)>,
) -> io::Result<(Function, bool)> {
    let (name, sig) = match header {
        Some(h) => h,
        None => (r.string()?, read_signature(r)?),
    };
    let flags = r.u8()?;
    let has_tail = (flags & 0x08) != 0;
    let locs_columns = (flags & LOCS_COLUMNS) != 0;
    if locs_columns && !has_tail {
        return Err(invalid());
    }
    let stack_protector = crate::StackProtector::from_bits((flags >> 5) & 0x03);
    let aarch64_fp16 = match flags & 0x03 {
        0 => None,
        1 => Some(false),
        2 => Some(true),
        _ => return Err(invalid()),
    };
    let pre_opt = (flags & 0x04) != 0;
    let ptr_32 = (flags & 0x10) != 0;
    let opt_byte = r.u8()?;
    if (opt_byte & !0x3F) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Forge IR wire data (built by a newer forge)",
        ));
    }
    let opt_cap = opt_byte & 0x03;
    let has_ro_slices = (opt_byte & 0x04) != 0;
    let has_ro_slice_loads = (opt_byte & 0x08) != 0;
    let opt_size = crate::OptSize::from_bits((opt_byte >> 4) & 0x03).ok_or_else(invalid)?;
    if (has_ro_slices || has_ro_slice_loads) && !has_tail {
        return Err(invalid());
    }

    let (n_insts, mut insts) = r.vec(1)?;
    for _ in 0..n_insts {
        insts.push(dec_inst(r)?);
    }

    let (n_results, mut results) = r.vec(1)?;
    let mut cursor = 0u32;
    for _ in 0..n_results {
        match r.u8()? {
            0 => results.push(Results { first: 0, len: 0 }),
            1 => {
                results.push(Results { first: cursor, len: 1 });
                cursor = cursor.checked_add(1).ok_or_else(invalid)?;
            }
            2 => {
                results.push(Results { first: cursor, len: 2 });
                cursor = cursor.checked_add(2).ok_or_else(invalid)?;
            }
            3 => results.push(Results { first: cursor, len: 0 }),
            4 => {
                let first = r.varu32()?;
                let len = r.varu16()?;
                results.push(Results { first, len });
                cursor = first.checked_add(len as u32).ok_or_else(invalid)?;
            }
            _ => return Err(invalid()),
        }
    }

    let (n_values, mut values) = r.vec(1)?;
    let mut next_inst = 0u32;
    let mut has_alias = false;
    for _ in 0..n_values {
        let tb = r.u8()?;
        let ty = dec_type(tb & 0x0f)?;
        let def = match tb & 0xf0 {
            0x00 => {
                let i = next_inst;
                next_inst = i.wrapping_add(1);
                ValueDef::Result(Inst(i), 0)
            }
            0x10 => {
                let i = next_inst.wrapping_add(1);
                next_inst = i.wrapping_add(1);
                ValueDef::Result(Inst(i), 0)
            }
            0x20 => {
                let i = next_inst.wrapping_add(2);
                next_inst = i.wrapping_add(1);
                ValueDef::Result(Inst(i), 0)
            }
            0x30 => {
                let i = next_inst.wrapping_add(3);
                next_inst = i.wrapping_add(1);
                ValueDef::Result(Inst(i), 0)
            }
            0x40 => {
                let i = r.varu32()?;
                next_inst = i.wrapping_add(1);
                ValueDef::Result(Inst(i), 0)
            }
            0x50 => {
                let i = r.varu32()?;
                let idx = r.varu16()?;
                next_inst = i.wrapping_add(1);
                ValueDef::Result(Inst(i), idx)
            }
            0x60 => ValueDef::Param(Block(r.varu32()?), 0),
            0x70 => ValueDef::Param(Block(r.varu32()?), r.varu16()?),
            0x80 => {
                has_alias = true;
                ValueDef::Alias(Value(r.varu32()?))
            }
            _ => return Err(invalid()),
        };
        values.push(ValueData { ty, def });
    }

    let (n_pool, mut pool) = r.vec(1)?;
    for _ in 0..n_pool {
        pool.push(Value(r.varu32()?));
    }

    let (n_blocks, mut blocks) = r.vec(3)?;
    for _ in 0..n_blocks {
        let flags = r.u8()?;
        if flags > 3 {
            return Err(invalid());
        }
        let (np, initial) = r.collection_len::<Value>(1)?;
        let mut params = SmallVec::with_capacity(initial);
        for _ in 0..np {
            params.push(Value(r.varu32()?));
        }
        let (ni, mut binsts) = r.vec(1)?;
        let mut prev = 0u32;
        for _ in 0..ni {
            let delta = r.vars32()?;
            let id = prev.wrapping_add(delta as u32);
            binsts.push(Inst(id));
            prev = id.wrapping_add(1);
        }
        blocks.push(BlockData { params, insts: binsts, cold: flags & 1 != 0, aside: flags & 2 != 0, pgo_trust: PgoTrust::Exact });
    }

    let (n_layout, mut layout) = r.vec(1)?;
    let mut prev_b = 0u32;
    for _ in 0..n_layout {
        let delta = r.vars32()?;
        let id = prev_b.wrapping_add(delta as u32);
        layout.push(Block(id));
        prev_b = id.wrapping_add(1);
    }

    let (heap_promoted, slots, sigs, switches, ro_args, noalias_args, deref_args, ro_slices, ro_slice_loads, emit_order, locs) =
        if has_tail {
            let heap_promoted = r.varu32()?;

            let (n_slots, mut slots) = r.vec(2)?;
            for _ in 0..n_slots {
                slots.push(StackSlotData { size: r.varu32()?, align: r.varu32()? });
            }

            let (n_sigs, mut sigs) = r.vec(3)?;
            for _ in 0..n_sigs {
                sigs.push(read_signature(r)?);
            }

            let (n_switches, mut switches) = r.vec(3)?;
            for _ in 0..n_switches {
                let (nc, mut cases) = r.vec(3)?;
                for _ in 0..nc {
                    let val = r.varu64()?;
                    let bc = dec_block_call(r)?;
                    cases.push((val, bc));
                }
                let default = dec_block_call(r)?;
                switches.push(SwitchData { cases, default });
            }

            let (n_ro, mut ro_args) = r.vec(2)?;
            for _ in 0..n_ro {
                ro_args.push((r.varu32()?, r.varu32()?));
            }
            let noalias_args = r.u32_vec()?;
            let (n_deref, mut deref_args) = r.vec(2)?;
            for _ in 0..n_deref {
                deref_args.push((r.varu32()?, r.varu32()?));
            }

            let (n_emit, mut emit_order) = r.vec(1)?;
            let mut prev_e = 0u32;
            for _ in 0..n_emit {
                let delta = r.vars32()?;
                let id = prev_e.wrapping_add(delta as u32);
                emit_order.push(Block(id));
                prev_e = id.wrapping_add(1);
            }
            let locs = if locs_columns {
                let (n_locs, mut locs) = r.vec(1)?;
                let mut prev_l = 0u64;
                for _ in 0..n_locs {
                    prev_l ^= r.varu64()?;
                    locs.push(prev_l);
                }
                locs
            } else {
                // Written before columns: absolute 32-bit locations.
                let (n_locs, mut locs) = r.vec(1)?;
                for _ in 0..n_locs {
                    locs.push(crate::legacy_loc(r.varu32()?));
                }
                locs
            };
            let ro_slices = if has_ro_slices {
                let (n_rs, mut rs) = r.vec(3)?;
                for _ in 0..n_rs {
                    rs.push((r.varu32()?, r.varu32()?, r.varu32()?));
                }
                rs
            } else {
                Vec::new()
            };
            let ro_slice_loads = if has_ro_slice_loads {
                let (n_rsl, mut rsl) = r.vec(3)?;
                for _ in 0..n_rsl {
                    rsl.push((Value(r.varu32()?), Value(r.varu32()?), r.varu32()?));
                }
                rsl
            } else {
                Vec::new()
            };
            (heap_promoted, slots, sigs, switches, ro_args, noalias_args, deref_args, ro_slices, ro_slice_loads, emit_order, locs)
        } else {
            (0, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

    Ok((
        Function {
            name,
            sig,
            ptr_32,
            aarch64_fp16,
            stack_protector,
            insts,
            results,
            values,
            pool,
            blocks,
            layout,
            slots,
            sigs,
            switches,
            ro_args,
            noalias_args,
            deref_args,
            ro_slices,
            ro_slice_loads,
            emit_order,
            heap_promoted,
            opt_cap,
            opt_size,
            pre_opt,
            locs,
            pgo_entry_count: None,
            pgo_block_counts: Vec::new(),
        },
        has_alias,
    ))
}
