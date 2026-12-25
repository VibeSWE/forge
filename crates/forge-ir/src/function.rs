use smallvec::SmallVec;

use crate::entity::*;
use crate::inst::*;
use crate::types::*;

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum ValueDef {
    /// `n`-th result of an instruction.
    Result(Inst, u16),
    /// `n`-th parameter of a block.
    Param(Block, u16),
    /// Replaced by another value (cheap replace-all-uses). Resolve with
    /// [`Function::resolve`]; [`Function::resolve_all_aliases`] rewrites all
    /// operands to their resolved values but retains the alias definitions.
    Alias(Value),
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct ValueData {
    pub ty: Type,
    pub def: ValueDef,
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Results {
    pub first: u32,
    pub len: u16,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Debug, Default)]
pub struct BlockData {
    #[serde(deserialize_with = "deserialize_block_params")]
    pub params: SmallVec<[Value; 2]>,
    pub insts: Vec<Inst>,
    /// Optimization hint: block is rarely executed (panics, cold paths).
    pub cold: bool,
    /// Layout hint: block of an extra version of a loop, placed after the
    /// blocks of the function that are neither cold nor aside. Not cold: it
    /// may run often, but its path can afford the branches there and back.
    #[serde(skip)]
    pub aside: bool,
    /// How far the count of the block in [`Function::pgo_block_counts`] can
    /// be trusted.
    #[serde(skip)]
    pub pgo_trust: PgoTrust,
}

/// Where a PGO block count comes from, from the best to the worst.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub enum PgoTrust {
    /// The profile counted it, or it follows from such counts.
    #[default]
    Exact,
    /// Scaled to one call site of an inlined callee, and rounded.
    Rounded,
    /// Nothing counted it (a callee without a profile, a branch or a loop an
    /// optimization made): it need not add up with the counts around it, and
    /// how often a loop repeats is left out or assumed.
    Guess,
}

// Grow from the values actually read. SmallVec's default deserializer
// would reserve from the untrusted sequence length before reading any values.
fn deserialize_block_params<'de, D: serde::Deserializer<'de>>(d: D) -> Result<SmallVec<[Value; 2]>, D::Error> {
    struct Params;
    impl<'de> serde::de::Visitor<'de> for Params {
        type Value = SmallVec<[Value; 2]>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a sequence of block parameters")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut params = SmallVec::new();
            while let Some(value) = seq.next_element()? {
                params.push(value);
            }
            Ok(params)
        }
    }
    d.deserialize_seq(Params)
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct StackSlotData {
    pub size: u32,
    pub align: u32,
}

/// Stack-smashing protection requested for a function (rustc's
/// `-Z stack-protector`). The backend decides from the final body whether
/// the function gets a canary (see `forge_codegen::stack_protect`):
///
/// * `Basic`: a stack slot that looks like a byte buffer (alignment 1, at
///   least 8 bytes), the closest the IR comes to LLVM's "char array".
/// * `Strong`: any stack slot (Forge keeps only arrays, aggregates and
///   address-taken locals in memory).
/// * `All`: every function that returns.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum StackProtector {
    #[default]
    None,
    Basic,
    Strong,
    All,
}

impl StackProtector {
    pub const ALL: [StackProtector; 4] = [StackProtector::None, StackProtector::Basic, StackProtector::Strong, StackProtector::All];

    pub fn name(self) -> &'static str {
        match self {
            StackProtector::None => "none",
            StackProtector::Basic => "basic",
            StackProtector::Strong => "strong",
            StackProtector::All => "all",
        }
    }

    pub fn from_name(s: &str) -> Option<StackProtector> {
        StackProtector::ALL.into_iter().find(|p| p.name() == s)
    }

    /// Two-bit encoding (wire format).
    pub fn bits(self) -> u8 {
        self as u8
    }

    pub fn from_bits(b: u8) -> StackProtector {
        StackProtector::ALL[(b & 3) as usize]
    }
}

/// Per-function size optimization preference (rustc's `-Copt-level=s` / `z`).
/// Carried by the text and wire (`forge-lto 7` and later)
/// formats; legacy bincode `forge-lto 3` bodies predate it and keep their layout.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum OptSize {
    #[default]
    None,
    /// `-Copt-level=s`: optimize for size.
    Size,
    /// `-Copt-level=z`: optimize aggressively for minimum size.
    MinSize,
}

impl OptSize {
    pub fn name(self) -> &'static str {
        match self {
            OptSize::None => "none",
            OptSize::Size => "s",
            OptSize::MinSize => "z",
        }
    }

    pub fn from_name(s: &str) -> Option<OptSize> {
        match s {
            "none" => Some(OptSize::None),
            "s" => Some(OptSize::Size),
            "z" => Some(OptSize::MinSize),
            _ => None,
        }
    }

    /// Numeric size level: 0 for `None`, 1 for `Size`, 2 for `MinSize`.
    pub fn level(self) -> u8 {
        self as u8
    }

    /// Two-bit encoding (wire format).
    pub fn bits(self) -> u8 {
        self as u8
    }

    pub fn from_bits(b: u8) -> Option<OptSize> {
        match b {
            0 => Some(OptSize::None),
            1 => Some(OptSize::Size),
            2 => Some(OptSize::MinSize),
            _ => None,
        }
    }
}

/// Whether two non-empty operand lists name a common pool slot.
#[inline]
pub fn lists_overlap(a: ValueList, b: ValueList) -> bool {
    let (a0, a1) = (u64::from(a.start), u64::from(a.start) + u64::from(a.len));
    let (b0, b1) = (u64::from(b.start), u64::from(b.start) + u64::from(b.len));
    a.len != 0 && b.len != 0 && a0 < b1 && b0 < a1
}

/// [`Function::try_unshare_pool_entries`] would exceed its allocation
/// budget or the `u32` reach of a [`ValueList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolFull;

/// A function body in SSA form.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct Function {
    pub name: String,
    pub sig: Signature,
    /// Whether pointers in this function are 32-bit (`Type::I32`) instead of 64-bit (`Type::I64`).
    #[serde(skip)]
    pub ptr_32: bool,
    /// Per-function AArch64 FP16 capability; None uses the ISA baseline.
    pub aarch64_fp16: Option<bool>,
    /// Stack-smashing protection requested for this function. Carried by
    /// the text and wire (`forge-lto 4`) formats; the legacy bincode
    /// `forge-lto 3` bodies predate it and keep their layout.
    #[serde(skip)]
    pub stack_protector: StackProtector,
    pub insts: Vec<InstData>,
    /// Indexed by `Inst`.
    pub results: Vec<Results>,
    pub values: Vec<ValueData>,
    /// Backing storage for all [`ValueList`]s.
    pub pool: Vec<Value>,
    pub blocks: Vec<BlockData>,
    /// Block order. `layout[0]` is the entry block; its params are the
    /// function params.
    pub layout: Vec<Block>,
    pub slots: Vec<StackSlotData>,
    pub sigs: Vec<Signature>,
    pub switches: Vec<SwitchData>,
    /// Entry params (by index) pointing to memory that stays unchanged and
    /// dereferenceable for this many bytes while the function runs (`&T`
    /// arguments with T free of interior mutability). 0 bytes is allowed
    /// (`&[T]`: the type does not say how long it is) and promises only that
    /// the memory stays unchanged.
    pub ro_args: Vec<(u32, u32)>,
    /// Entry params that are `noalias` pointers (`&mut T`, `&T` of a
    /// `Freeze` type, `Box<T>`, and the data pointers of such slices): while
    /// the function runs, memory accessed through one of them is accessed
    /// through no pointer derived from another.
    pub noalias_args: Vec<u32>,
    /// Entry params (by index) pointing to memory that stays dereferenceable
    /// for this many bytes while the function runs (`&T` and `&mut T`
    /// arguments, values passed by reference, the return slot): a load from
    /// it cannot fault wherever it is placed. An entry also says that the
    /// param is never zero; 0 bytes says only that (a `NonZero*` argument).
    pub deref_args: Vec<(u32, u32)>,
    /// Entry param triples `(ptr_idx, len_idx, elem_bytes)` for immutable,
    /// initialized, non-aliasing, non-freeable slices (`&[T]` of primitive
    /// integer/`bool`/`char` elements, or `&str`): `[ptr, ptr + len * elem_bytes)`
    /// stays readable and unchanged for the entire function call, with
    /// `len <= isize::MAX / elem_bytes` and `elem_bytes > 0`.
    #[serde(skip)]
    pub ro_slices: Vec<(u32, u32, u32)>,
    /// Value triples `(ptr_val, len_val, elem_bytes)` produced together by
    /// loading an immutable primitive slice (`&[T]` or `&str`) from memory.
    ///
    /// **Rust validity assumption** (same as Wave 28 [`Self::ro_slices`]):
    /// `rustc_codegen_forge::place::CValue::load_scalar_pair` only records
    /// pairs whose Rust type is `&[T]` or `&str` with primitive `T` (excluding
    /// `UnsafeCell`, `MaybeUninit`, ZSTs, and raw slices). Rust guarantees the
    /// loaded `&[T]` is non-dangling, properly aligned, initialized, and
    /// immutable over `[ptr, ptr + len * elem_bytes)` with
    /// `len <= isize::MAX / elem_bytes` and `elem_bytes > 0` at the load site.
    /// Valid at a consumer only while at least one value stays unaliased, both
    /// resolved values are `ValueDef::Result(Load)` in the same strictly
    /// dominating block, and no memory-writing/synchronizing/volatile/call/
    /// lifetime instruction executes on any path from those loads to the loop.
    #[serde(skip)]
    pub ro_slice_loads: Vec<(Value, Value, u32)>,
    /// Preferred order to emit blocks in (set by block layout; empty means
    /// `layout`). `layout` stays the order code generation works in.
    pub emit_order: Vec<Block>,
    /// Bytes of heap allocations this function's optimizer moved to stack
    /// slots (`heap2stack` caps them per function).
    pub heap_promoted: u32,
    /// The highest optimization level for this function (1 to 3 for O1 to
    /// O3; 0: the module's). The whole-program mode keeps each crate's
    /// level (the Forge-built std is compiled at O2).
    pub opt_cap: u8,
    /// Per-function size optimization level (`-Copt-level=s`/`z`), preserved
    /// across whole-program LTO when a dependency crate was compiled for size.
    /// Carried by the text and wire (`forge-lto 7` and later, and
    /// `FunctionCache`) formats; legacy bincode `forge-lto 3` bodies predate it
    /// and keep their layout.
    #[serde(skip)]
    pub opt_size: OptSize,
    /// The body went through inlining and the early pipeline in its own
    /// crate, which wrote it for the whole-program mode. The executable's
    /// optimizer only looks at what that crate could not see: the callees
    /// that became local with one call site.
    pub pre_opt: bool,
    /// Source location per instruction (indexed by `Inst`, see
    /// [`pack_loc`](crate::pack_loc); 0 or past the end: none). Empty
    /// without debug info. Best effort: an instruction the optimizer
    /// copies (inlining, unrolling, peeling, tail duplication) keeps its
    /// location ([`Function::copy_loc`]); one it creates has none, and
    /// code generation gives it the location of the instruction before it
    /// in its block.
    #[serde(with = "locs_serde")]
    pub locs: Vec<u64>,
    /// Profile-guided function entry execution count (`FORGE_PGO_USE`); `None` when no profile applies.
    #[serde(skip)]
    pub pgo_entry_count: Option<u64>,
    /// Profile-guided per-block execution counts indexed by `Block::index()`; empty when no profile applies.
    #[serde(skip)]
    pub pgo_block_counts: Vec<u64>,
}

/// `Function::locs` in the serde formats (`forge-lto 3`, snapshots). The
/// locations were 32 bits wide (see [`legacy_loc`](crate::legacy_loc)), and
/// a sequence of them reads as a sequence of 64-bit ones: the locations of
/// today follow a marker no 32-bit location is, and a sequence without it
/// is converted. (A reader of the old format rejects the marker.)
mod locs_serde {
    use serde::{Deserialize, Deserializer, Serializer, ser::SerializeSeq};

    const MARKER: u64 = u64::MAX;

    pub fn serialize<S: Serializer>(locs: &[u64], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(if locs.is_empty() { 0 } else { locs.len() + 1 }))?;
        if !locs.is_empty() {
            seq.serialize_element(&MARKER)?;
            for l in locs {
                seq.serialize_element(l)?;
            }
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u64>, D::Error> {
        let mut locs = Vec::<u64>::deserialize(d)?;
        if locs.first() == Some(&MARKER) {
            locs.remove(0);
            return Ok(locs);
        }
        for l in &mut locs {
            let old = u32::try_from(*l).map_err(|_| serde::de::Error::custom("source location out of range"))?;
            *l = crate::legacy_loc(old);
        }
        Ok(locs)
    }
}

impl Function {
    pub fn new(name: impl Into<String>, sig: Signature) -> Self {
        Function { name: name.into(), sig, ..Default::default() }
    }

    pub fn new_with_ptr(name: impl Into<String>, sig: Signature, ptr_32: bool) -> Self {
        Function { name: name.into(), sig, ptr_32, ..Default::default() }
    }

    #[inline]
    pub fn ptr_ty(&self) -> Type {
        if self.ptr_32 { Type::I32 } else { Type::I64 }
    }

    #[inline]
    pub fn ptr_bytes(&self) -> u32 {
        if self.ptr_32 { 4 } else { 8 }
    }

    /// True if this function's signature, values, or laid-out instructions use
    /// `Type::V256`, `VConcat`, `VHalf`, or any 256-bit `VecShape`. A
    /// `VConcat` or `VHalf` between `v256` and `v512` counts: one of its
    /// values is a `v256`.
    pub fn uses_v256(&self) -> bool {
        self.sig.uses_v256()
            || self.sigs.iter().any(Signature::uses_v256)
            || self.values.iter().any(|v| v.ty == Type::V256)
            || self.layout_insts().any(|(_, i)| match *self.inst(i) {
                InstData::VConcat { .. }
                | InstData::VHalf { .. }
                | InstData::Load { ty: Type::V256, .. }
                | InstData::AtomicLoad { ty: Type::V256, .. }
                | InstData::AtomicRmw { ty: Type::V256, .. }
                | InstData::AtomicCas { ty: Type::V256, .. } => true,
                InstData::Splat { shape, .. }
                | InstData::ExtractLane { shape, .. }
                | InstData::InsertLane { shape, .. }
                | InstData::VUnary { shape, .. }
                | InstData::VBinary { shape, .. }
                | InstData::VIcmp { shape, .. }
                | InstData::VFcmp { shape, .. }
                | InstData::VReduce { shape, .. }
                | InstData::VBitmask { shape, .. } => shape.bits() == 256,
                _ => false,
            })
    }

    /// True if this function's signature, values, or laid-out instructions use
    /// `Type::V512` or any 512-bit `VecShape`.
    pub fn uses_v512(&self) -> bool {
        self.sig.uses_v512()
            || self.sigs.iter().any(Signature::uses_v512)
            || self.values.iter().any(|v| v.ty == Type::V512)
            || self.layout_insts().any(|(_, i)| match *self.inst(i) {
                InstData::Load { ty: Type::V512, .. }
                | InstData::AtomicLoad { ty: Type::V512, .. }
                | InstData::AtomicRmw { ty: Type::V512, .. }
                | InstData::AtomicCas { ty: Type::V512, .. } => true,
                InstData::Splat { shape, .. }
                | InstData::ExtractLane { shape, .. }
                | InstData::InsertLane { shape, .. }
                | InstData::VUnary { shape, .. }
                | InstData::VBinary { shape, .. }
                | InstData::VIcmp { shape, .. }
                | InstData::VFcmp { shape, .. }
                | InstData::VReduce { shape, .. }
                | InstData::VBitmask { shape, .. } => shape.bits() == 512,
                _ => false,
            })
    }

    /// `(self.uses_v256(), self.uses_v512())` in one walk over the values and
    /// the laid-out instructions instead of two: a code generator asks both
    /// for every function it compiles, and almost none uses either.
    pub fn vector_widths(&self) -> (bool, bool) {
        let mut w256 = self.sig.uses_v256() || self.sigs.iter().any(Signature::uses_v256);
        let mut w512 = self.sig.uses_v512() || self.sigs.iter().any(Signature::uses_v512);
        if w256 && w512 {
            return (true, true);
        }
        for v in &self.values {
            match v.ty {
                Type::V256 => w256 = true,
                Type::V512 => w512 = true,
                _ => continue,
            }
            if w256 && w512 {
                return (true, true);
            }
        }
        for (_, i) in self.layout_insts() {
            match *self.inst(i) {
                InstData::VConcat { .. } | InstData::VHalf { .. } => w256 = true,
                InstData::Load { ty, .. }
                | InstData::AtomicLoad { ty, .. }
                | InstData::AtomicRmw { ty, .. }
                | InstData::AtomicCas { ty, .. } => match ty {
                    Type::V256 => w256 = true,
                    Type::V512 => w512 = true,
                    _ => continue,
                },
                InstData::Splat { shape, .. }
                | InstData::ExtractLane { shape, .. }
                | InstData::InsertLane { shape, .. }
                | InstData::VUnary { shape, .. }
                | InstData::VBinary { shape, .. }
                | InstData::VIcmp { shape, .. }
                | InstData::VFcmp { shape, .. }
                | InstData::VReduce { shape, .. }
                | InstData::VBitmask { shape, .. } => match shape.bits() {
                    256 => w256 = true,
                    512 => w512 = true,
                    _ => continue,
                },
                _ => continue,
            }
            if w256 && w512 {
                break;
            }
        }
        (w256, w512)
    }

    // ---------------------------------------------------------------- blocks

    pub fn create_block(&mut self) -> Block {
        let b = Block::new(self.blocks.len());
        self.blocks.push(BlockData::default());
        b
    }

    /// Creates a block and appends it to the layout.
    pub fn append_block(&mut self) -> Block {
        let b = self.create_block();
        self.layout.push(b);
        b
    }

    pub fn entry_block(&self) -> Option<Block> {
        self.layout.first().copied()
    }

    pub fn append_block_param(&mut self, block: Block, ty: Type) -> Value {
        let idx = u16::try_from(self.blocks[block.index()].params.len()).expect("block parameter count exceeds u16::MAX");
        let v = self.make_value(ty, ValueDef::Param(block, idx));
        self.blocks[block.index()].params.push(v);
        v
    }

    #[inline]
    pub fn block_params(&self, block: Block) -> &[Value] {
        &self.blocks[block.index()].params
    }

    #[inline]
    pub fn block_insts(&self, block: Block) -> &[Inst] {
        &self.blocks[block.index()].insts
    }

    /// Terminator of `block` (its last instruction), if any.
    #[inline]
    pub fn terminator(&self, block: Block) -> Option<Inst> {
        let last = *self.blocks[block.index()].insts.last()?;
        self.insts[last.index()].is_terminator().then_some(last)
    }

    /// Removes block params at the positions where `keep[i] == false` and
    /// renumbers the remaining ones. Callers must fix branch arguments.
    pub fn retain_block_params(&mut self, block: Block, keep: &[bool]) {
        let params = std::mem::take(&mut self.blocks[block.index()].params);
        let mut out = SmallVec::new();
        for (i, v) in params.into_iter().enumerate() {
            if keep[i] {
                self.values[v.index()].def = ValueDef::Param(block, u16::try_from(out.len()).expect("block parameter count exceeds u16::MAX"));
                out.push(v);
            }
        }
        self.blocks[block.index()].params = out;
    }

    // ---------------------------------------------------------------- values

    #[inline]
    pub fn make_value(&mut self, ty: Type, def: ValueDef) -> Value {
        let v = Value::new(self.values.len());
        self.values.push(ValueData { ty, def });
        v
    }

    #[inline]
    pub fn value_type(&self, v: Value) -> Type {
        self.values[v.index()].ty
    }

    /// Definition of `v`, following aliases.
    #[inline]
    pub fn value_def(&self, v: Value) -> ValueDef {
        self.values[self.resolve(v).index()].def
    }

    /// Follows alias chains.
    #[inline]
    pub fn resolve(&self, mut v: Value) -> Value {
        while let ValueDef::Alias(t) = self.values[v.index()].def {
            v = t;
        }
        v
    }

    /// Makes every use of `old` refer to `new` (lazily, via an alias).
    pub fn replace_uses(&mut self, old: Value, new: Value) {
        let new = self.resolve(new);
        if old == new {
            return;
        }
        debug_assert_eq!(self.value_type(old), self.value_type(new), "type mismatch replacing {old} with {new}");
        self.values[old.index()].def = ValueDef::Alias(new);
    }

    /// The defining instruction of `v`, if it is an instruction result.
    #[inline]
    pub fn value_inst(&self, v: Value) -> Option<Inst> {
        match self.value_def(v) {
            ValueDef::Result(i, _) => Some(i),
            _ => None,
        }
    }

    /// Instruction data of the definer of `v`, if it is an instruction result.
    #[inline]
    pub fn value_inst_data(&self, v: Value) -> Option<&InstData> {
        self.value_inst(v).map(|i| &self.insts[i.index()])
    }

    /// If `v` is defined by an `iconst`, returns the immediate.
    #[inline]
    pub fn iconst_value(&self, v: Value) -> Option<i64> {
        match self.value_inst_data(v)? {
            InstData::Iconst { imm, .. } => Some(*imm),
            _ => None,
        }
    }

    // ---------------------------------------------------------- instructions

    /// Creates an instruction with results of the given types. The
    /// instruction is not placed in any block. The two edges of a `Brif` or
    /// `Invoke` given one argument list get a list each
    /// ([`Function::privatize_edges`]).
    ///
    /// Pool ownership ([`Function::first_shared_pool_entry`]) across
    /// instructions is the caller's: the operand lists and the switch table
    /// in `data` must not be read by another laid-out instruction. Build
    /// them fresh ([`Function::make_list`], [`Function::block_call`]), take
    /// them from an instruction this one replaces, or copy them
    /// ([`Function::copy_inst_data`]). (Checking it here would scan the
    /// function on every call.)
    pub fn make_inst(&mut self, data: InstData, result_tys: &[Type]) -> Inst {
        let data = self.privatize_edges(data);
        let inst = Inst::new(self.insts.len());
        self.insts.push(data);
        let first = self.values.len() as u32;
        for (i, &ty) in result_tys.iter().enumerate() {
            self.make_value(ty, ValueDef::Result(inst, i as u16));
        }
        self.results.push(Results { first, len: result_tys.len() as u16 });
        inst
    }

    /// Gives `to` the source location of `from` (debug info: nothing to do
    /// without it, or when `from` has none). For a pass that copies or
    /// replaces an instruction.
    #[inline]
    pub fn copy_loc(&mut self, from: Inst, to: Inst) {
        if let Some(&loc) = self.locs.get(from.index())
            && loc != 0
        {
            if self.locs.len() <= to.index() {
                self.locs.resize(to.index() + 1, 0);
            }
            self.locs[to.index()] = loc;
        }
    }

    #[inline]
    pub fn inst(&self, inst: Inst) -> &InstData {
        &self.insts[inst.index()]
    }

    #[inline]
    pub fn inst_mut(&mut self, inst: Inst) -> &mut InstData {
        &mut self.insts[inst.index()]
    }

    #[inline]
    pub fn num_results(&self, inst: Inst) -> usize {
        self.results[inst.index()].len as usize
    }

    /// The `n`-th result of `inst`.
    #[inline]
    pub fn result(&self, inst: Inst, n: usize) -> Value {
        let r = self.results[inst.index()];
        debug_assert!(n < r.len as usize);
        Value(r.first + n as u32)
    }

    #[inline]
    pub fn first_result(&self, inst: Inst) -> Value {
        self.result(inst, 0)
    }

    pub fn inst_results(&self, inst: Inst) -> impl Iterator<Item = Value> + Clone {
        let r = self.results[inst.index()];
        (r.first..r.first + r.len as u32).map(Value)
    }

    /// Appends an existing instruction at the end of `block`.
    #[inline]
    pub fn append_inst(&mut self, block: Block, inst: Inst) {
        self.blocks[block.index()].insts.push(inst);
    }

    // ----------------------------------------------------------- value lists

    pub fn make_list(&mut self, vals: &[Value]) -> ValueList {
        if vals.is_empty() {
            return ValueList::EMPTY;
        }
        let start = self.pool.len() as u32;
        self.pool.extend_from_slice(vals);
        ValueList { start, len: vals.len() as u32 }
    }

    #[inline]
    pub fn list(&self, l: ValueList) -> &[Value] {
        &self.pool[l.start as usize..(l.start + l.len) as usize]
    }

    #[inline]
    pub fn list_mut(&mut self, l: ValueList) -> &mut [Value] {
        &mut self.pool[l.start as usize..(l.start + l.len) as usize]
    }

    /// Appends `v` to a list, relocating it to the end of the pool if needed.
    pub fn list_push(&mut self, l: &mut ValueList, v: Value) {
        let end = (l.start + l.len) as usize;
        if end != self.pool.len() || l.len == 0 {
            let start = self.pool.len();
            self.pool.extend_from_within(l.start as usize..end);
            l.start = start as u32;
        }
        self.pool.push(v);
        l.len += 1;
    }

    pub fn block_call(&mut self, block: Block, args: &[Value]) -> BlockCall {
        BlockCall { block, args: self.make_list(args) }
    }

    // --------------------------------------------------- pool ownership

    /// The pool-ownership invariant ([`crate::verify::check_pool_ownership`]):
    /// every operand list of a laid-out instruction (call and return
    /// arguments, the arguments of each branch edge, each switch case and
    /// default included) owns its pool slots, and every laid-out `Switch`
    /// owns its table. Two instructions that shared a list or a table would
    /// both change when a pass rewrites one of them in place
    /// ([`Function::map_args`], [`Function::list_mut`],
    /// [`Function::for_each_dest_mut`]). Returns the first violation, in
    /// layout order.
    pub fn first_shared_pool_entry(&self) -> Option<String> {
        let mut slots = BitSet::new(self.pool.len());
        let mut tables = BitSet::new(self.switches.len());
        for &b in &self.layout {
            for &i in &self.blocks[b.index()].insts {
                let mut bad = None;
                if let InstData::Switch { table, .. } = self.insts[i.index()]
                    && !tables.insert(table.index())
                {
                    return Some(format!("{i} in {b} shares switch table {table} with another switch"));
                }
                self.for_each_list(i, |l| {
                    if bad.is_none() {
                        bad = (l.start..l.start + l.len).find(|&k| !slots.insert(k as usize));
                    }
                });
                if let Some(k) = bad {
                    return Some(format!("{i} in {b} shares value-list pool slot {k} with another operand list"));
                }
            }
        }
        None
    }

    /// Re-establishes the pool-ownership invariant (see
    /// [`Function::first_shared_pool_entry`]) without changing the values
    /// any operand reads, in two walks over the laid-out instructions:
    ///
    /// 1. Tables: a `Switch` whose table an earlier switch (in layout order)
    ///    already names gets a table of its own, a shallow copy (the same
    ///    edges, so the same lists for now). After it every edge cell, an
    ///    instruction's own list field or a table entry, is read by exactly
    ///    one instruction.
    /// 2. Lists: every cell's list claims its pool slots; a list that names
    ///    a slot an earlier list already claimed gets a private copy of its
    ///    values at the end of the pool. Writing that copy into the cell
    ///    changes only the cell's own instruction, because of walk 1.
    ///
    /// A single walk that copied lists through a table two switches still
    /// shared would leave both switches reading the copy
    /// (`wave28_pools_no_sharing.lean`: `walk2_keeps_aliasing`; the proved
    /// two-walk model is `unshare2_owned`, `unshare2_preserves_denote`).
    /// Returns whether anything was copied. Indices out of range (a
    /// corrupt body, `check_indices`' to report) are skipped. Readers of
    /// bodies from outside (wire and binary sidecars, the body cache) call
    /// [`Function::try_unshare_pool_entries`] within their allocation
    /// budget, so passes only ever see owned lists. Panics where that one
    /// fails for want of `u32` slots.
    pub fn unshare_pool_entries(&mut self) -> bool {
        self.try_unshare_pool_entries(usize::MAX)
            .unwrap_or_else(|PoolFull| panic!("forge-ir: unsharing {} takes its value pool past u32::MAX slots", self.name))
    }

    /// [`Function::unshare_pool_entries`] within an allocation budget of
    /// `budget` bytes (each copied pool slot and each copied table entry
    /// counts its size), for readers that bound what a body may allocate.
    /// Fails with [`PoolFull`] when the copies would exceed the budget or
    /// take the pool past `u32::MAX` slots (the reach of a [`ValueList`]):
    /// the body is then left partly unshared and the reader rejects it.
    pub fn try_unshare_pool_entries(&mut self, budget: usize) -> Result<bool, PoolFull> {
        self.unshare_within(budget, u32::MAX as usize)
    }

    /// [`Function::try_unshare_pool_entries`] with the pool's end held to
    /// `slot_cap` (`u32::MAX` but in tests, which cannot build `2^32` slots).
    pub(crate) fn unshare_within(&mut self, budget: usize, slot_cap: usize) -> Result<bool, PoolFull> {
        let mut left = budget;
        let mut charge = |bytes: usize| -> Result<(), PoolFull> {
            left = left.checked_sub(bytes).ok_or(PoolFull)?;
            Ok(())
        };
        let mut changed = false;
        // Walk 1: one table per laid-out switch.
        let nt = self.switches.len();
        let mut tables = BitSet::new(nt);
        for bi in 0..self.layout.len() {
            let b = self.layout[bi];
            let Some(len) = self.blocks.get(b.index()).map(|d| d.insts.len()) else { continue };
            for ii in 0..len {
                let i = self.blocks[b.index()].insts[ii];
                if let Some(&InstData::Switch { arg, table }) = self.insts.get(i.index())
                    && table.index() < nt
                    && !tables.insert(table.index())
                {
                    let entries = self.switches[table.index()].cases.len() + 1;
                    charge(entries.saturating_mul(std::mem::size_of::<(u64, BlockCall)>()))?;
                    let t = self.push_switch(self.switches[table.index()].clone());
                    self.insts[i.index()] = InstData::Switch { arg, table: t };
                    changed = true;
                }
            }
        }
        // Walk 2: one owner per pool slot.
        let n = self.pool.len();
        let mut slots = BitSet::new(n);
        // Claims `l`'s slots; returns a private copy if one was needed.
        let mut own = |f: &mut Function, l: ValueList| -> Result<Option<ValueList>, PoolFull> {
            let (s, e) = (l.start as usize, l.start as usize + l.len as usize);
            if e > n || (s..e).all(|k| !slots.contains(k)) {
                (s.min(n)..e.min(n)).for_each(|k| {
                    slots.insert(k);
                });
                return Ok(None);
            }
            charge(l.len as usize * std::mem::size_of::<Value>())?;
            if f.pool.len().checked_add(l.len as usize).is_none_or(|end| end > slot_cap) {
                return Err(PoolFull);
            }
            let start = u32::try_from(f.pool.len()).map_err(|_| PoolFull)?;
            f.pool.extend_from_within(s..e);
            Ok(Some(ValueList { start, len: l.len }))
        };
        for bi in 0..self.layout.len() {
            let b = self.layout[bi];
            let Some(len) = self.blocks.get(b.index()).map(|d| d.insts.len()) else { continue };
            for ii in 0..len {
                let i = self.blocks[b.index()].insts[ii];
                let Some(&data) = self.insts.get(i.index()) else { continue };
                let mut data = data;
                let mut copied = false;
                match &mut data {
                    InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => {
                        if let Some(l) = own(self, *args)? {
                            *args = l;
                            copied = true;
                        }
                    }
                    InstData::Jump { dest } => {
                        if let Some(l) = own(self, dest.args)? {
                            dest.args = l;
                            copied = true;
                        }
                    }
                    InstData::Brif { then_dest: x, else_dest: y, .. } | InstData::Invoke { normal: x, unwind: y, .. } => {
                        for d in [x, y] {
                            if let Some(l) = own(self, d.args)? {
                                d.args = l;
                                copied = true;
                            }
                        }
                    }
                    InstData::Switch { table, .. } if table.index() < self.switches.len() => {
                        let t = table.index();
                        for k in 0..=self.switches[t].cases.len() {
                            let l = self.switches[t].cases.get(k).map_or(self.switches[t].default.args, |c| c.1.args);
                            if let Some(nl) = own(self, l)? {
                                match self.switches[t].cases.get_mut(k) {
                                    Some(c) => c.1.args = nl,
                                    None => self.switches[t].default.args = nl,
                                }
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
                if copied {
                    self.insts[i.index()] = data;
                    changed = true;
                }
            }
        }
        Ok(changed)
    }

    /// `data` with a private copy of the second edge's arguments when the
    /// two edges of a `Brif` or `Invoke` name overlapping lists (pool
    /// ownership inside one instruction). [`Function::make_inst`] calls it;
    /// a pass that writes a terminator over an existing instruction
    /// (`f.insts[i] = ..`) and may give both edges one list calls it too.
    #[inline]
    pub fn privatize_edges(&mut self, data: InstData) -> InstData {
        let mut data = data;
        if let InstData::Brif { then_dest: x, else_dest: y, .. } | InstData::Invoke { normal: x, unwind: y, .. } = &mut data
            && lists_overlap(x.args, y.args)
        {
            y.args = self.copy_list(y.args);
        }
        data
    }

    /// A private copy of the list `l`: the same values in new pool slots.
    /// (`wave28_pools_no_sharing.lean`: `privatize_preserves_denote`.)
    #[inline]
    pub fn copy_list(&mut self, l: ValueList) -> ValueList {
        if l.is_empty() {
            return ValueList::EMPTY;
        }
        let start = u32::try_from(self.pool.len())
            .ok()
            .filter(|s| s.checked_add(l.len).is_some())
            .unwrap_or_else(|| panic!("forge-ir: the value pool of {} is past u32::MAX slots", self.name));
        self.pool.extend_from_within(l.start as usize..l.start as usize + l.len as usize);
        ValueList { start, len: l.len }
    }

    /// A private copy of the edge `bc` (same block, same arguments in new
    /// pool slots).
    #[inline]
    pub fn copy_block_call(&mut self, bc: BlockCall) -> BlockCall {
        BlockCall { block: bc.block, args: self.copy_list(bc.args) }
    }

    /// `data` with private copies of its operand lists and of its switch
    /// table (whose lists are copied too). A pass that places a copy of an
    /// existing instruction (duplication, unswitching, merging) uses it, so
    /// the copy and the original own disjoint pool entries (see
    /// [`Function::first_shared_pool_entry`]). Instructions without lists
    /// come back unchanged.
    pub fn copy_inst_data(&mut self, data: InstData) -> InstData {
        let mut d = data;
        match &mut d {
            InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => {
                *args = self.copy_list(*args)
            }
            InstData::Jump { dest } => *dest = self.copy_block_call(*dest),
            InstData::Brif { then_dest: x, else_dest: y, .. } | InstData::Invoke { normal: x, unwind: y, .. } => {
                *x = self.copy_block_call(*x);
                *y = self.copy_block_call(*y);
            }
            InstData::Switch { table, .. } => *table = self.copy_switch(*table),
            _ => {}
        }
        d
    }

    /// A new table with the cases and default of `table`, each edge with a
    /// private copy of its arguments.
    pub fn copy_switch(&mut self, table: SwitchRef) -> SwitchRef {
        let mut t = self.switches[table.index()].clone();
        for c in &mut t.cases {
            c.1 = self.copy_block_call(c.1);
        }
        t.default = self.copy_block_call(t.default);
        // Every list is new and disjoint from the others: no overlap check.
        self.push_switch(t)
    }

    /// Calls `f` with every operand list of `inst` (see
    /// [`Function::first_shared_pool_entry`]).
    fn for_each_list(&self, inst: Inst, mut f: impl FnMut(ValueList)) {
        match &self.insts[inst.index()] {
            InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => f(*args),
            InstData::Jump { dest } => f(dest.args),
            InstData::Brif { then_dest: x, else_dest: y, .. } | InstData::Invoke { normal: x, unwind: y, .. } => {
                f(x.args);
                f(y.args)
            }
            InstData::Switch { table, .. } => {
                let t = &self.switches[table.index()];
                t.cases.iter().for_each(|c| f(c.1.args));
                f(t.default.args)
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------- operands

    /// Calls `f` for every value operand of `inst` (including branch args).
    pub fn for_each_arg(&self, inst: Inst, mut f: impl FnMut(Value)) {
        let lst = |l: ValueList, f: &mut dyn FnMut(Value)| {
            for &v in self.list(l) {
                f(v)
            }
        };
        match &self.insts[inst.index()] {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::VariadicStart
            | InstData::StackAddr { .. }
            | InstData::Lifetime { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::Fence { .. }
            | InstData::Vconst { .. }
            | InstData::LandingPad
            | InstData::Trap { .. } => {}
            InstData::Unary { arg, .. }
            | InstData::Splat { arg, .. }
            | InstData::ExtractLane { arg, .. }
            | InstData::VUnary { arg, .. }
            | InstData::VReduce { arg, .. }
            | InstData::VBitmask { arg, .. }
            | InstData::VHalf { arg, .. } => f(*arg),
            InstData::VSelect { args } => args.iter().for_each(|&v| f(v)),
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
                f(args[0]);
                f(args[1])
            }
            InstData::Select { cond, args } => {
                f(*cond);
                f(args[0]);
                f(args[1])
            }
            InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => f(*addr),
            InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
                f(*value);
                f(*addr)
            }
            InstData::AtomicRmw { addr, value, .. } => {
                f(*addr);
                f(*value)
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                f(*addr);
                f(*expected);
                f(*replacement)
            }
            InstData::Call { args, .. } => lst(*args, &mut f),
            InstData::CallIndirect { callee, args, .. } => {
                f(*callee);
                lst(*args, &mut f)
            }
            InstData::MemOp { args, .. } => args.iter().for_each(|&v| f(v)),
            InstData::Jump { dest } => lst(dest.args, &mut f),
            InstData::Brif { cond, then_dest, else_dest } => {
                f(*cond);
                lst(then_dest.args, &mut f);
                lst(else_dest.args, &mut f)
            }
            InstData::Switch { arg, table } => {
                f(*arg);
                let t = &self.switches[table.index()];
                for (_, bc) in &t.cases {
                    lst(bc.args, &mut f)
                }
                lst(t.default.args, &mut f)
            }
            InstData::Return { args } => lst(*args, &mut f),
            InstData::Invoke { normal, unwind, .. } => {
                lst(normal.args, &mut f);
                lst(unwind.args, &mut f)
            }
        }
    }

    /// Collects the operands of `inst`.
    pub fn inst_args(&self, inst: Inst) -> SmallVec<[Value; 4]> {
        let mut v = SmallVec::new();
        self.for_each_arg(inst, |a| v.push(a));
        v
    }

    /// Rewrites every value operand of `inst` (including branch args).
    pub fn map_args(&mut self, inst: Inst, mut f: impl FnMut(Value) -> Value) {
        fn lst(pool: &mut [Value], l: ValueList, f: &mut dyn FnMut(Value) -> Value) {
            for v in &mut pool[l.start as usize..(l.start + l.len) as usize] {
                *v = f(*v)
            }
        }
        let pool = &mut self.pool;
        match &mut self.insts[inst.index()] {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::VariadicStart
            | InstData::StackAddr { .. }
            | InstData::Lifetime { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::Fence { .. }
            | InstData::Vconst { .. }
            | InstData::LandingPad
            | InstData::Trap { .. } => {}
            InstData::Unary { arg, .. }
            | InstData::Splat { arg, .. }
            | InstData::ExtractLane { arg, .. }
            | InstData::VUnary { arg, .. }
            | InstData::VReduce { arg, .. }
            | InstData::VBitmask { arg, .. }
            | InstData::VHalf { arg, .. } => *arg = f(*arg),
            InstData::VSelect { args } => args.iter_mut().for_each(|v| *v = f(*v)),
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
                args[0] = f(args[0]);
                args[1] = f(args[1])
            }
            InstData::Select { cond, args } => {
                *cond = f(*cond);
                args[0] = f(args[0]);
                args[1] = f(args[1])
            }
            InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => *addr = f(*addr),
            InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
                *value = f(*value);
                *addr = f(*addr)
            }
            InstData::AtomicRmw { addr, value, .. } => {
                *addr = f(*addr);
                *value = f(*value)
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                *addr = f(*addr);
                *expected = f(*expected);
                *replacement = f(*replacement)
            }
            InstData::Call { args, .. } => lst(pool, *args, &mut f),
            InstData::CallIndirect { callee, args, .. } => {
                *callee = f(*callee);
                lst(pool, *args, &mut f)
            }
            InstData::MemOp { args, .. } => args.iter_mut().for_each(|v| *v = f(*v)),
            InstData::Jump { dest } => lst(pool, dest.args, &mut f),
            InstData::Brif { cond, then_dest, else_dest } => {
                *cond = f(*cond);
                lst(pool, then_dest.args, &mut f);
                lst(pool, else_dest.args, &mut f)
            }
            InstData::Switch { arg, table } => {
                *arg = f(*arg);
                let t = &self.switches[table.index()];
                for (_, bc) in &t.cases {
                    lst(pool, bc.args, &mut f)
                }
                lst(pool, t.default.args, &mut f)
            }
            InstData::Return { args } => lst(pool, *args, &mut f),
            InstData::Invoke { normal, unwind, .. } => {
                lst(pool, normal.args, &mut f);
                lst(pool, unwind.args, &mut f)
            }
        }
    }

    /// Whether a value's definition is an alias.
    pub fn has_aliases(&self) -> bool {
        self.values.iter().any(|v| matches!(v.def, ValueDef::Alias(_)))
    }

    /// Replaces every aliased operand with its resolved value.
    pub fn resolve_all_aliases(&mut self) {
        if !self.has_aliases() {
            return;
        }
        // Compress paths in the operand map. Keep the definitions intact
        // so a later replacement of an intermediate alias still propagates.
        let mut resolved: Vec<Value> = self.values.iter().enumerate().map(|(i, v)| match v.def {
            ValueDef::Alias(next) => next,
            _ => Value::new(i),
        }).collect();
        for i in 0..resolved.len() {
            let mut v = resolved[i];
            if v.index() == i { continue; }
            while resolved[v.index()] != v {
                let grandparent = resolved[resolved[v.index()].index()];
                resolved[v.index()] = grandparent;
                v = grandparent;
            }
            resolved[i] = v;
        }
        // Pool entries cover all list operands; fixed operands are rewritten per inst.
        for v in self.pool.iter_mut() {
            *v = resolved[v.index()];
        }
        for i in 0..self.insts.len() {
            let inst = Inst::new(i);
            match &mut self.insts[i] {
                InstData::Call { .. }
                | InstData::Jump { .. }
                | InstData::Invoke { .. }
                | InstData::Return { .. } => {}
                InstData::Switch { arg, .. } | InstData::Brif { cond: arg, .. }
                | InstData::CallIndirect { callee: arg, .. } => {
                    *arg = resolved[arg.index()];
                }
                _ => self.map_args(inst, |v| resolved[v.index()]),
            }
        }
    }

    // ------------------------------------------------------------- branches

    /// Calls `f` for each successor edge of the terminator `inst`.
    pub fn for_each_dest(&self, inst: Inst, mut f: impl FnMut(&BlockCall)) {
        match &self.insts[inst.index()] {
            InstData::Jump { dest } => f(dest),
            InstData::Brif { then_dest, else_dest, .. } => {
                f(then_dest);
                f(else_dest)
            }
            InstData::Invoke { normal, unwind, .. } => {
                f(normal);
                f(unwind)
            }
            InstData::Switch { table, .. } => {
                let t = &self.switches[table.index()];
                for (_, bc) in &t.cases {
                    f(bc)
                }
                f(&t.default)
            }
            _ => {}
        }
    }

    /// Mutable variant of [`Function::for_each_dest`].
    pub fn for_each_dest_mut(&mut self, inst: Inst, mut f: impl FnMut(&mut BlockCall)) {
        match &mut self.insts[inst.index()] {
            InstData::Jump { dest } => f(dest),
            InstData::Brif { then_dest, else_dest, .. } => {
                f(then_dest);
                f(else_dest)
            }
            InstData::Invoke { normal, unwind, .. } => {
                f(normal);
                f(unwind)
            }
            InstData::Switch { table, .. } => {
                let t = &mut self.switches[table.index()];
                for (_, bc) in &mut t.cases {
                    f(bc)
                }
                f(&mut t.default)
            }
            _ => {}
        }
    }

    /// Successor blocks of `block` (may contain duplicates).
    #[inline]
    pub fn successors(&self, block: Block) -> SmallVec<[Block; 2]> {
        let mut out = SmallVec::new();
        if let Some(t) = self.terminator(block) {
            self.for_each_dest(t, |bc| out.push(bc.block));
        }
        out
    }

    // ------------------------------------------------------------ misc tables

    pub fn create_stack_slot(&mut self, size: u32, align: u32) -> StackSlot {
        let s = StackSlot::new(self.slots.len());
        self.slots.push(StackSlotData { size, align: align.max(1) });
        s
    }

    pub fn import_signature(&mut self, sig: Signature) -> SigRef {
        if let Some(i) = self.sigs.iter().position(|s| *s == sig) {
            return SigRef::new(i);
        }
        let r = SigRef::new(self.sigs.len());
        self.sigs.push(sig);
        r
    }

    /// Adds a switch table. Edges given an argument list another edge of the
    /// table already has get a copy of it (pool ownership, see
    /// [`Function::first_shared_pool_entry`]). `O(e log e)` in the number
    /// `e` of edges with arguments, whatever slots their lists name: the
    /// lists are sorted by first slot, and one that starts before the end
    /// of the lists kept so far overlaps one of them.
    ///
    /// As with [`Function::make_inst`], the table's lists must not be read
    /// by another laid-out instruction: across instructions ownership is
    /// the caller's (build edges fresh, take them from what the table
    /// replaces, or copy them with [`Function::copy_block_call`]).
    pub fn create_switch(&mut self, data: SwitchData) -> SwitchRef {
        let mut data = data;
        let edge = |d: &SwitchData, k: usize| d.cases.get(k).map_or(d.default.args, |c| c.1.args);
        let mut spans: SmallVec<[(usize, usize, usize); 16]> = SmallVec::new();
        for k in 0..=data.cases.len() {
            let l = edge(&data, k);
            if !l.is_empty() {
                spans.push((l.start as usize, l.start as usize + l.len as usize, k));
            }
        }
        if spans.len() >= 2 {
            // Of lists starting at one slot, the edge listed first keeps its own.
            spans.sort_unstable();
            let mut end = 0;
            for (s, e, k) in spans {
                if s < end {
                    let nl = self.copy_list(edge(&data, k));
                    match data.cases.get_mut(k) {
                        Some(c) => c.1.args = nl,
                        None => data.default.args = nl,
                    }
                } else {
                    end = e;
                }
            }
        }
        self.push_switch(data)
    }

    /// Adds `data` as a table without the overlap check of
    /// [`Function::create_switch`]: for edges known to own disjoint lists.
    fn push_switch(&mut self, data: SwitchData) -> SwitchRef {
        let r = SwitchRef::new(self.switches.len());
        self.switches.push(data);
        r
    }

    /// Number of instructions currently placed in the layout.
    pub fn num_live_insts(&self) -> usize {
        self.layout.iter().map(|b| self.blocks[b.index()].insts.len()).sum()
    }

    /// Iterates `(block, inst)` over the layout in order.
    pub fn layout_insts(&self) -> impl Iterator<Item = (Block, Inst)> + '_ {
        self.layout.iter().flat_map(move |&b| self.blocks[b.index()].insts.iter().map(move |&i| (b, i)))
    }

    /// Number of uses of each value among placed instructions (aliases are
    /// resolved).
    pub fn use_counts(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.values.len()];
        for (_, inst) in self.layout_insts() {
            self.for_each_arg(inst, |v| counts[self.resolve(v).index()] += 1);
        }
        counts
    }

    /// Rough size estimate used by inlining heuristics.
    pub fn size_estimate(&self) -> usize {
        self.num_live_insts()
    }
}

#[cfg(test)]
mod block_param_limit_tests {
    use super::*;

    #[test]
    #[should_panic(expected = "block parameter count exceeds u16::MAX")]
    fn append_block_param_panics_instead_of_wrapping() {
        let mut f = Function::default();
        let b = f.append_block();
        for i in 0..=u16::MAX as usize {
            let v = f.append_block_param(b, Type::I32);
            assert_eq!(f.values[v.index()].def, ValueDef::Param(b, i as u16));
        }
        f.append_block_param(b, Type::I32);
    }
}
