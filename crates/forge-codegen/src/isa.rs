//! The ISA interface and its output: compiled functions with symbolic
//! relocations.

use std::any::Any;
use std::fmt;

use forge_ir::{DataId, FuncId, Function, ModuleDecls, Symbol};

use crate::triple::Triple;

/// Which functions keep a frame record (the saved frame pointer and the
/// frame-pointer register pointing at it): rustc's `-Cforce-frame-pointers`
/// over the target's default, as LLVM's `frame-pointer` attribute.
/// Backends keep the record wherever their unwind information needs it.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum FramePointers {
    /// Every function that sets up a frame keeps the record.
    Always,
    /// Functions that call keep it; a leaf may go without.
    #[default]
    NonLeaf,
    /// Any function may go without it.
    MayOmit,
}

impl FramePointers {
    /// A compact key for code caches; 0 for the default.
    pub fn cache_bits(self) -> u64 {
        match self {
            FramePointers::NonLeaf => 0,
            FramePointers::Always => 1,
            FramePointers::MayOmit => 2,
        }
    }

    /// Whether a function may go without its record, as far as this
    /// policy goes: `calls` is whether it calls another function.
    pub fn may_omit(self, calls: bool) -> bool {
        match self {
            FramePointers::Always => false,
            FramePointers::NonLeaf => !calls,
            FramePointers::MayOmit => true,
        }
    }
}

/// Runtime-library functions the backend may call on its own (memcpy for
/// large copies, i128 division, ...). Names are C-level symbol names; the
/// object writer adds the platform prefix (`_` on Mach-O).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum LibCall {
    Memcpy,
    Memmove,
    Memset,
    /// `u128 / u128` (compiler-builtins).
    Udivti3,
    /// `i128 / i128`
    Divti3,
    /// `u128 % u128`
    Umodti3,
    /// `i128 % i128`
    Modti3,
    /// f64 -> i128 (saturating in compiler-builtins' Rust implementation)
    FixDfTi,
    FixUnsDfTi,
    FixSfTi,
    FixUnsSfTi,
    FloatTiDf,
    FloatUnTiDf,
    FloatTiSf,
    FloatUnTiSf,
    /// Not a function: the `_tls_index` variable of a Windows image (the
    /// module's slot in the thread's TLS array).
    WinTlsIndex,
    /// MinGW stack probe, taking the frame size in rax.
    WinChkstk,
    /// MSVC x64 stack probe (`__chkstk`), taking the frame size in rax.
    WinChkstkMsvc,
    /// `__tls_get_addr`: the address of a thread-local variable (ELF
    /// general-dynamic TLS on x86-64); called by its own code sequence.
    TlsGetAddr,
    /// Not a function: the stack-protector guard `__stack_chk_guard`. A
    /// `call` of its reserved id is the guard load of
    /// [`crate::stack_protect`], which the ISA expands in place.
    StackChkGuard,
    /// `__stack_chk_fail()`: a stack-protector canary was overwritten.
    StackChkFail,
    /// Not a function: the Windows stack-protector guard
    /// `__security_cookie`.
    SecurityCookie,
    /// `__security_check_cookie(cookie)` (Windows MSVC).
    SecurityCheckCookie,
}

impl LibCall {
    pub fn symbol_name(self) -> &'static str {
        match self {
            LibCall::Memcpy => "memcpy",
            LibCall::Memmove => "memmove",
            LibCall::Memset => "memset",
            LibCall::Udivti3 => "__udivti3",
            LibCall::Divti3 => "__divti3",
            LibCall::Umodti3 => "__umodti3",
            LibCall::Modti3 => "__modti3",
            LibCall::FixDfTi => "__fixdfti",
            LibCall::FixUnsDfTi => "__fixunsdfti",
            LibCall::FixSfTi => "__fixsfti",
            LibCall::FixUnsSfTi => "__fixunssfti",
            LibCall::FloatTiDf => "__floattidf",
            LibCall::FloatUnTiDf => "__floatuntidf",
            LibCall::FloatTiSf => "__floattisf",
            LibCall::FloatUnTiSf => "__floatuntisf",
            LibCall::WinChkstk => "___chkstk_ms",
            LibCall::WinChkstkMsvc => "__chkstk",
            LibCall::WinTlsIndex => "_tls_index",
            LibCall::TlsGetAddr => "__tls_get_addr",
            LibCall::StackChkGuard => "__stack_chk_guard",
            LibCall::StackChkFail => "__stack_chk_fail",
            LibCall::SecurityCookie => "__security_cookie",
            LibCall::SecurityCheckCookie => "__security_check_cookie",
        }
    }

    /// The symbol names a data object, not a function.
    pub fn is_data(self) -> bool {
        matches!(self, LibCall::WinTlsIndex | LibCall::StackChkGuard | LibCall::SecurityCookie)
    }

    /// Calls never return.
    pub fn noreturn(self) -> bool {
        matches!(self, LibCall::StackChkFail)
    }
}

/// What a relocation points at.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RelocTarget {
    Func(FuncId),
    Data(DataId),
    LibCall(LibCall),
    /// WebAssembly `__stack_pointer` global.
    WasmStackPointer,
    /// WebAssembly `__indirect_function_table` table.
    WasmIndirectTable,
    /// WebAssembly indirect-call signature index (into the function's `Wasm` metadata).
    WasmType(u32),
    /// WebAssembly object-local unsigned 64x64->high64 multiply helper.
    WasmUmulhi64,
    /// WebAssembly `__tls_base` global: the address of the running
    /// thread's block of thread-local data.
    WasmTlsBase,
    /// WebAssembly `__cpp_exception` tag: the exceptions of the Itanium
    /// C++ ABI, which Rust panics are (one `i32`, the address of the
    /// `_Unwind_Exception`).
    WasmCppException,
}

/// Relocation kinds. Names follow the instruction field being patched, not a
/// particular object format; the object writer maps them to e.g.
/// `ARM64_RELOC_*` (Mach-O) or `R_AARCH64_*` (ELF).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RelocKind {
    /// AArch64 `bl`/`b` imm26.
    Arm64Call26,
    /// AArch64 `adrp` page of the symbol.
    Arm64Page21,
    /// AArch64 low 12 bits of the symbol address (`add`/`ldr`/`str` imm12).
    Arm64PageOff12,
    /// AArch64 `adrp` page of the symbol's GOT entry.
    Arm64GotPage21,
    /// AArch64 `ldr` offset of the symbol's GOT entry.
    Arm64GotPageOff12,
    /// AArch64 `adrp` page of a thread-local variable descriptor (Mach-O TLVP).
    Arm64TlvPage21,
    /// AArch64 `ldr` offset of a thread-local variable descriptor.
    Arm64TlvPageOff12,
    /// ELF TLS descriptor sequence (`adrp x0` / `ldr x1, [x0]` / `add x0` /
    /// `blr x1`): page of the descriptor, on the `adrp`.
    Arm64TlsDescPage21,
    /// ... offset of the descriptor, on the `ldr`.
    Arm64TlsDescLd64Lo12,
    /// ... offset of the descriptor, on the `add`.
    Arm64TlsDescAddLo12,
    /// ... marker on the `blr` (lets the linker relax the sequence).
    Arm64TlsDescCall,
    /// COFF: high 12 bits of the symbol's offset in its section (`add ..,
    /// lsl #12`); thread-local variables are addressed from the TLS block.
    Arm64SecRelHigh12A,
    /// COFF: low 12 bits of the symbol's offset in its section (`add`).
    Arm64SecRelLow12A,
    /// Absolute 64-bit address.
    Abs64,
    /// x86-64 `call`/`jmp` rel32 (through the PLT / a stub when needed).
    /// For the x86-64 kinds, `offset` is the position of the 32-bit field,
    /// which ends the instruction; `addend` is the symbol addend only (the
    /// object writer accounts for the 4-byte PC bias).
    X86CallPc32,
    /// x86-64 RIP-relative reference to the symbol (`lea`/`mov`).
    X86PcRel32,
    /// x86-64 RIP-relative load of the symbol's GOT entry (`mov r, [rip+got]`).
    X86GotPcRel32,
    /// x86-64 RIP-relative load of a thread-local variable descriptor
    /// (Mach-O TLV).
    X86TlvPcRel32,
    /// x86-64 ELF general-dynamic TLS: RIP-relative address of the
    /// variable's `tls_index` GOT entry, on the `lea rdi` of the
    /// `lea` / `call __tls_get_addr` sequence (which linkers relax).
    X86TlsGd,
    /// Win64 offset within the image TLS block.
    X86SecRel32,
    /// WebAssembly `R_WASM_FUNCTION_INDEX_LEB` (5-byte padded ULEB128).
    WasmFunctionIndexLeb,
    /// WebAssembly `R_WASM_TABLE_INDEX_SLEB` (5-byte padded SLEB128).
    WasmTableIndexSleb,
    /// WebAssembly `R_WASM_MEMORY_ADDR_LEB` (5-byte padded ULEB128, with addend).
    WasmMemoryAddrLeb,
    /// WebAssembly `R_WASM_MEMORY_ADDR_SLEB` (5-byte padded SLEB128, with addend).
    WasmMemoryAddrSleb,
    /// WebAssembly `R_WASM_TYPE_INDEX_LEB` (5-byte padded ULEB128).
    WasmTypeIndexLeb,
    /// WebAssembly `R_WASM_GLOBAL_INDEX_LEB` (5-byte padded ULEB128).
    WasmGlobalIndexLeb,
    /// WebAssembly `R_WASM_TABLE_NUMBER_LEB` (5-byte padded ULEB128).
    WasmTableNumberLeb,
    /// x86-64 ELF local-exec TLS: absolute thread-pointer offset (`lea r, [r + sym@TPOFF]`).
    X86TpOff32,
    /// x86-64 ELF initial-exec TLS: RIP-relative GOT entry of the offset (`add r, [rip + sym@GOTTPOFF]`).
    X86GotTpOff32,
    /// WebAssembly `R_WASM_MEMORY_ADDR_TLS_SLEB` (5-byte padded SLEB128,
    /// with addend): the offset of a thread-local from `__tls_base`.
    WasmMemoryAddrTlsSleb,
    /// WebAssembly `R_WASM_TAG_INDEX_LEB` (5-byte padded ULEB128).
    WasmTagIndexLeb,
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Reloc {
    /// Byte offset in the function's code.
    pub offset: u32,
    pub kind: RelocKind,
    pub target: RelocTarget,
    pub addend: i64,
}

/// Per-function unwind information and object-writer metadata.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum UnwindInfo {
    #[default]
    None,
    /// Mach-O compact unwind encoding (`__LD,__compact_unwind`).
    CompactUnwind(u32),
    /// Compact unwind encoding for a shrink-wrapped function whose prologue
    /// starts at `prologue_offset` bytes from function entry (all instructions
    /// in `[0, prologue_offset)` execute with no frame).
    CompactUnwindAt { encoding: u32, prologue_offset: u32 },
    /// Raw DWARF CFI instructions for a function whose frame cannot be
    /// represented in Mach-O compact unwind (for example, an off-Windows
    /// Win64 function saving `rsi`, `rdi`, `xmm6..15`, or more than 5 GPRs).
    DwarfCfi(Vec<u8>),
    /// Win64 UNWIND_INFO followed in the object by optional handler data,
    /// for the code before `code_len`. `ranges` is the code after it that
    /// unwinds with a record of its own (MSVC EH funclets: each starts with
    /// its own prologue), in increasing order. `cxx` makes
    /// `__CxxFrameHandler3` the handler of the function and of its ranges
    /// with `handler` set.
    WindowsX64 { record: Vec<u8>, code_len: u32, ranges: Vec<Win64Range>, cxx: Option<Box<CxxFuncInfo>> },
    /// Windows ARM64 frame encoding and byte offsets of return/tail-call
    /// epilogues in the final code. Each restores the same set of registers.
    WindowsArm64 { frame: u32, varargs_home: bool, reset_sp: bool, epilogues: Box<[u32]> },
    /// WebAssembly per-function metadata needed by the Wasm object writer.
    Wasm {
        indirect_sigs: Vec<forge_ir::Signature>,
        uses_stack_pointer: bool,
        uses_indirect_table: bool,
        /// The optional WebAssembly features the function's code uses, as
        /// [`forge_ir::WasmFeatures::bits`]: the object writer declares
        /// the union over its functions in the `target_features` section.
        features_used: u8,
    },
}

impl UnwindInfo {
    /// Returns `(encoding, prologue_offset)` for compact-unwind records.
    #[inline]
    pub fn compact_unwind(&self) -> Option<(u32, u32)> {
        match *self {
            UnwindInfo::CompactUnwind(enc) => Some((enc, 0)),
            UnwindInfo::CompactUnwindAt { encoding, prologue_offset } => Some((encoding, prologue_offset)),
            _ => None,
        }
    }
}

/// Code of a Win64 function that has an unwind record of its own: one
/// `.pdata` entry from `start` to `end` (byte offsets in the function's code).
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Win64Range {
    pub start: u32,
    pub end: u32,
    /// UNWIND_INFO of the range.
    pub record: Vec<u8>,
    /// The range is a catch funclet: it gets the function's C++ EH handler
    /// (cleanup funclets get none, as with MSVC and LLVM).
    pub handler: bool,
}

/// The `__CxxFrameHandler3` tables of an x64 function (the `FuncInfo` of
/// MSVC C++ EH). Code positions are byte offsets in the function's code;
/// state -1 is outside every state.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct CxxFuncInfo {
    /// One entry per state.
    pub unwind_map: Vec<CxxUnwindEntry>,
    /// Try blocks in LLVM's x64 order: a try block nested in another one's
    /// try range comes before it, one nested in its handlers after it.
    pub try_blocks: Vec<CxxTryBlock>,
    /// `(code offset, state)` by increasing offset: the state of the code up
    /// to the next entry. As in LLVM on x64, a state change after a call
    /// takes effect at the call's end + 1.
    pub ip_to_state: Vec<(u32, i32)>,
    /// Offset of the frame's UnwindHelp slot from the establisher frame.
    pub unwind_help: i32,
}

/// Leaving a state: the state to continue in (lower than the state left)
/// and the cleanup funclet to run, if any.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CxxUnwindEntry {
    pub to_state: i32,
    pub action: Option<u32>,
}

/// Code in states `try_low..=try_high` is caught by `handlers`, in order;
/// the handlers run in states `try_high + 1..=catch_high`.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct CxxTryBlock {
    pub try_low: i32,
    pub try_high: i32,
    pub catch_high: i32,
    pub handlers: Vec<CxxHandler>,
}

/// One catch clause (`HandlerType`).
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug)]
pub struct CxxHandler {
    /// `HT_*` flags: 0x8 catches by reference, 0x40 is `catch (...)`.
    pub adjectives: u32,
    /// The `TypeDescriptor` caught; `None` for `catch (...)`.
    pub type_descriptor: Option<DataId>,
    /// Where the runtime stores the caught object, from the establisher
    /// frame; 0 for none.
    pub catch_obj: i32,
    /// Offset of the catch funclet: the start of a range with `handler`.
    pub handler: u32,
    /// Offset of the parent's establisher frame from the funclet's.
    pub frame: u32,
}

/// A literal shared by all loads of its low bits, at their widest width.
/// `bits` holds bytes `0..16`, `hi` bytes `16..32` and `upper` bytes `32..64`
/// (zero for a literal of 32 bytes or fewer).
pub struct Literal {
    pub bits: u128,
    pub hi: u128,
    pub upper: [u128; 2],
    pub size: u32,
    pub offset: u32,
}

impl Literal {
    /// Bytes `0..64`; the literal is the first `size` of them.
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut out = [0; 64];
        for (chunk, word) in out.as_chunks_mut().0.iter_mut().zip([self.bits, self.hi, self.upper[0], self.upper[1]]) {
            *chunk = word.to_le_bytes();
        }
        out
    }
}

/// Append each literal at its natural alignment and record its code offset.
pub fn append_literals(code: &mut Vec<u8>, pool: &mut [Literal], padding: u8) -> u32 {
    let align = pool.iter().map(|c| c.size).max().unwrap_or(4);
    code.resize(code.len().next_multiple_of(align as usize), padding);
    // Widest first keeps every narrower entry naturally aligned.
    for size in [64, 32, 16, 8, 4] {
        for c in pool.iter_mut().filter(|c| c.size == size) {
            c.offset = code.len() as u32;
            code.extend_from_slice(&c.to_bytes()[..size as usize]);
        }
    }
    align
}

/// Reuse a literal loaded at multiple widths, retaining its widest load.
pub fn intern_literal(pool: &mut Vec<Literal>, bits: u128, size: u32) -> u32 {
    intern_literal256(pool, bits, 0, size)
}

/// Intern a literal up to 32 bytes wide (`lo` in bytes `0..16`, `hi` in bytes `16..32`).
pub fn intern_literal256(pool: &mut Vec<Literal>, lo: u128, hi: u128, size: u32) -> u32 {
    intern_literal512(pool, [lo, hi, 0, 0], size)
}

/// Intern a literal up to 64 bytes wide: `words[i]` holds bytes
/// `16 * i..16 * i + 16`. A full-width entry is 64-byte aligned.
pub fn intern_literal512(pool: &mut Vec<Literal>, words: [u128; 4], size: u32) -> u32 {
    let [lo, hi, upper @ ..] = words;
    let index = match pool.iter().position(|c| c.bits == lo && c.hi == hi && c.upper == upper) {
        Some(i) => {
            pool[i].size = pool[i].size.max(size);
            i
        }
        None => {
            pool.push(Literal { bits: lo, hi, upper, size, offset: 0 });
            pool.len() - 1
        }
    };
    index as u32
}

/// Base location that [`CompiledFunction::debug_slots`] offsets are relative to.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugFrameBase {
    /// DWARF Canonical Frame Address (`DW_OP_call_frame_cfa`).
    #[default]
    Cfa,
    /// Frame pointer register (`rbp` on x86-64, `x29` on AArch64).
    FramePointer,
    /// Stack pointer register (`rsp` on x86-64, `sp` on AArch64).
    StackPointer,
}

/// A table of signed offsets from the table base, laid out by the ELF writer.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct JumpTable {
    /// Function-relative offset of the RIP-relative LEA displacement.
    pub lea: u32,
    /// Function-relative byte offsets of the destinations after relaxation.
    pub targets: Vec<u32>,
}

/// A constant that x86-64 code reads: a literal or a table of values. The
/// object writer places it in read-only data, outside the function, so that
/// the function's bytes are instructions only.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Constant {
    #[serde(with = "serde_bytes")]
    pub bytes: Vec<u8>,
    /// Required alignment in bytes (legacy SSE memory operands fault on a
    /// misaligned address).
    pub align: u32,
    /// Function-relative offsets of the RIP-relative displacements that name
    /// the constant's first byte. Each one ends its instruction.
    pub refs: Vec<u32>,
    /// Like `refs`, of the instructions with an 8-bit immediate after the
    /// displacement (`vpternlogd zmm, zmm, [rip + c]{1to16}, imm8`).
    pub imm8_refs: Vec<u32>,
}

/// The output of compiling one function.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct CompiledFunction {
    #[serde(with = "serde_bytes")]
    pub code: Vec<u8>,
    pub relocs: Vec<Reloc>,
    /// Required alignment of the code in bytes.
    pub align: u32,
    pub unwind: UnwindInfo,
    /// Number of machine instructions emitted (statistics).
    pub num_insts: u32,
    /// Language-specific data area for the personality routine (the
    /// call-site table of the function's unwind edges, see [`build_lsda`]);
    /// empty when the function has no landing pads.
    #[serde(with = "serde_bytes")]
    pub lsda: Vec<u8>,
    /// Line-table rows: `(code offset, packed source location)` by
    /// increasing offset; empty without debug info.
    pub lines: Vec<(u32, u64)>,
    /// Place this function in the cold text section (`__TEXT,__text_cold` on Mach-O,
    /// `.text.unlikely` on ELF, `.text$z` on COFF).
    #[serde(default)]
    pub cold: bool,
    /// Base register or CFA that [`Self::debug_slots`] offsets are relative to.
    #[serde(default)]
    pub debug_frame_base: DebugFrameBase,
    /// Frame offset of each IR stack slot, relative to [`Self::debug_frame_base`]:
    /// `(slot, offset)` sorted by `slot`. Empty when the function has no debug variables.
    #[serde(default)]
    pub debug_slots: Vec<(u32, i64)>,
    #[serde(default)]
    pub jump_tables: Vec<JumpTable>,
    /// Read-only data the code refers to, placed by the object writer.
    #[serde(default)]
    pub constants: Vec<Constant>,
}

/// The symbols compiled code names: the targets of its relocations and the
/// types its MSVC C++ EH handlers catch. The function cache saves them by
/// position in the function's key and maps them back on restore.
impl forge_ir::body_cache::SymbolRefs for CompiledFunction {
    fn map_symbols(&mut self, map: &mut dyn FnMut(Symbol) -> Option<Symbol>) -> bool {
        for r in &mut self.relocs {
            r.target = match r.target {
                RelocTarget::Func(id) => match map(Symbol::Func(id)) {
                    Some(Symbol::Func(g)) => RelocTarget::Func(g),
                    _ => return false,
                },
                RelocTarget::Data(id) => match map(Symbol::Data(id)) {
                    Some(Symbol::Data(d)) => RelocTarget::Data(d),
                    _ => return false,
                },
                other => other,
            };
        }
        if let UnwindInfo::WindowsX64 { cxx: Some(cxx), .. } = &mut self.unwind {
            for handler in cxx.try_blocks.iter_mut().flat_map(|t| &mut t.handlers) {
                if let Some(td) = &mut handler.type_descriptor {
                    match map(Symbol::Data(*td)) {
                        Some(Symbol::Data(d)) => *td = d,
                        _ => return false,
                    }
                }
            }
        }
        true
    }
}

/// A call instruction with an unwind edge: byte offsets in the function's code.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CallSite {
    /// Offset of the call instruction.
    pub start: u32,
    /// Length of the call instruction.
    pub len: u32,
    /// Offset of the landing pad.
    pub pad: u32,
    /// The landing pad catches (stops the search phase); otherwise it is a
    /// cleanup.
    pub catch: bool,
}

/// Include a gap that cannot unwind in a neighbouring call site's range.
pub fn coalesce_call_sites(sites: &mut Vec<CallSite>, code_len: u32, mut non_call_gap: impl FnMut(u32, u32) -> bool) {
    sites.sort_unstable_by_key(|s| s.start);
    let mut kept = 0;
    let mut end = 0;
    for i in 0..sites.len() {
        let mut site = sites[i];
        let next_end = site.start + site.len;
        if non_call_gap(end, site.start) {
            if kept > 0 && (sites[kept - 1].pad, sites[kept - 1].catch) == (site.pad, site.catch) {
                sites[kept - 1].len = next_end - sites[kept - 1].start;
                end = next_end;
                continue;
            }
            site.start = end;
            site.len = next_end - end;
        }
        sites[kept] = site;
        kept += 1;
        end = next_end;
    }
    sites.truncate(kept);
    if let Some(last) = sites.last_mut()
        && non_call_gap(end, code_len)
    {
        last.len = code_len - last.start;
    }
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

/// Builds the LSDA (`__gcc_except_tab` / `.gcc_except_table` contents) of a
/// function of `code_len` bytes in the format the Itanium personality
/// routines read (Rust's `rust_eh_personality` included): landing pads
/// relative to the function start, a call-site table in ULEB128 covering
/// the whole function (ranges without a landing pad say "keep unwinding";
/// an address missing from the table would mean "terminate"), and, for
/// catching pads, one action record with a catch-all type.
pub fn build_lsda(sites: &mut [CallSite], code_len: u32) -> Vec<u8> {
    const DW_EH_PE_OMIT: u8 = 0xff;
    const DW_EH_PE_ULEB128: u8 = 0x01;
    const DW_EH_PE_UDATA4: u8 = 0x03;
    sites.sort_by_key(|s| s.start);
    let any_catch = sites.iter().any(|s| s.catch);
    let mut cs = Vec::new();
    let mut at = 0u32;
    let entry = |cs: &mut Vec<u8>, start: u32, len: u32, pad: u32, action: u64| {
        uleb(cs, start as u64);
        uleb(cs, len as u64);
        uleb(cs, pad as u64);
        uleb(cs, action);
    };
    for s in sites.iter() {
        if s.start > at {
            entry(&mut cs, at, s.start - at, 0, 0);
        }
        entry(&mut cs, s.start, s.len, s.pad, if s.catch { 1 } else { 0 });
        at = s.start + s.len;
    }
    if code_len > at {
        entry(&mut cs, at, code_len - at, 0, 0);
    }
    // Action table: one record (type filter 1 = the catch-all, no next).
    let actions: &[u8] = if any_catch { &[1, 0] } else { &[] };
    // Type table: one null entry (catch-all), indexed back from its end.
    let types: &[u8] = if any_catch { &[0, 0, 0, 0] } else { &[] };
    let mut cs_len = Vec::new();
    uleb(&mut cs_len, cs.len() as u64);
    let mut out = Vec::new();
    out.push(DW_EH_PE_OMIT); // landing pads are relative to the function start
    if any_catch {
        out.push(DW_EH_PE_UDATA4);
        uleb(&mut out, (1 + cs_len.len() + cs.len() + actions.len() + types.len()) as u64);
    } else {
        out.push(DW_EH_PE_OMIT);
    }
    out.push(DW_EH_PE_ULEB128);
    out.extend_from_slice(&cs_len);
    out.extend_from_slice(&cs);
    out.extend_from_slice(actions);
    out.extend_from_slice(types);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodegenError {
    /// The IR uses a feature this backend does not support (yet).
    Unsupported(String),
    /// The ABI cannot express the signature (e.g. too many return values).
    Abi(String),
    /// Malformed input or internal consistency failure.
    Invalid(String),
    /// The register allocator failed (too many simultaneously live fixed operands).
    RegAlloc(String),
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodegenError::Unsupported(s) => write!(f, "unsupported: {s}"),
            CodegenError::Abi(s) => write!(f, "ABI error: {s}"),
            CodegenError::Invalid(s) => write!(f, "invalid input: {s}"),
            CodegenError::RegAlloc(s) => write!(f, "register allocation failed: {s}"),
        }
    }
}
impl std::error::Error for CodegenError {}

/// Per-thread scratch state reused across function compilations so the
/// steady state allocates (almost) nothing.
#[derive(Default)]
pub struct CodegenContext {
    isa_scratch: Option<Box<dyn Any + Send>>,
    /// Scratch for the i128 legalizer.
    pub legalize: crate::legalize::LegalizeScratch,
    /// Fast `-O0` codegen mode: skip non-essential machine optimization passes
    /// while preserving ABI, unwind info, debug line tables, and frame safety.
    pub fast: bool,
    /// Preserve x86-64 ELF jump-table references for post-link tools.
    pub relocatable_jump_tables: bool,
    /// Whether the function is cold enough to skip optional fetch padding:
    /// placed in a cold section by the caller's layout, or (without one) a
    /// `cold` declaration that a measured hot PGO entry count overrides.
    /// `noreturn` alone never skips: diverging (`-> !`) functions commonly
    /// host hot loops. `None` lets the target infer the same predicate.
    /// Targets apply it only where cold text is link-isolated from hot text.
    pub function_cold: Option<bool>,
}

impl CodegenContext {
    pub fn new() -> Self {
        Self::default()
    }
    /// The ISA-specific scratch of type `T`, created on first use.
    pub fn isa_scratch<T: Any + Send + Default>(&mut self) -> &mut T {
        let fresh = match &self.isa_scratch {
            Some(b) => !b.is::<T>(),
            None => true,
        };
        if fresh {
            self.isa_scratch = Some(Box::new(T::default()));
        }
        self.isa_scratch.as_mut().unwrap().downcast_mut::<T>().unwrap()
    }
    /// Takes the ISA scratch out (so it can be borrowed alongside other
    /// fields); put it back with [`CodegenContext::put_isa_scratch`].
    pub fn take_isa_scratch<T: Any + Send + Default>(&mut self) -> Box<T> {
        match self.isa_scratch.take() {
            Some(b) => b.downcast::<T>().unwrap_or_default(),
            None => Box::default(),
        }
    }
    pub fn put_isa_scratch<T: Any + Send>(&mut self, b: Box<T>) {
        self.isa_scratch = Some(b);
    }
}

/// An instruction-set backend. Object safe; shared by all compilation
/// threads.
pub trait TargetIsa: Send + Sync {
    fn name(&self) -> &'static str;
    fn triple(&self) -> &Triple;
    /// Configuration beyond the triple that selects machine instructions.
    /// Backends opt into persistent code caching by providing this key.
    fn cache_features(&self) -> Option<u64> {
        None
    }
    /// Whether bytes summed into 32-bit lanes take one instruction (AArch64
    /// `udot`). The optimizer reads it as `ModuleDecls::dot_product`.
    fn dot_product(&self) -> bool {
        false
    }
    fn pointer_bytes(&self) -> u32 {
        8
    }
    /// Compiles one function. `decls` describes every symbol the function
    /// may reference; it is shared read-only between threads.
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError>;
}

#[cfg(test)]
mod literal256_tests {
    use super::*;

    #[test]
    fn literal256_intern_and_append_aligns_to_32_bytes() {
        let mut pool = Vec::new();
        let i0 = intern_literal(&mut pool, 0x1122_3344, 4);
        let i1 = intern_literal256(&mut pool, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20, 32);
        let i2 = intern_literal(&mut pool, 0xaabb_ccdd_eeff_0011, 16);
        // Re-interning the same 32-byte literal reuses the entry.
        assert_eq!(
            intern_literal256(&mut pool, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20, 32),
            i1
        );
        // Same low 128 bits with different high 128 bits does not collide.
        let i3 = intern_literal(&mut pool, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 16);
        assert_ne!(i3, i1);

        let mut code = vec![0x90; 13];
        let align = append_literals(&mut code, &mut pool, 0xCC);
        assert_eq!(align, 32);
        assert_eq!(pool[i1 as usize].offset, 32);
        assert_eq!(pool[i2 as usize].offset, 64);
        assert_eq!(pool[i3 as usize].offset, 80);
        assert_eq!(pool[i0 as usize].offset, 96);
        assert_eq!(&code[32..48], &0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128.to_le_bytes());
        assert_eq!(&code[48..64], &0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20u128.to_le_bytes());
    }

    #[test]
    fn literal512_intern_and_append_aligns_to_64_bytes() {
        let words = [
            0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10,
            0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20,
            0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30,
            0x3132_3334_3536_3738_393a_3b3c_3d3e_3f40,
        ];
        let mut pool = Vec::new();
        let i0 = intern_literal(&mut pool, 0x1122_3344, 4);
        let i1 = intern_literal512(&mut pool, words, 64);
        let i2 = intern_literal256(&mut pool, words[0], words[1], 32);
        let i3 = intern_literal(&mut pool, words[0], 16);
        // The same 64 bytes reuse their entry.
        assert_eq!(intern_literal512(&mut pool, words, 64), i1);
        // The same low words with other upper words are other literals.
        assert!(i1 != i2 && i2 != i3 && i1 != i3);
        let mut other = words;
        other[3] ^= 1;
        let i4 = intern_literal512(&mut pool, other, 64);
        assert_ne!(i4, i1);
        // A narrower literal has no upper words, whichever way it is interned.
        assert_eq!(intern_literal512(&mut pool, [words[0], words[1], 0, 0], 32), i2);
        assert_eq!(intern_literal512(&mut pool, [words[0], 0, 0, 0], 16), i3);
        assert_eq!(pool.len(), 5);

        let mut code = vec![0x90; 13];
        let align = append_literals(&mut code, &mut pool, 0xCC);
        assert_eq!(align, 64);
        assert!(code[13..64].iter().all(|&b| b == 0xCC));
        // Widest first: each entry is aligned to its own size.
        assert_eq!(pool[i1 as usize].offset, 64);
        assert_eq!(pool[i4 as usize].offset, 128);
        assert_eq!(pool[i2 as usize].offset, 192);
        assert_eq!(pool[i3 as usize].offset, 224);
        assert_eq!(pool[i0 as usize].offset, 240);
        assert_eq!(code.len(), 244);
        for (i, word) in words.iter().enumerate() {
            assert_eq!(&code[64 + 16 * i..80 + 16 * i], &word.to_le_bytes());
        }
        assert_eq!(&code[176..192], &other[3].to_le_bytes());
        assert_eq!(&code[192..208], &words[0].to_le_bytes());
        assert_eq!(&code[208..224], &words[1].to_le_bytes());
        assert_eq!(&code[224..240], &words[0].to_le_bytes());
        assert_eq!(&code[240..244], &0x1122_3344u32.to_le_bytes());
    }

    /// A pool without a 64-byte entry is laid out as it was before the
    /// pool could hold one.
    #[test]
    fn literal_pools_without_wide_entries_are_unchanged() {
        let mut pool = Vec::new();
        let a = intern_literal(&mut pool, 0xdead_beef, 4);
        let b = intern_literal(&mut pool, 0x0123_4567_89ab_cdef, 8);
        let c = intern_literal(&mut pool, 0xdead_beef, 8);
        assert_eq!(a, c, "one entry, at its widest load");
        let mut code = vec![0x90; 5];
        assert_eq!(append_literals(&mut code, &mut pool, 0xCC), 8);
        assert_eq!((pool[a as usize].offset, pool[b as usize].offset), (8, 16));
        assert_eq!(code.len(), 24);
        assert!(pool.iter().all(|l| l.hi == 0 && l.upper == [0; 2]));

        let mut empty: Vec<Literal> = Vec::new();
        let mut code = vec![0x90; 5];
        assert_eq!(append_literals(&mut code, &mut empty, 0xCC), 4);
        assert_eq!(code.len(), 8);
    }
}

#[cfg(test)]
mod symbol_refs_tests {
    use super::*;
    use forge_ir::body_cache::SymbolRefs;

    #[test]
    fn compiled_function_renames_relocations_and_catch_types() {
        let reloc = |target| Reloc { offset: 0, kind: RelocKind::X86CallPc32, target, addend: 0 };
        let handler = |d: Option<u32>| CxxHandler { adjectives: 0, type_descriptor: d.map(DataId), catch_obj: 0, handler: 0, frame: 0 };
        let mut cf = CompiledFunction {
            relocs: vec![
                reloc(RelocTarget::Func(FuncId(5))),
                reloc(RelocTarget::Data(DataId(7))),
                reloc(RelocTarget::LibCall(LibCall::Memcpy)),
            ],
            unwind: UnwindInfo::WindowsX64 {
                record: Vec::new(),
                code_len: 0,
                ranges: Vec::new(),
                cxx: Some(Box::new(CxxFuncInfo {
                    try_blocks: vec![CxxTryBlock { try_low: 0, try_high: 0, catch_high: 1, handlers: vec![handler(Some(7)), handler(None)] }],
                    ..Default::default()
                })),
            },
            ..Default::default()
        };
        // Module ids to local indices and back.
        let local = |r| match r {
            Symbol::Func(FuncId(5)) => Some(Symbol::Func(FuncId(0))),
            Symbol::Data(DataId(7)) => Some(Symbol::Data(DataId(0))),
            _ => None,
        };
        let shifted = |r| match r {
            Symbol::Func(FuncId(0)) => Some(Symbol::Func(FuncId(9))),
            Symbol::Data(DataId(0)) => Some(Symbol::Data(DataId(2))),
            _ => None,
        };
        assert!(cf.map_symbols(&mut |r| local(r)));
        assert_eq!(cf.relocs[0].target, RelocTarget::Func(FuncId(0)));
        assert_eq!(cf.relocs[1].target, RelocTarget::Data(DataId(0)));
        assert!(cf.map_symbols(&mut |r| shifted(r)));
        assert_eq!(cf.relocs[0].target, RelocTarget::Func(FuncId(9)));
        assert_eq!(cf.relocs[1].target, RelocTarget::Data(DataId(2)));
        assert_eq!(cf.relocs[2].target, RelocTarget::LibCall(LibCall::Memcpy));
        let UnwindInfo::WindowsX64 { cxx: Some(info), .. } = &cf.unwind else { unreachable!() };
        assert_eq!(info.try_blocks[0].handlers[0].type_descriptor, Some(DataId(2)));
        assert_eq!(info.try_blocks[0].handlers[1].type_descriptor, None);
        // A name outside the table: refused.
        assert!(!cf.clone().map_symbols(&mut |r| local(r)));
    }
}
