//! DWARF line tables (version 4): `.debug_line`, a `.debug_str` / `__debug_str`
//! string table, and a compile unit in `.debug_info` / `.debug_abbrev` with one
//! subprogram per function. Strings are interned per object and referenced via
//! `DW_FORM_strp` (relocated against `.debug_str` on ELF so linkers can merge
//! duplicates across objects via `SHF_MERGE | SHF_STRINGS`, and written as
//! direct section offsets on Mach-O).
//!
//! At `DebugLevel::LineTablesOnly`, subprogram DIEs emit only `DW_AT_low_pc`,
//! `DW_AT_high_pc`, and `DW_AT_name` (matching LLVM's `-gline-tables-only`
//! compact layout). At `DebugLevel::Limited` and `DebugLevel::Full`, subprograms
//! also include `DW_AT_linkage_name`, `DW_AT_decl_file`, and `DW_AT_decl_line`.
//! With variable debug info (`DebugLevel::Full` at `-Copt-level=0`), subprograms
//! also emit `DW_AT_frame_base`, `DW_TAG_formal_parameter`, and `DW_TAG_variable`
//! children with `DW_OP_fbreg` locations, plus base and structure type DIEs.
//!
//! On ELF each function is its own line-table sequence (its own section:
//! the linker is free to move or drop it). On Mach-O, where the functions
//! are at known offsets of one text section, the functions that follow
//! each other share a sequence, as LLVM writes it: one `DW_LNE_set_address`
//! (and its relocation) and one `DW_LNE_end_sequence` per run instead of
//! per function. A function's rows start with its own line (the
//! prologue); the first row of its code after that is marked
//! `prologue_end`, where a debugger stops for a breakpoint on the function.
//! Rows have file, line and column.

use forge_codegen::DebugFrameBase;
use forge_ir::{DebugFunc, DebugInfo, DebugLevel, DebugTypeKind, DebugVar, FuncId};
use object::write::{Object, Relocation, SectionId, SymbolId};
use object::{Architecture, BinaryFormat, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind};
use rustc_hash::FxHashMap;

use crate::ObjectError;

/// A function with code of its own in the object.
pub(crate) struct DebugRange<'a> {
    /// The function starts at `sym + addend`. Mach-O: the text section's
    /// symbol and the function's offset (readers of the object take the
    /// addresses as written, without applying relocations).
    pub sym: SymbolId,
    pub addend: i64,
    pub size: u64,
    pub func: &'a DebugFunc,
    /// The name of the function's symbol (see `local_names`).
    pub linkage_name: &'a str,
    /// `(code offset, packed location)` rows, by increasing offset (see
    /// [`forge_ir::pack_loc`]); the function's own line covers the code
    /// before the first row.
    pub rows: &'a [(u32, u64)],
    /// Base location that `slots` offsets are relative to.
    pub frame_base: DebugFrameBase,
    /// Frame offset of each IR stack slot, sorted by slot index.
    pub slots: &'a [(u32, i64)],
}

#[inline]
pub(crate) fn lookup_slot(slots: &[(u32, i64)], slot: u32) -> Option<i64> {
    if let Some(&(s, off)) = slots.get(slot as usize)
        && s == slot
    {
        return Some(off);
    }
    slots.binary_search_by_key(&slot, |&(s, _)| s).ok().map(|i| slots[i].1)
}

fn frame_base_op(arch: Architecture, base: DebugFrameBase) -> u8 {
    match base {
        DebugFrameBase::Cfa => 0x9c, // DW_OP_call_frame_cfa
        DebugFrameBase::FramePointer => match arch {
            Architecture::Aarch64 => 0x6d, // DW_OP_reg29 (x29)
            _ => 0x56,                     // DW_OP_reg6 (rbp)
        },
        DebugFrameBase::StackPointer => match arch {
            Architecture::Aarch64 => 0x6f, // DW_OP_reg31 (sp)
            _ => 0x57,                     // DW_OP_reg7 (rsp)
        },
    }
}

fn dwarf_base_encoding(kind: DebugTypeKind) -> Option<u8> {
    match kind {
        DebugTypeKind::Signed => Some(0x05),   // DW_ATE_signed
        DebugTypeKind::Unsigned => Some(0x07), // DW_ATE_unsigned
        DebugTypeKind::Float => Some(0x04),    // DW_ATE_float
        DebugTypeKind::Bool => Some(0x02),     // DW_ATE_boolean
        DebugTypeKind::Char => Some(0x10),     // DW_ATE_UTF
        DebugTypeKind::Pointer => Some(0x01),  // DW_ATE_address
        DebugTypeKind::Unit | DebugTypeKind::Composite => None,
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

fn sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

#[inline]
fn cstr(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    if !bytes.contains(&0) {
        out.extend_from_slice(bytes);
    } else {
        out.extend(bytes.iter().copied().filter(|&b| b != 0));
    }
    out.push(0);
}

/// Per-object `.debug_str` / `__debug_str` string table with deduplication.
struct StrTable<'a> {
    data: Vec<u8>,
    offsets: FxHashMap<&'a str, u32>,
}

impl<'a> StrTable<'a> {
    fn with_capacity(bytes: usize, entries: usize) -> Self {
        let mut offsets = FxHashMap::default();
        offsets.reserve(entries);
        Self { data: Vec::with_capacity(bytes), offsets }
    }

    fn intern(&mut self, s: &'a str) -> Result<u32, ObjectError> {
        if let Some(&off) = self.offsets.get(s) {
            return Ok(off);
        }
        let off = u32::try_from(self.data.len()).map_err(|_| ObjectError(".debug_str exceeds 4 GiB".into()))?;
        cstr(&mut self.data, s);
        self.offsets.insert(s, off);
        Ok(off)
    }
}

fn abs(size: u8) -> RelocationFlags {
    RelocationFlags::Generic { kind: RelocationKind::Absolute, encoding: RelocationEncoding::Generic, size }
}

// The special opcodes of the line program: one byte appends a row after
// advancing the address by `(op - OPCODE_BASE) / LINE_RANGE` and the line
// by `LINE_BASE + (op - OPCODE_BASE) % LINE_RANGE`.
const LINE_BASE: i8 = -5;
const LINE_RANGE: u32 = 14;
const OPCODE_BASE: u32 = 13;
/// What `DW_LNS_const_add_pc` adds to the address.
const CONST_ADD_PC: u32 = (255 - OPCODE_BASE) / LINE_RANGE;

/// The state of the line-number machine within one sequence.
struct Seq {
    file: u32,
    ln: u32,
    col: u32,
    /// The address, from the start of the sequence.
    at: u64,
}

impl Seq {
    fn new() -> Seq {
        Seq { file: 1, ln: 1, col: 0, at: 0 }
    }
}

/// Whether a function's own location is a row (see [`line_rows`]).
fn has_head(files: u32, head: u64) -> bool {
    let (file, line, _) = forge_ir::unpack_loc(head);
    line != 0 && file < files
}

/// The rows `(code offset, packed location)` of a function that starts
/// `base` bytes into the sequence. `head` is the function's own location
/// (its row is at offset 0; no line: none). A location in none of the
/// unit's `files` is no location.
fn line_rows(
    line: &mut Vec<u8>,
    seq: &mut Seq,
    files: u32,
    base: u64,
    head: u64,
    rows: impl Iterator<Item = (u32, u64)>,
    min_inst_len: u64,
) {
    // Rows written: the first one of the code (the one after the
    // function's own) ends the prologue.
    let mut written = 0u32;
    let body = u32::from(has_head(files, head));
    for (k, (off, loc)) in std::iter::once((0, head)).chain(rows).enumerate() {
        let (f, l, c) = forge_ir::unpack_loc(loc);
        if l == 0 || f >= files {
            continue;
        }
        // (The row that ends the prologue is written even where it
        // repeats the function's own: a debugger stops there. The first
        // row of a function is written even where it repeats the last
        // one of the function before it.)
        let prologue_end = k != 0 && written == body;
        if written != 0 && !prologue_end && f + 1 == seq.file && l == seq.ln && c == seq.col {
            continue;
        }
        if f + 1 != seq.file {
            line.push(4); // DW_LNS_set_file
            uleb(line, f as u64 + 1);
            seq.file = f + 1;
        }
        if c != seq.col {
            line.push(5); // DW_LNS_set_column
            uleb(line, c as u64);
            seq.col = c;
        }
        if prologue_end {
            line.push(10); // DW_LNS_set_prologue_end
        }
        written += 1;
        let mut step = l as i64 - seq.ln as i64 - i64::from(LINE_BASE);
        seq.ln = l;
        if !(0..i64::from(LINE_RANGE)).contains(&step) {
            line.push(3); // DW_LNS_advance_line
            sleb(line, step + i64::from(LINE_BASE));
            step = -i64::from(LINE_BASE);
        }
        let step = step as u32;
        let pc_bytes = (base + u64::from(off)).saturating_sub(seq.at);
        seq.at += pc_bytes;
        let mut pc = pc_bytes / min_inst_len;
        // The furthest a special opcode advances the address with `step`.
        let reach = u64::from((255 - OPCODE_BASE - step) / LINE_RANGE);
        if pc > reach {
            if (u64::from(CONST_ADD_PC)..=u64::from(CONST_ADD_PC) + reach).contains(&pc) {
                line.push(8); // DW_LNS_const_add_pc
                pc -= u64::from(CONST_ADD_PC);
            } else if pc >= 16384 && pc_bytes <= u64::from(u16::MAX) {
                // `DW_LNS_fixed_advance_pc` takes an unscaled `u16` byte delta
                // (3 bytes total vs 4 bytes for `DW_LNS_advance_pc` + 3-byte ULEB128).
                line.push(9); // DW_LNS_fixed_advance_pc
                line.extend_from_slice(&(pc_bytes as u16).to_le_bytes());
                pc = 0;
            } else {
                line.push(2); // DW_LNS_advance_pc
                uleb(line, pc);
                pc = 0;
            }
        }
        line.push((u64::from(OPCODE_BASE + step) + u64::from(LINE_RANGE) * pc) as u8);
    }
}

/// The end of the sequence, `end` bytes from its start.
fn line_end(line: &mut Vec<u8>, seq: &Seq, end: u64, min_inst_len: u64) {
    let delta_bytes = end.saturating_sub(seq.at);
    let delta = delta_bytes / min_inst_len;
    if delta == 0 {
        // Address is already at `end`: omit redundant `DW_LNS_advance_pc(0)`.
    } else if delta == u64::from(CONST_ADD_PC) {
        line.push(8); // DW_LNS_const_add_pc
    } else if delta >= 16384 && delta_bytes <= u64::from(u16::MAX) {
        line.push(9); // DW_LNS_fixed_advance_pc (unscaled u16 bytes)
        line.extend_from_slice(&(delta_bytes as u16).to_le_bytes());
    } else {
        line.push(2); // DW_LNS_advance_pc
        uleb(line, delta);
    }
    line.extend_from_slice(&[0, 1, 1]); // DW_LNE_end_sequence
}

/// A sequence of one function of `size` bytes, after its
/// `DW_LNE_set_address`.
#[cfg(test)]
fn line_sequence(line: &mut Vec<u8>, files: u32, head: u64, rows: impl Iterator<Item = (u32, u64)>, size: u64) {
    line_sequence_with_min_inst(line, files, head, rows, size, 1);
}

#[cfg(test)]
fn line_sequence_with_min_inst(
    line: &mut Vec<u8>,
    files: u32,
    head: u64,
    rows: impl Iterator<Item = (u32, u64)>,
    size: u64,
    min_inst_len: u64,
) {
    let mut seq = Seq::new();
    line_rows(line, &mut seq, files, 0, head, rows, min_inst_len);
    line_end(line, &seq, size, min_inst_len);
}

/// The sequences of `fns`, and where each `DW_LNE_set_address` takes the
/// address of `(symbol, addend)`. `shared`: the functions are at offsets
/// of shared text sections, and those that follow each other in the same
/// section share a sequence. (A function without a line of its own starts
/// a sequence: its first bytes are then no line, not the last line of the
/// function before it.)
fn line_program(
    line: &mut Vec<u8>,
    relocs: &mut Vec<(u64, SymbolId, i64)>,
    files: u32,
    fns: &[DebugRange],
    shared: bool,
    min_inst_len: u64,
) {
    let mut order: Vec<usize> = (0..fns.len()).collect();
    if shared {
        order.sort_by_key(|&k| (fns[k].sym, fns[k].addend));
    }
    // The open sequence: its symbol and start, its state, and where its
    // last function ends.
    let mut open: Option<(SymbolId, i64, Seq, i64)> = None;
    for k in order {
        let r = &fns[k];
        let head = forge_ir::pack_loc(r.func.file, r.func.line, 0);
        let joins = shared
            && has_head(files, head)
            && open.as_ref().is_some_and(|&(sym, _, _, end)| sym == r.sym && r.addend >= end);
        if !joins {
            if let Some((_, start, seq, end)) = open.take() {
                line_end(line, &seq, (end - start) as u64, min_inst_len);
            }
            line.extend_from_slice(&[0, 9, 2]); // DW_LNE_set_address
            relocs.push((line.len() as u64, r.sym, r.addend));
            line.extend_from_slice(&[0; 8]);
            open = Some((r.sym, r.addend, Seq::new(), r.addend));
        }
        let (_, start, seq, end) = open.as_mut().unwrap();
        line_rows(line, seq, files, (r.addend - *start) as u64, head, r.rows.iter().copied(), min_inst_len);
        *end = r.addend + r.size as i64;
    }
    if let Some((_, start, seq, end)) = open {
        line_end(line, &seq, (end - start) as u64, min_inst_len);
    }
}

/// `cu_ranges`: contiguous `(symbol, addend, size)` code ranges covered by this
/// compile unit (Mach-O: `lldb` / `dsymutil` finds the unit of an address by
/// them). One range emits `DW_AT_low_pc` + `DW_AT_high_pc`; multiple ranges
/// (e.g. `__text` + `__text_cold` under PGO) emit `DW_AT_low_pc = 0` +
/// `DW_AT_ranges` backed by `.debug_ranges` / `__debug_ranges`.
/// Emits DWARF debug sections into `obj` and returns the number of new local
/// symbols created on `obj` (ELF section symbols for `.debug_abbrev`,
/// `.debug_line`, `.debug_str`, and `.debug_ranges` when present; 0 on Mach-O
/// or when `fns` is empty).
pub(crate) fn emit<'a>(
    obj: &mut Object,
    dbg: &'a DebugInfo,
    fns: &[DebugRange<'a>],
    cu_ranges: &[(SymbolId, i64, u64)],
) -> Result<usize, ObjectError> {
    if fns.is_empty() {
        return Ok(0);
    }
    let macho = obj.format() == BinaryFormat::MachO;
    let section = |obj: &mut Object, name: &str| -> SectionId {
        if macho {
            obj.add_section(b"__DWARF".to_vec(), format!("__debug_{name}").into_bytes(), SectionKind::Debug)
        } else {
            obj.add_section(Vec::new(), format!(".debug_{name}").into_bytes(), SectionKind::Debug)
        }
    };
    let abbrev_sec = section(obj, "abbrev");
    let info_sec = section(obj, "info");
    let line_sec = section(obj, "line");
    let str_sec = if macho {
        obj.add_section(b"__DWARF".to_vec(), b"__debug_str".to_vec(), SectionKind::DebugString)
    } else {
        // `object` 0.37 sets `SHF_MERGE | SHF_STRINGS` on both `DebugString`
        // and `OtherString`, but only sets `sh_entsize = 1` on `OtherString`,
        // which ELF linkers require to merge strings across objects.
        obj.add_section(Vec::new(), b".debug_str".to_vec(), SectionKind::OtherString)
    };
    // Functions in shared text sections (Mach-O, or ELF without
    // `-Zfunction-sections`) share line sequences per section.
    let shared = !cu_ranges.is_empty();
    // No ranges given (ELF, a section per function): the unit covers its
    // functions. Without them a reader can't find the unit of an address
    // (`llvm-symbolizer` then names another unit's file).
    let derived: Vec<(SymbolId, i64, u64)>;
    let cu_ranges = if cu_ranges.is_empty() && !macho {
        derived = fns.iter().map(|r| (r.sym, r.addend, r.size)).collect();
        &derived[..]
    } else {
        cu_ranges
    };
    let non_empty_ranges: Vec<(SymbolId, i64, u64)> =
        cu_ranges.iter().copied().filter(|&(_, _, size)| size > 0).collect();
    let use_range_list = non_empty_ranges.len() > 1;
    let single_range = (!use_range_list).then(|| non_empty_ranges.first().copied()).flatten();
    let ranges_sec = use_range_list.then(|| section(obj, "ranges"));
    let err = |e: object::write::Error| ObjectError(e.to_string());

    let line_tables_only = dbg.level == DebugLevel::LineTablesOnly;
    let has_vars = dbg.level == DebugLevel::Full && !dbg.vars.is_empty();

    // ---- .debug_abbrev
    #[rustfmt::skip]
    let mut abbrev: Vec<u8> = vec![
        // 1: DW_TAG_compile_unit, has children
        1, 0x11, 1,
        0x25, 0x0e, // producer, strp
        0x13, 0x05, // language, data2
        0x03, 0x0e, // name, strp
        0x1b, 0x0e, // comp_dir, strp
        0x10, 0x17, // stmt_list, sec_offset
    ];
    if single_range.is_some() {
        abbrev.extend_from_slice(&[0x11, 0x01, 0x12, 0x06]); // low_pc, addr; high_pc, data4
    } else if use_range_list {
        abbrev.extend_from_slice(&[0x11, 0x01, 0x55, 0x17]); // low_pc, addr (0); ranges, sec_offset
    }
    abbrev.extend_from_slice(&[0, 0]);
    if line_tables_only {
        #[rustfmt::skip]
        abbrev.extend_from_slice(&[
            // 2: DW_TAG_subprogram, no children (compact line-tables-only)
            2, 0x2e, 0,
            0x11, 0x01, // low_pc, addr
            0x12, 0x06, // high_pc, data4 (size)
            0x03, 0x0e, // name, strp
            0, 0,
        ]);
    } else {
        #[rustfmt::skip]
        abbrev.extend_from_slice(&[
            // 2: DW_TAG_subprogram, no children
            2, 0x2e, 0,
            0x11, 0x01, // low_pc, addr
            0x12, 0x06, // high_pc, data4 (size)
            0x03, 0x0e, // name, strp
            0x6e, 0x0e, // linkage_name, strp
            0x3a, 0x0f, // decl_file, udata
            0x3b, 0x0f, // decl_line, udata
            0, 0,
        ]);
    }
    if has_vars {
        #[rustfmt::skip]
        abbrev.extend_from_slice(&[
            // 3: DW_TAG_subprogram, has children
            3, 0x2e, 1,
            0x11, 0x01, // low_pc, addr
            0x12, 0x06, // high_pc, data4 (size)
            0x03, 0x0e, // name, strp
            0x6e, 0x0e, // linkage_name, strp
            0x3a, 0x0f, // decl_file, udata
            0x3b, 0x0f, // decl_line, udata
            0x40, 0x18, // frame_base, exprloc
            0, 0,
            // 4: DW_TAG_formal_parameter
            4, 0x05, 0,
            0x03, 0x0e, // name, strp
            0x49, 0x13, // type, ref4
            0x02, 0x18, // location, exprloc
            0x3a, 0x0f, // decl_file, udata
            0x3b, 0x0f, // decl_line, udata
            0, 0,
            // 5: DW_TAG_variable
            5, 0x34, 0,
            0x03, 0x0e, // name, strp
            0x49, 0x13, // type, ref4
            0x02, 0x18, // location, exprloc
            0x3a, 0x0f, // decl_file, udata
            0x3b, 0x0f, // decl_line, udata
            0, 0,
            // 6: DW_TAG_base_type
            6, 0x24, 0,
            0x03, 0x0e, // name, strp
            0x0b, 0x0f, // byte_size, udata
            0x3e, 0x0b, // encoding, data1
            0, 0,
            // 7: DW_TAG_structure_type (composite / unit)
            7, 0x13, 0,
            0x03, 0x0e, // name, strp
            0x0b, 0x0f, // byte_size, udata
            0, 0,
        ]);
    }
    abbrev.push(0);
    obj.append_section_data(abbrev_sec, &abbrev, 1);

    // ---- .debug_line
    let min_inst_len: u64 = if obj.architecture() == Architecture::Aarch64
        && fns.iter().all(|r| {
            r.addend.rem_euclid(4) == 0
                && r.size.is_multiple_of(4)
                && r.rows.iter().all(|&(off, _)| off.is_multiple_of(4))
        })
    {
        4
    } else {
        1
    };
    let line_cap = 64
        + dbg.files.iter().map(|f| f.len() + 4).sum::<usize>()
        + fns.iter().map(|r| 24 + r.rows.len() * 4).sum::<usize>();
    let mut line = Vec::with_capacity(line_cap);
    line.extend_from_slice(&[0; 4]); // unit_length
    line.extend_from_slice(&4u16.to_le_bytes());
    line.extend_from_slice(&[0; 4]); // header_length
    line.extend_from_slice(&[min_inst_len as u8, 1, 1, LINE_BASE as u8, LINE_RANGE as u8, OPCODE_BASE as u8]);
    line.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    line.push(0); // no include directories: names are relative to comp_dir
    for f in &dbg.files {
        cstr(&mut line, f);
        line.extend_from_slice(&[0, 0, 0]);
    }
    line.push(0);
    let header_len = (line.len() - 10) as u32;
    line[6..10].copy_from_slice(&header_len.to_le_bytes());
    let mut line_relocs = Vec::with_capacity(fns.len());
    line_program(&mut line, &mut line_relocs, dbg.files.len() as u32, fns, shared, min_inst_len);
    let len = (line.len() - 4) as u32;
    line[0..4].copy_from_slice(&len.to_le_bytes());
    obj.append_section_data(line_sec, &line, 1);
    for (at, sym, addend) in line_relocs {
        obj.add_relocation(line_sec, Relocation { offset: at, symbol: sym, addend, flags: abs(64) }).map_err(err)?;
    }

    // ---- .debug_ranges (when CU spans multiple code ranges, e.g. `__text` + `__text_cold`)
    if let Some(ranges_sec) = ranges_sec {
        let mut ranges_data = Vec::with_capacity((non_empty_ranges.len() + 1) * 16);
        let mut ranges_relocs = Vec::with_capacity(non_empty_ranges.len() * 2);
        for &(sym, addend, size) in &non_empty_ranges {
            ranges_relocs.push((ranges_data.len() as u64, sym, addend));
            ranges_data.extend_from_slice(&[0; 8]);
            ranges_relocs.push((ranges_data.len() as u64, sym, addend + size as i64));
            ranges_data.extend_from_slice(&[0; 8]);
        }
        // End-of-list entry: (0, 0).
        ranges_data.extend_from_slice(&[0; 16]);
        obj.append_section_data(ranges_sec, &ranges_data, 1);
        for (at, sym, addend) in ranges_relocs {
            obj.add_relocation(ranges_sec, Relocation { offset: at, symbol: sym, addend, flags: abs(64) }).map_err(err)?;
        }
    }

    // ---- .debug_info + .debug_str
    // Group debug variables by function once in O(V) and deduplicate type DIEs
    // with a hash map so emission stays strictly O(F + V).
    let mut vars_by_func: FxHashMap<FuncId, Vec<&DebugVar>> = FxHashMap::default();
    let mut type_keys: Vec<(&'a str, u32, DebugTypeKind)> = Vec::new();
    let mut type_index: FxHashMap<(&'a str, u32, DebugTypeKind), usize> = FxHashMap::default();
    if has_vars {
        vars_by_func.reserve(fns.len().min(dbg.vars.len()));
        for v in &dbg.vars {
            vars_by_func.entry(v.func).or_default().push(v);
            let key = (v.type_name.as_str(), v.type_size, v.type_kind);
            type_index.entry(key).or_insert_with(|| {
                let idx = type_keys.len();
                type_keys.push(key);
                idx
            });
        }
    }
    let str_entries_est = 3 + fns.len() * if line_tables_only { 1 } else { 2 } + type_keys.len();
    let mut strtab = StrTable::with_capacity(
        dbg.producer.len() + dbg.name.len() + dbg.comp_dir.len() + fns.len() * 32 + 64,
        str_entries_est,
    );
    let mut strp_relocs: Vec<(u64, u32)> = if macho {
        Vec::new()
    } else {
        Vec::with_capacity(str_entries_est + if has_vars { dbg.vars.len() } else { 0 })
    };
    let emit_strp = |info: &mut Vec<u8>,
                     strtab: &mut StrTable<'a>,
                     strp_relocs: &mut Vec<(u64, u32)>,
                     s: &'a str|
     -> Result<(), ObjectError> {
        let off = strtab.intern(s)?;
        if macho {
            info.extend_from_slice(&off.to_le_bytes());
        } else {
            strp_relocs.push((info.len() as u64, off));
            info.extend_from_slice(&[0; 4]);
        }
        Ok(())
    };
    let info_cap = 64
        + fns.len() * if line_tables_only { 17 } else { 28 }
        + type_keys.len() * 10
        + if has_vars { dbg.vars.len() * 20 } else { 0 };
    let mut info = Vec::with_capacity(info_cap);
    info.extend_from_slice(&[0; 4]); // unit_length
    info.extend_from_slice(&4u16.to_le_bytes());
    let abbrev_at = info.len() as u64;
    info.extend_from_slice(&[0; 4]); // abbrev offset
    info.push(8); // address size
    info.push(1);
    emit_strp(&mut info, &mut strtab, &mut strp_relocs, &dbg.producer)?;
    info.extend_from_slice(&0x1cu16.to_le_bytes()); // DW_LANG_Rust
    emit_strp(&mut info, &mut strtab, &mut strp_relocs, &dbg.name)?;
    emit_strp(&mut info, &mut strtab, &mut strp_relocs, &dbg.comp_dir)?;
    let stmt_at = info.len() as u64;
    info.extend_from_slice(&[0; 4]);
    let mut info_relocs = Vec::with_capacity(fns.len() + 1);
    let mut ranges_at = None;
    if let Some((sym, addend, size)) = single_range {
        info_relocs.push((info.len() as u64, sym, addend));
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&(size as u32).to_le_bytes());
    } else if use_range_list {
        // DW_AT_low_pc = 0 (base address 0), DW_AT_ranges = 0 (start of __debug_ranges).
        info.extend_from_slice(&[0; 8]);
        ranges_at = Some(info.len() as u64);
        info.extend_from_slice(&[0; 4]);
    }
    // Type DIEs, and their CU-relative offsets (`DW_FORM_ref4`).
    let mut type_at = Vec::with_capacity(type_keys.len());
    for &(name, size, kind) in &type_keys {
        type_at.push(info.len() as u32);
        if let Some(encoding) = dwarf_base_encoding(kind) {
            info.push(6); // DW_TAG_base_type
            emit_strp(&mut info, &mut strtab, &mut strp_relocs, name)?;
            uleb(&mut info, u64::from(size));
            info.push(encoding);
        } else {
            info.push(7); // DW_TAG_structure_type
            emit_strp(&mut info, &mut strtab, &mut strp_relocs, name)?;
            uleb(&mut info, u64::from(size));
        }
    }
    let arch = obj.architecture();
    let mut resolved: Vec<(&DebugVar, i64)> = Vec::new();
    let mut expr: Vec<u8> = Vec::with_capacity(16);
    for r in fns {
        resolved.clear();
        if has_vars
            && let Some(vars) = vars_by_func.get(&r.func.func)
        {
            for &v in vars {
                if let Some(slot) = v.slot
                    && let Some(base_off) = lookup_slot(r.slots, slot)
                    && let Some(total) = base_off.checked_add(v.offset)
                {
                    resolved.push((v, total));
                }
            }
        }
        let has_children = !resolved.is_empty();
        info.push(if has_children { 3 } else { 2 });
        info_relocs.push((info.len() as u64, r.sym, r.addend));
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&(r.size as u32).to_le_bytes());
        emit_strp(&mut info, &mut strtab, &mut strp_relocs, &r.func.name)?;
        if !line_tables_only {
            emit_strp(&mut info, &mut strtab, &mut strp_relocs, crate::parse_symbol_name(r.linkage_name).0)?;
            // (0: no file, for an index that is none of the unit's files.)
            uleb(&mut info, if (r.func.file as usize) < dbg.files.len() { r.func.file as u64 + 1 } else { 0 });
            uleb(&mut info, r.func.line as u64);
        }
        if has_children {
            info.extend_from_slice(&[1, frame_base_op(arch, r.frame_base)]);
            for &(v, fb_off) in &resolved {
                info.push(if v.arg { 4 } else { 5 });
                emit_strp(&mut info, &mut strtab, &mut strp_relocs, &v.name)?;
                let tidx = type_index[&(v.type_name.as_str(), v.type_size, v.type_kind)];
                info.extend_from_slice(&type_at[tidx].to_le_bytes());
                expr.clear();
                expr.push(0x91); // DW_OP_fbreg
                sleb(&mut expr, fb_off);
                uleb(&mut info, expr.len() as u64);
                info.extend_from_slice(&expr);
                uleb(&mut info, if (v.file as usize) < dbg.files.len() { v.file as u64 + 1 } else { 0 });
                uleb(&mut info, v.line as u64);
            }
            info.push(0); // end of the subprogram's children
        }
    }
    info.push(0); // end of the unit's children
    let len = (info.len() - 4) as u32;
    info[0..4].copy_from_slice(&len.to_le_bytes());
    obj.append_section_data(str_sec, &strtab.data, 1);
    obj.append_section_data(info_sec, &info, 1);
    for (at, sym, addend) in info_relocs {
        obj.add_relocation(info_sec, Relocation { offset: at, symbol: sym, addend, flags: abs(64) }).map_err(err)?;
    }
    let mut created_local_syms = 0usize;
    if !macho {
        // Section offsets are relocated on ELF (the linker
        // concatenates or merges the sections); Mach-O keeps them as written.
        let a = obj.section_symbol(abbrev_sec);
        created_local_syms += 1;
        let l = obj.section_symbol(line_sec);
        created_local_syms += 1;
        let s = obj.section_symbol(str_sec);
        created_local_syms += 1;
        obj.add_relocation(info_sec, Relocation { offset: abbrev_at, symbol: a, addend: 0, flags: abs(32) }).map_err(err)?;
        obj.add_relocation(info_sec, Relocation { offset: stmt_at, symbol: l, addend: 0, flags: abs(32) }).map_err(err)?;
        if let (Some(at), Some(rsec)) = (ranges_at, ranges_sec) {
            let r = obj.section_symbol(rsec);
            created_local_syms += 1;
            obj.add_relocation(info_sec, Relocation { offset: at, symbol: r, addend: 0, flags: abs(32) }).map_err(err)?;
        }
        for (at, str_off) in strp_relocs {
            obj.add_relocation(
                info_sec,
                Relocation { offset: at, symbol: s, addend: i64::from(str_off), flags: abs(32) },
            )
            .map_err(err)?;
        }
    }
    Ok(created_local_syms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{pack_loc, unpack_loc};

    fn read(p: &[u8], i: &mut usize, signed: bool) -> i64 {
        let (mut v, mut shift) = (0i64, 0);
        loop {
            let b = p[*i];
            *i += 1;
            v |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return if signed && b & 0x40 != 0 { v | -1 << shift } else { v };
            }
        }
    }

    /// A row of the line table: address, file, line, column, and whether
    /// it ends the prologue.
    type Row = (i64, i64, i64, i64, bool);

    /// The state machine of DWARF 4, 6.2: the rows, and the address of the
    /// end of the sequence.
    fn decode(p: &[u8]) -> (Vec<Row>, i64) {
        decode_with_min_inst(p, 1)
    }

    fn decode_with_min_inst(p: &[u8], min_inst_len: i64) -> (Vec<Row>, i64) {
        let (rows, end, len) = decode_one_with_min_inst(p, min_inst_len);
        assert_eq!(len, p.len(), "only the end of the sequence");
        (rows, end)
    }

    /// The rows and end of the sequence at the start of `p`, and its
    /// length.
    fn decode_one(p: &[u8]) -> (Vec<Row>, i64, usize) {
        decode_one_with_min_inst(p, 1)
    }

    fn decode_one_with_min_inst(p: &[u8], min_inst_len: i64) -> (Vec<Row>, i64, usize) {
        let (mut pc, mut file, mut line, mut col, mut rows, mut i) = (0i64, 1, 1, 0, Vec::new(), 0);
        let mut prologue_end = false;
        loop {
            let op = p[i];
            i += 1;
            match op {
                0 => {
                    assert_eq!(p[i..i + 2], [1, 1], "DW_LNE_end_sequence");
                    return (rows, pc, i + 2);
                }
                2 => pc += read(p, &mut i, false) * min_inst_len,
                3 => line += read(p, &mut i, true),
                4 => file = read(p, &mut i, false),
                5 => col = read(p, &mut i, false),
                8 => pc += ((255 - 13) / 14) * min_inst_len,
                9 => {
                    let adv = u16::from_le_bytes([p[i], p[i + 1]]);
                    i += 2;
                    pc += i64::from(adv); // unscaled bytes
                }
                10 => prologue_end = true,
                13.. => {
                    let op = i64::from(op) - 13;
                    pc += (op / 14) * min_inst_len;
                    line += op % 14 - 5;
                    rows.push((pc, file, line, col, prologue_end));
                    prologue_end = false;
                }
                _ => panic!("opcode {op}"),
            }
        }
    }

    /// The rows `line_sequence` must describe.
    fn expected(files: u32, head: u64, rows: &[(u32, u64)], size: u64) -> (Vec<Row>, i64) {
        let (mut at, mut last, mut out) = (0, None, Vec::<Row>::new());
        let body = usize::from(unpack_loc(head).1 != 0 && unpack_loc(head).0 < files);
        for (k, &(off, loc)) in std::iter::once(&(0, head)).chain(rows).enumerate() {
            let (f, l, c) = unpack_loc(loc);
            let pos = (i64::from(f) + 1, i64::from(l), i64::from(c));
            let prologue_end = k != 0 && out.len() == body;
            if l == 0 || f >= files || (last == Some(pos) && !prologue_end) {
                continue;
            }
            at = at.max(i64::from(off));
            last = Some(pos);
            out.push((at, pos.0, pos.1, pos.2, prologue_end));
        }
        (out, at.max(size as i64))
    }

    /// The files of the unit of the tests.
    const FILES: u32 = 4;

    fn check_files(files: u32, head: u64, rows: &[(u32, u64)], size: u64) -> Vec<u8> {
        let mut p = Vec::new();
        line_sequence(&mut p, files, head, rows.iter().copied(), size);
        assert_eq!(decode(&p), expected(files, head, rows, size), "{files} {head} {rows:?}");
        p
    }

    fn check_from(head: u64, rows: &[(u32, u64)], size: u64) -> Vec<u8> {
        check_files(FILES, head, rows, size)
    }

    fn check(rows: &[(u32, u64)], size: u64) -> Vec<u8> {
        check_from(0, rows, size)
    }

    #[test]
    fn common_rows_are_one_byte() {
        let row = |off, line| (off, pack_loc(0, line, 0));
        // +4 bytes, +1 line; then -5 lines at the same address; then +17, -5.
        // (10: the first row of the code ends the prologue.)
        let p = check(&[row(0, 10), row(4, 11), row(4, 6), row(21, 1)], 24);
        assert_eq!(p, [10, 3, 9, 18, 0x4b, 13, 251, 2, 3, 0, 1, 1]);
        // Out of reach: the line, the address (once 17 more), both.
        let p = check(&[row(0, 1), row(4, 10), row(39, 9), row(60, 9 + 8), row(1000, 1)], 1000);
        assert_eq!(p, [
            10, 18, // line 1
            3, 9, 18 + 4 * 14, // +9 lines, then +4 bytes
            2, 35, 17, // +35 bytes, then -1 line
            8, 13 + 13 + 4 * 14, // +17 bytes, then +4 bytes and +8 lines
            3, 0x70, 2, 0xac, 7, 18, // -16 lines, +940 bytes
            0, 1, 1,
        ]);
    }

    #[test]
    fn rows_have_columns_and_the_prologue_ends_at_the_first_one_of_the_code() {
        let row = |off, line, col| (off, pack_loc(0, line, col));
        // The function's line, then its code: the column is set where it
        // changes, a row differing in the column only is a row.
        let p = check_from(pack_loc(0, 7, 0), &[row(8, 8, 5), row(12, 8, 5), row(16, 8, 20), row(20, 9, 5)], 24);
        assert_eq!(p, [
            18 + 6, // line 7
            5, 5, 10, 18 + 1 + 8 * 14, // column 5, prologue end, +8 bytes and +1 line
            5, 20, 18 + 8 * 14, // column 20, +8 bytes (the row at 12 repeats the one before)
            5, 5, 18 + 1 + 4 * 14, // column 5, +4 bytes and +1 line
            2, 4, 0, 1, 1,
        ]);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (8, 1, 8, 5, true), (16, 1, 8, 20, false), (20, 1, 9, 5, false)]);
        // Code at the function's first byte: both rows are there.
        let p = check_from(pack_loc(0, 7, 0), &[row(0, 8, 9)], 4);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (0, 1, 8, 9, true)]);
        // A function without a line of its own.
        let p = check_from(0, &[row(4, 8, 9)], 8);
        assert_eq!(decode(&p).0, [(4, 1, 8, 9, true)]);
        // A column too large for a location is none.
        assert_eq!(unpack_loc(pack_loc(3, 8, 1 << 20)), (3, 8, 0));
    }

    #[test]
    fn the_prologue_ends_at_the_first_row_of_the_code_even_where_it_repeats_the_function_s() {
        let row = |off, line, col| (off, pack_loc(0, line, col));
        // A one-line function: its code is on its own line, without a
        // column. The row is written again, with `prologue_end`.
        let p = check_from(pack_loc(0, 7, 0), &[row(8, 7, 0), row(12, 7, 0), row(16, 8, 3)], 24);
        assert_eq!(p, [
            18 + 6, // line 7
            10, 18 + 8 * 14, // prologue end, +8 bytes
            5, 3, 18 + 1 + 8 * 14, // column 3, +8 bytes and +1 line (the row at 12 is a repeat)
            2, 8, 0, 1, 1,
        ]);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (8, 1, 7, 0, true), (16, 1, 8, 3, false)]);
        // The only row of the code, at the function's first byte.
        let p = check_from(pack_loc(0, 7, 0), &[row(0, 7, 0)], 4);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (0, 1, 7, 0, true)]);
        // Rows without a line before it are not the first row of the code.
        let p = check_from(pack_loc(0, 7, 0), &[row(0, 0, 0), row(4, 7, 0), row(8, 7, 0)], 12);
        assert_eq!(decode(&p).0, [(0, 1, 7, 0, false), (4, 1, 7, 0, true)]);
    }

    #[test]
    fn a_file_index_out_of_the_table_is_no_location() {
        let row = |off, file, line| (off, pack_loc(file, line, 1));
        // Two files: indices 0 and 1 (files 1 and 2 of the table).
        let p = check_files(2, pack_loc(1, 7, 0), &[row(4, 2, 8), row(8, 1, 9), row(12, 70_000, 10), row(16, 0, 11)], 20);
        assert_eq!(decode(&p).0, [(0, 2, 7, 0, false), (8, 2, 9, 1, true), (16, 1, 11, 1, false)]);
        assert!(!p.windows(2).any(|w| w[0] == 4 && w[1] > 2), "no `DW_LNS_set_file` past the table: {p:?}");
        // The function's own file: no row for it, and the first row of
        // the code ends the prologue.
        let p = check_files(2, pack_loc(2, 7, 0), &[row(4, 0, 8)], 8);
        assert_eq!(decode(&p).0, [(4, 1, 8, 1, true)]);
        // No file at all.
        let p = check_files(0, pack_loc(0, 7, 0), &[row(4, 0, 8)], 8);
        assert_eq!(decode(&p), (vec![], 8));
    }

    #[test]
    fn decoded_rows_are_unchanged() {
        // Every line step and address step around the limits.
        for line in -20i64..=20 {
            for pc in (0..60).chain([127, 128, 16383, 16384, 1 << 20]) {
                check(&[(0, pack_loc(0, 100, 0)), (pc, pack_loc(0, (100 + line) as u32, 3)), (pc + 3, pack_loc(0, 7, 3))], u64::from(pc) + 9);
            }
        }
        // Other files, rows without a line, repeats, several rows at one
        // address, no first row, none at all.
        check(&[], 0);
        check(&[], 12);
        check_from(pack_loc(2, 30, 0), &[], 12);
        check(&[(5, pack_loc(3, 8, 0))], 5);
        check(&[(0, pack_loc(0, 1, 0)), (0, pack_loc(0, 1, 0)), (0, pack_loc(2, 1, 0)), (6, pack_loc(2, 1, 0)), (7, pack_loc(1, 900, 0))], 7);
        check(&[(0, pack_loc(1, 4, 1)), (8, pack_loc(1, 0, 1)), (9, pack_loc(1, 5, 2)), (9, pack_loc(0, 5, 2)), (9, pack_loc(0, 65000, 4000))], 40);
        let mut seed = 99u32;
        for _ in 0..2000 {
            let mut next = |n: u32| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) % n
            };
            let (mut off, mut line) = (0, 50i64);
            let head = if next(2) == 0 { 0 } else { pack_loc(next(3), 40 + next(20), 0) };
            let rows: Vec<_> = (0..next(20)).map(|_| {
                off += [0, 4, 17, 18, 35, 300][next(6) as usize];
                line = (line + i64::from(next(40)) - 20).max(0);
                (off, pack_loc(next(3), line as u32, [0, 5, 9, 200][next(4) as usize]))
            }).collect();
            // (Sometimes a file of the rows is not in the table.)
            check_files(2 + next(2), head, &rows, u64::from(off + next(50)));
        }
    }

    #[test]
    fn functions_that_follow_each_other_share_a_sequence() {
        let mut obj = Object::new(BinaryFormat::MachO, object::Architecture::X86_64, object::Endianness::Little);
        let text = obj.add_section(Vec::new(), b"__text".to_vec(), SectionKind::Text);
        let sym = obj.section_symbol(text);
        let func = |line| DebugFunc { func: forge_ir::FuncId::new(0), name: String::new(), linkage_name: String::new(), file: 0, line };
        let (f7, f20, f0) = (func(7), func(20), func(0));
        let row = |off, line, col| (off, pack_loc(0, line, col));
        let (a, b, c, d) = ([row(4, 8, 3), row(9, 9, 3)], [row(2, 21, 5)], [row(3, 30, 1)], [row(0, 40, 2)]);
        // A at 0 (12 bytes), B at 16 (10, after padding), C at 26 (no line
        // of its own), D at 40. Listed out of address order.
        let fns = [
            DebugRange { sym, addend: 16, size: 10, func: &f20, linkage_name: "", rows: &b, frame_base: DebugFrameBase::Cfa, slots: &[] },
            DebugRange { sym, addend: 0, size: 12, func: &f7, linkage_name: "", rows: &a, frame_base: DebugFrameBase::Cfa, slots: &[] },
            DebugRange { sym, addend: 40, size: 8, func: &f20, linkage_name: "", rows: &d, frame_base: DebugFrameBase::Cfa, slots: &[] },
            DebugRange { sym, addend: 26, size: 6, func: &f0, linkage_name: "", rows: &c, frame_base: DebugFrameBase::Cfa, slots: &[] },
        ];
        // Every row at its address, and the ends of the sequences.
        let decode_program = |p: &[u8], relocs: &[(u64, SymbolId, i64)]| {
            let (mut rows, mut ends, mut i) = (Vec::new(), Vec::new(), 0);
            for &(at, _, addend) in relocs {
                assert_eq!((p[i..i + 3].to_vec(), at), (vec![0, 9, 2], i as u64 + 3));
                i += 11;
                let (r, end, len) = decode_one(&p[i..]);
                rows.extend(r.into_iter().map(|(pc, f, l, c, e)| (pc + addend, f, l, c, e)));
                ends.push(end + addend);
                i += len;
            }
            assert_eq!(i, p.len());
            (rows, ends)
        };
        let (mut shared, mut shared_relocs) = (Vec::new(), Vec::new());
        line_program(&mut shared, &mut shared_relocs, FILES, &fns, true, 1);
        let (mut apart, mut apart_relocs) = (Vec::new(), Vec::new());
        line_program(&mut apart, &mut apart_relocs, FILES, &fns, false, 1);
        // A and B share one; C starts another (its first bytes are no
        // line), which D joins.
        assert_eq!(shared_relocs.iter().map(|r| r.2).collect::<Vec<_>>(), [0, 26]);
        assert_eq!(apart_relocs.len(), 4);
        assert!(shared.len() + 2 * 11 <= apart.len(), "{} {}", shared.len(), apart.len());
        let (rows, ends) = decode_program(&shared, &shared_relocs);
        assert_eq!(ends, [26, 48]);
        assert_eq!(rows, [
            (0, 1, 7, 0, false), (4, 1, 8, 3, true), (9, 1, 9, 3, false),
            (16, 1, 20, 0, false), (18, 1, 21, 5, true),
            (29, 1, 30, 1, true),
            (40, 1, 20, 0, false), (40, 1, 40, 2, true),
        ]);
        // The same rows as one sequence per function (sorted).
        let (mut apart_rows, _) = decode_program(&apart, &apart_relocs);
        apart_rows.sort_by_key(|r| r.0);
        assert_eq!(apart_rows, rows);
    }

    /// On ELF the unit's address ranges are its functions' (each in a
    /// section of its own): one function is `low_pc` + `high_pc`, more are
    /// a `.debug_ranges` list.
    #[test]
    fn elf_units_cover_their_functions() {
        use object::{Object as _, ObjectSection as _};
        let unit = |sizes: &[u64]| {
            let mut obj = Object::new(BinaryFormat::Elf, object::Architecture::X86_64, object::Endianness::Little);
            let funcs: Vec<_> = (0..sizes.len())
                .map(|k| DebugFunc { func: forge_ir::FuncId::new(k), name: format!("f{k}"), linkage_name: format!("f{k}"), file: 0, line: 3 })
                .collect();
            let dbg = DebugInfo { producer: "p".into(), name: "u".into(), comp_dir: "/".into(), files: vec!["a.rs".into()], funcs: funcs.clone(), vars: Vec::new(), ..Default::default() };
            let fns: Vec<_> = sizes
                .iter()
                .zip(&funcs)
                .map(|(&size, func)| {
                    let sec = obj.add_section(Vec::new(), format!(".text.{}", func.name).into_bytes(), SectionKind::Text);
                    obj.append_section_data(sec, &vec![0xc3; size as usize], 16);
                    DebugRange { sym: obj.section_symbol(sec), addend: 0, size, func, linkage_name: &func.linkage_name, rows: &[], frame_base: DebugFrameBase::Cfa, slots: &[] }
                })
                .collect();
            emit(&mut obj, &dbg, &fns, &[]).unwrap();
            let bytes = obj.write().unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let abbrev = file.section_by_name(".debug_abbrev").unwrap().data().unwrap().to_vec();
            let ranges = file.section_by_name(".debug_ranges").map(|s| (s.data().unwrap().len(), s.relocations().count()));
            (abbrev, ranges)
        };
        let unit_attrs = |abbrev: &[u8]| abbrev[..abbrev.windows(2).position(|w| w == [0, 0]).unwrap()].to_vec();
        let (abbrev, ranges) = unit(&[5]);
        assert!(unit_attrs(&abbrev).ends_with(&[0x11, 0x01, 0x12, 0x06]), "{abbrev:x?}");
        assert_eq!(ranges, None);
        // Two ranges and the end of the list; a relocation for each bound.
        let (abbrev, ranges) = unit(&[5, 9]);
        assert!(unit_attrs(&abbrev).ends_with(&[0x11, 0x01, 0x55, 0x17]), "{abbrev:x?}");
        assert_eq!(ranges, Some((48, 4)));
    }

    #[test]
    fn subprograms_emit_scalar_composite_and_frame_base_variants() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

        for (arch, sp_op) in [(Architecture::X86_64, 0x57u8), (Architecture::Aarch64, 0x6fu8)] {
            let mut obj = Object::new(BinaryFormat::Elf, arch, object::Endianness::Little);
            let t0 = obj.add_section(Vec::new(), b".text.f0".to_vec(), SectionKind::Text);
            let t1 = obj.add_section(Vec::new(), b".text.f1".to_vec(), SectionKind::Text);
            let s0 = obj.section_symbol(t0);
            let s1 = obj.section_symbol(t1);
            let funcs = vec![
                DebugFunc { func: FuncId::new(0), name: "m::f0".into(), linkage_name: "f0".into(), file: 0, line: 3 },
                DebugFunc { func: FuncId::new(1), name: "m::f1".into(), linkage_name: "f1".into(), file: 0, line: 9 },
            ];
            let dbg = DebugInfo {
                producer: "forge".into(),
                name: "unit".into(),
                comp_dir: "/src".into(),
                files: vec!["lib.rs".into()],
                funcs,
                vars: vec![
                    DebugVar {
                        func: FuncId::new(0),
                        name: "n".into(),
                        type_name: "u32".into(),
                        type_size: 4,
                        type_kind: DebugTypeKind::Unsigned,
                        file: 0,
                        line: 3,
                        arg: true,
                        slot: Some(0),
                        offset: 0,
                    },
                    DebugVar {
                        func: FuncId::new(1),
                        name: "pair".into(),
                        type_name: "m::Pair".into(),
                        type_size: 24,
                        type_kind: DebugTypeKind::Composite,
                        file: 0,
                        line: 10,
                        arg: false,
                        slot: Some(0),
                        offset: 0,
                    },
                ],
                level: DebugLevel::Full,
            };
            let fns = [
                DebugRange { sym: s0, addend: 0, size: 8, func: &dbg.funcs[0], linkage_name: "", rows: &[], frame_base: DebugFrameBase::Cfa, slots: &[(0, -24)] },
                DebugRange { sym: s1, addend: 0, size: 8, func: &dbg.funcs[1], linkage_name: "", rows: &[], frame_base: DebugFrameBase::StackPointer, slots: &[(0, 16)] },
            ];
            emit(&mut obj, &dbg, &fns, &[]).unwrap();
            let bytes = obj.write().unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let info_sec = file.section_by_name(".debug_info").unwrap();
            let info = info_sec.data().unwrap();
            let strtab = file.section_by_name(".debug_str").unwrap().data().unwrap();
            let cstr_at = |off: usize| -> &str {
                let end = strtab[off..].iter().position(|&b| b == 0).unwrap();
                std::str::from_utf8(&strtab[off..off + end]).unwrap()
            };
            // Map each DW_FORM_strp relocation offset in `.debug_info` to its resolved string.
            let mut strp_at: FxHashMap<usize, &str> = FxHashMap::default();
            for (rel_off, rel) in info_sec.relocations() {
                if rel.size() == 32
                    && let object::RelocationTarget::Symbol(sym_idx) = rel.target()
                    && let Ok(sym) = file.symbol_by_index(sym_idx)
                    && sym.section_index() == Some(file.section_by_name(".debug_str").unwrap().index())
                {
                    strp_at.insert(rel_off as usize, cstr_at(rel.addend() as usize));
                }
            }
            let find_die_by_strp = |want: &str| -> usize {
                *strp_at.iter().find(|&(_, &s)| s == want).unwrap_or_else(|| panic!("missing strp `{want}`")).0
            };
            // Base type (abbrev 6) for u32 and structure type (abbrev 7) for m::Pair.
            let u32_at = find_die_by_strp("u32");
            assert_eq!(info[u32_at - 1], 6, "u32 must be DW_TAG_base_type");
            let pair_at = find_die_by_strp("m::Pair");
            assert_eq!(info[pair_at - 1], 7, "composite must be DW_TAG_structure_type");
            // Parameter "n" (abbrev 4): 4-byte strp + 4-byte ref4 + DW_OP_fbreg(-24 = 0x68).
            let n_at = find_die_by_strp("n");
            assert_eq!(info[n_at - 1], 4, "arg must use DW_TAG_formal_parameter");
            assert_eq!(info[n_at + 4 + 4..n_at + 4 + 7], [2, 0x91, 0x68]);
            // Local "pair" (abbrev 5): 4-byte strp + 4-byte ref4 + DW_OP_fbreg(+16 = 0x10).
            let p_at = find_die_by_strp("pair");
            assert_eq!(info[p_at - 1], 5, "local must use DW_TAG_variable");
            assert_eq!(info[p_at + 4 + 4..p_at + 4 + 7], [2, 0x91, 0x10]);
            // Both DW_OP_call_frame_cfa (0x9c) and target SP register frame_base are present.
            assert!(info.windows(2).any(|w| w == [1, 0x9c]), "missing DW_OP_call_frame_cfa");
            assert!(info.windows(2).any(|w| w == [1, sp_op]), "missing SP DW_AT_frame_base");
        }
    }

    #[test]
    fn debug_str_flags_dedup_and_level_layouts() {
        use object::elf::{SHF_MERGE, SHF_STRINGS};
        use object::read::elf::SectionHeader as _;
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SectionFlags};

        let dwarfdump = ["llvm-dwarfdump", "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-dwarfdump", "dwarfdump"]
            .into_iter()
            .find(|bin| std::process::Command::new(bin).arg("--version").output().is_ok_and(|o| o.status.success()));

        let build = |fmt: BinaryFormat, arch: Architecture, level: DebugLevel| -> Vec<u8> {
            let mut obj = Object::new(fmt, arch, object::Endianness::Little);
            let mut funcs = Vec::new();
            let mut vars = Vec::new();
            let shared_name = "core::ops::function::FnOnce::call_once";
            for i in 0..16 {
                let fid = FuncId::new(i);
                let name = if i % 2 == 0 { shared_name.to_string() } else { format!("my_crate::module::func_{i}") };
                let linkage_name = format!("_RNvCs1234_8my_crate6module6func_{i}");
                funcs.push(DebugFunc { func: fid, name, linkage_name, file: 0, line: 10 + i as u32 });
                vars.push(DebugVar {
                    func: fid,
                    name: "shared_arg".into(),
                    type_name: "u64".into(),
                    type_size: 8,
                    type_kind: DebugTypeKind::Unsigned,
                    file: 0,
                    line: 10 + i as u32,
                    arg: true,
                    slot: Some(0),
                    offset: 0,
                });
            }
            let dbg = DebugInfo {
                producer: "forge (rustc_codegen_forge)".into(),
                name: "my_crate".into(),
                comp_dir: "/workspace/project".into(),
                files: vec!["src/lib.rs".into()],
                funcs,
                vars,
                level,
            };
            let slots = [(0u32, -16i64)];
            let (ranges, cu_ranges): (Vec<DebugRange<'_>>, Vec<(SymbolId, i64, u64)>) = if fmt == BinaryFormat::MachO {
                let text = obj.add_section(b"__TEXT".to_vec(), b"__text".to_vec(), SectionKind::Text);
                let code = vec![0x90u8; dbg.funcs.len() * 16];
                obj.append_section_data(text, &code, 16);
                let sym = obj.section_symbol(text);
                let r = dbg
                    .funcs
                    .iter()
                    .enumerate()
                    .map(|(i, func)| DebugRange {
                        sym,
                        addend: (i * 16) as i64,
                        size: 16,
                        func,
                        linkage_name: &func.linkage_name,
                        rows: &[],
                        frame_base: DebugFrameBase::Cfa,
                        slots: &slots,
                    })
                    .collect();
                (r, vec![(sym, 0, code.len() as u64)])
            } else {
                let r = dbg
                    .funcs
                    .iter()
                    .map(|func| {
                        let sec = obj.add_section(Vec::new(), format!(".text.{}", func.linkage_name).into_bytes(), SectionKind::Text);
                        obj.append_section_data(sec, &[0xc3; 16], 16);
                        DebugRange {
                            sym: obj.section_symbol(sec),
                            addend: 0,
                            size: 16,
                            func,
                            linkage_name: &func.linkage_name,
                            rows: &[],
                            frame_base: DebugFrameBase::Cfa,
                            slots: &slots,
                        }
                    })
                    .collect();
                (r, Vec::new())
            };
            emit(&mut obj, &dbg, &ranges, &cu_ranges).unwrap();
            obj.write().unwrap()
        };

        for (fmt, arch) in [
            (BinaryFormat::Elf, Architecture::X86_64),
            (BinaryFormat::Elf, Architecture::Aarch64),
            (BinaryFormat::MachO, Architecture::X86_64),
            (BinaryFormat::MachO, Architecture::Aarch64),
        ] {
            let lt_bytes = build(fmt, arch, DebugLevel::LineTablesOnly);
            let lim_bytes = build(fmt, arch, DebugLevel::Limited);
            let full_bytes = build(fmt, arch, DebugLevel::Full);

            let parse = |bytes: &[u8]| {
                let file = object::File::parse(bytes).unwrap();
                let name = |s: &str| if fmt == BinaryFormat::MachO { format!("__debug_{s}") } else { format!(".debug_{s}") };
                let abbrev = file.section_by_name(&name("abbrev")).unwrap().data().unwrap().to_vec();
                let info = file.section_by_name(&name("info")).unwrap().data().unwrap().to_vec();
                let str_sec = file.section_by_name(&name("str")).unwrap();
                let strtab = str_sec.data().unwrap().to_vec();
                let flags = str_sec.flags();
                (abbrev, info, strtab, flags)
            };

            let (lt_abbrev, lt_info, lt_str, lt_flags) = parse(&lt_bytes);
            let (lim_abbrev, lim_info, lim_str, _) = parse(&lim_bytes);
            let (full_abbrev, full_info, full_str, _) = parse(&full_bytes);

            // ELF `.debug_str` must carry `SHF_MERGE | SHF_STRINGS` and `sh_entsize == 1`.
            if fmt == BinaryFormat::Elf {
                let want = u64::from(SHF_MERGE | SHF_STRINGS);
                assert_eq!(lt_flags, SectionFlags::Elf { sh_flags: want }, "{arch:?}: wrong .debug_str flags");
                let elf = object::read::elf::ElfFile64::<object::Endianness>::parse(&*lt_bytes).unwrap();
                let shdr = elf.section_by_name(".debug_str").unwrap().elf_section_header();
                assert_eq!(shdr.sh_entsize(elf.endian()), 1, "{arch:?}: .debug_str sh_entsize must be 1 for linker merging");
                // Verify `.debug_info` relocations into `.debug_str` use 32-bit absolute relocs and zero placeholders.
                let info_sec = elf.section_by_name(".debug_info").unwrap();
                let str_idx = elf.section_by_name(".debug_str").unwrap().index();
                let str_relocs: Vec<_> = info_sec
                    .relocations()
                    .filter(|(_, r)| {
                        matches!(r.target(), object::RelocationTarget::Symbol(si)
                            if elf.symbol_by_index(si).is_ok_and(|s| s.section_index() == Some(str_idx)))
                    })
                    .collect();
                // 3 CU strings + 16 subprogram DW_AT_name strings = 19 relocations at LineTablesOnly.
                assert_eq!(str_relocs.len(), 19, "{arch:?}: expected 19 strp relocs at LineTablesOnly");
                for (off, rel) in str_relocs {
                    assert_eq!(rel.size(), 32);
                    assert_eq!(rel.kind(), RelocationKind::Absolute);
                    let o = off as usize;
                    assert_eq!(&lt_info[o..o + 4], &[0, 0, 0, 0], "RELA placeholder must be 0");
                    assert!((rel.addend() as usize) < lt_str.len());
                }
            }

            // Repeated function/variable names deduplicate to a single copy in `.debug_str`.
            let needle = b"core::ops::function::FnOnce::call_once\0";
            assert_eq!(lt_str.windows(needle.len()).filter(|w| *w == needle).count(), 1);
            assert_eq!(full_str.windows(needle.len()).filter(|w| *w == needle).count(), 1);
            assert_eq!(full_str.windows(b"shared_arg\0".len()).filter(|w| *w == b"shared_arg\0").count(), 1);

            // LineTablesOnly drops DW_AT_linkage_name (0x6e), DW_AT_decl_file (0x3a), DW_AT_decl_line (0x3b), and vars.
            assert!(!lt_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "LineTablesOnly must omit DW_AT_linkage_name");
            assert!(!lt_abbrev.windows(2).any(|w| w == [0x3a, 0x0f]), "LineTablesOnly must omit DW_AT_decl_file");
            assert!(!lt_abbrev.windows(2).any(|w| w == [0x3b, 0x0f]), "LineTablesOnly must omit DW_AT_decl_line");
            assert!(!lt_str.windows(b"_RNvCs1234_".len()).any(|w| w == b"_RNvCs1234_"), "LineTablesOnly must not intern linkage_name");
            assert!(!lt_str.windows(b"shared_arg\0".len()).any(|w| w == b"shared_arg\0"), "LineTablesOnly must not intern vars");

            // Limited keeps DW_AT_linkage_name + decl_file/line via strp, but omits vars.
            assert!(lim_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), "Limited must keep DW_AT_linkage_name");
            assert!(lim_abbrev.windows(2).any(|w| w == [0x3a, 0x0f]), "Limited must keep DW_AT_decl_file");
            assert!(lim_abbrev.windows(2).any(|w| w == [0x3b, 0x0f]), "Limited must keep DW_AT_decl_line");
            assert!(!lim_abbrev.windows(3).any(|w| w == [4, 0x05, 0]), "Limited must omit DW_TAG_formal_parameter");
            assert!(lim_str.windows(b"_RNvCs1234_".len()).any(|w| w == b"_RNvCs1234_"));

            // Full keeps linkage_name + variables + types.
            assert!(full_abbrev.windows(2).any(|w| w == [0x6e, 0x0e]));
            assert!(full_abbrev.windows(3).any(|w| w == [4, 0x05, 0]));

            // LineTablesOnly `.debug_info` + `.debug_str` is substantially smaller than Limited/Full.
            assert!(lt_info.len() < lim_info.len(), "lt_info={} lim_info={}", lt_info.len(), lim_info.len());
            assert!(lt_info.len() + lt_str.len() < lim_info.len() + lim_str.len());
            assert!(lim_info.len() < full_info.len());

            // Verify with llvm-dwarfdump / dwarfdump when available.
            if let Some(bin) = dwarfdump {
                for (tag, bytes) in [("lt", &lt_bytes), ("lim", &lim_bytes), ("full", &full_bytes)] {
                    let p = std::env::temp_dir().join(format!("forge_dwarf_strp_{fmt:?}_{arch:?}_{tag}_{}.o", std::process::id()));
                    std::fs::write(&p, bytes).unwrap();
                    let out = std::process::Command::new(bin).args(["--verify"]).arg(&p).output().unwrap();
                    let _ = std::fs::remove_file(&p);
                    assert!(
                        out.status.success(),
                        "{bin} --verify failed for {fmt:?}/{arch:?}/{tag}:\n{}\n{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
        }
    }

    #[test]
    fn dwarf_emission_scales_linearly_for_40k_functions() {
        const NF: usize = 40_000;
        const NV: usize = 5;
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, object::Endianness::Little);
        let text = obj.add_section(Vec::new(), b".text".to_vec(), SectionKind::Text);
        let sym = obj.section_symbol(text);
        let mut funcs = Vec::with_capacity(NF);
        let mut vars = Vec::with_capacity(NF * NV);
        for i in 0..NF {
            let fid = FuncId::new(i);
            funcs.push(DebugFunc { func: fid, name: format!("f{i}"), linkage_name: format!("f{i}"), file: 0, line: 1 });
            for j in 0..NV {
                vars.push(DebugVar {
                    func: fid,
                    name: format!("v{j}"),
                    type_name: "u64".into(),
                    type_size: 8,
                    type_kind: DebugTypeKind::Unsigned,
                    file: 0,
                    line: 2 + j as u32,
                    arg: j == 0,
                    slot: Some(j as u32),
                    offset: 0,
                });
            }
        }
        let dbg = DebugInfo {
            producer: "forge".into(),
            name: "big".into(),
            comp_dir: "/".into(),
            files: vec!["a.rs".into()],
            funcs,
            vars,
            ..Default::default()
        };
        let slots: Vec<(u32, i64)> = (0..NV as u32).map(|j| (j, -16 - 8 * i64::from(j))).collect();
        let ranges: Vec<DebugRange<'_>> = dbg
            .funcs
            .iter()
            .enumerate()
            .map(|(i, func)| DebugRange {
                sym,
                addend: (i * 16) as i64,
                size: 16,
                func,
                linkage_name: &func.linkage_name,
                rows: &[],
                frame_base: DebugFrameBase::Cfa,
                slots: &slots,
            })
            .collect();
        let t0 = std::time::Instant::now();
        emit(&mut obj, &dbg, &ranges, &[(sym, 0, (NF * 16) as u64)]).unwrap();
        let elapsed = t0.elapsed();
        // O(F * V) would take many seconds; O(F + V) finishes in tens of ms.
        assert!(elapsed.as_secs_f64() < 5.0, "dwarf::emit took {elapsed:?} for {NF} funcs x {NV} vars");
    }

    #[test]
    fn line_end_compact_encodings_and_min_inst_len_4() {
        let row = |off, line| (off, pack_loc(0, line, 0));
        // 1. delta == 0 omits DW_LNS_advance_pc(0) -> ends directly with [0, 1, 1].
        let p = check(&[row(0, 1), row(16, 2)], 16);
        assert_eq!(&p[p.len() - 3..], &[0, 1, 1]);
        assert!(!p.ends_with(&[2, 0, 0, 1, 1]));

        // 2. delta == 17 (CONST_ADD_PC) with min_inst_len == 1 uses 1-byte DW_LNS_const_add_pc ([8]).
        let p = check(&[row(0, 1)], 17);
        assert_eq!(&p[p.len() - 4..], &[8, 0, 1, 1]);

        // 3. delta in 16384..=65535 with min_inst_len == 1 uses 3-byte DW_LNS_fixed_advance_pc ([9, lo, hi]).
        for delta in [16384u64, 30000, 65535] {
            let p = check(&[row(0, 1)], delta);
            let le = (delta as u16).to_le_bytes();
            assert_eq!(&p[p.len() - 6..], &[9, le[0], le[1], 0, 1, 1], "delta={delta}");
        }
        // Above 65535 falls back to DW_LNS_advance_pc.
        let p = check(&[row(0, 1)], 65536);
        assert_eq!(decode(&p), expected(FILES, 0, &[row(0, 1)], 65536));

        // 4. min_inst_len == 4 (AArch64): delta_bytes == 68 -> delta == 17 -> [8];
        //    all 4-byte aligned offsets round-trip identically and encode smaller.
        for &(delta_bytes, expect_const_add) in &[
            (0u64, false),
            (4, false),
            (68, true),
            (132, false),
            (508, false),
            (16384, false),
            (65532, false),
            (100_000, false),
        ] {
            let rows = [row(0, 10), row(12, 11), row(76, 12)];
            let size = 76 + delta_bytes;
            let mut p4 = Vec::new();
            line_sequence_with_min_inst(&mut p4, FILES, 0, rows.iter().copied(), size, 4);
            assert_eq!(decode_with_min_inst(&p4, 4), expected(FILES, 0, &rows, size), "delta_bytes={delta_bytes}");
            if expect_const_add {
                assert_eq!(&p4[p4.len() - 4..], &[8, 0, 1, 1]);
            }
            let mut p1 = Vec::new();
            line_sequence_with_min_inst(&mut p1, FILES, 0, rows.iter().copied(), size, 1);
            assert!(p4.len() <= p1.len(), "min_inst=4 ({}) should not be larger than min_inst=1 ({})", p4.len(), p1.len());
        }
    }

    #[test]
    fn aarch64_min_inst_len_4_and_fallback() {
        use object::{Object as _, ObjectSection as _};

        let emit_line = |arch: Architecture, size: u64, row_off: u32| -> (Vec<u8>, Vec<u8>) {
            let mut obj = Object::new(BinaryFormat::Elf, arch, object::Endianness::Little);
            let sec = obj.add_section(Vec::new(), b".text.f".to_vec(), SectionKind::Text);
            obj.append_section_data(sec, &vec![0; size as usize], 4);
            let sym = obj.section_symbol(sec);
            let func = DebugFunc { func: FuncId::new(0), name: "f".into(), linkage_name: "f".into(), file: 0, line: 1 };
            let dbg = DebugInfo {
                producer: "forge".into(),
                name: "u.rs".into(),
                comp_dir: "/src".into(),
                files: vec!["u.rs".into()],
                funcs: vec![func],
                vars: Vec::new(),
                level: DebugLevel::LineTablesOnly,
            };
            let rows = [(0, pack_loc(0, 2, 1)), (row_off, pack_loc(0, 3, 1)), (row_off + 68, pack_loc(0, 4, 1))];
            let range = DebugRange {
                sym,
                addend: 0,
                size,
                func: &dbg.funcs[0],
                linkage_name: &dbg.funcs[0].linkage_name,
                rows: &rows,
                frame_base: DebugFrameBase::Cfa,
                slots: &[],
            };
            emit(&mut obj, &dbg, &[range], &[]).unwrap();
            let bytes = obj.write().unwrap();
            let parsed = object::File::parse(&*bytes).unwrap();
            let line = parsed.section_by_name(".debug_line").unwrap().data().unwrap().to_vec();
            (bytes, line)
        };

        // 4-byte aligned AArch64 rows & size -> minimum_instruction_length == 4, smaller than x86-64.
        let (arm_bytes, arm_line) = emit_line(Architecture::Aarch64, 256, 36);
        let (_, x86_line) = emit_line(Architecture::X86_64, 256, 36);
        assert_eq!(arm_line[10], 4, "AArch64 aligned .debug_line must set minimum_instruction_length = 4");
        assert_eq!(x86_line[10], 1, "x86-64 .debug_line must keep minimum_instruction_length = 1");
        assert!(arm_line.len() < x86_line.len(), "arm={} x86={}", arm_line.len(), x86_line.len());

        // Non-multiple-of-4 size or row offset falls back safely to minimum_instruction_length == 1.
        let (_, bad_size_line) = emit_line(Architecture::Aarch64, 258, 36);
        assert_eq!(bad_size_line[10], 1);
        let (_, bad_off_line) = emit_line(Architecture::Aarch64, 256, 37);
        assert_eq!(bad_off_line[10], 1);

        // Verify with llvm-dwarfdump when available.
        if let Ok(out) = std::process::Command::new("llvm-dwarfdump").arg("--version").output()
            && out.status.success()
        {
            let p = std::env::temp_dir().join(format!("forge_arm64_min_inst4_{}.o", std::process::id()));
            std::fs::write(&p, &arm_bytes).unwrap();
            let out = std::process::Command::new("llvm-dwarfdump").args(["--verify"]).arg(&p).output().unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(out.status.success(), "llvm-dwarfdump --verify failed: {}", String::from_utf8_lossy(&out.stderr));
        }
    }
}
