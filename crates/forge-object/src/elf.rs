//! ELF64 relocatable objects (AArch64 and x86-64 Linux) on top of the
//! `object` crate.
//!
//! * Functions and data objects normally get their own sections
//!   (`.text.<name>`, `.rodata.<name>`, ...), so `--gc-sections` drops what
//!   the link does not reach. With `-Zfunction-sections=no` they share one
//!   section per kind (`.text`, `.rodata`, ...), as with LLVM. Data objects
//!   with the same `#[link_section]` name share that section instead.
//!   `Weak` definitions are weak symbols
//!   without a COMDAT group (the
//!   `object` crate leaves relocation sections out of groups, which GNU ld
//!   rejects): the linker binds every reference to one copy and garbage
//!   collection drops the sections of the others.
//! * The constants x86-64 code reads are in `.rodata.cst4` to
//!   `.rodata.cst64`, mergeable by the linker, or in `.rodata.<name>` (see
//!   `constants.rs`).
//! * Symbols carry no prefix. `Import` declarations only become undefined
//!   symbols when a relocation refers to them (`symbols.rs`).
//! * Unwind information is `.eh_frame` (see [`eh_frame`]). Functions with
//!   landing pads (`panic=unwind`) get their LSDA in
//!   `.gcc_except_table.<name>` and a CIE that names the personality routine.
//! * `.note.GNU-stack` marks the stack non-executable.

use std::borrow::Cow;

use forge_codegen::{Arch, CompiledFunction, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::write::{Object, Relocation, SectionId, StandardSection, Symbol, SymbolId, SymbolSection, WritableBuffer};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf,
};

use crate::symbols::Symbols;
use crate::fold::{ANON_DATA_PREFIX, data_rep_align, fold_identical_tagged, func_rep_props, is_anon_const};
use crate::{ObjectError, ObjectOptions};

/// ELF section type for the address-significance table read by `lld --icf=safe`.
const SHT_LLVM_ADDRSIG: u32 = 0x6fff_4c03;

fn scope_of(l: Linkage) -> (SymbolScope, bool) {
    match l {
        Linkage::Export | Linkage::Import => (SymbolScope::Dynamic, false),
        Linkage::Hidden => (SymbolScope::Linkage, false),
        Linkage::Local => (SymbolScope::Compilation, false),
        Linkage::Weak | Linkage::WeakImport => (SymbolScope::Dynamic, true),
    }
}

/// The section type the linker and loader expect of a `.note*` section or
/// the `.init_array` family, as LLVM gives it.
fn elf_array_type(name: &str) -> Option<u32> {
    let is = |base: &str| name == base || name.strip_prefix(base).is_some_and(|rest| rest.starts_with('.'));
    if name.starts_with(".note") {
        Some(elf::SHT_NOTE)
    } else if is(".init_array") {
        Some(elf::SHT_INIT_ARRAY)
    } else if is(".fini_array") {
        Some(elf::SHT_FINI_ARRAY)
    } else if is(".preinit_array") {
        Some(elf::SHT_PREINIT_ARRAY)
    } else {
        None
    }
}

struct ElfBuilt<'a> {
    obj: Object<'a>,
    addrsig_syms: rustc_hash::FxHashSet<SymbolId>,
    all_syms: rustc_hash::FxHashSet<SymbolId>,
    dwarf_local_syms: usize,
}

fn build<'a>(
    triple: &Triple,
    decls: &'a ModuleDecls,
    funcs: &'a [(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<ElfBuilt<'a>, ObjectError> {
    let x86 = match triple.arch {
        Arch::Aarch64 => false,
        Arch::X86_64 => true,
        #[allow(unreachable_patterns)]
        _ => return Err(ObjectError(format!("ELF for {:?} is not supported yet", triple.arch))),
    };
    let arch = if x86 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let min_func_align = crate::min_func_align(arch);
    let abs64 = if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 };
    let mut obj = Object::new(BinaryFormat::Elf, arch, Endianness::Little);
    // `SHF_GNU_RETAIN` (set on a `#[used]` static below) is a GNU extension:
    // GNU ld only honors OS-specific section flags of an object that declares
    // the GNU ABI, as GCC's objects do, and otherwise drops the section.
    if decls.datas.iter().any(|d| d.used) {
        obj.flags = object::FileFlags::Elf { os_abi: elf::ELFOSABI_GNU, abi_version: 0, e_flags: 0 };
    }
    let mut syms = Symbols::new(decls, SymbolScope::Unknown);
    let mut all_syms: rustc_hash::FxHashSet<SymbolId> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(funcs.len() + decls.datas.len(), Default::default());

    // Fold identical functions regardless of alignment or hot/cold placement,
    // keeping each representative at the max alignment of its class and hot
    // whenever any member is hot (so cold copies share the already-hot body
    // instead of duplicating machine code and `.eh_frame` FDEs).
    let (fcanon, dcanon) = fold_identical_tagged(decls, funcs, opts.fold_identical, opts.keep_functions, &[], &[]);
    let (rep_func_align, rep_cold) = func_rep_props(funcs, &fcanon);
    let rep_data_align = data_rep_align(decls, &dcanon);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);
    // The linker keeps the local symbols of each object together, after its
    // `STT_FILE` symbol. When several objects have a local `f` (one copy per
    // codegen unit), BOLT needs it to find which one `f.cold.N` is from.
    if local_names.has_split() {
        all_syms.insert(obj.add_file_symbol(b"forge".to_vec()));
    }
    // The suffix of a per-symbol section name (`.text.<name>`); empty names
    // the section after its kind alone (`.text`).
    // Without function sections every symbol of a kind shares one section,
    // so the suffix is never used (see `ObjectOptions::function_sections`).
    let split = opts.function_sections;
    let unique = |name: &[u8]| -> Vec<u8> {
        if !split || opts.no_unique_section_names { Vec::new() } else { name.to_vec() }
    };

    // Functions: one section each (`.text.<name>` for hot, `.text.unlikely.<name>`
    // for cold) so `--gc-sections` and `lld --icf` operate per function.
    let mut func_sec: Vec<SectionId> = Vec::with_capacity(funcs.len());
    // Start of each function in its section (0: a section of its own).
    let mut func_off: Vec<u64> = Vec::with_capacity(funcs.len());
    let (mut text, mut cold_text): (Option<SectionId>, Option<SectionId>) = (None, None);
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if syms.funcs[id.index()].is_some() {
            return Err(ObjectError(format!("function {} compiled twice", d.name)));
        }
        let rep = fcanon[k] as usize;
        if rep != k && d.linkage == Linkage::Local {
            // A reference to a private function must not become a reference
            // to a global symbol another shared object can interpose at load
            // time (calls to an exported function go through the PLT). When
            // the representative is exported, keep a local symbol at the same
            // address, as the linker's ICF does; otherwise the
            // representative's symbol is private too and can be reused.
            if decls.func(funcs[rep].0).linkage == Linkage::Export {
                let raw_name = crate::parse_symbol_name(local_names.name(*id, d)).0;
                let sym = obj.add_symbol(Symbol {
                    name: raw_name.as_bytes().to_vec(),
                    value: 0,
                    size: 0,
                    kind: SymbolKind::Text,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Undefined,
                    flags: SymbolFlags::None,
                });
                all_syms.insert(sym);
                syms.funcs[id.index()] = Some(sym);
                obj.set_symbol_data(sym, func_sec[rep], func_off[rep], cf.code.len() as u64);
                func_sec.push(func_sec[rep]);
                func_off.push(func_off[rep]);
                continue;
            }
            // Folded: references go to the representative.
            syms.funcs[id.index()] = syms.funcs[funcs[rep].0.index()];
            func_sec.push(func_sec[rep]);
            func_off.push(func_off[rep]);
            continue;
        }
        let (scope, weak) = scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(local_names.name(*id, d)).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        all_syms.insert(sym);
        syms.funcs[id.index()] = Some(sym);
        if rep != k {
            // Folded: an alias of the representative.
            obj.set_symbol_data(sym, func_sec[rep], func_off[rep], cf.code.len() as u64);
            func_sec.push(func_sec[rep]);
            func_off.push(func_off[rep]);
            continue;
        }
        let align = u64::from(rep_func_align[k].max(min_func_align));
        let (sec, off) = if split {
            let sec = if rep_cold[k] {
                let mut name = b".text.unlikely.".to_vec();
                name.extend_from_slice(&unique(crate::parse_symbol_name(&d.name).0.as_bytes()));
                let sec = obj.add_section(Vec::new(), name, SectionKind::Text);
                obj.section_mut(sec).flags = object::SectionFlags::Elf {
                    sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
                };
                sec
            } else {
                obj.add_subsection(StandardSection::Text, &unique(crate::parse_symbol_name(&d.name).0.as_bytes()))
            };
            obj.set_section_data(sec, cf.code.as_slice(), align);
            (sec, 0)
        } else {
            // One `.text` (`.text.unlikely.` for cold code), as LLVM lays out
            // a module without function sections: functions follow each
            // other, each aligned, and symbols point into the section.
            let sec = if rep_cold[k] {
                *cold_text.get_or_insert_with(|| {
                    let sec = obj.add_section(Vec::new(), b".text.unlikely.".to_vec(), SectionKind::Text);
                    obj.section_mut(sec).flags = object::SectionFlags::Elf {
                        sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
                    };
                    sec
                })
            } else {
                *text.get_or_insert_with(|| obj.section_id(StandardSection::Text))
            };
            if x86 {
                crate::pad_x86_text(&mut obj, sec, align);
            }
            (sec, obj.append_section_data(sec, cf.code.as_slice(), align))
        };
        obj.set_symbol_data(sym, sec, off, cf.code.len() as u64);
        if !cf.jump_tables.is_empty() {
            let ro = if split {
                obj.add_subsection(StandardSection::ReadOnlyData, &unique(crate::parse_symbol_name(&d.name).0.as_bytes()))
            } else {
                obj.section_id(StandardSection::ReadOnlyData)
            };
            // Section symbols keep references local even for interposable
            // functions. The two directions also keep section GC paired.
            let code = obj.section_symbol(sec);
            let tables = obj.section_symbol(ro);
            all_syms.insert(code);
            all_syms.insert(tables);
            let flags = RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 };
            for table in &cf.jump_tables {
                let base = obj.append_section_data(ro, &vec![0; 4 * table.targets.len()], 4);
                // The LEA's RIP is just past its four-byte field.
                obj.add_relocation(sec, Relocation {
                    offset: off + u64::from(table.lea), symbol: tables, addend: base as i64 - 4, flags,
                }).map_err(|e| ObjectError(e.to_string()))?;
                for (i, &target) in table.targets.iter().enumerate() {
                    // PC32 subtracts the entry address, not the table base:
                    // cancel the entry's offset so every word is BB - base.
                    let delta = 4 * i as u64;
                    obj.add_relocation(ro, Relocation {
                        offset: base + delta, symbol: code, addend: (off + u64::from(target) + delta) as i64, flags,
                    }).map_err(|e| ObjectError(e.to_string()))?;
                }
            }
        }
        func_sec.push(sec);
        func_off.push(off);
    }

    // Data objects: one section each, except those a `#[link_section]` puts
    // in a section of its name.
    let mut data_sec: Vec<Option<SectionId>> = vec![None; decls.datas.len()];
    let mut data_base: Vec<u64> = vec![0; decls.datas.len()];
    // Data named by its section symbol (an anonymous allocation in a shared
    // section): references to it add `data_base` to their addend.
    let mut section_symbol_data: Vec<bool> = vec![false; decls.datas.len()];
    let mut section_writable: rustc_hash::FxHashMap<&str, bool> = Default::default();
    let mut section_used: rustc_hash::FxHashMap<&str, bool> = Default::default();
    for d in decls.datas.iter().filter(|d| d.linkage.is_definition()) {
        if let Some(name) = d.section.as_deref() {
            let writable = matches!(d.kind, DataKind::Writable | DataKind::Zeroed) || !d.relocs.is_empty();
            *section_writable.entry(name).or_insert(false) |= writable;
            *section_used.entry(name).or_insert(false) |= d.used;
        }
    }
    let mut alias_targets: rustc_hash::FxHashSet<usize> = Default::default();
    for alias in &decls.data_aliases {
        alias_targets.insert(dcanon[alias.target.index()] as usize);
    }
    let mut order: Vec<usize> = (0..decls.datas.len()).collect();
    if !split {
        // Without `-Zfunction-sections`, pack `.rodata` constants in descending
        // alignment order to eliminate inter-constant alignment padding.
        order.sort_by_key(|&i| {
            let d = &decls.datas[i];
            let is_rodata = d.section.is_none()
                && d.kind == DataKind::ReadOnly
                && (d.relocs.is_empty() || opts.static_reloc);
            std::cmp::Reverse(if is_rodata { rep_data_align[i].max(1) } else { u32::MAX })
        });
    }
    let mut rodata_str1_1: Option<SectionId> = None;
    let mut rodata_cst: [Option<SectionId>; 4] = [None; 4]; // 4, 8, 16, 32
    let mut lc_counter = 0usize;
    let mut named_secs: rustc_hash::FxHashMap<&str, SectionId> = Default::default();
    for i in order {
        let d = &decls.datas[i];
        if !d.linkage.is_definition() || dcanon[i] != i as u32 {
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let align = rep_data_align[i].max(1) as u64;
        // Route relocation-free, non-`#[used]` anonymous constants into
        // `SHF_MERGE` sections (`.rodata.str1.1` / `.rodata.cst{4,8,16,32}`)
        // referenced via stripped local `.LC<idx>` symbols (never `STT_SECTION`,
        // so `R_X86_64_PC32` `-4` and one-past-end addends stay sound).
        if is_anon_const(d) && d.relocs.is_empty() && !d.used && !alias_targets.contains(&i) {
            let bytes = d.bytes.as_slice();
            let str_eligible = align == 1
                && !bytes.is_empty()
                && bytes.last() == Some(&0)
                && !bytes[..bytes.len() - 1].contains(&0);
            if str_eligible {
                let sec = *rodata_str1_1.get_or_insert_with(|| {
                    obj.add_section(Vec::new(), b".rodata.str1.1".to_vec(), SectionKind::ReadOnlyString)
                });
                let entry_off = obj.append_section_data(sec, bytes, 1);
                let entry_size = bytes.len() as u64;
                let sym = obj.add_symbol(Symbol {
                    name: format!(".LC{lc_counter}").into_bytes(),
                    value: entry_off,
                    size: entry_size,
                    kind: SymbolKind::Data,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Section(sec),
                    flags: SymbolFlags::None,
                });
                lc_counter += 1;
                all_syms.insert(sym);
                syms.datas[i] = Some(sym);
                data_base[i] = entry_off;
                section_symbol_data[i] = false;
                data_sec[i] = Some(sec);
                continue;
            }
            let cst_slot = match bytes.len() {
                4 => Some((0usize, 4u64, &b".rodata.cst4"[..])),
                8 => Some((1, 8, &b".rodata.cst8"[..])),
                16 => Some((2, 16, &b".rodata.cst16"[..])),
                32 => Some((3, 32, &b".rodata.cst32"[..])),
                _ => None,
            }
            .filter(|&(_, e, _)| align == e);
            if let Some((slot, e, name)) = cst_slot {
                let sec = *rodata_cst[slot].get_or_insert_with(|| {
                    let sec = obj.add_section(Vec::new(), name.to_vec(), SectionKind::ReadOnlyData);
                    obj.section_mut(sec).flags = object::SectionFlags::Elf {
                        sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_MERGE),
                    };
                    sec
                });
                let entry_off = obj.append_section_data(sec, bytes, e);
                let sym = obj.add_symbol(Symbol {
                    name: format!(".LC{lc_counter}").into_bytes(),
                    value: entry_off,
                    size: e,
                    kind: SymbolKind::Data,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Section(sec),
                    flags: SymbolFlags::None,
                });
                lc_counter += 1;
                all_syms.insert(sym);
                syms.datas[i] = Some(sym);
                data_base[i] = entry_off;
                section_symbol_data[i] = false;
                data_sec[i] = Some(sec);
                continue;
            }
        }
        // An anonymous allocation has no symbol of its own (it would end up
        // in the linked symbol table): it is the start of its section.
        if d.linkage == Linkage::Local
            && d.section.is_none()
            && d.name.starts_with(ANON_DATA_PREFIX)
            && matches!(d.kind, DataKind::ReadOnly | DataKind::Writable)
            && !d.bytes.is_empty()
        {
            let std = match d.kind {
                DataKind::ReadOnly if d.relocs.is_empty() || opts.static_reloc => StandardSection::ReadOnlyData,
                DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
                _ => StandardSection::Data,
            };
            let sec = if split { obj.add_subsection(std, &unique(d.name.as_bytes())) } else { obj.section_id(std) };
            data_base[i] = if split {
                obj.set_section_data(sec, d.bytes.as_slice(), align);
                0
            } else {
                obj.append_section_data(sec, d.bytes.as_slice(), align)
            };
            let sec_sym = obj.section_symbol(sec);
            all_syms.insert(sec_sym);
            syms.datas[i] = Some(sec_sym);
            section_symbol_data[i] = true;
            data_sec[i] = Some(sec);
            continue;
        }
        let (scope, weak) = scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(&d.name).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        all_syms.insert(sym);
        syms.datas[i] = Some(sym);
        if let Some(name) = d.section.as_deref() {
            if tls {
                return Err(ObjectError(format!("link_section \"{name}\" on `{}`: not supported on a thread-local static", d.name)));
            }
            if d.kind.is_macho_initializer() {
                return Err(ObjectError(format!("link_section \"{name}\" on `{}`: Mach-O initializers require a Mach-O target", d.name)));
            }
            if name.is_empty() {
                return Err(ObjectError(format!("link_section \"\" on `{}`: empty section name", d.name)));
            }
            let sec = *named_secs.entry(name).or_insert_with(|| {
                let writable = section_writable.get(name).copied().unwrap_or(false);
                let kind = match elf_array_type(name) {
                    Some(sh_type) => SectionKind::Elf(sh_type),
                    None if writable => SectionKind::Data,
                    None => SectionKind::ReadOnlyData,
                };
                let sec = obj.add_section(Vec::new(), name.as_bytes().to_vec(), kind);
                let mut sh_flags = u64::from(elf::SHF_ALLOC);
                if writable {
                    sh_flags |= u64::from(elf::SHF_WRITE);
                }
                if section_used.get(name).copied().unwrap_or(false) {
                    sh_flags |= u64::from(elf::SHF_GNU_RETAIN);
                }
                obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags };
                sec
            });
            data_base[i] = obj.add_symbol_data(sym, sec, d.bytes.as_slice(), align);
            data_sec[i] = Some(sec);
            continue;
        }
        let all_zero = d.relocs.is_empty() && d.bytes.iter().all(|&b| b == 0);
        let std = match d.kind {
            DataKind::ReadOnly if d.relocs.is_empty() || opts.static_reloc => StandardSection::ReadOnlyData,
            DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => return Err(ObjectError("Mach-O initializers require a Mach-O target".into())),
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let sec = if split { obj.add_subsection(std, &unique(raw_name.as_bytes())) } else { obj.section_id(std) };
        if matches!(std, StandardSection::UninitializedData | StandardSection::UninitializedTls) {
            obj.add_symbol_bss(sym, sec, d.bytes.len() as u64, align);
        } else if split {
            obj.set_section_data(sec, d.bytes.as_slice(), align);
            obj.set_symbol_data(sym, sec, 0, d.bytes.len() as u64);
        } else {
            data_base[i] = obj.add_symbol_data(sym, sec, d.bytes.as_slice(), align);
        }
        if d.used {
            let object::SectionFlags::Elf { sh_flags } = obj.section_flags_mut(sec) else { unreachable!() };
            *sh_flags |= u64::from(elf::SHF_GNU_RETAIN);
        }
        data_sec[i] = Some(sec);
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if !d.linkage.is_definition() || dcanon[i] == i as u32 {
            continue;
        }
        // Folded: references go to the representative.
        let rep = dcanon[i] as usize;
        syms.datas[i] = syms.datas[rep];
        data_base[i] = data_base[rep];
        section_symbol_data[i] = section_symbol_data[rep];
    }

    // Data symbol aliases (e.g. externally implementable statics).
    for alias in &decls.data_aliases {
        let target_idx = dcanon[alias.target.index()] as usize;
        let Some(sec) = data_sec[target_idx] else {
            return Err(ObjectError(format!(
                "data alias `{}` targets undefined data `{}`",
                alias.name, decls.datas[target_idx].name
            )));
        };
        let target = &decls.datas[target_idx];
        let tls = target.kind == DataKind::ThreadLocal;
        let (scope, weak) = scope_of(alias.linkage);
        let raw_name = crate::parse_symbol_name(&alias.name).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: data_base[target_idx],
            size: target.bytes.len() as u64,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Section(sec),
            flags: SymbolFlags::None,
        });
        all_syms.insert(sym);
        if let Some(import_id) = decls.data_by_name(&alias.name)
            && !decls.datas[import_id.index()].linkage.is_definition()
        {
            syms.datas[import_id.index()] = Some(sym);
        }
    }

    // The constants of the code. A relocation to a mergeable section must
    // name a symbol in it: a linker finds the merged entry from the symbol's
    // value, and from the addend, which here includes the -4 of the
    // displacement, for a section symbol. Linkers leave `.L` symbols of
    // mergeable sections out of the linked symbol table.
    let constants = crate::constants::collect(funcs, &fcanon);
    let mut merge_sec: [Option<SectionId>; 7] = [None; 7];
    merge_sec[2..6].copy_from_slice(&rodata_cst);
    let mut constant_at: Vec<(SymbolId, i64)> = Vec::with_capacity(constants.entries.len());
    for (n, c) in constants.entries.iter().enumerate() {
        let at = if let Some(size) = c.literal_size() {
            let sec = *merge_sec[size.trailing_zeros() as usize].get_or_insert_with(|| {
                let sec = obj.add_section(Vec::new(), format!(".rodata.cst{size}").into_bytes(), SectionKind::ReadOnlyData);
                // `set_merge_entsize` adds the entry size.
                obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_MERGE) };
                sec
            });
            let value = obj.append_section_data(sec, c.bytes, size);
            let sym = obj.add_symbol(Symbol {
                name: format!(".LCPI{n}").into_bytes(),
                value,
                size: 0,
                kind: SymbolKind::Label,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Section(sec),
                flags: SymbolFlags::None,
            });
            (sym, 0)
        } else {
            let sec = if split {
                let owner = &decls.func(funcs[c.owner].0).name;
                obj.add_subsection(StandardSection::ReadOnlyData, &unique(crate::parse_symbol_name(owner).0.as_bytes()))
            } else {
                obj.section_id(StandardSection::ReadOnlyData)
            };
            let off = obj.append_section_data(sec, c.bytes, u64::from(c.align));
            (obj.section_symbol(sec), off as i64)
        };
        all_syms.insert(at.0);
        constant_at.push(at);
    }
    for &(k, at, n, trail) in &constants.refs {
        let (symbol, off) = constant_at[n];
        obj.add_relocation(
            func_sec[k],
            Relocation {
                offset: func_off[k] + u64::from(at),
                symbol,
                addend: off - 4 - i64::from(trail),
                flags: RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 },
            },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
    }

    // Symbols whose address is observed by non-call code relocations or
    // data relocations (for `.llvm_addrsig`, consumed by `lld --icf=safe`).
    let mut addrsig_syms: rustc_hash::FxHashSet<SymbolId> = Default::default();

    // Code relocations.
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        for r in &cf.relocs {
            let at = r.offset as usize;
            let word = cf.code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
            let (r_type, addend) = if x86 {
                // The 32-bit fields end their instruction: the value is
                // relative to the address after the field.
                (x86_64_reloc(r.kind, &cf.code, at), if matches!(r.kind, RelocKind::Abs64 | RelocKind::X86TpOff32) { r.addend } else { r.addend - 4 })
            } else {
                (aarch64_reloc(r.kind, word), r.addend)
            };
            let r_type = r_type
                .ok_or_else(|| ObjectError(format!("{}: relocation {:?} on {word:#010x} has no ELF form", decls.func(*id).name, r.kind)))?;
            let symbol = syms.target(&mut obj, r.target);
            all_syms.insert(symbol);
            // A data object named by its section symbol moves with the offset
            // it has in the shared section.
            let addend = match r.target {
                RelocTarget::Data(d) if section_symbol_data[d.index()] => addend.wrapping_add(data_base[d.index()] as i64),
                _ => addend,
            };
            // Calls and tail calls do not take the callee's address, direct or
            // through its GOT slot. A load of the GOT slot does.
            let call = match r.kind {
                RelocKind::X86CallPc32 | RelocKind::Arm64Call26 => true,
                RelocKind::X86GotPcRel32 => x86 && x86_64_got_call(&cf.code, at),
                _ => false,
            };
            let target_anon_const = matches!(r.target, RelocTarget::Data(t) if is_anon_const(&decls.datas[t.index()]));
            if !call && !target_anon_const {
                addrsig_syms.insert(symbol);
            }
            obj.add_relocation(
                func_sec[k],
                Relocation { offset: func_off[k] + r.offset as u64, symbol, addend, flags: RelocationFlags::Elf { r_type } },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations.
    for (i, d) in decls.datas.iter().enumerate() {
        let Some(sec) = data_sec[i] else { continue };
        let anon_const = is_anon_const(d);
        for r in &d.relocs {
            let (symbol, addend) = match r.target {
                IrSymbol::Func(f) => (syms.func(&mut obj, f), r.addend),
                IrSymbol::Data(t) => {
                    let base = if section_symbol_data[t.index()] { data_base[t.index()] } else { 0 };
                    (syms.data(&mut obj, t), r.addend.wrapping_add(base as i64))
                }
            };
            all_syms.insert(symbol);
            // Non-anonymous data (user statics, `.init_array`, etc.) makes
            // every referenced symbol address-significant. Anonymous read-only
            // allocations (`__forge_alloc.*`, which include Rust vtables and
            // promoted constants) keep referenced non-anonymous statics unique,
            // while leaving vtable function targets foldable (matching rustc's
            // `unnamed_addr` on Rust functions).
            let target_anon_const = matches!(r.target, IrSymbol::Data(t) if is_anon_const(&decls.datas[t.index()]));
            if (!anon_const || matches!(r.target, IrSymbol::Data(_))) && !target_anon_const {
                addrsig_syms.insert(symbol);
            }
            obj.add_relocation(
                sec,
                Relocation {
                    offset: data_base[i] + r.offset as u64,
                    symbol,
                    addend,
                    flags: RelocationFlags::Elf { r_type: abs64 },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    if opts.unwind_info && !funcs.is_empty() {
        eh_frame(&mut obj, decls, &mut syms, &mut all_syms, funcs, &func_sec, &func_off, &fcanon, x86, split && !opts.no_unique_section_names)?;
    }

    let mut dwarf_local_syms = 0usize;
    if let Some(dbg) = &decls.debug {
        let mut at: rustc_hash::FxHashMap<forge_ir::FuncId, usize> =
            rustc_hash::FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
        for (k, (id, _)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32 {
                at.insert(*id, k);
            }
        }
        let mut cu_ranges: Vec<(SymbolId, i64, u64)> = Vec::new();
        let ranges: Vec<_> = if !split {
            let mut dbg_text: Option<SymbolId> = None;
            let mut dbg_cold: Option<SymbolId> = None;
            let mut hot_bounds: Option<(i64, i64)> = None;
            let mut cold_bounds: Option<(i64, i64)> = None;
            let ranges = dbg
                .funcs
                .iter()
                .filter_map(|f| {
                    let k = *at.get(&f.func)?;
                    let sec = func_sec[k];
                    let off = func_off[k] as i64;
                    let size = funcs[k].1.code.len() as u64;
                    let hi = off + size as i64;
                    let sym = if Some(sec) == cold_text {
                        cold_bounds = Some(match cold_bounds {
                            Some((cur_lo, cur_hi)) => (cur_lo.min(off), cur_hi.max(hi)),
                            None => (off, hi),
                        });
                        *dbg_cold.get_or_insert_with(|| {
                            let s = obj.section_symbol(sec);
                            all_syms.insert(s);
                            s
                        })
                    } else if Some(sec) == text {
                        hot_bounds = Some(match hot_bounds {
                            Some((cur_lo, cur_hi)) => (cur_lo.min(off), cur_hi.max(hi)),
                            None => (off, hi),
                        });
                        *dbg_text.get_or_insert_with(|| {
                            let s = obj.section_symbol(sec);
                            all_syms.insert(s);
                            s
                        })
                    } else {
                        syms.funcs[f.func.index()]?
                    };
                    Some(crate::dwarf::DebugRange {
                        sym,
                        addend: off,
                        size,
                        func: f,
                        linkage_name: local_names.renamed(f.func).unwrap_or(&f.linkage_name),
                        rows: &funcs[k].1.lines,
                        frame_base: funcs[k].1.debug_frame_base,
                        slots: &funcs[k].1.debug_slots,
                    })
                })
                .collect();
            if let (Some(sym), Some((lo, hi))) = (dbg_text, hot_bounds) {
                cu_ranges.push((sym, lo, (hi - lo) as u64));
            }
            if let (Some(sym), Some((lo, hi))) = (dbg_cold, cold_bounds) {
                cu_ranges.push((sym, lo, (hi - lo) as u64));
            }
            ranges
        } else {
            dbg.funcs
                .iter()
                .filter_map(|f| {
                    let k = *at.get(&f.func)?;
                    let sym = syms.funcs[f.func.index()]?;
                    Some(crate::dwarf::DebugRange {
                        sym,
                        addend: 0,
                        size: funcs[k].1.code.len() as u64,
                        func: f,
                        linkage_name: local_names.renamed(f.func).unwrap_or(&f.linkage_name),
                        rows: &funcs[k].1.lines,
                        frame_base: funcs[k].1.debug_frame_base,
                        slots: &funcs[k].1.debug_slots,
                    })
                })
                .collect()
        };
        dwarf_local_syms = crate::dwarf::emit(&mut obj, dbg, &ranges, &cu_ranges)?;
    }

    // Non-executable stack.
    obj.add_section(Vec::new(), b".note.GNU-stack".to_vec(), SectionKind::Other);

    // Address-significance table for `lld --icf=safe`: `object::write` sets
    // `sh_link: 0` on custom sections and reorders local/global symbols during
    // `write()`, so we emit the section header here and patch `sh_link` plus
    // exact finalized ULEB128 `.symtab` indices right after `obj.write()`.
    let addrsig_sec = obj.add_section(Vec::new(), b".llvm_addrsig".to_vec(), SectionKind::Elf(SHT_LLVM_ADDRSIG));
    obj.section_mut(addrsig_sec).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_EXCLUDE) };

    Ok(ElfBuilt { obj, addrsig_syms, all_syms, dwarf_local_syms })
}

pub(crate) fn write(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let built = build(triple, decls, funcs, opts)?;
    let mut wanted_addrsig: rustc_hash::FxHashSet<(&[u8], u8, bool)> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(built.addrsig_syms.len(), Default::default());
    for &sym_id in &built.addrsig_syms {
        let sym = built.obj.symbol(sym_id);
        if matches!(sym.kind, SymbolKind::Section | SymbolKind::File) || sym.name.is_empty() {
            continue;
        }
        if let SymbolFlags::Elf { st_info, .. } = built.obj.symbol_flags(sym) {
            wanted_addrsig.insert((sym.name.as_slice(), st_info, sym.is_undefined()));
        }
    }

    let mut bytes = built.obj.write().map_err(|e| ObjectError(e.to_string()))?;
    populate_addrsig(&mut bytes, &wanted_addrsig)?;
    Ok(bytes)
}

pub(crate) fn write_to<W: std::io::Write>(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
    writer: &mut W,
) -> Result<(), ObjectError> {
    let built = build(triple, decls, funcs, opts)?;
    let (payload, predicted_num_local, predicted_num_total) =
        compute_addrsig_payload(&built.obj, &built.addrsig_syms, built.all_syms, built.dwarf_local_syms)?;
    let mut stream = ElfAddrsigStream::new(writer, payload, predicted_num_local, predicted_num_total);
    built.obj.emit(&mut stream).map_err(|e| ObjectError(e.to_string()))?;
    stream.finish()
}

/// Computes the ULEB128 `.llvm_addrsig` payload and expected `.symtab` counts
/// directly from `obj` in `object::write`'s exact local-then-global symbol
/// order so [`ElfAddrsigStream`] can stream section data without buffering
/// the entire ELF object in memory.
fn compute_addrsig_payload(
    obj: &Object<'_>,
    addrsig_syms: &rustc_hash::FxHashSet<SymbolId>,
    all_syms: rustc_hash::FxHashSet<SymbolId>,
    dwarf_local_syms: usize,
) -> Result<(Vec<u8>, u32, u64), ObjectError> {
    let mut sorted_syms: Vec<SymbolId> = all_syms.into_iter().collect();
    sorted_syms.sort_unstable();

    let mut wanted: rustc_hash::FxHashSet<(&[u8], u8, bool)> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(addrsig_syms.len(), Default::default());
    for &sym_id in addrsig_syms {
        let sym = obj.symbol(sym_id);
        if matches!(sym.kind, SymbolKind::Section | SymbolKind::File) || sym.name.is_empty() {
            continue;
        }
        if let SymbolFlags::Elf { st_info, .. } = obj.symbol_flags(sym) {
            wanted.insert((sym.name.as_slice(), st_info, sym.is_undefined()));
        }
    }

    let mut payload = Vec::new();
    let mut matched: rustc_hash::FxHashSet<(&[u8], u8, bool)> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(wanted.len(), Default::default());
    // Index 0 is the ELF null symbol. All local symbols follow in insertion
    // order (including `dwarf::emit`'s section symbols appended at the end of
    // the local range), then all non-local symbols in insertion order.
    let mut sym_idx: u64 = 0;
    for &sym_id in &sorted_syms {
        let sym = obj.symbol(sym_id);
        if !sym.is_local() {
            continue;
        }
        sym_idx += 1;
        if !wanted.is_empty()
            && !sym.name.is_empty()
            && !matches!(sym.kind, SymbolKind::Section | SymbolKind::File)
            && let SymbolFlags::Elf { st_info, .. } = obj.symbol_flags(sym)
            && !matches!(st_info & 0x0f, elf::STT_SECTION | elf::STT_FILE)
        {
            let key = (sym.name.as_slice(), st_info, sym.is_undefined());
            if wanted.contains(&key) {
                uleb(&mut payload, sym_idx);
                matched.insert(key);
            }
        }
    }
    sym_idx += dwarf_local_syms as u64;
    let predicted_num_local = u32::try_from(sym_idx + 1)
        .map_err(|_| ObjectError("ELF64 local symbol count overflow".into()))?;
    for &sym_id in &sorted_syms {
        let sym = obj.symbol(sym_id);
        if sym.is_local() {
            continue;
        }
        sym_idx += 1;
        if !wanted.is_empty()
            && !sym.name.is_empty()
            && !matches!(sym.kind, SymbolKind::Section | SymbolKind::File)
            && let SymbolFlags::Elf { st_info, .. } = obj.symbol_flags(sym)
            && !matches!(st_info & 0x0f, elf::STT_SECTION | elf::STT_FILE)
        {
            let key = (sym.name.as_slice(), st_info, sym.is_undefined());
            if wanted.contains(&key) {
                uleb(&mut payload, sym_idx);
                matched.insert(key);
            }
        }
    }
    if matched.len() != wanted.len() {
        return Err(ObjectError(format!(
            "ELF64 .llvm_addrsig matched {} of {} address-significant symbols",
            matched.len(),
            wanted.len()
        )));
    }
    let predicted_num_total = sym_idx + 1;
    Ok((payload, predicted_num_local, predicted_num_total))
}

/// Streams an ELF64 object directly to `writer` while inserting the finalized
/// `.llvm_addrsig` payload before the section header table and patching both
/// `e_shoff` and `.llvm_addrsig`'s section header to match [`populate_addrsig`]
/// byte-for-byte.
struct ElfAddrsigStream<'a, W: std::io::Write> {
    writer: &'a mut W,
    payload: Vec<u8>,
    predicted_num_local: u32,
    predicted_num_total: u64,
    total_size: usize,
    pos: usize,
    ehdr: [u8; 64],
    e_shoff: usize,
    e_shnum_raw: u16,
    shdrs: Vec<u8>,
    io_err: Option<std::io::Error>,
    format_err: Option<ObjectError>,
}

impl<'a, W: std::io::Write> ElfAddrsigStream<'a, W> {
    fn new(
        writer: &'a mut W,
        payload: Vec<u8>,
        predicted_num_local: u32,
        predicted_num_total: u64,
    ) -> Self {
        Self {
            writer,
            payload,
            predicted_num_local,
            predicted_num_total,
            total_size: 0,
            pos: 0,
            ehdr: [0; 64],
            e_shoff: 0,
            e_shnum_raw: 0,
            shdrs: Vec::new(),
            io_err: None,
            format_err: None,
        }
    }

    fn finish(self) -> Result<(), ObjectError> {
        const SHDR_SIZE: usize = 64;
        const SYM_SIZE: u64 = 24;
        if let Some(e) = self.io_err {
            return Err(ObjectError(e.to_string()));
        }
        if let Some(e) = self.format_err {
            return Err(e);
        }
        if self.pos < 64 || self.pos != self.total_size {
            return Err(ObjectError("truncated ELF64 stream".into()));
        }
        let u32_at = |buf: &[u8], off: usize| -> Result<u32, ObjectError> {
            let s: [u8; 4] = buf
                .get(off..off + 4)
                .ok_or_else(|| ObjectError("truncated ELF64 table".into()))?
                .try_into()
                .unwrap();
            Ok(u32::from_le_bytes(s))
        };
        let u64_at = |buf: &[u8], off: usize| -> Result<u64, ObjectError> {
            let s: [u8; 8] = buf
                .get(off..off + 8)
                .ok_or_else(|| ObjectError("truncated ELF64 table".into()))?
                .try_into()
                .unwrap();
            Ok(u64::from_le_bytes(s))
        };
        let shnum = if self.e_shnum_raw == 0 {
            usize::try_from(u64_at(&self.shdrs, 32)?).map_err(|_| ObjectError("ELF64 shnum overflow".into()))?
        } else {
            usize::from(self.e_shnum_raw)
        };
        let shdrs_len = shnum
            .checked_mul(SHDR_SIZE)
            .ok_or_else(|| ObjectError("ELF64 shdr size overflow".into()))?;
        if self.shdrs.len() != shdrs_len {
            return Err(ObjectError("ELF64 section header table did not end at EOF".into()));
        }
        let mut symtab_idx: Option<usize> = None;
        let mut addrsig_idx: Option<usize> = None;
        for idx in 0..shnum {
            let sh_type = u32_at(&self.shdrs, idx * SHDR_SIZE + 4)?;
            if sh_type == elf::SHT_SYMTAB {
                symtab_idx = Some(idx);
            } else if sh_type == SHT_LLVM_ADDRSIG {
                addrsig_idx = Some(idx);
            }
        }
        let symtab_idx = symtab_idx.ok_or_else(|| ObjectError("missing ELF64 .symtab section".into()))?;
        let addrsig_idx = addrsig_idx.ok_or_else(|| ObjectError("missing ELF64 .llvm_addrsig section".into()))?;
        let symtab_hdr = symtab_idx * SHDR_SIZE;
        let actual_num_total = u64_at(&self.shdrs, symtab_hdr + 32)? / SYM_SIZE;
        let actual_num_local = u32_at(&self.shdrs, symtab_hdr + 44)?;
        if actual_num_local != self.predicted_num_local || actual_num_total != self.predicted_num_total {
            return Err(ObjectError(format!(
                "ELF64 streaming .symtab count mismatch: predicted ({}, {}) vs actual ({}, {})",
                self.predicted_num_local, self.predicted_num_total, actual_num_local, actual_num_total
            )));
        }
        let symtab_link = u32::try_from(symtab_idx).map_err(|_| ObjectError("ELF64 symtab section index overflow".into()))?;
        let mut shdrs = self.shdrs;
        set_merge_entsize(&mut shdrs);
        let hdr = addrsig_idx * SHDR_SIZE;
        if self.payload.is_empty() {
            shdrs[hdr + 40..hdr + 44].copy_from_slice(&symtab_link.to_le_bytes());
        } else {
            let data_off = self.e_shoff as u64;
            self.writer.write_all(&self.payload).map_err(|e| ObjectError(e.to_string()))?;
            let pad = (8 - (self.e_shoff + self.payload.len()) % 8) % 8;
            if pad != 0 {
                self.writer.write_all(&[0u8; 8][..pad]).map_err(|e| ObjectError(e.to_string()))?;
            }
            shdrs[hdr + 24..hdr + 32].copy_from_slice(&data_off.to_le_bytes());
            shdrs[hdr + 32..hdr + 40].copy_from_slice(&(self.payload.len() as u64).to_le_bytes());
            shdrs[hdr + 40..hdr + 44].copy_from_slice(&symtab_link.to_le_bytes());
        }
        self.writer.write_all(&shdrs).map_err(|e| ObjectError(e.to_string()))?;
        Ok(())
    }
}

impl<W: std::io::Write> WritableBuffer for ElfAddrsigStream<'_, W> {
    #[inline]
    fn len(&self) -> usize {
        self.pos
    }

    #[inline]
    fn reserve(&mut self, size: usize) -> Result<(), ()> {
        self.total_size = size;
        Ok(())
    }

    #[inline]
    fn resize(&mut self, new_len: usize) {
        debug_assert!(self.pos <= new_len);
        while self.pos < new_len {
            let write_amt = (new_len - self.pos - 1) % 1024 + 1;
            self.write_bytes(&[0; 1024][..write_amt]);
        }
    }

    fn write_bytes(&mut self, mut val: &[u8]) {
        if self.io_err.is_some() || self.format_err.is_some() {
            self.pos += val.len();
            return;
        }
        while !val.is_empty() {
            if self.pos < 64 {
                let take = val.len().min(64 - self.pos);
                self.ehdr[self.pos..self.pos + take].copy_from_slice(&val[..take]);
                self.pos += take;
                val = &val[take..];
                if self.pos == 64 {
                    let e_shoff_u64 = u64::from_le_bytes(self.ehdr[40..48].try_into().unwrap());
                    let Ok(e_shoff) = usize::try_from(e_shoff_u64) else {
                        self.format_err = Some(ObjectError("ELF64 e_shoff overflow".into()));
                        self.pos += val.len();
                        return;
                    };
                    let e_shentsize = usize::from(u16::from_le_bytes(self.ehdr[58..60].try_into().unwrap()));
                    if e_shentsize != 64 {
                        self.format_err = Some(ObjectError(format!("unexpected ELF64 e_shentsize {e_shentsize}")));
                        self.pos += val.len();
                        return;
                    }
                    if e_shoff < 64 || e_shoff > self.total_size {
                        self.format_err = Some(ObjectError("ELF64 section header table out of bounds".into()));
                        self.pos += val.len();
                        return;
                    }
                    self.e_shoff = e_shoff;
                    self.e_shnum_raw = u16::from_le_bytes(self.ehdr[60..62].try_into().unwrap());
                    self.shdrs.reserve(self.total_size - e_shoff);
                    let new_shoff = if self.payload.is_empty() {
                        e_shoff_u64
                    } else {
                        let after = e_shoff + self.payload.len();
                        ((after + 7) & !7) as u64
                    };
                    self.ehdr[40..48].copy_from_slice(&new_shoff.to_le_bytes());
                    if let Err(e) = self.writer.write_all(&self.ehdr) {
                        self.io_err = Some(e);
                        self.pos += val.len();
                        return;
                    }
                }
            } else if self.pos < self.e_shoff {
                let take = val.len().min(self.e_shoff - self.pos);
                if let Err(e) = self.writer.write_all(&val[..take]) {
                    self.io_err = Some(e);
                    self.pos += val.len();
                    return;
                }
                self.pos += take;
                val = &val[take..];
            } else {
                self.shdrs.extend_from_slice(val);
                self.pos += val.len();
                break;
            }
        }
    }
}

/// Sets the entry size of the `SHF_MERGE` sections in the ELF64 section
/// header table `shdrs`, which `object::write` leaves at 0 (it has no field
/// for it): the writer gives each one its entry size as alignment.
fn set_merge_entsize(shdrs: &mut [u8]) {
    for hdr in shdrs.as_chunks_mut::<64>().0 {
        let sh_flags = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if sh_flags & u64::from(elf::SHF_MERGE) != 0 && hdr[56..64] == [0; 8] {
            hdr.copy_within(48..56, 56);
        }
    }
}

/// Populates `.llvm_addrsig` with ULEB128-encoded 1-based `.symtab` indices
/// for every symbol in `wanted` and sets its `sh_link` to the `.symtab`
/// section index. Preserves all ELF64 invariants including `SHN_XINDEX`
/// (`e_shnum == 0`) and 8-byte alignment of `e_shoff`.
fn populate_addrsig(
    bytes: &mut Vec<u8>,
    wanted: &rustc_hash::FxHashSet<(&[u8], u8, bool)>,
) -> Result<(), ObjectError> {
    const EHDR_SIZE: usize = 64;
    const SHDR_SIZE: usize = 64;
    const SYM_SIZE: usize = 24;
    let u16_at = |buf: &[u8], off: usize| -> Result<u16, ObjectError> {
        let s: [u8; 2] = buf.get(off..off + 2).ok_or_else(|| ObjectError("truncated ELF64 header".into()))?.try_into().unwrap();
        Ok(u16::from_le_bytes(s))
    };
    let u32_at = |buf: &[u8], off: usize| -> Result<u32, ObjectError> {
        let s: [u8; 4] = buf.get(off..off + 4).ok_or_else(|| ObjectError("truncated ELF64 table".into()))?.try_into().unwrap();
        Ok(u32::from_le_bytes(s))
    };
    let u64_at = |buf: &[u8], off: usize| -> Result<u64, ObjectError> {
        let s: [u8; 8] = buf.get(off..off + 8).ok_or_else(|| ObjectError("truncated ELF64 table".into()))?.try_into().unwrap();
        Ok(u64::from_le_bytes(s))
    };

    if bytes.len() < EHDR_SIZE {
        return Err(ObjectError("truncated ELF64 header".into()));
    }
    let e_shoff = usize::try_from(u64_at(bytes, 40)?).map_err(|_| ObjectError("ELF64 e_shoff overflow".into()))?;
    let e_shentsize = usize::from(u16_at(bytes, 58)?);
    if e_shentsize != SHDR_SIZE {
        return Err(ObjectError(format!("unexpected ELF64 e_shentsize {e_shentsize}")));
    }
    let e_shnum_raw = u16_at(bytes, 60)?;
    let shnum = if e_shnum_raw == 0 {
        usize::try_from(u64_at(bytes, e_shoff + 32)?).map_err(|_| ObjectError("ELF64 shnum overflow".into()))?
    } else {
        usize::from(e_shnum_raw)
    };
    let shdrs_end = e_shoff
        .checked_add(shnum.checked_mul(SHDR_SIZE).ok_or_else(|| ObjectError("ELF64 shdr size overflow".into()))?)
        .ok_or_else(|| ObjectError("ELF64 shdr range overflow".into()))?;
    if shdrs_end > bytes.len() {
        return Err(ObjectError("ELF64 section header table out of bounds".into()));
    }

    set_merge_entsize(&mut bytes[e_shoff..shdrs_end]);
    let mut symtab_idx: Option<usize> = None;
    let mut addrsig_idx: Option<usize> = None;
    for idx in 0..shnum {
        let sh_type = u32_at(bytes, e_shoff + idx * SHDR_SIZE + 4)?;
        if sh_type == elf::SHT_SYMTAB {
            symtab_idx = Some(idx);
        } else if sh_type == SHT_LLVM_ADDRSIG {
            addrsig_idx = Some(idx);
        }
    }
    let symtab_idx = symtab_idx.ok_or_else(|| ObjectError("missing ELF64 .symtab section".into()))?;
    let addrsig_idx = addrsig_idx.ok_or_else(|| ObjectError("missing ELF64 .llvm_addrsig section".into()))?;
    let symtab_link = u32::try_from(symtab_idx).map_err(|_| ObjectError("ELF64 symtab section index overflow".into()))?;
    set_merge_entsize(&mut bytes[e_shoff..shdrs_end]);

    let mut payload = Vec::new();
    if !wanted.is_empty() {
        let symtab_hdr = e_shoff + symtab_idx * SHDR_SIZE;
        let symtab_off = usize::try_from(u64_at(bytes, symtab_hdr + 24)?).map_err(|_| ObjectError("ELF64 symtab offset overflow".into()))?;
        let symtab_size = usize::try_from(u64_at(bytes, symtab_hdr + 32)?).map_err(|_| ObjectError("ELF64 symtab size overflow".into()))?;
        let strtab_idx = u32_at(bytes, symtab_hdr + 40)? as usize;
        if strtab_idx >= shnum {
            return Err(ObjectError("ELF64 .symtab sh_link out of bounds".into()));
        }
        let strtab_hdr = e_shoff + strtab_idx * SHDR_SIZE;
        let strtab_off = usize::try_from(u64_at(bytes, strtab_hdr + 24)?).map_err(|_| ObjectError("ELF64 strtab offset overflow".into()))?;
        let strtab_size = usize::try_from(u64_at(bytes, strtab_hdr + 32)?).map_err(|_| ObjectError("ELF64 strtab size overflow".into()))?;
        let symtab_end = symtab_off.checked_add(symtab_size).ok_or_else(|| ObjectError("ELF64 symtab end overflow".into()))?;
        let strtab_end = strtab_off.checked_add(strtab_size).ok_or_else(|| ObjectError("ELF64 strtab end overflow".into()))?;
        let symtab = bytes.get(symtab_off..symtab_end).ok_or_else(|| ObjectError("ELF64 .symtab out of bounds".into()))?;
        let strtab = bytes.get(strtab_off..strtab_end).ok_or_else(|| ObjectError("ELF64 .strtab out of bounds".into()))?;
        let num_syms = symtab_size / SYM_SIZE;
        let mut matched_keys: rustc_hash::FxHashSet<(&[u8], u8, bool)> =
            rustc_hash::FxHashSet::with_capacity_and_hasher(wanted.len(), Default::default());
        for sym_idx in 1..num_syms {
            let entry = &symtab[sym_idx * SYM_SIZE..(sym_idx + 1) * SYM_SIZE];
            let st_name = u32::from_le_bytes(entry[0..4].try_into().unwrap()) as usize;
            let st_info = entry[4];
            let st_shndx = u16::from_le_bytes(entry[6..8].try_into().unwrap());
            let st_type = st_info & 0x0f;
            if st_name == 0 || matches!(st_type, elf::STT_SECTION | elf::STT_FILE) {
                continue;
            }
            let tail = strtab.get(st_name..).ok_or_else(|| ObjectError("ELF64 st_name out of bounds".into()))?;
            let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            let name = &tail[..end];
            let undefined = st_shndx == elf::SHN_UNDEF;
            let key = (name, st_info, undefined);
            if wanted.contains(&key) {
                uleb(&mut payload, sym_idx as u64);
                matched_keys.insert(key);
            }
        }
        if matched_keys.len() != wanted.len() {
            return Err(ObjectError(format!(
                "ELF64 .llvm_addrsig matched {} of {} address-significant symbols",
                matched_keys.len(),
                wanted.len()
            )));
        }
    }

    if payload.is_empty() {
        let link_off = e_shoff + addrsig_idx * SHDR_SIZE + 40;
        bytes[link_off..link_off + 4].copy_from_slice(&symtab_link.to_le_bytes());
    } else if shdrs_end == bytes.len() {
        // Canonical layout: place `.llvm_addrsig` bytes before the 8-byte
        // aligned section header table at EOF.
        let mut shdrs = bytes.split_off(e_shoff);
        let data_off = bytes.len() as u64;
        bytes.extend_from_slice(&payload);
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        let new_shoff = bytes.len() as u64;
        let hdr = addrsig_idx * SHDR_SIZE;
        shdrs[hdr + 24..hdr + 32].copy_from_slice(&data_off.to_le_bytes());
        shdrs[hdr + 32..hdr + 40].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        shdrs[hdr + 40..hdr + 44].copy_from_slice(&symtab_link.to_le_bytes());
        bytes.extend_from_slice(&shdrs);
        bytes[40..48].copy_from_slice(&new_shoff.to_le_bytes());
    } else {
        let data_off = bytes.len() as u64;
        bytes.extend_from_slice(&payload);
        let hdr = e_shoff + addrsig_idx * SHDR_SIZE;
        bytes[hdr + 24..hdr + 32].copy_from_slice(&data_off.to_le_bytes());
        bytes[hdr + 32..hdr + 40].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes[hdr + 40..hdr + 44].copy_from_slice(&symtab_link.to_le_bytes());
    }
    Ok(())
}

/// Relocatable partial links (`ld -r` / `rust-lld -flavor gnu -r`) keep
/// `SHT_LLVM_ADDRSIG` sections with `sh_link = 0` and stale symbol indices,
/// causing final `lld --icf=safe` links to emit warnings. Neutralize any
/// unlinked `SHT_LLVM_ADDRSIG` section header in a little-endian ELF64 object
/// to an empty excluded `SHT_PROGBITS` section so final links stay quiet and
/// conservatively preserve the joined object.
pub fn neutralize_unlinked_addrsig(bytes: &mut [u8]) {
    const EHDR_SIZE: usize = 64;
    const SHDR_SIZE: usize = 64;
    if bytes.len() < EHDR_SIZE || &bytes[0..6] != b"\x7fELF\x02\x01" {
        return;
    }
    let e_shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
    let e_shnum_raw = u16::from_le_bytes(bytes[60..62].try_into().unwrap());
    if e_shentsize != SHDR_SIZE || e_shoff == 0 || e_shoff + SHDR_SIZE > bytes.len() {
        return;
    }
    let shnum = if e_shnum_raw == 0 {
        u64::from_le_bytes(bytes[e_shoff + 32..e_shoff + 40].try_into().unwrap()) as usize
    } else {
        usize::from(e_shnum_raw)
    };
    let Some(shdrs_end) = shnum.checked_mul(SHDR_SIZE).and_then(|n| e_shoff.checked_add(n)) else {
        return;
    };
    if shdrs_end > bytes.len() {
        return;
    }
    for idx in 0..shnum {
        let hdr = e_shoff + idx * SHDR_SIZE;
        let sh_type = u32::from_le_bytes(bytes[hdr + 4..hdr + 8].try_into().unwrap());
        let sh_link = u32::from_le_bytes(bytes[hdr + 40..hdr + 44].try_into().unwrap());
        if sh_type == SHT_LLVM_ADDRSIG && sh_link == 0 {
            bytes[hdr + 4..hdr + 8].copy_from_slice(&elf::SHT_PROGBITS.to_le_bytes());
            bytes[hdr + 8..hdr + 16].copy_from_slice(&u64::from(elf::SHF_EXCLUDE).to_le_bytes());
            bytes[hdr + 32..hdr + 40].copy_from_slice(&0u64.to_le_bytes());
        }
    }
}

/// The ELF relocation type for `kind` applied to the instruction `word`.
/// The ISA's relocation kinds name the field being patched; ELF further
/// splits them by instruction (`bl` vs `b`, `add` vs the scaled offset of a
/// load/store).
fn aarch64_reloc(kind: RelocKind, word: u32) -> Option<u32> {
    Some(match kind {
        RelocKind::Arm64Call26 => {
            if word >> 31 == 1 {
                elf::R_AARCH64_CALL26
            } else {
                elf::R_AARCH64_JUMP26
            }
        }
        RelocKind::Arm64Page21 => elf::R_AARCH64_ADR_PREL_PG_HI21,
        RelocKind::Arm64PageOff12 => {
            if word & 0x1f00_0000 == 0x1100_0000 {
                elf::R_AARCH64_ADD_ABS_LO12_NC
            } else if word & 0x3b00_0000 == 0x3900_0000 {
                // Load/store with a scaled unsigned offset: the scale is
                // the access size (SIMD&FP 128-bit: size 00, opc 1x).
                let size = word >> 30;
                let vector = word & (1 << 26) != 0;
                match (size, vector && word & (1 << 23) != 0) {
                    (0, true) => elf::R_AARCH64_LDST128_ABS_LO12_NC,
                    (0, false) => elf::R_AARCH64_LDST8_ABS_LO12_NC,
                    (1, _) => elf::R_AARCH64_LDST16_ABS_LO12_NC,
                    (2, _) => elf::R_AARCH64_LDST32_ABS_LO12_NC,
                    _ => elf::R_AARCH64_LDST64_ABS_LO12_NC,
                }
            } else {
                return None;
            }
        }
        RelocKind::Arm64GotPage21 => elf::R_AARCH64_ADR_GOT_PAGE,
        RelocKind::Arm64GotPageOff12 => elf::R_AARCH64_LD64_GOT_LO12_NC,
        RelocKind::Arm64TlsDescPage21 => elf::R_AARCH64_TLSDESC_ADR_PAGE21,
        RelocKind::Arm64TlsDescLd64Lo12 => elf::R_AARCH64_TLSDESC_LD64_LO12,
        RelocKind::Arm64TlsDescAddLo12 => elf::R_AARCH64_TLSDESC_ADD_LO12,
        RelocKind::Arm64TlsDescCall => elf::R_AARCH64_TLSDESC_CALL,
        RelocKind::Abs64 => elf::R_AARCH64_ABS64,
        // Mach-O thread-local variable descriptors.
        RelocKind::Arm64TlvPage21 | RelocKind::Arm64TlvPageOff12 => return None,
        #[allow(unreachable_patterns)]
        _ => return None,
    })
}

/// The ELF relocation type for the x86-64 `kind` whose 32-bit field is at
/// `at` in `code`.
fn x86_64_reloc(kind: RelocKind, code: &[u8], at: usize) -> Option<u32> {
    Some(match kind {
        // Through the PLT when the callee is not in the link unit.
        RelocKind::X86CallPc32 => elf::R_X86_64_PLT32,
        RelocKind::X86PcRel32 => elf::R_X86_64_PC32,
        // `mov r64, [rip + sym@GOTPCREL]` with a REX prefix: the linker may
        // relax it to a `lea` when the symbol binds locally.
        // `call`/`jmp [rip + sym@GOTPCREL]`: relaxable to a direct one.
        RelocKind::X86GotPcRel32 => {
            if at >= 3 && code[at - 2] == 0x8B && code[at - 3] & 0xF8 == 0x48 && code[at - 1] & 0xC7 == 0x05 {
                elf::R_X86_64_REX_GOTPCRELX
            } else if x86_64_got_call(code, at) {
                elf::R_X86_64_GOTPCRELX
            } else {
                elf::R_X86_64_GOTPCREL
            }
        }
        RelocKind::X86TlsGd => elf::R_X86_64_TLSGD,
        RelocKind::X86TpOff32 => elf::R_X86_64_TPOFF32,
        RelocKind::X86GotTpOff32 => elf::R_X86_64_GOTTPOFF,
        RelocKind::Abs64 => elf::R_X86_64_64,
        // Mach-O thread-local variable descriptors, AArch64 kinds.
        _ => return None,
    })
}

/// Whether the RIP-relative field at `at` in `code` ends a
/// `call [rip + disp32]` (`FF /2`) or `jmp [rip + disp32]` (`FF /4`).
fn x86_64_got_call(code: &[u8], at: usize) -> bool {
    at >= 2 && code[at - 2] == 0xFF && matches!(code[at - 1], 0x15 | 0x25)
}

// ------------------------------------------------------------- .eh_frame

const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
const DW_CFA_ADVANCE_LOC: u8 = 0x40;
const DW_CFA_OFFSET: u8 = 0x80;
const DW_CFA_OFFSET_EXTENDED: u8 = 0x05;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0d;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
/// DW_EH_PE_pcrel | DW_EH_PE_sdata4
const PTR_ENC: u8 = 0x1b;
/// DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4
const PERSONALITY_ENC: u8 = 0x9b;
const DW_SP: u8 = 31;
const DW_FP: u8 = 29;
const DW_LR: u8 = 30;
/// Code is 4-byte instructions; saved registers are 8-byte slots below the CFA.
const CODE_ALIGN: u8 = 4;
const DATA_ALIGN: i64 = -8;

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// `reg` is saved at CFA - `below` (a positive multiple of 8).
fn cfa_offset(out: &mut Vec<u8>, reg: u8, below: u32) {
    let factored = (below as i64 / -DATA_ALIGN) as u64;
    if reg < 64 {
        out.push(DW_CFA_OFFSET | reg);
    } else {
        out.push(DW_CFA_OFFSET_EXTENDED);
        uleb(out, reg as u64);
    }
    uleb(out, factored);
}

/// The DWARF register number of the first register of a callee-saved pair
/// (and its partner right after it): x19..x28, then d8..d15 (v8 is 72).
const PAIRS: [(u32, u8); 9] =
    [(0x001, 19), (0x002, 21), (0x004, 23), (0x008, 25), (0x010, 27), (0x100, 72), (0x200, 74), (0x400, 76), (0x800, 78)];

/// Advances the CFI location by `units` code-alignment units (no-op when `units == 0`).
fn cfa_advance_loc(out: &mut Vec<u8>, units: u32) {
    if units == 0 {
        return;
    }
    if units < 64 {
        out.push(DW_CFA_ADVANCE_LOC | units as u8);
    } else if units <= u8::MAX as u32 {
        out.push(DW_CFA_ADVANCE_LOC1);
        out.push(units as u8);
    } else if units <= u16::MAX as u32 {
        out.push(DW_CFA_ADVANCE_LOC2);
        out.extend_from_slice(&(units as u16).to_le_bytes());
    } else {
        out.push(DW_CFA_ADVANCE_LOC4);
        out.extend_from_slice(&units.to_le_bytes());
    }
}

/// The call frame instructions of an AArch64 function, from its compact
/// unwind encoding. The backend's frames have one shape (`emit.rs`, the same
/// one Mach-O compact unwind's FRAME mode describes), so the encoding is the
/// whole frame description:
///
/// ```text
///   stp  b_n, a_n, [sp, #-(16 + cs)]!     // or stp x29, x30, [sp, #-16]!
///   stp  b_k, a_k, [sp, #cs - 16(k+1)]    // remaining pairs, k = 0..n-1
///   stp  x29, x30, [sp, #cs]
///   add  x29, sp, #cs                     // CFA = x29 + 16 from here on
/// ```
///
/// Pair k is saved with `a` at fp - 16k - 8 and `b` at fp - 16k - 16. Each
/// prologue instruction gets its own row, so the tables are exact at every
/// instruction but the epilogue (which compact unwind does not describe
/// either).
fn aarch64_cfi(enc: u32, prologue_offset: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless leaf with no stack: the CIE's `CFA = sp` holds throughout.
        0x0200_0000 if enc & 0x00ff_f000 == 0 => return Some(out),
        0x0400_0000 => {}
        _ => return None,
    }
    if !prologue_offset.is_multiple_of(CODE_ALIGN as u32) {
        return None;
    }
    cfa_advance_loc(&mut out, prologue_offset / CODE_ALIGN as u32);
    let pairs: Vec<u8> = PAIRS.iter().filter(|(bit, _)| enc & bit != 0).map(|&(_, r)| r).collect();
    let n = pairs.len() as u32;
    let cs = 16 * n;
    let save_pair = |out: &mut Vec<u8>, k: u32| {
        let a = pairs[k as usize];
        cfa_offset(out, a, 24 + 16 * k);
        cfa_offset(out, a + 1, 32 + 16 * k);
    };
    let save_fp_lr = |out: &mut Vec<u8>| {
        cfa_offset(out, DW_FP, 16);
        cfa_offset(out, DW_LR, 8);
    };
    // After the first instruction: sp moved by the whole register area.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA_OFFSET);
    uleb(&mut out, (16 + cs) as u64);
    if n == 0 {
        save_fp_lr(&mut out);
    } else {
        save_pair(&mut out, n - 1);
        for k in 0..n - 1 {
            out.push(DW_CFA_ADVANCE_LOC | 1);
            save_pair(&mut out, k);
        }
        out.push(DW_CFA_ADVANCE_LOC | 1);
        save_fp_lr(&mut out);
    }
    // After `add x29, sp, #cs` (or `mov x29, sp` when `n == 0`).
    out.push(DW_CFA_ADVANCE_LOC | 1);
    if n == 0 {
        // `DW_CFA_def_cfa_offset 16` above already set the CFA offset to 16.
        out.push(DW_CFA_DEF_CFA_REGISTER);
        uleb(&mut out, DW_FP as u64);
    } else {
        out.push(DW_CFA_DEF_CFA);
        uleb(&mut out, DW_FP as u64);
        uleb(&mut out, 16);
    }
    Some(out)
}

/// x86-64 DWARF register numbers.
const DW_X86_RBP: u8 = 6;
const DW_X86_RSP: u8 = 7;
const DW_X86_RA: u8 = 16;

/// The call frame instructions of an x86-64 function, from its compact
/// unwind encoding (`forge-x86_64/src/emit.rs`: the frames have one shape,
/// which Mach-O's RBP_FRAME mode describes):
///
/// ```text
///   push rbp                 // 1 byte
///   mov  rbp, rsp            // 3 bytes; CFA = rbp + 16 from here on
///   push r_0 ... push r_n-1  // callee-saved: rbx (1 byte), r12..r15 (2 bytes)
/// ```
///
/// `r_j` is saved at rbp - 8(j + 1). The encoding lists the registers last
/// pushed first. Each prologue instruction gets its own row; the epilogue
/// is not described (as in compact unwind).
fn x86_64_cfi(enc: u32, prologue_offset: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless, nothing but the return address on the stack: the
        // CIE's `CFA = rsp + 8` holds throughout.
        0x0200_0000 if enc & 0x00ff_ffff == 0x0001_0000 => return Some(out),
        0x0100_0000 => {}
        _ => return None,
    }
    cfa_advance_loc(&mut out, prologue_offset);
    // After `push rbp`.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA_OFFSET);
    uleb(&mut out, 16);
    cfa_offset(&mut out, DW_X86_RBP, 16);
    // After `mov rbp, rsp`.
    out.push(DW_CFA_ADVANCE_LOC | 3);
    out.push(DW_CFA_DEF_CFA_REGISTER);
    uleb(&mut out, DW_X86_RBP as u64);
    let n = (enc >> 16) & 0xff;
    if n > 5 {
        return None;
    }
    for j in 0..n {
        let (reg, push_len) = match (enc >> (3 * (n - 1 - j))) & 7 {
            1 => (3, 1),
            2 => (12, 2),
            3 => (13, 2),
            4 => (14, 2),
            5 => (15, 2),
            _ => return None,
        };
        out.push(DW_CFA_ADVANCE_LOC | push_len);
        cfa_offset(&mut out, reg, 16 + 8 * (j + 1));
    }
    Some(out)
}

/// Pads `out` with `DW_CFA_NOP` until its `.eh_frame` section offset is a
/// multiple of `align`.
fn pad_eh_frame(out: &mut Vec<u8>, align: usize) {
    while !out.len().is_multiple_of(align) {
        out.push(DW_CFA_NOP);
    }
}

/// Appends a CIE with the common call frame setup (`CFA = sp`; on x86-64
/// `CFA = rsp + 8` with the return address at CFA - 8). With
/// `personality`, the augmentation is "zPLR" and the offset of the
/// personality pointer (to relocate) is returned; otherwise it is "zR".
fn cie(data: &mut Vec<u8>, personality: bool, x86: bool) -> Option<u64> {
    let start = data.len();
    let mut at = None;
    data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
    data.extend_from_slice(&0u32.to_le_bytes()); // CIE id
    data.push(1); // version
    data.extend_from_slice(if personality { &b"zPLR\0"[..] } else { &b"zR\0"[..] });
    uleb(data, if x86 { 1 } else { CODE_ALIGN as u64 });
    data.push((DATA_ALIGN & 0x7f) as u8); // sleb128(-8)
    uleb(data, if x86 { DW_X86_RA } else { DW_LR } as u64); // return address register
    if personality {
        uleb(data, 7); // augmentation data length
        data.push(PERSONALITY_ENC);
        at = Some(data.len() as u64);
        data.extend_from_slice(&0u32.to_le_bytes()); // personality pointer slot (relocated)
        data.push(PTR_ENC); // LSDA pointers
    } else {
        uleb(data, 1); // augmentation data length
    }
    data.push(PTR_ENC); // FDE pointers
    data.push(DW_CFA_DEF_CFA);
    if x86 {
        uleb(data, DW_X86_RSP as u64);
        uleb(data, 8);
        cfa_offset(data, DW_X86_RA, 8);
    } else {
        uleb(data, DW_SP as u64);
        uleb(data, 0);
    }
    // Every `.eh_frame` pointer uses 4-byte `sdata4` encoding (`PTR_ENC` /
    // `PERSONALITY_ENC`) and 4-byte headers, so CIEs only need 4-byte
    // alignment (matching LLVM's `MCDwarf` `EmitCIE`). If this CIE turns out
    // to be the final record in the section, `eh_frame` extends its padding to
    // 8 bytes to match `sh_addralign`.
    pad_eh_frame(data, 4);
    let len = (data.len() - start - 4) as u32;
    data[start..start + 4].copy_from_slice(&len.to_le_bytes());
    at
}

/// Writes `.eh_frame`: a CIE and an FDE per function. FDEs address their
/// function through its section symbol (pc-relative, `R_AARCH64_PREL32` /
/// `R_X86_64_PC32`),
/// so the linker drops the FDE along with a discarded function section.
///
/// Functions with landing pads (`panic=unwind`) use a second CIE with the
/// augmentation "zPLR": it names the personality routine through a pointer
/// slot (`DW.ref.<personality>`, a hidden weak data object like the ones
/// GCC and LLVM emit, so the read-only `.eh_frame` needs no dynamic
/// relocation), and each FDE points to the function's LSDA, which lives in
/// a garbage-collectable section shared by functions with identical tables.
#[allow(clippy::too_many_arguments)]
fn eh_frame<'a>(
    obj: &mut Object<'a>,
    decls: &ModuleDecls,
    syms: &mut Symbols<'_>,
    all_syms: &mut rustc_hash::FxHashSet<SymbolId>,
    funcs: &'a [(FuncId, CompiledFunction)],
    func_sec: &[SectionId],
    func_off: &[u64],
    fcanon: &[u32],
    x86: bool,
    unique_names: bool,
) -> Result<(), ObjectError> {
    let mut data: Vec<u8> = Vec::with_capacity(32 + 40 * funcs.len());
    let has_unwind = |cf: &CompiledFunction| cf.unwind.compact_unwind().is_some() || matches!(cf.unwind, UnwindInfo::DwarfCfi(_));
    let has_lsda = |cf: &CompiledFunction| !cf.lsda.is_empty() && has_unwind(cf);
    let any_lsda = funcs.iter().enumerate().any(|(k, (_, cf))| fcanon[k] == k as u32 && has_lsda(cf));
    let any_plain = funcs.iter().enumerate().any(|(k, (_, cf))| fcanon[k] == k as u32 && has_unwind(cf) && !has_lsda(cf));
    let mut last_record = 0;
    let plain_cie = (any_plain || !any_lsda).then(|| {
        let at = data.len();
        last_record = at;
        cie(&mut data, false, x86);
        at
    });
    let lsda_cie = data.len();
    let personality_at = if any_lsda {
        last_record = lsda_cie;
        cie(&mut data, true, x86)
    } else {
        None
    };

    let mut tables = rustc_hash::FxHashMap::default();
    // (offset in .eh_frame, section the 32-bit pc-relative field points to,
    // the function's offset in it)
    let mut relocs: Vec<(u64, SectionId, i64)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            // Folded: the representative's FDE covers it.
            continue;
        }
        let cfi: Cow<'_, [u8]> = match &cf.unwind {
            UnwindInfo::DwarfCfi(bytes) => Cow::Borrowed(bytes.as_slice()),
            _ => {
                let Some((enc, prologue_offset)) = cf.unwind.compact_unwind() else { continue };
                let Some(cfi) = (if x86 { x86_64_cfi(enc, prologue_offset) } else { aarch64_cfi(enc, prologue_offset) }) else {
                    return Err(ObjectError(format!("unwind encoding {enc:#x} has no DWARF form")));
                };
                Cow::Owned(cfi)
            }
        };
        let lsda = has_lsda(cf);
        let start = data.len();
        let cie_at = if lsda { lsda_cie } else { plain_cie.unwrap() };
        data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
        data.extend_from_slice(&((start + 4 - cie_at) as u32).to_le_bytes()); // distance back to the CIE
        relocs.push((data.len() as u64, func_sec[k], func_off[k] as i64));
        data.extend_from_slice(&0u32.to_le_bytes()); // pc begin (relocated)
        data.extend_from_slice(&(cf.code.len() as u32).to_le_bytes()); // pc range
        if lsda {
            // Forge encodes call sites relative to their function. Equal tables
            // have no function-specific relocation and can share one section.
            let et = *tables.entry(cf.lsda.as_slice()).or_insert_with(|| {
                let mut name = b".gcc_except_table".to_vec();
                if unique_names {
                    name.push(b'.');
                    name.extend_from_slice(decls.func(*id).name.as_bytes());
                }
                let et = obj.add_section(Vec::new(), name, SectionKind::ReadOnlyData);
                obj.set_section_data(et, cf.lsda.as_slice(), crate::lsda_align(&cf.lsda));
                et
            });
            data.push(4); // augmentation data length
            relocs.push((data.len() as u64, et, 0));
            data.extend_from_slice(&0u32.to_le_bytes()); // LSDA (relocated)
        } else {
            data.push(0); // augmentation data length
        }
        data.extend_from_slice(&cfi);
        // FDEs use 4-byte `DW_EH_PE_pcrel | DW_EH_PE_sdata4` pointers and a
        // 4-byte length/CIE-pointer header, so 4-byte padding suffices for
        // every non-final FDE (matching LLVM `MCDwarf::EmitFDE`).
        pad_eh_frame(&mut data, 4);
        let len = (data.len() - start - 4) as u32;
        data[start..start + 4].copy_from_slice(&len.to_le_bytes());
        last_record = start;
    }
    // `.eh_frame` has `sh_addralign = 8`. Its total size must be a multiple of
    // 8 so concatenating input `.eh_frame` sections never inserts 4 zero bytes
    // of inter-section padding, which unwinders read as a 0-length terminator
    // CIE. Account for that trailing alignment inside the final record
    // (matching LLVM `MCDwarf`'s `LastInSection` padding).
    pad_eh_frame(&mut data, 8);
    let last_len = (data.len() - last_record - 4) as u32;
    data[last_record..last_record + 4].copy_from_slice(&last_len.to_le_bytes());
    // The x86-64 psABI types `.eh_frame` as `SHT_X86_64_UNWIND` (as LLVM and
    // `object`'s own `StandardSection::EhFrame` do); GNU as still uses
    // `SHT_PROGBITS`, and AArch64 has no such type, so it keeps that.
    let kind = if x86 { SectionKind::Elf(elf::SHT_X86_64_UNWIND) } else { SectionKind::ReadOnlyData };
    let sec = obj.add_section(Vec::new(), b".eh_frame".to_vec(), kind);
    obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags: u64::from(elf::SHF_ALLOC) };
    obj.set_section_data(sec, data, 8);
    let prel32 = RelocationFlags::Elf { r_type: if x86 { elf::R_X86_64_PC32 } else { elf::R_AARCH64_PREL32 } };
    let abs64 = RelocationFlags::Elf { r_type: if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 } };
    // Relocations in address order: GNU ld reads `.eh_frame` and its
    // relocations in one pass (out of order, it gives up on `.eh_frame_hdr`).
    if let Some(at) = personality_at {
        let personality = match decls.personality.or_else(|| decls.func_by_name("rust_eh_personality")) {
            Some(p) => syms.func(obj, p),
            None => obj.add_symbol(Symbol {
                name: b"rust_eh_personality".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Unknown,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            }),
        };
        all_syms.insert(personality);
        let mut name = b"DW.ref.".to_vec();
        name.extend_from_slice(&obj.symbol(personality).name);
        // One slot per object; the linker binds every reference to one
        // copy (weak, hidden), which also lets it merge the CIEs.
        let slot = obj.add_symbol(Symbol {
            name: name.clone(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: true,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        all_syms.insert(slot);
        let slot_sec = obj.add_subsection(StandardSection::ReadOnlyDataWithRel, &name);
        obj.add_symbol_data(slot, slot_sec, &[0; 8], 8);
        obj.add_relocation(
            slot_sec,
            Relocation { offset: 0, symbol: personality, addend: 0, flags: abs64 },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
        obj.add_relocation(sec, Relocation { offset: at, symbol: slot, addend: 0, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    for (at, target, addend) in relocs {
        let symbol = obj.section_symbol(target);
        all_syms.insert(symbol);
        obj.add_relocation(sec, Relocation { offset: at, symbol, addend, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{Reloc, RelocKind as K, RelocTarget, UnwindInfo};
    use object::read::elf::{ElfFile64, SectionHeader as _};
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags as RF};

    const IR: &str = r#"
decl @ext(i64) -> i64 import
decl @unused(i64) -> i64 import
data @msg local rodata align 1 = "hi\00"
data @tl export tls align 8 = "\07\00\00\00\00\00\00\00"
data @tz hidden tls align 8 zero 16
data @tab hidden rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @g
data @imp import data align 8 zero 8
data @unused_imp import data align 8 zero 8
func @f(i64) -> i64 export {
block0(v0: i64):
  return v0
}
func @g(i64) -> i64 hidden {
block0(v0: i64):
  return v0
}
func @w(i64) -> i64 weak {
block0(v0: i64):
  return v0
}
func @l(i64) -> i64 local {
block0(v0: i64):
  return v0
}
"#;

    fn code(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn build() -> Vec<u8> {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let r = |offset: u32, kind, target, addend| Reloc { offset, kind, target, addend };
        let ext = RelocTarget::Func(func("ext"));
        let f = CompiledFunction {
            lines: Vec::new(),
            code: code(&[
                0x9400_0000, // bl ext
                0x9000_0000, // adrp x0, msg
                0x9100_0000, // add x0, x0, :lo12:msg
                0x9000_0000, // adrp x0, :got:imp
                0xF940_0000, // ldr x0, [x0, :got_lo12:imp]
                0xB940_0001, // ldr w1, [x0, :lo12:msg+4]
                0x3DC0_0000, // ldr q0, [x0, :lo12:msg]
                0x9000_0000, // adrp x0, :tlsdesc:tl
                0xF940_0001, // ldr x1, [x0, :tlsdesc_lo12:tl]
                0x9100_0000, // add x0, x0, :tlsdesc_lo12:tl
                0xD63F_0020, // blr x1
                0x1400_0000, // b ext
            ]),
            relocs: vec![
                r(0, K::Arm64Call26, ext, 0),
                r(4, K::Arm64Page21, data("msg"), 0),
                r(8, K::Arm64PageOff12, data("msg"), 0),
                r(12, K::Arm64GotPage21, data("imp"), 0),
                r(16, K::Arm64GotPageOff12, data("imp"), 0),
                r(20, K::Arm64PageOff12, data("msg"), 4),
                r(24, K::Arm64PageOff12, data("msg"), 0),
                r(28, K::Arm64TlsDescPage21, data("tl"), 0),
                r(32, K::Arm64TlsDescLd64Lo12, data("tl"), 0),
                r(36, K::Arm64TlsDescAddLo12, data("tl"), 0),
                r(40, K::Arm64TlsDescCall, data("tl"), 0),
                r(44, K::Arm64Call26, ext, 0),
            ],
            align: 4,
            // Frame with the x19/x20 and d8/d9 pairs.
            unwind: UnwindInfo::CompactUnwind(0x0400_0101),
            num_insts: 12,
            lsda: Vec::new(),
            cold: false,
            ..Default::default()
        };
        let leaf = |unwind| CompiledFunction { code: code(&[0xD65F_03C0]), relocs: vec![], align: 4, unwind, num_insts: 1, lsda: Vec::new(), lines: Vec::new(), cold: false, ..Default::default() };
        let funcs = vec![
            (func("f"), f),
            (func("g"), leaf(UnwindInfo::CompactUnwind(0x0200_0000))),
            (func("w"), leaf(UnwindInfo::CompactUnwind(0x0400_0000))),
            (func("l"), leaf(UnwindInfo::None)),
        ];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap()
    }

    /// `a` and `b` load identical anonymous constants; `c` and `d` only
    /// differ by which of them they call.
    #[test]
    fn identical_code_folding() {
        let m = forge_ir::parse::parse_module(
            r#"
data @__forge_alloc.0 local rodata align 1 = "hi\00"
data @__forge_alloc.1 local rodata align 1 = "hi\00"
data @named local rodata align 1 = "hi\00"
func @a(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @b(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @c(i64) -> i64 hidden {
block0(v0: i64):
  return v0
}
func @d(i64) -> i64 export {
block0(v0: i64):
  return v0
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |words: &[u32], relocs: Vec<Reloc>| CompiledFunction {
            lines: Vec::new(),
            code: code(words),
            relocs,
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: words.len() as u32,
            lsda: Vec::new(),
            cold: false,
            ..Default::default()
        };
        let load = |alloc: &str| {
            let target = RelocTarget::Data(d.data_by_name(alloc).unwrap());
            vec![Reloc { offset: 0, kind: K::Arm64Page21, target, addend: 0 }, Reloc { offset: 4, kind: K::Arm64PageOff12, target, addend: 0 }]
        };
        let call = |f: &str| vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(func(f)), addend: 0 }];
        const LOAD: [u32; 3] = [0x9000_0000, 0x9100_0000, 0xD65F_03C0];
        let funcs = vec![
            (func("a"), cf(&LOAD, load("__forge_alloc.0"))),
            (func("b"), cf(&LOAD, load("__forge_alloc.1"))),
            (func("c"), cf(&[0x1400_0000], call("a"))),
            (func("d"), cf(&[0x1400_0000], call("b"))),
        ];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let names: Vec<_> = obj.sections().map(|s| s.name().unwrap().to_string()).collect();
        for (sec, present) in [
            (".text.a", true),
            (".text.b", false),
            (".text.c", true),
            (".text.d", false),
            (".rodata.str1.1", true),
            (".rodata.__forge_alloc.0", false),
            (".rodata.__forge_alloc.1", false),
            (".rodata.named", true),
        ] {
            assert_eq!(names.iter().any(|n| n == sec), present, "{sec} in {names:?}");
        }
        let sym = |n: &str| obj.symbols().find(|s| s.name() == Ok(n));
        // A folded local function and the anonymous constants have no
        // IR-named symbol; a folded exported function is an alias.
        assert!(sym("a").is_some() && sym("b").is_none() && sym("named").is_some());
        assert!(sym("__forge_alloc.0").is_none() && sym("__forge_alloc.1").is_none());
        let (c, dd) = (sym("c").unwrap(), sym("d").unwrap());
        assert_eq!((c.section_index(), c.address(), c.size()), (dd.section_index(), dd.address(), dd.size()));
        // `a` addresses the merged string constant through a stripped local `.LC*` symbol.
        let text_a = obj.section_by_name(".text.a").unwrap();
        let (_, r) = text_a.relocations().next().unwrap();
        let object::RelocationTarget::Symbol(target) = r.target() else { panic!("{r:?}") };
        let target = obj.symbol_by_index(target).unwrap();
        assert!(target.name().unwrap().starts_with(".LC"), "expected .LC* symbol, got {:?}", target.name());
        assert!(target.is_local());
        assert_eq!(target.section_index(), Some(obj.section_by_name(".rodata.str1.1").unwrap().index()));
        // One FDE per emitted function: a CIE, then two FDEs.
        let eh = obj.section_by_name(".eh_frame").unwrap();
        assert_eq!(eh.relocations().count(), 2);
    }

    /// A local function folded into an exported one keeps its own local
    /// symbol: references to a private function must not become references to
    /// a global symbol another shared object can interpose at load time.
    #[test]
    fn a_folded_local_function_keeps_a_local_symbol() {
        let m = forge_ir::parse::parse_module(
            r#"
func @exp(i64) -> i64 export {
block0(v0: i64):
  return v0
}
func @loc(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @caller(i64) -> i64 local {
block0(v0: i64):
  r = call @loc(v0)
  return r
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let leaf = || CompiledFunction {
            code: code(&[0xD65F_03C0]),
            relocs: vec![],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 1,
            lsda: Vec::new(),
            lines: Vec::new(),
            cold: false,
            ..Default::default()
        };
        let caller = CompiledFunction {
            code: code(&[0x9400_0000, 0xD65F_03C0]),
            relocs: vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(func("loc")), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 2,
            lsda: Vec::new(),
            lines: Vec::new(),
            cold: false,
            ..Default::default()
        };
        let funcs = vec![(func("exp"), leaf()), (func("loc"), leaf()), (func("caller"), caller)];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let sym = |n: &str| obj.symbols().find(|s| s.name() == Ok(n));
        let loc = sym("loc").expect("the folded local function keeps a symbol");
        assert_eq!(loc.scope(), object::SymbolScope::Compilation, "a private function must stay locally bound");
        let text = obj.section_by_name(".text.caller").unwrap();
        let (_, r) = text.relocations().next().unwrap();
        let object::RelocationTarget::Symbol(t) = r.target() else { panic!("{r:?}") };
        assert_eq!(obj.symbol_by_index(t).unwrap().name(), Ok("loc"));
    }

    #[test]
    fn sections_symbols_relocations() {
        let bytes = build();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let names: Vec<_> = obj.sections().map(|s| s.name().unwrap().to_string()).collect();
        for want in [".text.f", ".text.g", ".text.w", ".text.l", ".rodata.msg", ".tdata.tl", ".tbss.tz", ".data.rel.ro.tab", ".eh_frame", ".note.GNU-stack"] {
            assert!(names.iter().any(|n| n == want), "{want} not in {names:?}");
        }
        let sym = |n: &str| obj.symbols().find(|s| s.name() == Ok(n));
        // Unreferenced imports leave no undefined symbol behind.
        assert!(sym("unused").is_none() && sym("unused_imp").is_none());
        assert!(sym("ext").unwrap().is_undefined() && sym("imp").unwrap().is_undefined());
        let info = |n: &str| match sym(n).unwrap().flags() {
            object::SymbolFlags::Elf { st_info, st_other } => (st_info >> 4, st_info & 15, st_other),
            f => panic!("{f:?}"),
        };
        assert_eq!(info("f"), (elf::STB_GLOBAL, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("g"), (elf::STB_GLOBAL, elf::STT_FUNC, elf::STV_HIDDEN));
        assert_eq!(info("w"), (elf::STB_WEAK, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("l"), (elf::STB_LOCAL, elf::STT_FUNC, elf::STV_DEFAULT));
        assert_eq!(info("tl"), (elf::STB_GLOBAL, elf::STT_TLS, elf::STV_DEFAULT));
        assert_eq!(info("tz"), (elf::STB_GLOBAL, elf::STT_TLS, elf::STV_HIDDEN));
        assert_eq!(sym("f").unwrap().size(), 48);

        let relocs = |sec: &str| -> Vec<(u64, u32, String, i64)> {
            let s = obj.section_by_name(sec).unwrap();
            s.relocations()
                .map(|(off, r)| {
                    let RF::Elf { r_type } = r.flags() else { panic!() };
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                    (off, r_type, obj.symbol_by_index(i).unwrap().name().unwrap().to_string(), r.addend())
                })
                .collect()
        };
        let got: Vec<(u64, u32, &str, i64)> = vec![
            (0, elf::R_AARCH64_CALL26, "ext", 0),
            (4, elf::R_AARCH64_ADR_PREL_PG_HI21, "msg", 0),
            (8, elf::R_AARCH64_ADD_ABS_LO12_NC, "msg", 0),
            (12, elf::R_AARCH64_ADR_GOT_PAGE, "imp", 0),
            (16, elf::R_AARCH64_LD64_GOT_LO12_NC, "imp", 0),
            (20, elf::R_AARCH64_LDST32_ABS_LO12_NC, "msg", 4),
            (24, elf::R_AARCH64_LDST128_ABS_LO12_NC, "msg", 0),
            (28, elf::R_AARCH64_TLSDESC_ADR_PAGE21, "tl", 0),
            (32, elf::R_AARCH64_TLSDESC_LD64_LO12, "tl", 0),
            (36, elf::R_AARCH64_TLSDESC_ADD_LO12, "tl", 0),
            (40, elf::R_AARCH64_TLSDESC_CALL, "tl", 0),
            (44, elf::R_AARCH64_JUMP26, "ext", 0),
        ];
        let have = relocs(".text.f");
        assert_eq!(have.iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), got);
        assert_eq!(relocs(".data.rel.ro.tab"), vec![(0, elf::R_AARCH64_ABS64, "g".to_string(), 0)]);
    }

    /// `-Zno-unique-section-names`: every function and data object still has
    /// its own section, but the sections share the plain names.
    #[test]
    fn no_unique_section_names() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let leaf = |lsda: &[u8], cold| CompiledFunction {
            code: code(&[0xD65F_03C0]),
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 1,
            lsda: lsda.to_vec(),
            cold,
            ..Default::default()
        };
        let table = [0xff, 0xff, 0x01, 0x04, 0x00, 0x04, 0x00, 0x00];
        let funcs = vec![(func("f"), leaf(&[], false)), (func("g"), leaf(&table, false)), (func("w"), leaf(&[], false)), (func("l"), leaf(&[], true))];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let section_of = |bytes: &[u8]| -> Vec<(String, String)> {
            let obj = ElfFile64::<object::Endianness>::parse(bytes).unwrap();
            let mut v: Vec<_> = ["f", "g", "w", "l", "msg", "tl", "tz", "tab"]
                .iter()
                .map(|n| {
                    let s = obj.symbols().find(|s| s.name() == Ok(n)).unwrap();
                    (n.to_string(), obj.section_by_index(s.section_index().unwrap()).unwrap().name().unwrap().to_string())
                })
                .collect();
            v.extend(obj.sections().filter_map(|s| s.name().ok().filter(|n| n.starts_with(".gcc_except_table")).map(|n| ("lsda".to_string(), n.to_string()))));
            v
        };
        let unique = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let plain = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, no_unique_section_names: true, ..Default::default() }).unwrap();
        let pairs = |v: &[(&str, &str)]| v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        assert_eq!(
            section_of(&unique),
            pairs(&[("f", ".text.f"), ("g", ".text.g"), ("w", ".text.w"), ("l", ".text.unlikely.l"), ("msg", ".rodata.msg"), ("tl", ".tdata.tl"), ("tz", ".tbss.tz"), ("tab", ".data.rel.ro.tab"), ("lsda", ".gcc_except_table.g")])
        );
        assert_eq!(
            section_of(&plain),
            pairs(&[("f", ".text"), ("g", ".text"), ("w", ".text"), ("l", ".text.unlikely."), ("msg", ".rodata"), ("tl", ".tdata"), ("tz", ".tbss"), ("tab", ".data.rel.ro"), ("lsda", ".gcc_except_table")])
        );
        // Still one section per function, so `--gc-sections` can drop each.
        let obj = ElfFile64::<object::Endianness>::parse(&*plain).unwrap();
        let text: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".text")).map(|s| s.index()).collect();
        assert_eq!(text.len(), 3, "{:?}", obj.sections().map(|s| s.name().unwrap().to_string()).collect::<Vec<_>>());
    }

    #[test]
    fn jump_tables_use_section_relative_bases_and_participate_in_folding() {
        let m = forge_ir::parse::parse_module("func @f() export {\nblock0:\n  return\n}\nfunc @g() export {\nblock0:\n  return\n}\n").unwrap();
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        // Identical code bytes, different dispatch maps. Two tables per
        // function exercise both a nonzero table base and a nonzero text base.
        let body = |last| CompiledFunction {
            code: vec![0; 16],
            jump_tables: vec![
                forge_codegen::JumpTable { lea: 0, targets: vec![8, 12] },
                forge_codegen::JumpTable { lea: 4, targets: vec![12, last] },
            ],
            ..Default::default()
        };
        let funcs = [(m.decls.func_by_name("f").unwrap(), body(8)), (m.decls.func_by_name("g").unwrap(), body(10))];
        let opts = ObjectOptions { function_sections: false, fold_identical: true, unwind_info: false, ..Default::default() };
        let bytes = crate::write_object(&triple, &m.decls, &funcs, &opts).unwrap();
        let obj = ElfFile64::<object::LittleEndian>::parse(&*bytes).unwrap();
        let text = obj.section_by_name(".text").unwrap();
        let ro = obj.section_by_name(".rodata").unwrap();
        assert_eq!((text.size(), ro.size(), ro.align()), (32, 32, 4));
        let pc32 = |r: object::Relocation, target| {
            assert_eq!(r.flags(), RF::Elf { r_type: elf::R_X86_64_PC32 });
            let object::RelocationTarget::Symbol(sym) = r.target() else { panic!() };
            let sym = obj.symbol_by_index(sym).unwrap();
            assert_eq!(sym.kind(), SymbolKind::Section);
            assert_eq!(sym.section_index(), Some(target));
            r.addend()
        };
        let leas: Vec<_> = text.relocations().map(|(off, r)| (off, pc32(r, ro.index()) + 4)).collect();
        assert_eq!(leas, [(0, 0), (4, 8), (16, 16), (20, 24)]);
        let targets: Vec<_> = ro.relocations().map(|(off, r)| pc32(r, text.index()) - (off % 8) as i64).collect();
        assert_eq!(targets, [8, 12, 12, 8, 24, 28, 28, 26]);
    }

    /// `-Zfunction-sections=no`: every function and data object of a kind
    /// shares one section, as LLVM lays them out; symbols, relocations and
    /// unwind entries point into it.
    #[test]
    fn function_sections_disabled_shares_sections() {
        let m = forge_ir::parse::parse_module(
            r#"
data @named local rodata align 8 = "12345678"
data @__forge_alloc.0 local rodata align 4 = "abcd"
data @__forge_alloc.1 local rodata align 4 = "12345"
data @ptr local rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.0 reloc 8 @__forge_alloc.1
data @z0 local bss align 4 zero 4
data @z1 local bss align 8 zero 8
func @a(i64) -> i64 export {
block0(v0: i64):
  return v0
}
func @b(i64) -> i64 hidden {
block0(v0: i64):
  return v0
}
func @c(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @l(i64) -> i64 local {
block0(v0: i64):
  return v0
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |words: &[u32], relocs: Vec<Reloc>, cold| CompiledFunction {
            lines: Vec::new(),
            code: code(words),
            relocs,
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: words.len() as u32,
            lsda: Vec::new(),
            cold,
            ..Default::default()
        };
        let anon = RelocTarget::Data(d.data_by_name("__forge_alloc.0").unwrap());
        let anon_ro = RelocTarget::Data(d.data_by_name("__forge_alloc.1").unwrap());
        let funcs = vec![
            (func("a"), cf(&[0xD65F_03C0, 0xD503_201F], vec![], false)),
            (func("b"), cf(&[0xD65F_03C0], vec![], false)),
            (
                func("c"),
                cf(
                    &[0x9000_0000, 0xF940_0000, 0x9000_0000],
                    vec![
                        Reloc { offset: 0, kind: K::Arm64Page21, target: anon, addend: 0 },
                        Reloc { offset: 4, kind: K::Arm64PageOff12, target: anon, addend: 0 },
                        Reloc { offset: 8, kind: K::Arm64Page21, target: anon_ro, addend: 0 },
                    ],
                    false,
                ),
            ),
            (func("l"), cf(&[0xD65F_03C0], vec![], true)),
        ];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, function_sections: false, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let names: Vec<_> = obj.sections().map(|s| s.name().unwrap().to_string()).collect();
        for absent in [".text.a", ".text.b", ".text.c", ".text.unlikely.l", ".rodata.named", ".rodata.__forge_alloc.0", ".rodata.__forge_alloc.1", ".bss.z0"] {
            assert!(!names.iter().any(|n| n == absent), "{absent} in {names:?}");
        }
        for shared in [".text", ".text.unlikely.", ".rodata", ".rodata.cst4", ".data.rel.ro", ".bss"] {
            assert_eq!(names.iter().filter(|n| *n == shared).count(), 1, "{shared} in {names:?}");
        }
        let sym = |n: &str| obj.symbols().find(|s| s.name() == Ok(n)).unwrap();
        // Functions follow each other, each aligned: a (8), b (4), c (12).
        assert_eq!((sym("a").address(), sym("a").size()), (0, 8));
        assert_eq!((sym("b").address(), sym("b").size()), (8, 4));
        assert_eq!((sym("c").address(), sym("c").size()), (12, 12));
        assert_eq!(sym("l").address(), 0);
        let text = obj.section_by_name(".text").unwrap();
        assert_eq!(text.data().unwrap().len(), 24);
        // Data: `named` at 0, then non-mergeable `__forge_alloc.1` in `.rodata`;
        // mergeable 4-byte `__forge_alloc.0` goes to `.rodata.cst4`.
        let rodata = obj.section_by_name(".rodata").unwrap();
        assert_eq!((sym("named").address(), sym("named").size()), (0, 8));
        assert_eq!(rodata.data().unwrap(), b"1234567812345");
        let cst4 = obj.section_by_name(".rodata.cst4").unwrap();
        assert_eq!(cst4.data().unwrap(), b"abcd");
        // `ptr` holds relocations, so it is relocated read-only data.
        let relro = obj.section_by_name(".data.rel.ro").unwrap();
        assert_eq!((sym("ptr").address(), sym("ptr").size()), (0, 16));
        assert_eq!((sym("z0").address(), sym("z1").address()), (0, 8));
        // c's code relocations: mergeable `__forge_alloc.0` via `.LC0` (addend 0),
        // non-mergeable `__forge_alloc.1` via `.rodata` section symbol (addend 8).
        let text_relocs: Vec<_> = text.relocations().map(|(off, r)| (off, r.addend())).collect();
        assert_eq!(text_relocs, vec![(12, 0), (16, 0), (20, 8)]);
        let data_relocs: Vec<_> = relro.relocations().map(|(off, r)| (off, r.addend())).collect();
        assert_eq!(data_relocs, vec![(0, 0), (8, 8)]);
        // Each FDE starts at its function's offset in its section.
        let eh: Vec<_> = obj.section_by_name(".eh_frame").unwrap().relocations().map(|(_, r)| r.addend()).collect();
        assert_eq!(eh, vec![0, 8, 12, 0]);
    }

    fn sectioned(section: &str, kind: &str, relocs: bool) -> Vec<u8> {
        let reloc = if relocs { " reloc 0 @g" } else { "" };
        let src = format!(
            "data @reg export {kind} align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"{reloc}\nfunc @g(i64) -> i64 export {{\nblock0(v0: i64):\n  return v0\n}}\n"
        );
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let id = m.decls.data_by_name("reg").unwrap();
        m.decls.datas[id.index()].section = Some(section.to_string());
        let g = CompiledFunction { code: code(&[0xD65F_03C0]), align: 4, ..Default::default() };
        let funcs = [(m.decls.func_by_name("g").unwrap(), g)];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: false, fold_identical: true, ..Default::default() }).unwrap()
    }

    #[test]
    fn link_section_statics_go_in_the_named_section() {
        let bytes = sectioned("my_registry", "rodata", true);
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let sec = obj.section_by_name("my_registry").unwrap();
        let header = sec.elf_section_header();
        let e = object::Endianness::Little;
        assert_eq!(header.sh_type(e), elf::SHT_PROGBITS);
        // The pointer in it needs a relocation, so it must be writable.
        assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC | elf::SHF_WRITE));
        let sym = obj.symbols().find(|s| s.name() == Ok("reg")).unwrap();
        assert_eq!(sym.section_index(), Some(sec.index()));
        assert_eq!(sym.size(), 8);
        let relocs: Vec<_> = sec.relocations().collect();
        assert_eq!(relocs.len(), 1);
        assert_eq!(relocs[0].0, 0);
        let object::RelocationTarget::Symbol(target) = relocs[0].1.target() else { panic!("{:?}", relocs[0].1) };
        assert_eq!(obj.symbol_by_index(target).unwrap().name(), Ok("g"));
        // Nothing of its own is left over.
        assert!(obj.section_by_name(".rodata.reg").is_none() && obj.section_by_name(".data.reg").is_none());

        let bytes = sectioned("my_consts", "rodata", false);
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let header = obj.section_by_name("my_consts").unwrap().elf_section_header();
        assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC));
    }

    #[test]
    fn used_statics_get_gnu_retain() {
        for (named, section_name) in [(false, ".rodata.reg"), (true, "my_registry")] {
            let section = if named { " section \"my_registry\"" } else { "" };
            let src = format!("data @reg local rodata align 1 = \"x\" used{section}\n");
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
            let bytes = write(&triple, &m.decls, &[], &ObjectOptions { unwind_info: false, ..Default::default() }).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let sec = obj.section_by_name(section_name).unwrap();
            assert_eq!(sec.data().unwrap(), b"x");
            let flags = sec.elf_section_header().sh_flags(object::Endianness::Little);
            assert_eq!(flags & u64::from(elf::SHF_GNU_RETAIN), u64::from(elf::SHF_GNU_RETAIN));
        }
    }

    /// `SHF_GNU_RETAIN` is a GNU extension: GNU ld ignores OS-specific
    /// section flags of an object that does not declare the GNU ABI, and
    /// drops a `#[used]` static under `--gc-sections`.
    #[test]
    fn used_statics_declare_the_gnu_abi() {
        let object = |used: bool| {
            let src = format!("data @reg local rodata align 1 = \"x\"{}\n", if used { " used" } else { "" });
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
            write(&triple, &m.decls, &[], &ObjectOptions { unwind_info: false, ..Default::default() }).unwrap()
        };
        // e_ident[EI_OSABI]
        assert_eq!(object(true)[7], elf::ELFOSABI_GNU);
        assert_eq!(object(false)[7], elf::ELFOSABI_NONE);
    }

    #[test]
    fn compiler_used_statics_omit_gnu_retain_and_osabi() {
        let src = "data @reg local rodata align 1 = \"x\" compiler_used\n";
        let m = forge_ir::parse::parse_module(src).unwrap();
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, &m.decls, &[], &ObjectOptions { unwind_info: false, ..Default::default() }).unwrap();
        assert_eq!(bytes[7], elf::ELFOSABI_NONE);
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let sec = obj.section_by_name(".rodata.reg").unwrap();
        let flags = sec.elf_section_header().sh_flags(object::Endianness::Little);
        assert_eq!(flags & u64::from(elf::SHF_GNU_RETAIN), 0);
    }

    #[test]
    fn data_aliases_share_section_and_bind_same_name_imports() {
        let src = concat!(
            "data @impl_s local rodata align 8 = \"\\05\\00\\00\\00\\00\\00\\00\\00\"\n",
            "data @eii_s import rodata align 8 = \"\"\n",
            "data @ptr_table export rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @eii_s\n",
            "data_alias @eii_s weak @impl_s\n",
        );
        let m = forge_ir::parse::parse_module(src).unwrap();
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, &m.decls, &[], &ObjectOptions { unwind_info: false, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let impl_sym = obj.symbols().find(|s| s.name() == Ok("impl_s")).unwrap();
        let eii_syms: Vec<_> = obj.symbols().filter(|s| s.name() == Ok("eii_s")).collect();
        // Exactly one `eii_s` symbol (defined weak alias, no duplicate undefined import).
        assert_eq!(eii_syms.len(), 1);
        let eii_sym = &eii_syms[0];
        assert!(eii_sym.is_definition());
        assert!(eii_sym.is_weak());
        assert_eq!(eii_sym.section_index(), impl_sym.section_index());
        assert_eq!(eii_sym.address(), impl_sym.address());
        assert_eq!(eii_sym.size(), 8);
    }

    #[test]
    fn init_array_sections_get_their_type() {
        let e = object::Endianness::Little;
        for (name, sh_type) in [
            (".init_array", elf::SHT_INIT_ARRAY),
            (".init_array.00099", elf::SHT_INIT_ARRAY),
            (".fini_array", elf::SHT_FINI_ARRAY),
            (".preinit_array", elf::SHT_PREINIT_ARRAY),
            (".init_arrayx", elf::SHT_PROGBITS),
        ] {
            let bytes = sectioned(name, "data", true);
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let header = obj.section_by_name(name).unwrap().elf_section_header();
            assert_eq!(header.sh_type(e), sh_type, "{name}");
            assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC | elf::SHF_WRITE), "{name}");
        }
    }

    /// A `#[link_section = ".note..."]` static is an ELF note: the linker
    /// only gathers `SHT_NOTE` sections into a `PT_NOTE` segment.
    #[test]
    fn note_sections_get_their_type() {
        let e = object::Endianness::Little;
        for (name, sh_type) in [(".note.forge", elf::SHT_NOTE), (".note", elf::SHT_NOTE), (".notes", elf::SHT_NOTE), (".nota", elf::SHT_PROGBITS)] {
            let bytes = sectioned(name, "rodata", false);
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let header = obj.section_by_name(name).unwrap().elf_section_header();
            assert_eq!(header.sh_type(e), sh_type, "{name}");
            assert_eq!(header.sh_flags(e), u64::from(elf::SHF_ALLOC), "{name}");
        }
    }

    /// Every ELF object says its code needs no executable stack: without an
    /// empty, flag-less `.note.GNU-stack`, GNU linkers assume it does and
    /// mark the whole program's stack executable (`PT_GNU_STACK` RWX).
    #[test]
    fn every_object_marks_the_stack_non_executable() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let empty = forge_ir::parse::parse_module("").unwrap();
        let full = build();
        let mut objects = vec![full];
        for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl", "aarch64-linux-android"] {
            let triple = Triple::parse(target).unwrap();
            for decls in [&m.decls, &empty.decls] {
                for unwind_info in [false, true] {
                    objects.push(crate::write_object(&triple, decls, &[], &ObjectOptions { unwind_info, fold_identical: true, ..Default::default() }).unwrap());
                }
            }
        }
        for bytes in objects {
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let notes: Vec<_> = obj.sections().filter(|s| s.name() == Ok(".note.GNU-stack")).collect();
            assert_eq!(notes.len(), 1);
            let note = &notes[0];
            assert_eq!(note.size(), 0);
            let header = note.elf_section_header();
            assert_eq!(header.sh_type(object::Endianness::Little), elf::SHT_PROGBITS);
            let flags = header.sh_flags(object::Endianness::Little);
            assert_eq!(flags & u64::from(elf::SHF_EXECINSTR), 0, "executable stack requested");
            assert_eq!(flags & u64::from(elf::SHF_ALLOC | elf::SHF_WRITE), 0);
        }
    }

    /// Malformed input is an error, never a panic or an object whose
    /// relocations patch bytes outside their section.
    #[test]
    fn out_of_bounds_relocations_and_ids_are_rejected() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let f = d.func_by_name("f").unwrap();
        let ret = CompiledFunction { code: code(&[0xD65F_03C0]), relocs: vec![], align: 4, unwind: UnwindInfo::None, num_insts: 1, lsda: Vec::new(), lines: Vec::new(), cold: false, ..Default::default() };
        let with = |offset, kind, target| {
            let mut cf = ret.clone();
            cf.relocs.push(Reloc { offset, kind, target, addend: 0 });
            cf
        };
        let ext = RelocTarget::Func(d.func_by_name("ext").unwrap());
        let bad_cases = [
            (f, with(4, RelocKind::Arm64Call26, ext)),
            (f, with(2, RelocKind::Arm64Call26, ext)),
            (f, with(u32::MAX, RelocKind::Arm64Call26, ext)),
            (f, with(0, RelocKind::Abs64, ext)),
            (f, with(0, RelocKind::Arm64Call26, RelocTarget::Func(FuncId::new(9999)))),
            (f, with(0, RelocKind::Arm64Page21, RelocTarget::Data(forge_ir::DataId::new(9999)))),
            (FuncId::new(9999), ret.clone()),
        ];
        for target in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin", "aarch64-pc-windows-msvc", "x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let triple = Triple::parse(target).unwrap();
            for (id, cf) in &bad_cases {
                let r = std::panic::catch_unwind(|| crate::write_object(&triple, d, &[(*id, cf.clone())], &ObjectOptions::default()));
                assert!(r.is_ok_and(|r| r.is_err()), "{target}: {cf:?}");
            }
            // Data relocations past the end of their object.
            let mut bad = m.decls.clone();
            let tab = bad.data_by_name("tab").unwrap();
            bad.datas[tab.index()].relocs[0].offset = 4;
            assert!(crate::write_object(&triple, &bad, &[], &ObjectOptions::default()).unwrap_err().0.contains("outside the data"));
        }
        // In bounds, the same relocation is fine.
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        crate::write_object(&triple, d, &[(f, with(0, RelocKind::Arm64Call26, ext))], &ObjectOptions::default()).unwrap();
    }

    #[test]
    fn weak_import_pointer_relocations() {
        let m = forge_ir::parse::parse_module(r#"
decl @optional_fn() weak_import
data @optional_data weak_import data align 1 = ""
data @unused weak_import data align 1 = ""
data @cells local data align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @optional_fn reloc 8 @optional_data
"#).unwrap();
        for (target, abs) in [("aarch64-linux-android", elf::R_AARCH64_ABS64), ("x86_64-unknown-linux-gnu", elf::R_X86_64_64)] {
            let triple = Triple::parse(target).unwrap();
            let bytes = crate::write_object(&triple, &m.decls, &[], &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            assert!(obj.symbol_by_name("unused").is_none());
            let cells = obj.section_by_name(".data.cells").unwrap();
            let relocs: Vec<_> = cells.relocations().map(|(off, r)| {
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                let sym = obj.symbol_by_index(i).unwrap();
                assert!(sym.is_undefined() && sym.is_weak());
                assert_eq!(r.flags(), RF::Elf { r_type: abs });
                (off, sym.name().unwrap(), r.addend())
            }).collect();
            assert_eq!(relocs, [(0, "optional_fn", 0), (8, "optional_data", 0)]);
        }
        for target in ["aarch64-apple-darwin", "aarch64-pc-windows-msvc"] {
            let err = crate::write_object(&Triple::parse(target).unwrap(), &m.decls, &[], &ObjectOptions::default()).unwrap_err();
            assert!(err.0.contains("weak imports require ELF"));
        }
    }

    /// x86-64: relocation types (the 32-bit fields are relative to the end
    /// of the field), the CIE and the call frame instructions of a frame.
    #[test]
    fn x86_64_relocations_and_eh_frame() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let r = |offset: u32, kind, target, addend| Reloc { offset, kind, target, addend };
        let f = CompiledFunction {
            lines: Vec::new(),
            code: vec![
                0xE8, 0, 0, 0, 0, // call ext
                0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + msg + 2]
                0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + imp@GOTPCREL]
                0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, // data16 lea rdi, [rip + tl@TLSGD]
                0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0, // data16 data16 rex.W call __tls_get_addr
                0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, // mov rax, fs:[0]
                0x48, 0x8D, 0x80, 0, 0, 0, 0, // lea rax, [rax + tz@TPOFF + 8]
                0x48, 0x03, 0x05, 0, 0, 0, 0, // add rax, [rip + tl@GOTTPOFF]
                0xFF, 0x15, 0, 0, 0, 0, // call [rip + ext@GOTPCREL]
                0xFF, 0x25, 0, 0, 0, 0, // jmp [rip + ext@GOTPCREL]
                0xC3,
            ],
            relocs: vec![
                r(1, K::X86CallPc32, RelocTarget::Func(func("ext")), 0),
                r(8, K::X86PcRel32, data("msg"), 2),
                r(15, K::X86GotPcRel32, data("imp"), 0),
                r(23, K::X86TlsGd, data("tl"), 0),
                r(31, K::X86CallPc32, RelocTarget::LibCall(forge_codegen::LibCall::TlsGetAddr), 0),
                r(47, K::X86TpOff32, data("tz"), 8),
                r(54, K::X86GotTpOff32, data("tl"), 0),
                r(60, K::X86GotPcRel32, RelocTarget::Func(func("ext")), 0),
                r(66, K::X86GotPcRel32, RelocTarget::Func(func("ext")), 0),
            ],
            align: 16,
            // rbp frame, rbx then r12 pushed.
            unwind: UnwindInfo::CompactUnwind(0x0102_000A),
            num_insts: 11,
            lsda: Vec::new(),
            cold: false,
            ..Default::default()
        };
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &[(func("f"), f)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.architecture(), Architecture::X86_64);
        let relocs = |sec: &str| -> Vec<(u64, u32, String, i64)> {
            let s = obj.section_by_name(sec).unwrap();
            s.relocations()
                .map(|(off, r)| {
                    let RF::Elf { r_type } = r.flags() else { panic!() };
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                    (off, r_type, obj.symbol_by_index(i).unwrap().name().unwrap().to_string(), r.addend())
                })
                .collect()
        };
        let want: Vec<(u64, u32, &str, i64)> = vec![
            (1, elf::R_X86_64_PLT32, "ext", -4),
            (8, elf::R_X86_64_PC32, "msg", -2),
            (15, elf::R_X86_64_REX_GOTPCRELX, "imp", -4),
            (23, elf::R_X86_64_TLSGD, "tl", -4),
            (31, elf::R_X86_64_PLT32, "__tls_get_addr", -4),
            // Absolute offset from the thread pointer: no PC bias.
            (47, elf::R_X86_64_TPOFF32, "tz", 8),
            (54, elf::R_X86_64_GOTTPOFF, "tl", -4),
            // Calls and tail calls through the GOT: relaxable to direct ones.
            (60, elf::R_X86_64_GOTPCRELX, "ext", -4),
            (66, elf::R_X86_64_GOTPCRELX, "ext", -4),
        ];
        let have = relocs(".text.f");
        assert_eq!(have.iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), want);
        assert_eq!(relocs(".data.rel.ro.tab"), vec![(0, elf::R_X86_64_64, "g".to_string(), 0)]);

        let sec = obj.section_by_name(".eh_frame").unwrap();
        let eh = sec.data().unwrap();
        // CIE: code align 1, data align -8, return address column 16, pcrel
        // sdata4, CFA = rsp + 8, return address at CFA - 8.
        assert_eq!(&eh[8..12], b"\x01zR\0");
        assert_eq!(&eh[12..22], [1, 0x78, 16, 1, 0x1b, 0x0c, 7, 8, 0x90, 1]);
        let cie_len = u32::from_le_bytes(eh[0..4].try_into().unwrap()) as usize;
        let fde = &eh[4 + cie_len..];
        assert_eq!(u32::from_le_bytes(fde[12..16].try_into().unwrap()), 71, "pc range");
        // push rbp; mov rbp, rsp; push rbx; push r12.
        assert_eq!(&fde[17..31], [0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x83, 3, 0x42, 0x8c, 4]);
        let (off, r) = sec.relocations().next().unwrap();
        assert_eq!((off as usize, r.flags()), (4 + cie_len + 8, RF::Elf { r_type: elf::R_X86_64_PC32 }));
        // Frameless: no instructions; an unknown encoding is refused.
        assert_eq!(x86_64_cfi(0x0201_0000, 0), Some(vec![]));
        assert_eq!(x86_64_cfi(0x0301_0000, 0), None);
        // Deferred prologue advances loc before prologue CFI.
        assert_eq!(
            x86_64_cfi(0x0102_000A, 6),
            Some(vec![0x46, 0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x83, 3, 0x42, 0x8c, 4])
        );
        assert_eq!(aarch64_cfi(0x0400_0001, 8).unwrap()[0], DW_CFA_ADVANCE_LOC | 2);
        // Compact unwind only supports up to 5 GPRs from {rbx, r12..r15};
        // codes 6/7 (or >5 regs) are invalid compact unwind and must use DwarfCfi.
        assert_eq!(x86_64_cfi(0x0102_0067, 0), None);
        assert_eq!(x86_64_cfi(0x0106_0000, 0), None);
    }

    #[test]
    fn eh_frame_records() {
        let bytes = build();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let sec = obj.section_by_name(".eh_frame").unwrap();
        let data = sec.data().unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        assert!(data.len().is_multiple_of(8), ".eh_frame section length must be a multiple of 8");
        // Walk the records: one CIE, then an FDE per function with unwind info.
        let mut at = 0;
        let mut fdes = Vec::new();
        while at < data.len() {
            let len = u32_at(at) as usize;
            assert!(len > 0 && (len + 4).is_multiple_of(4), "record at {at} has length {len}");
            let id = u32_at(at + 4);
            if at == 0 {
                assert_eq!(id, 0);
                assert_eq!(&data[8..12], b"\x01zR\0");
                // code align 4, data align -8, return address x30, pcrel sdata4, CFA = sp + 0.
                assert_eq!(&data[12..20], [4, 0x78, 30, 1, 0x1b, 0x0c, 31, 0]);
            } else {
                assert_eq!(id as usize, at + 4, "CIE pointer");
                fdes.push((at + 8, u32_at(at + 12), data[at + 17..at + 4 + len].to_vec()));
            }
            at += 4 + len;
        }
        assert_eq!(fdes.len(), 3);
        // pc begin is relocated against each function's section.
        let targets: Vec<(u64, String)> = sec
            .relocations()
            .map(|(off, r)| {
                assert_eq!(r.flags(), RF::Elf { r_type: elf::R_AARCH64_PREL32 });
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                let s = obj.symbol_by_index(i).unwrap();
                (off, obj.section_by_index(s.section_index().unwrap()).unwrap().name().unwrap().to_string())
            })
            .collect();
        let want: Vec<(u64, String)> =
            fdes.iter().zip([".text.f", ".text.g", ".text.w"]).map(|(f, n)| (f.0 as u64, n.to_string())).collect();
        assert_eq!(targets, want);
        assert_eq!(fdes.iter().map(|f| f.1).collect::<Vec<_>>(), [48, 4, 4]);
        let strip = |v: &[u8]| v[..v.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1)].to_vec();
        // f: stp d9, d8, [sp, #-48]! / stp x20, x19, [sp, #16] / stp x29, x30, [sp, #32] / add x29, sp, #32
        assert_eq!(
            strip(&fdes[0].2),
            [
                0x41, 0x0e, 48, 0x05, 72, 5, 0x05, 73, 6, // d8 at CFA-40, d9 at CFA-48
                0x41, 0x93, 3, 0x94, 4, // x19 at CFA-24, x20 at CFA-32
                0x41, 0x9d, 2, 0x9e, 1, // x29 at CFA-16, x30 at CFA-8
                0x41, 0x0c, 29, 16, // CFA = x29 + 16
            ]
        );
        // g: frameless leaf.
        assert!(strip(&fdes[1].2).is_empty());
        // w: stp x29, x30, [sp, #-16]! / mov x29, sp (n == 0 uses 2-byte DW_CFA_def_cfa_register)
        assert_eq!(strip(&fdes[2].2), [0x41, 0x0e, 16, 0x9d, 2, 0x9e, 1, 0x41, 0x0d, 29]);
    }

    /// The x86-64 psABI types `.eh_frame` as `SHT_X86_64_UNWIND` (LLVM does
    /// the same); AArch64 has no such type and keeps `SHT_PROGBITS`.
    #[test]
    fn eh_frame_has_the_target_unwind_type() {
        let e = object::Endianness::Little;
        let m = forge_ir::parse::parse_module("func @f() export {\nblock0:\n  return\n}\n").unwrap();
        for (target, x86) in [("x86_64-unknown-linux-gnu", true), ("aarch64-unknown-linux-gnu", false)] {
            let triple = Triple::parse(target).unwrap();
            let body = if x86 { vec![0xC3] } else { code(&[0xD65F_03C0]) };
            let funcs = [(m.decls.func_by_name("f").unwrap(), CompiledFunction { code: body, align: 4, ..Default::default() })];
            let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let hdr = obj.section_by_name(".eh_frame").unwrap().elf_section_header();
            let want = if x86 { elf::SHT_X86_64_UNWIND } else { elf::SHT_PROGBITS };
            assert_eq!(hdr.sh_type(e), want, "{target}");
            assert_eq!(hdr.sh_flags(e), u64::from(elf::SHF_ALLOC), "{target}");
            assert_eq!(hdr.sh_addralign(e), 8, "{target}");
            assert_eq!(hdr.sh_link(e), 0, "{target}");
            assert_eq!(hdr.sh_info(e), 0, "{target}");
        }
    }

    /// A function with landing pads: LSDA section, "zPLR" CIE, personality slot.
    #[test]
    fn lsda_and_personality() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |lsda: &[u8]| CompiledFunction {
            lines: Vec::new(),
            code: code(&[0xD65F_03C0]),
            relocs: vec![],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 1,
            lsda: lsda.to_vec(),
            cold: false,
            ..Default::default()
        };
        let table = [0xff, 0xff, 0x01, 0x04, 0x00, 0x04, 0x00, 0x00];
        let funcs = vec![(func("f"), cf(&[])), (func("g"), cf(&table)), (func("l"), cf(&table))];
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name(".gcc_except_table.g").unwrap().data().unwrap(), table);
        assert!(obj.section_by_name(".gcc_except_table.l").is_none());
        assert!(obj.section_by_name(".gcc_except_table.f").is_none());

        // The personality slot: hidden, weak, 8 bytes pointing to the routine.
        let slot = obj.symbols().find(|s| s.name() == Ok("DW.ref.rust_eh_personality")).unwrap();
        let object::SymbolFlags::Elf { st_info, st_other } = slot.flags() else { panic!() };
        assert_eq!((st_info >> 4, st_info & 15, st_other, slot.size()), (elf::STB_WEAK, elf::STT_OBJECT, elf::STV_HIDDEN, 8));
        let slot_sec = obj.section_by_name(".data.rel.ro.DW.ref.rust_eh_personality").unwrap();
        let target = |r: &object::Relocation| {
            let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
            let s = obj.symbol_by_index(i).unwrap();
            match s.section_index() {
                Some(sec) if s.kind() == object::SymbolKind::Section => obj.section_by_index(sec).unwrap().name().unwrap().to_string(),
                _ => s.name().unwrap().to_string(),
            }
        };
        let rs: Vec<_> = slot_sec.relocations().map(|(o, r)| (o, r.flags(), target(&r))).collect();
        assert_eq!(rs, vec![(0, RF::Elf { r_type: elf::R_AARCH64_ABS64 }, "rust_eh_personality".to_string())]);

        let sec = obj.section_by_name(".eh_frame").unwrap();
        let data = sec.data().unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        // CIE 0 is "zR"; CIE 1 is "zPLR".
        let c1 = 4 + u32_at(0) as usize;
        assert_eq!(&data[8..12], b"\x01zR\0");
        assert_eq!(u32_at(c1 + 4), 0);
        assert_eq!(&data[c1 + 8..c1 + 14], b"\x01zPLR\0");
        // code align, data align, return register, 7 bytes: P encoding + pointer, L, R encodings.
        assert_eq!(&data[c1 + 14..c1 + 19], [4, 0x78, 30, 7, 0x9b]);
        assert_eq!(&data[c1 + 23..c1 + 28], [0x1b, 0x1b, 0x0c, 31, 0]);
        assert!(data.len().is_multiple_of(8), ".eh_frame section length must be a multiple of 8");
        // FDEs: f under CIE 0 without augmentation data, g and l under CIE 1 with an LSDA pointer.
        let mut at = c1 + 4 + u32_at(c1) as usize;
        let mut fdes = Vec::new();
        while at < data.len() {
            let len = u32_at(at) as usize;
            assert!(len > 0 && (len + 4).is_multiple_of(4), "record at {at} has length {len}");
            fdes.push((at, at + 4 - u32_at(at + 4) as usize, data[at + 16]));
            at += 4 + len;
        }
        assert_eq!(fdes.iter().map(|f| (f.1, f.2)).collect::<Vec<_>>(), [(0, 0), (c1, 4), (c1, 4)]);
        let rs: Vec<_> = sec.relocations().map(|(o, r)| (o as usize, r.flags(), target(&r))).collect();
        let prel = RF::Elf { r_type: elf::R_AARCH64_PREL32 };
        let mut want = vec![
            (fdes[0].0 + 8, prel, ".text.f".to_string()),
            (fdes[1].0 + 8, prel, ".text.g".to_string()),
            (fdes[1].0 + 17, prel, ".gcc_except_table.g".to_string()),
            (fdes[2].0 + 8, prel, ".text.l".to_string()),
            (fdes[2].0 + 17, prel, ".gcc_except_table.g".to_string()),
            (c1 + 19, prel, "DW.ref.rust_eh_personality".to_string()),
        ];
        // In address order (GNU ld needs that to build `.eh_frame_hdr`).
        want.sort_by_key(|w| w.0);
        assert_eq!(rs, want);
    }

    /// The same on x86-64: `R_X86_64_PC32` for the pc-relative fields of
    /// `.eh_frame` (functions, LSDAs, the personality slot) and
    /// `R_X86_64_64` in the slot.
    #[test]
    fn lsda_and_personality_x86_64() {
        let m = forge_ir::parse::parse_module(IR).unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let cf = |lsda: &[u8]| CompiledFunction {
            lines: Vec::new(),
            code: vec![0xC3],
            relocs: vec![],
            align: 16,
            unwind: UnwindInfo::CompactUnwind(0x0102_000A),
            num_insts: 1,
            lsda: lsda.to_vec(),
            cold: false,
            ..Default::default()
        };
        let table = [0xff, 0xff, 0x01, 0x04, 0x00, 0x01, 0x00, 0x00];
        let funcs = vec![(func("f"), cf(&[])), (func("g"), cf(&table))];
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name(".gcc_except_table.g").unwrap().data().unwrap(), table);
        assert!(obj.section_by_name(".gcc_except_table.f").is_none());
        let target = |r: &object::Relocation| {
            let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
            let s = obj.symbol_by_index(i).unwrap();
            match s.section_index() {
                Some(sec) if s.kind() == object::SymbolKind::Section => obj.section_by_index(sec).unwrap().name().unwrap().to_string(),
                _ => s.name().unwrap().to_string(),
            }
        };
        let slot_sec = obj.section_by_name(".data.rel.ro.DW.ref.rust_eh_personality").unwrap();
        let rs: Vec<_> = slot_sec.relocations().map(|(o, r)| (o, r.flags(), r.addend(), target(&r))).collect();
        assert_eq!(rs, vec![(0, RF::Elf { r_type: elf::R_X86_64_64 }, 0, "rust_eh_personality".to_string())]);

        let sec = obj.section_by_name(".eh_frame").unwrap();
        let data = sec.data().unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        let c1 = 4 + u32_at(0) as usize;
        assert_eq!(&data[c1 + 8..c1 + 14], b"\x01zPLR\0");
        // code align 1, data align -8, return address column 16, then P, L, R.
        assert_eq!(&data[c1 + 14..c1 + 19], [1, 0x78, 16, 7, 0x9b]);
        assert_eq!(&data[c1 + 23..c1 + 25], [0x1b, 0x1b]);
        let f = c1 + 4 + u32_at(c1) as usize;
        let g = f + 4 + u32_at(f) as usize;
        assert_eq!((f + 4 - u32_at(f + 4) as usize, data[f + 16]), (0, 0));
        assert_eq!((g + 4 - u32_at(g + 4) as usize, data[g + 16]), (c1, 4));
        // Data fields: the addend is 0 (no -4 as in an instruction operand).
        let rs: Vec<_> = sec.relocations().map(|(o, r)| (o as usize, r.flags(), r.addend(), target(&r))).collect();
        let pc32 = RF::Elf { r_type: elf::R_X86_64_PC32 };
        assert_eq!(
            rs,
            vec![
                (c1 + 19, pc32, 0, "DW.ref.rust_eh_personality".to_string()),
                (f + 8, pc32, 0, ".text.f".to_string()),
                (g + 8, pc32, 0, ".text.g".to_string()),
                (g + 17, pc32, 0, ".gcc_except_table.g".to_string()),
            ]
        );
    }

    #[test]
    fn verbatim_x01_symbols_strip_prefix_on_elf() {
        let mut m = forge_ir::Module::new();
        let imp_cpp = m.declare_func("\x01_ZN7SkPaint8setColorEj", Default::default(), Linkage::Import);
        let imp_weak = m.declare_func("\x01_ZN7SkPaint5resetEv", Default::default(), Linkage::WeakImport);
        let imp_data = m.declare_data("\x01_ZN8SkString9gEmptyRecE", Linkage::Import, DataKind::ReadOnly);
        let exp_fn = m.declare_func("\x01_ZN4Demo3runEv", Default::default(), Linkage::Export);
        let exp_data = m.declare_data("\x01_ZN4Demo5valueE", Linkage::Export, DataKind::ReadOnly);
        m.decls.datas[exp_data.index()].bytes = vec![42, 0, 0, 0];
        m.decls.datas[exp_data.index()].align = 4;

        for triple_str in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let triple = Triple::parse(triple_str).unwrap();
            let (call_kind, data_kind, code) = if triple.arch == Arch::X86_64 {
                (RelocKind::X86CallPc32, RelocKind::X86PcRel32, vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3])
            } else {
                (
                    RelocKind::Arm64Call26,
                    RelocKind::Arm64Page21,
                    [0x9400_0000u32, 0x9400_0000, 0x9000_0000, 0xD65F_03C0].into_iter().flat_map(u32::to_le_bytes).collect(),
                )
            };
            let relocs = if triple.arch == Arch::X86_64 {
                vec![
                    forge_codegen::Reloc { offset: 1, kind: call_kind, target: RelocTarget::Func(imp_cpp), addend: 0 },
                    forge_codegen::Reloc { offset: 6, kind: call_kind, target: RelocTarget::Func(imp_weak), addend: 0 },
                    forge_codegen::Reloc { offset: 13, kind: data_kind, target: RelocTarget::Data(imp_data), addend: 0 },
                ]
            } else {
                vec![
                    forge_codegen::Reloc { offset: 0, kind: call_kind, target: RelocTarget::Func(imp_cpp), addend: 0 },
                    forge_codegen::Reloc { offset: 4, kind: call_kind, target: RelocTarget::Func(imp_weak), addend: 0 },
                    forge_codegen::Reloc { offset: 8, kind: data_kind, target: RelocTarget::Data(imp_data), addend: 0 },
                ]
            };
            let cf = CompiledFunction { code, relocs, align: 4, ..Default::default() };
            let bytes = write(&triple, &m.decls, &[(exp_fn, cf)], &ObjectOptions::default()).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let names: Vec<String> = obj.symbols().filter_map(|s| s.name().ok().map(str::to_string)).collect();
            assert!(names.iter().any(|n| n == "_ZN7SkPaint8setColorEj"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN7SkPaint5resetEv"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN8SkString9gEmptyRecE"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN4Demo3runEv"), "{triple_str}: {names:?}");
            assert!(names.iter().any(|n| n == "_ZN4Demo5valueE"), "{triple_str}: {names:?}");
            assert!(!names.iter().any(|n| n.contains('\x01')), "{triple_str}: {names:?}");
            assert!(obj.section_by_name(".text._ZN4Demo3runEv").is_some(), "{triple_str}");
            assert!(obj.section_by_name(".rodata._ZN4Demo5valueE").is_some(), "{triple_str}");
            let weak_sym = obj.symbol_by_name("_ZN7SkPaint5resetEv").unwrap();
            assert!(weak_sym.is_weak() && weak_sym.is_undefined(), "{triple_str}");
        }
    }

    fn decode_uleb_list(mut bytes: &[u8]) -> Vec<u64> {
        let mut out = Vec::new();
        while !bytes.is_empty() {
            let (mut val, mut shift) = (0u64, 0u32);
            loop {
                let b = bytes[0];
                bytes = &bytes[1..];
                val |= u64::from(b & 0x7f) << shift;
                if b & 0x80 == 0 {
                    break;
                }
                shift += 7;
            }
            out.push(val);
        }
        out
    }

    #[test]
    fn llvm_addrsig_section_and_soundness() {
        let m = forge_ir::parse::parse_module(
            r#"
decl @direct_imp() import
decl @addr_imp() import
decl @vtable_imp() import
data @named_static export rodata align 8 = "\01\00\00\00\00\00\00\00"
data @static_from_anon export rodata align 8 = "\02\00\00\00\00\00\00\00"
data @__forge_alloc.0 local rodata align 1 = "hi\00"
data @__forge_alloc.1 local rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @vtable_fn reloc 8 @vtable_imp reloc 16 @static_from_anon reloc 24 @__forge_alloc.0
data @user_fn_table export rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @table_fn
func @caller() export {
block0:
  return
}
func @direct_local() local {
block0:
  return
}
func @addr_local() local {
block0:
  return
}
func @vtable_fn() export {
block0:
  return
}
func @table_fn() export {
block0:
  return
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let func = |n: &str| d.func_by_name(n).unwrap();
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let e = object::Endianness::Little;

        for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let triple = Triple::parse(target).unwrap();
            let caller = if triple.arch == Arch::X86_64 {
                CompiledFunction {
                    code: vec![
                        0xE8, 0, 0, 0, 0, // call direct_imp
                        0xE8, 0, 0, 0, 0, // call direct_local
                        0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + addr_local]
                        0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + addr_imp@GOTPCREL]
                        0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + named_static]
                        0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + __forge_alloc.1]
                        0xC3,
                    ],
                    relocs: vec![
                        Reloc { offset: 1, kind: K::X86CallPc32, target: RelocTarget::Func(func("direct_imp")), addend: 0 },
                        Reloc { offset: 6, kind: K::X86CallPc32, target: RelocTarget::Func(func("direct_local")), addend: 0 },
                        Reloc { offset: 13, kind: K::X86PcRel32, target: RelocTarget::Func(func("addr_local")), addend: 0 },
                        Reloc { offset: 20, kind: K::X86GotPcRel32, target: RelocTarget::Func(func("addr_imp")), addend: 0 },
                        Reloc { offset: 27, kind: K::X86PcRel32, target: data("named_static"), addend: 0 },
                        Reloc { offset: 34, kind: K::X86PcRel32, target: data("__forge_alloc.1"), addend: 0 },
                    ],
                    align: 16,
                    ..Default::default()
                }
            } else {
                CompiledFunction {
                    code: code(&[
                        0x9400_0000, // bl direct_imp
                        0x9400_0000, // bl direct_local
                        0x9000_0000, // adrp x0, addr_local
                        0x9000_0000, // adrp x0, :got:addr_imp
                        0x9000_0000, // adrp x0, named_static
                        0x9000_0000, // adrp x0, __forge_alloc.1
                        0xD65F_03C0,
                    ]),
                    relocs: vec![
                        Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(func("direct_imp")), addend: 0 },
                        Reloc { offset: 4, kind: K::Arm64Call26, target: RelocTarget::Func(func("direct_local")), addend: 0 },
                        Reloc { offset: 8, kind: K::Arm64Page21, target: RelocTarget::Func(func("addr_local")), addend: 0 },
                        Reloc { offset: 12, kind: K::Arm64GotPage21, target: RelocTarget::Func(func("addr_imp")), addend: 0 },
                        Reloc { offset: 16, kind: K::Arm64Page21, target: data("named_static"), addend: 0 },
                        Reloc { offset: 20, kind: K::Arm64Page21, target: data("__forge_alloc.1"), addend: 0 },
                    ],
                    align: 4,
                    ..Default::default()
                }
            };
            let ret_fn = |b: Vec<u8>| CompiledFunction { code: b, align: 4, ..Default::default() };
            let ret_bytes = if triple.arch == Arch::X86_64 { vec![0xC3] } else { code(&[0xD65F_03C0]) };
            let funcs = vec![
                (func("caller"), caller),
                (func("direct_local"), ret_fn(ret_bytes.clone())),
                (func("addr_local"), ret_fn(ret_bytes.clone())),
                (func("vtable_fn"), ret_fn(ret_bytes.clone())),
                (func("table_fn"), ret_fn(ret_bytes)),
            ];
            let bytes = write(&triple, d, &funcs, &ObjectOptions { unwind_info: false, fold_identical: false, static_reloc: false, ..Default::default() }).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let addrsig = obj.section_by_name(".llvm_addrsig").expect("missing .llvm_addrsig");
            let hdr = addrsig.elf_section_header();
            assert_eq!(hdr.sh_type(e), SHT_LLVM_ADDRSIG, "{target}");
            assert_eq!(hdr.sh_flags(e), u64::from(elf::SHF_EXCLUDE), "{target}");
            assert_eq!(hdr.sh_addralign(e), 1, "{target}");
            assert_eq!(hdr.sh_entsize(e), 0, "{target}");
            assert_eq!(hdr.sh_info(e), 0, "{target}");
            let symtab = obj.section_by_name(".symtab").unwrap();
            assert_eq!(hdr.sh_link(e) as usize, symtab.index().0, "{target}");

            let indices = decode_uleb_list(addrsig.data().unwrap());
            assert!(indices.windows(2).all(|w| w[0] < w[1]), "{target}: not strictly ascending: {indices:?}");
            let mut names = Vec::new();
            for idx in indices {
                assert_ne!(idx, 0, "{target}: STN_UNDEF must not be in .llvm_addrsig");
                let sym = obj.symbol_by_index(object::SymbolIndex(idx as usize)).unwrap();
                assert_ne!(sym.kind(), object::SymbolKind::Section, "{target}: STT_SECTION in .llvm_addrsig");
                assert_ne!(sym.kind(), object::SymbolKind::File, "{target}: STT_FILE in .llvm_addrsig");
                names.push(sym.name().unwrap().to_string());
            }
            names.sort();
            // Direct call targets (`direct_imp`, `direct_local`), vtable function targets
            // (`vtable_fn`, `vtable_imp`), and anonymous constants (`__forge_alloc.*`) are
            // excluded; address-taken functions, user-table function pointers, and named
            // statics (even when referenced from anonymous promoted constants) are included.
            assert_eq!(
                names,
                ["addr_imp", "addr_local", "named_static", "static_from_anon", "table_fn"],
                "{target}"
            );
        }

        // Empty object: valid empty `.llvm_addrsig` with `sh_link == .symtab`.
        let empty = forge_ir::parse::parse_module("").unwrap();
        let bytes = write(&Triple::parse("x86_64-unknown-linux-gnu").unwrap(), &empty.decls, &[], &ObjectOptions::default()).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let addrsig = obj.section_by_name(".llvm_addrsig").unwrap();
        assert_eq!(addrsig.size(), 0);
        assert_eq!(addrsig.elf_section_header().sh_type(e), SHT_LLVM_ADDRSIG);
        assert_eq!(addrsig.elf_section_header().sh_flags(e), u64::from(elf::SHF_EXCLUDE));
        assert_eq!(addrsig.elf_section_header().sh_link(e) as usize, obj.section_by_name(".symtab").unwrap().index().0);
    }

    #[test]
    fn llvm_addrsig_encodes_multibyte_uleb128_indices() {
        let mut ir = String::new();
        for i in 0..160 {
            ir.push_str(&format!("func @f{i}() export {{\nblock0:\n  return\n}}\n"));
        }
        ir.push_str("data @ptr_table export rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @f159\n");
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let funcs: Vec<_> = (0..160)
            .map(|i| (m.decls.func_by_name(&format!("f{i}")).unwrap(), CompiledFunction { code: vec![0xC3], align: 4, ..Default::default() }))
            .collect();
        let bytes = write(&Triple::parse("x86_64-unknown-linux-gnu").unwrap(), &m.decls, &funcs, &ObjectOptions::default()).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let addrsig = obj.section_by_name(".llvm_addrsig").unwrap();
        let raw = addrsig.data().unwrap();
        assert!(raw.len() >= 2, "expected multi-byte ULEB128 for symbol index >= 128, got {raw:?}");
        let indices = decode_uleb_list(raw);
        assert_eq!(indices.len(), 1);
        assert!(indices[0] >= 128);
        assert_eq!(obj.symbol_by_index(object::SymbolIndex(indices[0] as usize)).unwrap().name(), Ok("f159"));
    }

    #[test]
    fn llvm_addrsig_skips_calls_through_the_got() {
        let m = forge_ir::parse::parse_module(
            r#"
decl @got_call() import
decl @got_tail() import
decl @got_load() import
decl @got_push() import
decl @called_and_loaded() import
func @caller() export {
block0:
  return
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let got = |offset, n: &str| Reloc { offset, kind: K::X86GotPcRel32, target: RelocTarget::Func(d.func_by_name(n).unwrap()), addend: 0 };
        let caller = CompiledFunction {
            code: vec![
                0xFF, 0x15, 0, 0, 0, 0, // call [rip + got_call@GOTPCREL]
                0xFF, 0x15, 0, 0, 0, 0, // call [rip + called_and_loaded@GOTPCREL]
                0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + got_load@GOTPCREL]
                0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + called_and_loaded@GOTPCREL]
                0xFF, 0x35, 0, 0, 0, 0, // push [rip + got_push@GOTPCREL]
                0xFF, 0x25, 0, 0, 0, 0, // jmp [rip + got_tail@GOTPCREL]
            ],
            relocs: vec![
                got(2, "got_call"),
                got(8, "called_and_loaded"),
                got(15, "got_load"),
                got(22, "called_and_loaded"),
                got(28, "got_push"),
                got(34, "got_tail"),
            ],
            align: 16,
            ..Default::default()
        };
        let funcs = vec![(d.func_by_name("caller").unwrap(), caller)];
        let opts = ObjectOptions { unwind_info: false, fold_identical: false, static_reloc: false, ..Default::default() };
        let bytes = write(&Triple::parse("x86_64-unknown-linux-gnu").unwrap(), d, &funcs, &opts).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();

        // The calls are relaxable GOT calls, the loads GOT loads.
        let text = obj.section_by_name(".text.caller").unwrap();
        let have: Vec<(u64, u32, String)> = text
            .relocations()
            .map(|(off, r)| {
                let RF::Elf { r_type } = r.flags() else { panic!() };
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                (off, r_type, obj.symbol_by_index(i).unwrap().name().unwrap().to_string())
            })
            .collect();
        let want = [
            (2, elf::R_X86_64_GOTPCRELX, "got_call"),
            (8, elf::R_X86_64_GOTPCRELX, "called_and_loaded"),
            (15, elf::R_X86_64_REX_GOTPCRELX, "got_load"),
            (22, elf::R_X86_64_REX_GOTPCRELX, "called_and_loaded"),
            (28, elf::R_X86_64_GOTPCREL, "got_push"),
            (34, elf::R_X86_64_GOTPCRELX, "got_tail"),
        ];
        assert_eq!(have.iter().map(|(o, t, n)| (*o, *t, n.as_str())).collect::<Vec<_>>(), want);

        // Only what reads a GOT slot as data takes the address: `lld
        // --icf=safe` may still fold a function that is only called.
        let addrsig = obj.section_by_name(".llvm_addrsig").unwrap();
        let mut names: Vec<_> = decode_uleb_list(addrsig.data().unwrap())
            .into_iter()
            .map(|i| obj.symbol_by_index(object::SymbolIndex(i as usize)).unwrap().name().unwrap().to_string())
            .collect();
        names.sort();
        assert_eq!(names, ["called_and_loaded", "got_load", "got_push"]);
    }

    #[test]
    fn mixed_direct_plt32_and_gotpcrelx_calls_keep_addrsig_clean() {
        let m = forge_ir::parse::parse_module(
            r#"
decl @_RNvNtCscore9panicking5panic() import
decl @malloc() import
decl @taken_fn() import
func @local_helper() local {
block0:
  return
}
func @caller() export {
block0:
  return
}
"#,
        )
        .unwrap();
        let d = &m.decls;
        let rel = |offset, kind, n: &str| Reloc { offset, kind, target: RelocTarget::Func(d.func_by_name(n).unwrap()), addend: 0 };
        let caller = CompiledFunction {
            code: vec![
                0xE8, 0, 0, 0, 0, // call local_helper (5B)
                0xE8, 0, 0, 0, 0, // call _RNvNtCscore9panicking5panic (5B)
                0xFF, 0x15, 0, 0, 0, 0, // call [rip + malloc@GOTPCREL] (6B)
                0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + taken_fn@GOTPCREL] (7B)
                0xE9, 0, 0, 0, 0, // jmp _RNvNtCscore9panicking5panic (5B)
            ],
            relocs: vec![
                rel(1, K::X86CallPc32, "local_helper"),
                rel(6, K::X86CallPc32, "_RNvNtCscore9panicking5panic"),
                rel(12, K::X86GotPcRel32, "malloc"),
                rel(19, K::X86GotPcRel32, "taken_fn"),
                rel(24, K::X86CallPc32, "_RNvNtCscore9panicking5panic"),
            ],
            align: 16,
            ..Default::default()
        };
        let local_helper = CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() };
        let funcs = vec![
            (d.func_by_name("local_helper").unwrap(), local_helper),
            (d.func_by_name("caller").unwrap(), caller),
        ];
        let opts = ObjectOptions { unwind_info: false, fold_identical: false, static_reloc: false, ..Default::default() };
        let bytes = write(&Triple::parse("x86_64-unknown-linux-gnu").unwrap(), d, &funcs, &opts).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();

        let text = obj.section_by_name(".text.caller").unwrap();
        let have: Vec<(u64, u32, String, i64)> = text
            .relocations()
            .map(|(off, r)| {
                let RF::Elf { r_type } = r.flags() else { panic!() };
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                (off, r_type, obj.symbol_by_index(i).unwrap().name().unwrap().to_string(), r.addend())
            })
            .collect();
        let want = [
            (1, elf::R_X86_64_PLT32, "local_helper", -4),
            (6, elf::R_X86_64_PLT32, "_RNvNtCscore9panicking5panic", -4),
            (12, elf::R_X86_64_GOTPCRELX, "malloc", -4),
            (19, elf::R_X86_64_REX_GOTPCRELX, "taken_fn", -4),
            (24, elf::R_X86_64_PLT32, "_RNvNtCscore9panicking5panic", -4),
        ];
        assert_eq!(have.iter().map(|(o, t, n, a)| (*o, *t, n.as_str(), *a)).collect::<Vec<_>>(), want);

        let addrsig = obj.section_by_name(".llvm_addrsig").unwrap();
        let names: Vec<_> = decode_uleb_list(addrsig.data().unwrap())
            .into_iter()
            .map(|i| obj.symbol_by_index(object::SymbolIndex(i as usize)).unwrap().name().unwrap().to_string())
            .collect();
        assert_eq!(names, ["taken_fn"]);
    }

    #[test]
    fn static_reloc_places_relocated_rodata_in_rodata() {
        let m = forge_ir::parse::parse_module(
            r#"
data @named_tab export rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @target
data @__forge_alloc.0 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @target
func @target() export {
block0:
  return
}
"#,
        )
        .unwrap();
        let e = object::Endianness::Little;
        for (triple_str, abs_reloc) in [
            ("x86_64-unknown-linux-gnu", elf::R_X86_64_64),
            ("aarch64-unknown-linux-gnu", elf::R_AARCH64_ABS64),
        ] {
            let triple = Triple::parse(triple_str).unwrap();
            let ret = if triple.arch == Arch::X86_64 { vec![0xC3] } else { code(&[0xD65F_03C0]) };
            let funcs = [(m.decls.func_by_name("target").unwrap(), CompiledFunction { code: ret, align: 4, ..Default::default() })];

            // Default (PIC/PIE-safe): relocated rodata lives in `.data.rel.ro.*`.
            let pic_bytes = write(&triple, &m.decls, &funcs, &ObjectOptions::default()).unwrap();
            let pic_obj = ElfFile64::<object::Endianness>::parse(&*pic_bytes).unwrap();
            for name in [".data.rel.ro.named_tab", ".data.rel.ro.__forge_alloc.0"] {
                let sec = pic_obj.section_by_name(name).unwrap_or_else(|| panic!("{triple_str}: missing {name}"));
                assert_eq!(sec.elf_section_header().sh_flags(e), u64::from(elf::SHF_ALLOC | elf::SHF_WRITE));
            }
            assert!(pic_obj.section_by_name(".rodata.named_tab").is_none());
            assert!(pic_obj.section_by_name(".rodata.__forge_alloc.0").is_none());

            // Static relocation model: relocated rodata lives in `.rodata.*` (read-only).
            let static_bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { static_reloc: true, ..Default::default() }).unwrap();
            let static_obj = ElfFile64::<object::Endianness>::parse(&*static_bytes).unwrap();
            assert!(!static_obj.sections().any(|s| s.name().is_ok_and(|n| n.starts_with(".data.rel.ro"))), "{triple_str}");
            for name in [".rodata.named_tab", ".rodata.__forge_alloc.0"] {
                let sec = static_obj.section_by_name(name).unwrap_or_else(|| panic!("{triple_str}: missing {name}"));
                assert_eq!(sec.elf_section_header().sh_flags(e), u64::from(elf::SHF_ALLOC));
                let relocs: Vec<_> = sec.relocations().collect();
                assert_eq!(relocs.len(), 1);
                assert_eq!(relocs[0].1.flags(), RF::Elf { r_type: abs_reloc });
            }
        }
    }

    #[test]
    fn lld_icf_safe_folds_only_non_addrsig_functions() {
        let find_tool = |name: &str, subdir: &str| -> Option<std::path::PathBuf> {
            let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
            if !out.status.success() {
                return None;
            }
            let sysroot = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            let lib = sysroot.join("lib").join("rustlib");
            for entry in std::fs::read_dir(&lib).ok()?.flatten() {
                let p = entry.path().join("bin").join(subdir).join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
            None
        };
        let Some(lld) = find_tool("ld.lld", "gcc-ld") else { return };
        let readobj = find_tool("llvm-readobj", "");

        // Two separate ELF objects with identical function bodies:
        // - `fold_a` & `fold_b`: only called directly -> folded by `lld --icf=safe`
        // - `vt_a` & `vt_b`: only referenced by `__forge_alloc.*` vtables -> folded by `lld --icf=safe`
        // - `uniq_a` & `uniq_b`: address taken (code lea / user static table) -> kept distinct!
        let make_obj = |ir: &str, body_fn: &str, entry_relocs: Option<&[(&str, K)]>, extra_fns: &[&str]| -> Vec<u8> {
            let m = forge_ir::parse::parse_module(ir).unwrap();
            let d = &m.decls;
            let func = |n: &str| d.func_by_name(n).unwrap();
            let mut funcs = Vec::new();
            // Distinct 5-byte function bodies per group (mov eax, <imm>; ret).
            let imm_body = |imm: u32| -> Vec<u8> {
                let mut v = vec![0xB8];
                v.extend_from_slice(&imm.to_le_bytes());
                v.push(0xC3);
                v
            };
            if let Some(relocs) = entry_relocs {
                let mut code = Vec::new();
                let mut rs = Vec::new();
                for &(name, kind) in relocs {
                    if kind == K::X86CallPc32 {
                        code.push(0xE8);
                        rs.push(Reloc { offset: code.len() as u32, kind, target: RelocTarget::Func(func(name)), addend: 0 });
                        code.extend_from_slice(&[0; 4]);
                    } else {
                        code.extend_from_slice(&[0x48, 0x8D, 0x05]);
                        rs.push(Reloc { offset: code.len() as u32, kind, target: RelocTarget::Func(func(name)), addend: 0 });
                        code.extend_from_slice(&[0; 4]);
                    }
                }
                code.push(0xC3);
                funcs.push((func(body_fn), CompiledFunction { code, relocs: rs, align: 16, ..Default::default() }));
            }
            for &name in extra_fns {
                let imm = if name.starts_with("fold_") {
                    1
                } else if name.starts_with("vt_") {
                    2
                } else {
                    3
                };
                funcs.push((func(name), CompiledFunction { code: imm_body(imm), align: 16, ..Default::default() }));
            }
            let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
            write(&triple, d, &funcs, &ObjectOptions { unwind_info: false, fold_identical: false, static_reloc: true, ..Default::default() }).unwrap()
        };

        let ir_a = r#"
decl @fold_b() import
decl @uniq_b() import
data @__forge_alloc.0 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @vt_a
data @user_tab_a export rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @uniq_a
func @_start() export {
block0:
  return
}
func @fold_a() export {
block0:
  return
}
func @vt_a() export {
block0:
  return
}
func @uniq_a() export {
block0:
  return
}
"#;
        let ir_b = r#"
data @__forge_alloc.0 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @vt_b
data @user_tab_b export rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @uniq_b
func @fold_b() export {
block0:
  return
}
func @vt_b() export {
block0:
  return
}
func @uniq_b() export {
block0:
  return
}
"#;
        let obj_a = make_obj(
            ir_a,
            "_start",
            Some(&[("fold_a", K::X86CallPc32), ("fold_b", K::X86CallPc32), ("uniq_a", K::X86PcRel32), ("uniq_b", K::X86PcRel32)]),
            &["fold_a", "vt_a", "uniq_a"],
        );
        let obj_b = make_obj(ir_b, "", None, &["fold_b", "vt_b", "uniq_b"]);

        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(std::env::temp_dir().join(format!("forge-lld-icf-{}", std::process::id())));
        let _ = std::fs::create_dir_all(&dir.0);
        let a_path = dir.0.join("a.o");
        let b_path = dir.0.join("b.o");
        let out_path = dir.0.join("out.elf");
        std::fs::write(&a_path, &obj_a).unwrap();
        std::fs::write(&b_path, &obj_b).unwrap();

        if let Some(readobj) = readobj {
            let ro = std::process::Command::new(&readobj).args(["--addrsig"]).arg(&a_path).output().unwrap();
            assert!(ro.status.success(), "llvm-readobj failed: {}", String::from_utf8_lossy(&ro.stderr));
            let text = String::from_utf8_lossy(&ro.stdout);
            assert!(text.contains("Sym: uniq_a "), "{text}");
            assert!(text.contains("Sym: uniq_b "), "{text}");
            assert!(!text.contains("fold_a"), "{text}");
            assert!(!text.contains("vt_a"), "{text}");
        }

        let link = std::process::Command::new(&lld)
            .args(["--icf=safe", "-e", "_start", "-o"])
            .arg(&out_path)
            .arg(&a_path)
            .arg(&b_path)
            .output()
            .unwrap();
        assert!(link.status.success(), "ld.lld --icf=safe failed: {}", String::from_utf8_lossy(&link.stderr));
        let linked = std::fs::read(&out_path).unwrap();
        let elf = ElfFile64::<object::Endianness>::parse(&*linked).unwrap();
        let addr = |name: &str| elf.symbol_by_name(name).unwrap_or_else(|| panic!("missing {name}")).address();
        assert_eq!(addr("fold_a"), addr("fold_b"), "direct-call identical functions should fold under --icf=safe");
        assert_eq!(addr("vt_a"), addr("vt_b"), "vtable identical functions should fold under --icf=safe");
        assert_ne!(addr("uniq_a"), addr("uniq_b"), "address-significant functions must stay distinct under --icf=safe");

        // Verify `neutralize_unlinked_addrsig` turns a `sh_link = 0` SHT_LLVM_ADDRSIG
        // (as left by `ld -r`) into an empty excluded SHT_PROGBITS section while
        // leaving a valid `sh_link != 0` SHT_LLVM_ADDRSIG untouched.
        let mut valid_copy = obj_a.clone();
        neutralize_unlinked_addrsig(&mut valid_copy);
        assert_eq!(valid_copy, obj_a, "valid addrsig with sh_link != 0 must be untouched");
        let r_path = dir.0.join("joined.o");
        let partial = std::process::Command::new(&lld)
            .args(["-r", "-o"])
            .arg(&r_path)
            .arg(&a_path)
            .arg(&b_path)
            .output()
            .unwrap();
        assert!(partial.status.success(), "ld.lld -r failed: {}", String::from_utf8_lossy(&partial.stderr));
        let mut joined_bytes = std::fs::read(&r_path).unwrap();
        neutralize_unlinked_addrsig(&mut joined_bytes);
        let parsed = ElfFile64::<object::Endianness>::parse(&*joined_bytes).unwrap();
        let e = object::Endianness::Little;
        assert!(
            !parsed.elf_section_table().iter().any(|h| h.sh_type(e) == SHT_LLVM_ADDRSIG),
            "unlinked SHT_LLVM_ADDRSIG must be neutralized after ld -r"
        );
    }

    #[test]
    fn cold_text_unlikely_relocs_and_eh_frame() {
        let mut m = forge_ir::Module::new();
        let hot = m.declare_func("hot_fn", Default::default(), Linkage::Export);
        let cold1 = m.declare_func("cold_fn_1", Default::default(), Linkage::Export);
        let cold2 = m.declare_func("cold_fn_2", Default::default(), Linkage::Export);
        let cold_weak = m.declare_func("cold_weak", Default::default(), Linkage::Weak);
        let hot_cf = CompiledFunction {
            code: code(&[0xD503_201F, 0x9400_0000, 0xD65F_03C0]),
            relocs: vec![Reloc { offset: 4, kind: K::Arm64Call26, target: RelocTarget::Func(cold1), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 3,
            ..Default::default()
        };
        let cold1_cf = CompiledFunction {
            code: code(&[0x9400_0000, 0xD65F_03C0]),
            relocs: vec![Reloc { offset: 0, kind: K::Arm64Call26, target: RelocTarget::Func(hot), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 2,
            cold: true,
            ..Default::default()
        };
        let cold2_cf = CompiledFunction {
            code: code(&[0xD503_201F, 0x9400_0000, 0xD65F_03C0]),
            relocs: vec![Reloc { offset: 4, kind: K::Arm64Call26, target: RelocTarget::Func(hot), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 3,
            cold: true,
            ..Default::default()
        };
        let cold_weak_cf = CompiledFunction {
            code: code(&[0xD503_201F, 0xD503_201F, 0x9400_0000, 0xD65F_03C0]),
            relocs: vec![Reloc { offset: 8, kind: K::Arm64Call26, target: RelocTarget::Func(hot), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: 4,
            cold: true,
            ..Default::default()
        };
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };

        // Without cold functions, no `.text.unlikely*` section is emitted.
        let hot_only = write(&triple, &m.decls, &[(hot, hot_cf.clone())], &opts).unwrap();
        let hot_obj = ElfFile64::<object::Endianness>::parse(&*hot_only).unwrap();
        assert!(!hot_obj.sections().any(|s| s.name().is_ok_and(|n| n.starts_with(".text.unlikely"))));

        // With cold functions, each cold function gets its own `.text.unlikely.<name>`
        // section (for `--gc-sections` and `lld --icf`), with its own relocations and FDE.
        let bytes = write(
            &triple,
            &m.decls,
            &[(hot, hot_cf), (cold1, cold1_cf), (cold2, cold2_cf), (cold_weak, cold_weak_cf)],
            &opts,
        )
        .unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert!(obj.section_by_name(".text.unlikely").is_none());

        let s_c1 = obj.section_by_name(".text.unlikely.cold_fn_1").unwrap();
        let s_c2 = obj.section_by_name(".text.unlikely.cold_fn_2").unwrap();
        let s_cw = obj.section_by_name(".text.unlikely.cold_weak").unwrap();
        assert_ne!(s_c1.index(), s_c2.index());
        assert_ne!(s_c1.index(), s_cw.index());
        assert_ne!(s_c2.index(), s_cw.index());

        for (sec, expected_len) in [(&s_c1, 8usize), (&s_c2, 12), (&s_cw, 16)] {
            let object::SectionFlags::Elf { sh_flags } = sec.flags() else { panic!() };
            assert_eq!(sh_flags, u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR));
            assert_eq!(sec.data().unwrap().len(), expected_len);
        }

        let c1_sym = obj.symbol_by_name("cold_fn_1").unwrap();
        let c2_sym = obj.symbol_by_name("cold_fn_2").unwrap();
        let cw_sym = obj.symbol_by_name("cold_weak").unwrap();
        assert_eq!(c1_sym.section_index(), Some(s_c1.index()));
        assert_eq!(c2_sym.section_index(), Some(s_c2.index()));
        assert_eq!(cw_sym.section_index(), Some(s_cw.index()));
        assert_eq!(c1_sym.address(), 0);
        assert_eq!(c2_sym.address(), 0);
        assert_eq!(cw_sym.address(), 0);

        // Per-section relocations in `.rela.text.unlikely.<name>` at local offsets.
        let sec_relocs = |sec: &object::read::elf::ElfSection64<'_, '_, object::Endianness>| -> Vec<(u64, String)> {
            sec.relocations()
                .map(|(off, r)| {
                    let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                    (off, obj.symbol_by_index(i).unwrap().name().unwrap().to_string())
                })
                .collect()
        };
        assert_eq!(sec_relocs(&s_c1), vec![(0, "hot_fn".to_string())]);
        assert_eq!(sec_relocs(&s_c2), vec![(4, "hot_fn".to_string())]);
        assert_eq!(sec_relocs(&s_cw), vec![(8, "hot_fn".to_string())]);

        // `.eh_frame` FDEs point to each function's own section symbol with addend 0.
        let eh = obj.section_by_name(".eh_frame").unwrap();
        let eh_targets: Vec<(String, i64)> = eh
            .relocations()
            .map(|(_, r)| {
                let object::RelocationTarget::Symbol(i) = r.target() else { panic!() };
                let s = obj.symbol_by_index(i).unwrap();
                assert_eq!(s.kind(), object::SymbolKind::Section);
                let name = obj.section_by_index(s.section_index().unwrap()).unwrap().name().unwrap().to_string();
                (name, r.addend())
            })
            .collect();
        assert_eq!(
            eh_targets,
            vec![
                (".text.hot_fn".to_string(), 0),
                (".text.unlikely.cold_fn_1".to_string(), 0),
                (".text.unlikely.cold_fn_2".to_string(), 0),
                (".text.unlikely.cold_weak".to_string(), 0),
            ]
        );
    }

    #[test]
    fn x86_64_dwarf_cfi_emits_eh_frame_fde() {
        let m = forge_ir::parse::parse_module(
            r#"
func @win_plain() win64cc export {
block0:
  return
}
func @win_lsda() win64cc export {
block0:
  return
}
"#,
        )
        .unwrap();
        let cfi = vec![0x41, 0x0e, 16, 0x86, 2, 0x43, 0x0d, 6, 0x41, 0x84, 3, 0x41, 0x85, 4];
        let funcs = vec![
            (
                m.decls.func_by_name("win_plain").unwrap(),
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x56, 0x57, 0x5f, 0x5e, 0x5d, 0xc3],
                    relocs: vec![],
                    align: 16,
                    unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                    num_insts: 10,
                    lsda: Vec::new(),
                    lines: Vec::new(),
                    cold: false,
                    ..Default::default()
                },
            ),
            (
                m.decls.func_by_name("win_lsda").unwrap(),
                CompiledFunction {
                    code: vec![0x55, 0x48, 0x89, 0xe5, 0x56, 0x57, 0x5f, 0x5e, 0x5d, 0xc3],
                    relocs: vec![],
                    align: 16,
                    unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                    num_insts: 10,
                    lsda: vec![0xff, 0xff, 0x01, 0x00],
                    lines: Vec::new(),
                    cold: false,
                    ..Default::default()
                },
            ),
        ];
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let eh = obj.section_by_name(".eh_frame").unwrap();
        let data = eh.data().unwrap();
        assert!(data.windows(cfi.len()).filter(|w| *w == cfi.as_slice()).count() == 2);
        // Personality slot + 2 FDE pc_begin + 1 LSDA = 4 relocations in .eh_frame.
        assert_eq!(eh.relocations().count(), 4);
    }

    #[test]
    fn x86_shared_text_pads_between_functions_with_int3() {
        let mut m = forge_ir::Module::default();
        let a = m.declare_func("a", Default::default(), Linkage::Export);
        let b = m.declare_func("b", Default::default(), Linkage::Export);
        let cold_a = m.declare_func("cold_a", Default::default(), Linkage::Local);
        let cold_b = m.declare_func("cold_b", Default::default(), Linkage::Local);
        let funcs = vec![
            (a, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 16, ..Default::default() }),
            (b, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() }),
            (cold_a, CompiledFunction { code: vec![0x90, 0xC3], align: 16, cold: true, ..Default::default() }),
            (cold_b, CompiledFunction { code: vec![0xC3], align: 16, cold: true, ..Default::default() }),
        ];
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { function_sections: false, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let text = obj.section_by_name(".text").unwrap().data().unwrap();
        assert_eq!(&text[0..3], &[0x90, 0x90, 0xC3]);
        assert!(text[3..16].iter().all(|&byte| byte == 0xCC), "expected int3 padding in .text, got {:02x?}", &text[3..16]);
        assert_eq!(text[16], 0xC3);
        let cold_text = obj.section_by_name(".text.unlikely.").unwrap().data().unwrap();
        assert_eq!(&cold_text[0..2], &[0x90, 0xC3]);
        assert!(cold_text[2..16].iter().all(|&byte| byte == 0xCC), "expected int3 padding in .text.unlikely., got {:02x?}", &cold_text[2..16]);
        assert_eq!(cold_text[16], 0xC3);
    }

    #[test]
    fn cold_function_folds_into_identical_hot_function() {
        let mut m = forge_ir::Module::new();
        let cold = m.declare_func("cold_dup", Default::default(), Linkage::Export);
        let hot = m.declare_func("hot_dup", Default::default(), Linkage::Export);
        let body = vec![0x90, 0xC3];
        let funcs = vec![
            (cold, CompiledFunction { code: body.clone(), align: 16, cold: true, ..Default::default() }),
            (hot, CompiledFunction { code: body, align: 16, cold: false, ..Default::default() }),
        ];
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };
        let bytes = write(&triple, &m.decls, &funcs, &opts).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        // Cold representative is promoted to hot `.text.*` because its folded peer is hot,
        // and only one `.text.*` section (and no `.text.unlikely.*`) is emitted.
        assert!(!obj.sections().any(|s| s.name().is_ok_and(|n| n.starts_with(".text.unlikely"))));
        let text_secs: Vec<_> = obj.sections().filter(|s| s.name().is_ok_and(|n| n.starts_with(".text."))).collect();
        assert_eq!(text_secs.len(), 1);
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct ParsedCie {
        offset: usize,
        total_len: usize,
        aug: Vec<u8>,
        code_align: u64,
        data_align: i64,
        ret_reg: u64,
        has_lsda: bool,
        init_cfa: (u64, u64),
        init_saved: Vec<(u64, i64)>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct ParsedFde {
        offset: usize,
        total_len: usize,
        cie_offset: usize,
        pc_range: u32,
        aug_len: u64,
        final_cfa: (u64, u64),
        saved_regs: Vec<(u64, i64)>,
        loc_advance: u64,
    }

    fn read_uleb128(data: &[u8], pos: &mut usize) -> u64 {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            assert!(*pos < data.len(), "truncated ULEB128 at {}", *pos);
            let b = data[*pos];
            *pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return out;
            }
            shift += 7;
            assert!(shift < 64, "ULEB128 overflow");
        }
    }

    fn read_sleb128(data: &[u8], pos: &mut usize) -> i64 {
        let mut out = 0i64;
        let mut shift = 0u32;
        let mut b;
        loop {
            assert!(*pos < data.len(), "truncated SLEB128 at {}", *pos);
            b = data[*pos];
            *pos += 1;
            out |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
            assert!(shift < 64, "SLEB128 overflow");
        }
        if shift < 64 && (b & 0x40) != 0 {
            out |= !0i64 << shift;
        }
        out
    }

    /// Executes DWARF CFI instructions in `insns`, validating every opcode and
    /// operand and returning the resulting `(cfa_reg, cfa_off)`, saved register
    /// offsets, and total code location advance.
    fn verify_cfi_insns(
        insns: &[u8],
        code_align: u64,
        data_align: i64,
        mut cfa: (u64, u64),
        mut saved: Vec<(u64, i64)>,
    ) -> ((u64, u64), Vec<(u64, i64)>, u64) {
        let mut pos = 0;
        let mut loc = 0u64;
        while pos < insns.len() {
            let op = insns[pos];
            pos += 1;
            match op & 0xc0 {
                0x40 => loc += u64::from(op & 0x3f) * code_align,
                0x80 => {
                    let reg = u64::from(op & 0x3f);
                    let factored = read_uleb128(insns, &mut pos) as i64;
                    saved.push((reg, factored * data_align));
                }
                0x00 => match op {
                    DW_CFA_NOP => {}
                    DW_CFA_ADVANCE_LOC1 => {
                        assert!(pos < insns.len(), "truncated DW_CFA_advance_loc1");
                        loc += u64::from(insns[pos]) * code_align;
                        pos += 1;
                    }
                    DW_CFA_ADVANCE_LOC2 => {
                        assert!(pos + 2 <= insns.len(), "truncated DW_CFA_advance_loc2");
                        let delta = u16::from_le_bytes(insns[pos..pos + 2].try_into().unwrap());
                        loc += u64::from(delta) * code_align;
                        pos += 2;
                    }
                    DW_CFA_ADVANCE_LOC4 => {
                        assert!(pos + 4 <= insns.len(), "truncated DW_CFA_advance_loc4");
                        let delta = u32::from_le_bytes(insns[pos..pos + 4].try_into().unwrap());
                        loc += u64::from(delta) * code_align;
                        pos += 4;
                    }
                    DW_CFA_OFFSET_EXTENDED => {
                        let reg = read_uleb128(insns, &mut pos);
                        let factored = read_uleb128(insns, &mut pos) as i64;
                        saved.push((reg, factored * data_align));
                    }
                    DW_CFA_DEF_CFA => {
                        let reg = read_uleb128(insns, &mut pos);
                        let off = read_uleb128(insns, &mut pos);
                        cfa = (reg, off);
                    }
                    DW_CFA_DEF_CFA_REGISTER => {
                        cfa.0 = read_uleb128(insns, &mut pos);
                    }
                    DW_CFA_DEF_CFA_OFFSET => {
                        cfa.1 = read_uleb128(insns, &mut pos);
                    }
                    other => panic!("unexpected CFI opcode {other:#x} at offset {}", pos - 1),
                },
                other => panic!("unexpected high CFI opcode {other:#x} at offset {}", pos - 1),
            }
        }
        (cfa, saved, loc)
    }

    /// Parses and validates an entire `.eh_frame` section, verifying record
    /// alignment, CIE/FDE framing, pointer encodings, and every CFI instruction.
    fn parse_and_verify_eh_frame(data: &[u8], x86: bool) -> (Vec<ParsedCie>, Vec<ParsedFde>) {
        assert!(!data.is_empty(), ".eh_frame must not be empty");
        assert!(data.len().is_multiple_of(8), ".eh_frame section length {} must be a multiple of 8", data.len());
        let mut cies: Vec<ParsedCie> = Vec::new();
        let mut fdes: Vec<ParsedFde> = Vec::new();
        let mut at = 0;
        while at < data.len() {
            assert!(at.is_multiple_of(4), "record at {at} is not 4-byte aligned");
            assert!(at + 8 <= data.len(), "truncated record header at {at}");
            let len = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            assert!(len > 0 && len != u32::MAX as usize, "invalid record length {len} at {at}");
            let total_len = 4 + len;
            assert!(total_len.is_multiple_of(4), "record at {at} has total length {total_len} not divisible by 4");
            let end = at + total_len;
            assert!(end <= data.len(), "record at {at} overruns .eh_frame ({end} > {})", data.len());
            let id = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap());
            let mut pos = at + 8;
            if id == 0 {
                let version = data[pos];
                pos += 1;
                assert_eq!(version, 1, "expected CIE version 1");
                let nul = data[pos..end].iter().position(|&b| b == 0).expect("unterminated augmentation");
                let aug = data[pos..pos + nul].to_vec();
                pos += nul + 1;
                let code_align = read_uleb128(data, &mut pos);
                let data_align = read_sleb128(data, &mut pos);
                let ret_reg = read_uleb128(data, &mut pos);
                assert_eq!(code_align, if x86 { 1 } else { 4 });
                assert_eq!(data_align, -8);
                assert_eq!(ret_reg, if x86 { u64::from(DW_X86_RA) } else { u64::from(DW_LR) });
                assert_eq!(aug.first(), Some(&b'z'), "expected 'z' augmentation");
                let aug_data_len = read_uleb128(data, &mut pos) as usize;
                let aug_end = pos + aug_data_len;
                assert!(aug_end <= end, "CIE augmentation overruns record");
                let mut has_lsda = false;
                for &ch in &aug[1..] {
                    match ch {
                        b'P' => {
                            let enc = data[pos];
                            pos += 1;
                            assert_eq!(enc, PERSONALITY_ENC);
                            pos += 4; // sdata4 personality slot
                        }
                        b'L' => {
                            let enc = data[pos];
                            pos += 1;
                            assert_eq!(enc, PTR_ENC);
                            has_lsda = true;
                        }
                        b'R' => {
                            let enc = data[pos];
                            pos += 1;
                            assert_eq!(enc, PTR_ENC);
                        }
                        other => panic!("unexpected CIE augmentation char {other:#x}"),
                    }
                }
                assert_eq!(pos, aug_end, "CIE augmentation length mismatch");
                let (init_cfa, init_saved, loc) = verify_cfi_insns(&data[pos..end], code_align, data_align, (0, 0), Vec::new());
                assert_eq!(loc, 0, "CIE initial instructions should not advance loc");
                assert_eq!(init_cfa, if x86 { (u64::from(DW_X86_RSP), 8) } else { (u64::from(DW_SP), 0) });
                cies.push(ParsedCie { offset: at, total_len, aug, code_align, data_align, ret_reg, has_lsda, init_cfa, init_saved });
            } else {
                let cie_offset = (at + 4).checked_sub(id as usize).expect("FDE CIE pointer underflow");
                let cie = cies.iter().find(|c| c.offset == cie_offset).unwrap_or_else(|| panic!("FDE at {at} points to unknown CIE {cie_offset}"));
                let _pc_begin = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let pc_range = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                let aug_len = read_uleb128(data, &mut pos);
                if cie.has_lsda {
                    assert_eq!(aug_len, 4, "LSDA FDE augmentation must be 4 bytes");
                    pos += 4;
                } else {
                    assert_eq!(aug_len, 0, "plain FDE augmentation must be 0 bytes");
                }
                let (final_cfa, saved_regs, loc_advance) =
                    verify_cfi_insns(&data[pos..end], cie.code_align, cie.data_align, cie.init_cfa, cie.init_saved.clone());
                fdes.push(ParsedFde { offset: at, total_len, cie_offset, pc_range, aug_len, final_cfa, saved_regs, loc_advance });
            }
            at = end;
        }
        assert_eq!(at, data.len());
        (cies, fdes)
    }

    #[test]
    fn eh_frame_pad4_and_final_section_align8() {
        let e = object::Endianness::Little;
        for (triple_str, x86) in [("x86_64-unknown-linux-gnu", true), ("aarch64-unknown-linux-gnu", false)] {
            let triple = Triple::parse(triple_str).unwrap();
            let body = if x86 { vec![0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3] } else { code(&[0xD65F_03C0, 0xD65F_03C0]) };
            let frameless = if x86 { UnwindInfo::CompactUnwind(0x0201_0000) } else { UnwindInfo::CompactUnwind(0x0200_0000) };
            let framed = if x86 { UnwindInfo::CompactUnwind(0x0102_000A) } else { UnwindInfo::CompactUnwind(0x0400_0101) };

            // 1. Check 0, 1, 2, and 3 frameless FDEs: covers zero-FDE CIE-only
            // sections and final FDEs starting at both 0 mod 8 and 4 mod 8.
            for count in 0..=3usize {
                let mut m = forge_ir::Module::default();
                let mut funcs = Vec::new();
                if count == 0 {
                    let f = m.declare_func("no_unwind", Default::default(), Linkage::Export);
                    funcs.push((f, CompiledFunction { code: body.clone(), align: 4, unwind: UnwindInfo::None, ..Default::default() }));
                } else {
                    for i in 0..count {
                        let f = m.declare_func(&format!("leaf_{i}"), Default::default(), Linkage::Export);
                        funcs.push((f, CompiledFunction { code: body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }));
                    }
                }
                let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
                let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
                let sec = obj.section_by_name(".eh_frame").unwrap();
                assert_eq!(sec.elf_section_header().sh_addralign(e), 8, "{triple_str} count={count}");
                let data = sec.data().unwrap();
                let (cies, fdes) = parse_and_verify_eh_frame(data, x86);
                assert_eq!(cies.len(), 1, "{triple_str} count={count}");
                assert_eq!(fdes.len(), count, "{triple_str} count={count}");
                // Every non-final frameless FDE has unpadded size 17 (1 mod 8),
                // so 4-byte padding emits 20 bytes instead of 24.
                for fde in fdes.iter().take(count.saturating_sub(1)) {
                    assert_eq!(fde.total_len, 20, "{triple_str} count={count}: expected 20-byte non-final frameless FDE");
                }
            }

            // 2. Sweep CFI payload lengths covering all unpadded FDE sizes mod 8
            // (0..8) for both plain ("zR") and LSDA ("zPLR") FDEs, plus framed
            // compact unwind records.
            let mut m = forge_ir::Module::default();
            let mut funcs = Vec::new();
            let mut expected_unpadded = Vec::new();
            let lsda = vec![0xff, 0xff, 0x01, 0x04, 0x00, 0x01, 0x00, 0x00];
            for extra_nops in 0..8usize {
                // Build valid CFI with a controllable exact byte length:
                // 3-byte `DW_CFA_def_cfa_offset` + `extra_nops` `DW_CFA_nop`s.
                let mut cfi = vec![DW_CFA_ADVANCE_LOC | 1, DW_CFA_DEF_CFA_OFFSET, 16];
                cfi.resize(3 + extra_nops, DW_CFA_NOP);
                let f_plain = m.declare_func(&format!("plain_{extra_nops}"), Default::default(), Linkage::Export);
                funcs.push((
                    f_plain,
                    CompiledFunction { code: body.clone(), align: 4, unwind: UnwindInfo::DwarfCfi(cfi.clone()), ..Default::default() },
                ));
                expected_unpadded.push(17 + cfi.len());

                let f_lsda = m.declare_func(&format!("lsda_{extra_nops}"), Default::default(), Linkage::Export);
                funcs.push((
                    f_lsda,
                    CompiledFunction {
                        code: body.clone(),
                        align: 4,
                        unwind: UnwindInfo::DwarfCfi(cfi.clone()),
                        lsda: lsda.clone(),
                        ..Default::default()
                    },
                ));
                expected_unpadded.push(21 + cfi.len());
            }
            // Add a compact-unwind framed function as the final FDE to verify
            // CFA/register rules end to end.
            let f_last = m.declare_func("framed_last", Default::default(), Linkage::Export);
            funcs.push((f_last, CompiledFunction { code: body.clone(), align: 4, unwind: framed, ..Default::default() }));

            let bytes = write(&triple, &m.decls, &funcs, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();
            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            let sec = obj.section_by_name(".eh_frame").unwrap();
            let data = sec.data().unwrap();
            let (cies, fdes) = parse_and_verify_eh_frame(data, x86);
            assert_eq!(cies.len(), 2, "{triple_str}: expected zR and zPLR CIEs");
            assert_eq!(fdes.len(), expected_unpadded.len() + 1, "{triple_str}");

            // Every non-final FDE must be padded strictly to 4 bytes, saving 4
            // bytes whenever `unpadded % 8` is in `1..=4`.
            let mut saved_count = 0usize;
            for (fde, &unpadded) in fdes.iter().zip(expected_unpadded.iter()) {
                let pad4 = unpadded.next_multiple_of(4);
                let pad8 = unpadded.next_multiple_of(8);
                assert_eq!(fde.total_len, pad4, "{triple_str}: unpadded={unpadded}");
                if (1..=4).contains(&(unpadded % 8)) {
                    assert_eq!(fde.total_len + 4, pad8, "{triple_str}: expected 4-byte savings for unpadded={unpadded}");
                    saved_count += 1;
                }
                assert_eq!(fde.final_cfa.1, 16, "{triple_str}: CFI def_cfa_offset rule mismatch");
            }
            assert_eq!(saved_count, 8, "{triple_str}: expected 4 plain + 4 LSDA FDEs to save 4 bytes each");

            // Check the framed final FDE's CFA and saved-register rules.
            let last = fdes.last().unwrap();
            if x86 {
                assert_eq!(last.final_cfa, (u64::from(DW_X86_RBP), 16));
                assert!(last.saved_regs.contains(&(u64::from(DW_X86_RA), -8)));
                assert!(last.saved_regs.contains(&(u64::from(DW_X86_RBP), -16)));
                assert!(last.saved_regs.contains(&(3, -24))); // rbx
                assert!(last.saved_regs.contains(&(12, -32))); // r12
            } else {
                assert_eq!(last.final_cfa, (u64::from(DW_FP), 16));
                assert!(last.saved_regs.contains(&(u64::from(DW_FP), -16)));
                assert!(last.saved_regs.contains(&(u64::from(DW_LR), -8)));
                assert!(last.saved_regs.contains(&(19, -24))); // x19
                assert!(last.saved_regs.contains(&(72, -40))); // d8
            }

            // Relocations in `.eh_frame` must remain strictly ascending by offset.
            let reloc_offs: Vec<u64> = sec.relocations().map(|(off, _)| off).collect();
            assert!(reloc_offs.windows(2).all(|w| w[0] < w[1]), "{triple_str}: .eh_frame relocations out of order");
        }
    }

    #[test]
    fn eh_frame_pad4_links_with_lld_and_validates_with_dwarfdump() {
        let find_sysroot_tool = |name: &str, subdir: &str| -> Option<std::path::PathBuf> {
            let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
            if !out.status.success() {
                return None;
            }
            let sysroot = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            let lib = sysroot.join("lib").join("rustlib");
            for entry in std::fs::read_dir(&lib).ok()?.flatten() {
                let p = entry.path().join("bin").join(subdir).join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
            None
        };
        let find_dwarfdump = || -> Option<std::path::PathBuf> {
            if let Ok(out) = std::process::Command::new("llvm-dwarfdump").arg("--version").output()
                && out.status.success()
            {
                return Some(std::path::PathBuf::from("llvm-dwarfdump"));
            }
            if let Ok(out) = std::process::Command::new("xcrun").args(["--find", "llvm-dwarfdump"]).output()
                && out.status.success()
            {
                let p = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
                if p.is_file() {
                    return Some(p);
                }
            }
            None
        };
        let lld = find_sysroot_tool("ld.lld", "gcc-ld");
        let dwarfdump = find_dwarfdump();
        let has_readelf = std::process::Command::new("readelf").arg("--version").output().is_ok_and(|o| o.status.success());

        let dir = std::env::temp_dir().join(format!("forge-eh-frame-pad4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for (triple_str, x86, emul) in
            [("x86_64-unknown-linux-gnu", true, "elf_x86_64"), ("aarch64-unknown-linux-gnu", false, "aarch64linux")]
        {
            let triple = Triple::parse(triple_str).unwrap();
            let ret_body = if x86 { vec![0xC3] } else { code(&[0xD65F_03C0]) };
            let frameless = if x86 { UnwindInfo::CompactUnwind(0x0201_0000) } else { UnwindInfo::CompactUnwind(0x0200_0000) };
            let framed = if x86 { UnwindInfo::CompactUnwind(0x0102_000A) } else { UnwindInfo::CompactUnwind(0x0400_0101) };
            let lsda = vec![0xff, 0xff, 0x01, 0x04, 0x00, 0x01, 0x00, 0x00];

            // Object A: entry point `_start` + `rust_eh_personality` + LSDA function + frameless leaf.
            let mut ma = forge_ir::Module::default();
            let f_start = ma.declare_func("_start", Default::default(), Linkage::Export);
            let f_pers = ma.declare_func("rust_eh_personality", Default::default(), Linkage::Export);
            let f_a1 = ma.declare_func("a_leaf", Default::default(), Linkage::Export);
            let f_a2 = ma.declare_func("a_lsda", Default::default(), Linkage::Export);
            let call_b = ma.declare_func("b_framed", Default::default(), Linkage::Import);
            let mut start_code = if x86 { vec![0xE8, 0, 0, 0, 0, 0xC3] } else { code(&[0x9400_0000, 0xD65F_03C0]) };
            let start_reloc = Reloc {
                offset: if x86 { 1 } else { 0 },
                kind: if x86 { K::X86CallPc32 } else { K::Arm64Call26 },
                target: RelocTarget::Func(call_b),
                addend: if x86 { -4 } else { 0 },
            };
            if x86 {
                start_code.push(0x90);
            }
            let funcs_a = vec![
                (f_start, CompiledFunction { code: start_code, relocs: vec![start_reloc], align: 4, unwind: framed.clone(), ..Default::default() }),
                (f_pers, CompiledFunction { code: ret_body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
                (f_a1, CompiledFunction { code: ret_body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
                (f_a2, CompiledFunction { code: ret_body.clone(), align: 4, unwind: framed.clone(), lsda: lsda.clone(), ..Default::default() }),
            ];
            let obj_a = write(&triple, &ma.decls, &funcs_a, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();

            // Object B: 3 functions so its `.eh_frame` exercises concatenation
            // right after Object A's 8-byte-padded section.
            let mut mb = forge_ir::Module::default();
            let f_b1 = mb.declare_func("b_framed", Default::default(), Linkage::Export);
            let f_b2 = mb.declare_func("b_leaf_1", Default::default(), Linkage::Export);
            let f_b3 = mb.declare_func("b_leaf_2", Default::default(), Linkage::Export);
            let funcs_b = vec![
                (f_b1, CompiledFunction { code: ret_body.clone(), align: 4, unwind: framed.clone(), lsda: lsda.clone(), ..Default::default() }),
                (f_b2, CompiledFunction { code: ret_body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
                (f_b3, CompiledFunction { code: ret_body.clone(), align: 4, unwind: frameless.clone(), ..Default::default() }),
            ];
            let obj_b = write(&triple, &mb.decls, &funcs_b, &ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() }).unwrap();

            let path_a = dir.join(format!("a-{emul}.o"));
            let path_b = dir.join(format!("b-{emul}.o"));
            let path_out = dir.join(format!("out-{emul}"));
            std::fs::write(&path_a, &obj_a).unwrap();
            std::fs::write(&path_b, &obj_b).unwrap();

            if let Some(ref dd) = dwarfdump {
                for (path, want_fdes) in [(&path_a, 4usize), (&path_b, 3usize)] {
                    let out = std::process::Command::new(dd).args(["--eh-frame"]).arg(path).output().unwrap();
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    assert!(out.status.success(), "{triple_str} llvm-dwarfdump failed: {stderr}");
                    assert!(stderr.is_empty(), "{triple_str} llvm-dwarfdump stderr: {stderr}");
                    assert_eq!(stdout.matches(" FDE ").count(), want_fdes, "{triple_str} {path:?}:\n{stdout}");
                }
            }
            if has_readelf {
                for path in [&path_a, &path_b] {
                    let out = std::process::Command::new("readelf").args(["--debug-dump=frames"]).arg(path).output().unwrap();
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    assert!(out.status.success(), "{triple_str} readelf failed: {stderr}");
                    assert!(stderr.is_empty(), "{triple_str} readelf stderr: {stderr}");
                }
            }
            if let Some(ref lld_path) = lld {
                // Relocatable link (`-r`) concatenates input `.eh_frame` sections
                // directly: verify no zero-length terminator padding is inserted.
                let path_rel = dir.join(format!("rel-{emul}.o"));
                let rel_status = std::process::Command::new(lld_path)
                    .args(["-m", emul, "-r", "-o"])
                    .arg(&path_rel)
                    .arg(&path_a)
                    .arg(&path_b)
                    .output()
                    .unwrap();
                assert!(
                    rel_status.status.success(),
                    "{triple_str} ld.lld -r failed: {}",
                    String::from_utf8_lossy(&rel_status.stderr)
                );
                let rel_bytes = std::fs::read(&path_rel).unwrap();
                let rel_obj = ElfFile64::<object::Endianness>::parse(&*rel_bytes).unwrap();
                let rel_eh = rel_obj.section_by_name(".eh_frame").unwrap().data().unwrap();
                let (rel_cies, rel_fdes) = parse_and_verify_eh_frame(rel_eh, x86);
                assert_eq!(rel_cies.len(), 4, "{triple_str}: expected 2 CIEs from each input object");
                assert_eq!(rel_fdes.len(), 7, "{triple_str}: expected all 7 FDEs preserved across -r concatenation");

                let status = std::process::Command::new(lld_path)
                    .args(["-m", emul, "--eh-frame-hdr", "--gc-sections", "-e", "_start", "-o"])
                    .arg(&path_out)
                    .arg(&path_a)
                    .arg(&path_b)
                    .output()
                    .unwrap();
                assert!(
                    status.status.success(),
                    "{triple_str} ld.lld failed: {}",
                    String::from_utf8_lossy(&status.stderr)
                );
                let linked_bytes = std::fs::read(&path_out).unwrap();
                let linked = ElfFile64::<object::Endianness>::parse(&*linked_bytes).unwrap();
                assert!(linked.section_by_name(".eh_frame").is_some(), "{triple_str}: missing linked .eh_frame");
                assert!(linked.section_by_name(".eh_frame_hdr").is_some(), "{triple_str}: missing linked .eh_frame_hdr");
                if let Some(ref dd) = dwarfdump {
                    let out = std::process::Command::new(dd).args(["--eh-frame"]).arg(&path_out).output().unwrap();
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    assert!(out.status.success(), "{triple_str} linked llvm-dwarfdump failed: {stderr}");
                    assert!(stderr.is_empty(), "{triple_str} linked llvm-dwarfdump stderr: {stderr}");
                    assert!(stdout.contains(" CIE") && stdout.contains(" FDE "), "{triple_str} linked:\n{stdout}");
                }
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn icf_unifies_alignment_for_funcs_and_data() {
        let ir = r#"
data @__forge_alloc.0 local rodata align 1 = "\01\00\02\03\04"
data @__forge_alloc.1 local rodata align 16 = "\01\00\02\03\04"
func @cold_lo() export {
block0:
  return
}
func @hot_hi() export {
block0:
  return
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        let body = vec![0x90, 0xC3];
        let funcs = vec![
            (d.func_by_name("cold_lo").unwrap(), CompiledFunction { code: body.clone(), align: 4, cold: true, ..Default::default() }),
            (d.func_by_name("hot_hi").unwrap(), CompiledFunction { code: body, align: 16, cold: false, ..Default::default() }),
        ];
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let opts = ObjectOptions { unwind_info: true, fold_identical: true, ..Default::default() };
        let bytes = write(&triple, d, &funcs, &opts).unwrap();
        let mut streamed = Vec::new();
        write_to(&triple, d, &funcs, &opts, &mut streamed).unwrap();
        assert_eq!(streamed, bytes);

        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        assert!(!obj.sections().any(|s| s.name().is_ok_and(|n| n.starts_with(".text.unlikely"))));
        let text_secs: Vec<_> = obj.sections().filter(|s| s.name().is_ok_and(|n| n.starts_with(".text."))).collect();
        assert_eq!(text_secs.len(), 1);
        assert_eq!(text_secs[0].align(), 16, "folded hot/cold function must keep max(4, 16) alignment");
        let ro = obj.section_by_name(".rodata.__forge_alloc.0").unwrap();
        assert!(obj.section_by_name(".rodata.__forge_alloc.1").is_none());
        assert_eq!(ro.align(), 16, "folded anonymous constant must keep max(1, 16) alignment");
    }

    #[test]
    fn shf_merge_strings_and_constants_buffered_and_streaming() {
        let ir = r#"
data @__forge_alloc.str_nul local rodata align 1 = "hello\00"
data @__forge_alloc.str_nul2 local rodata align 1 = "rust\00"
data @__forge_alloc.str_rust local rodata align 1 = "rust"
data @__forge_alloc.str_mid_nul5 local rodata align 1 = "a\00b\00c"
data @__forge_alloc.cst4_bin local rodata align 1 = "\01\00\02\00"
data @__forge_alloc.cst4 local rodata align 4 = "\01\02\03\04"
data @__forge_alloc.cst8 local rodata align 8 = "\01\02\03\04\05\06\07\08"
data @__forge_alloc.cst16 local rodata align 16 = "\00\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f"
data @__forge_alloc.cst32 local rodata align 32 = "\00\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10\11\12\13\14\15\16\17\18\19\1a\1b\1c\1d\1e\1f"
data @__forge_alloc.overalign8 local rodata align 16 = "\11\22\33\44\55\66\77\88"
data @__forge_alloc.used_cst local rodata align 4 = "\aa\bb\cc\dd" used
data @__forge_alloc.reloc_cst local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.cst8
data @user_tab export rodata align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.cst8 + 8 reloc 8 @__forge_alloc.str_nul2
func @use_all() export {
block0:
  return
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        let data = |n: &str| RelocTarget::Data(d.data_by_name(n).unwrap());
        let e = object::Endianness::Little;

        for (triple_str, x86) in [("x86_64-unknown-linux-gnu", true), ("aarch64-unknown-linux-gnu", false)] {
            let triple = Triple::parse(triple_str).unwrap();
            let cf = if x86 {
                CompiledFunction {
                    // 4x `lea rax, [rip + disp32]` (7 bytes each) + `ret`
                    code: vec![
                        0x48, 0x8D, 0x05, 0, 0, 0, 0,
                        0x48, 0x8D, 0x05, 0, 0, 0, 0,
                        0x48, 0x8D, 0x05, 0, 0, 0, 0,
                        0x48, 0x8D, 0x05, 0, 0, 0, 0,
                        0xC3,
                    ],
                    relocs: vec![
                        Reloc { offset: 3, kind: K::X86PcRel32, target: data("__forge_alloc.str_nul"), addend: 0 },
                        Reloc { offset: 10, kind: K::X86PcRel32, target: data("__forge_alloc.str_nul2"), addend: 0 },
                        Reloc { offset: 17, kind: K::X86PcRel32, target: data("__forge_alloc.cst16"), addend: 16 }, // one-past-end
                        Reloc { offset: 24, kind: K::X86PcRel32, target: data("__forge_alloc.cst32"), addend: 0 },
                    ],
                    align: 16,
                    ..Default::default()
                }
            } else {
                CompiledFunction {
                    code: code(&[0x9000_0000, 0x9000_0000, 0x9000_0000, 0x9000_0000, 0xD65F_03C0]),
                    relocs: vec![
                        Reloc { offset: 0, kind: K::Arm64Page21, target: data("__forge_alloc.str_nul"), addend: 0 },
                        Reloc { offset: 4, kind: K::Arm64Page21, target: data("__forge_alloc.str_nul2"), addend: 0 },
                        Reloc { offset: 8, kind: K::Arm64Page21, target: data("__forge_alloc.cst16"), addend: 16 },
                        Reloc { offset: 12, kind: K::Arm64Page21, target: data("__forge_alloc.cst32"), addend: 0 },
                    ],
                    align: 4,
                    ..Default::default()
                }
            };
            let funcs = vec![(d.func_by_name("use_all").unwrap(), cf)];

            for split in [true, false] {
                let opts = ObjectOptions {
                    unwind_info: false,
                    fold_identical: true,
                    function_sections: split,
                    ..Default::default()
                };
                let bytes = write(&triple, d, &funcs, &opts).unwrap();
                let mut streamed = Vec::new();
                write_to(&triple, d, &funcs, &opts, &mut streamed).unwrap();
                assert_eq!(streamed, bytes, "{triple_str} split={split}: buffered vs streaming mismatch");

                let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();

                // `.rodata.str1.1`: SHF_ALLOC | SHF_MERGE | SHF_STRINGS, sh_entsize == 1.
                let str_sec = obj.section_by_name(".rodata.str1.1").unwrap();
                let str_hdr = str_sec.elf_section_header();
                assert_eq!(
                    str_hdr.sh_flags(e),
                    u64::from(elf::SHF_ALLOC | elf::SHF_MERGE | elf::SHF_STRINGS),
                    "{triple_str} split={split}"
                );
                assert_eq!(str_hdr.sh_entsize(e), 1, "{triple_str} split={split}");
                assert_eq!(str_hdr.sh_addralign(e), 1, "{triple_str} split={split}");
                assert_eq!(str_sec.data().unwrap(), b"hello\0rust\0", "{triple_str} split={split}");

                // `.rodata.cst{4,8,16,32}`: SHF_ALLOC | SHF_MERGE, sh_addralign == E, sh_entsize == E.
                for (name, ent, expected_len) in [
                    (".rodata.cst4", 4u64, 4usize),
                    (".rodata.cst8", 8, 8),
                    (".rodata.cst16", 16, 16),
                    (".rodata.cst32", 32, 32),
                ] {
                    let sec = obj.section_by_name(name).unwrap_or_else(|| panic!("missing {name}"));
                    let hdr = sec.elf_section_header();
                    assert_eq!(hdr.sh_flags(e), u64::from(elf::SHF_ALLOC | elf::SHF_MERGE), "{name}");
                    assert_eq!(hdr.sh_addralign(e), ent, "{name}");
                    assert_eq!(hdr.sh_entsize(e), ent, "{name}");
                    assert_eq!(sec.data().unwrap().len(), expected_len, "{name}");
                }

                // Non-mergeable items must stay outside SHF_MERGE:
                // - non-NUL Rust `&str`, align-1 4-byte binary blob, interior-NUL 5-byte blob,
                //   over-aligned 8-byte (align 16), #[used] constant, relocated constant.
                if split {
                    assert!(obj.section_by_name(".rodata.__forge_alloc.str_rust").is_some());
                    assert!(obj.section_by_name(".rodata.__forge_alloc.cst4_bin").is_some());
                    assert!(obj.section_by_name(".rodata.__forge_alloc.str_mid_nul5").is_some());
                    assert_eq!(obj.section_by_name(".rodata.__forge_alloc.overalign8").unwrap().align(), 16);
                    assert!(obj.section_by_name(".rodata.__forge_alloc.used_cst").is_some());
                    assert!(obj.section_by_name(".data.rel.ro.__forge_alloc.reloc_cst").is_some());
                }

                // Code relocations into SHF_MERGE use STB_LOCAL `.LC*` symbols, NOT STT_SECTION.
                let text = if split {
                    obj.section_by_name(".text.use_all").unwrap()
                } else {
                    obj.section_by_name(".text").unwrap()
                };
                let rels: Vec<_> = text.relocations().collect();
                assert_eq!(rels.len(), 4);
                for (idx, (_, r)) in rels.iter().enumerate() {
                    let object::RelocationTarget::Symbol(si) = r.target() else { panic!("{r:?}") };
                    let sym = obj.symbol_by_index(si).unwrap();
                    assert_eq!(sym.kind(), SymbolKind::Data, "reloc {idx} must use .LC* data symbol, not section symbol");
                    assert!(sym.is_local(), "reloc {idx} must be STB_LOCAL");
                    assert!(sym.name().unwrap().starts_with(".LC"), "reloc {idx}: {:?}", sym.name());
                }
                if x86 {
                    // PC32 addends: 0 - 4 = -4; 0 - 4 = -4; one-past-end 16 - 4 = 12; 0 - 4 = -4.
                    let addends: Vec<i64> = rels.iter().map(|(_, r)| r.addend()).collect();
                    assert_eq!(addends, vec![-4, -4, 12, -4]);
                } else {
                    let addends: Vec<i64> = rels.iter().map(|(_, r)| r.addend()).collect();
                    assert_eq!(addends, vec![0, 0, 16, 0]);
                }

                // Data relocation with one-past-end addend (+8 on cst8) keeps exact addend 8 against `.LC*`.
                let utab = if split {
                    obj.section_by_name(".data.rel.ro.user_tab").unwrap()
                } else {
                    obj.section_by_name(".data.rel.ro").unwrap()
                };
                let utab_rels: Vec<(u64, String, i64)> = utab
                    .relocations()
                    .map(|(off, r)| {
                        let object::RelocationTarget::Symbol(si) = r.target() else { panic!() };
                        let sym = obj.symbol_by_index(si).unwrap();
                        (off, sym.name().unwrap().to_string(), r.addend())
                    })
                    .collect();
                assert!(utab_rels.iter().any(|(_, n, a)| n.starts_with(".LC") && *a == 8));
                assert!(utab_rels.iter().any(|(_, n, a)| n.starts_with(".LC") && *a == 0));

                // `.llvm_addrsig` must NEVER list any `.LC*` symbol.
                let addrsig = obj.section_by_name(".llvm_addrsig").unwrap().data().unwrap();
                let mut pos = 0usize;
                while pos < addrsig.len() {
                    let idx = read_uleb128(addrsig, &mut pos) as usize;
                    let sym = obj.symbol_by_index(object::SymbolIndex(idx)).unwrap();
                    assert!(!sym.name().unwrap().starts_with(".LC"), "addrsig leaked .LC symbol {:?}", sym.name());
                }
            }
        }
    }

    #[test]
    fn dwarf_shared_line_sequences_when_function_sections_disabled() {
        let dwarfdump = std::process::Command::new("llvm-dwarfdump")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());

        for (triple_str, x86) in [("x86_64-unknown-linux-gnu", true), ("aarch64-unknown-linux-gnu", false)] {
            let triple = Triple::parse(triple_str).unwrap();
            let body = if x86 {
                vec![0x90, 0x90, 0x90, 0xC3]
            } else {
                code(&[0xD503_201F, 0xD65F_03C0])
            };

            for include_cold in [false, true] {
                let mut m = forge_ir::Module::default();
                let f0 = m.declare_func("hot0", Default::default(), Linkage::Export);
                let f1 = m.declare_func("hot1", Default::default(), Linkage::Export);
                let f2 = m.declare_func("hot2", Default::default(), Linkage::Export);
                let mut debug_funcs = vec![
                    forge_ir::DebugFunc { func: f0, name: "hot0".into(), linkage_name: "hot0".into(), file: 0, line: 10 },
                    forge_ir::DebugFunc { func: f1, name: "hot1".into(), linkage_name: "hot1".into(), file: 0, line: 20 },
                    forge_ir::DebugFunc { func: f2, name: "hot2".into(), linkage_name: "hot2".into(), file: 0, line: 30 },
                ];
                let mut funcs = vec![
                    (f0, CompiledFunction { code: body.clone(), align: 4, lines: vec![(0, forge_ir::pack_loc(0, 11, 1))], ..Default::default() }),
                    (f1, CompiledFunction { code: body.clone(), align: 4, lines: vec![(0, forge_ir::pack_loc(0, 21, 1))], ..Default::default() }),
                    (f2, CompiledFunction { code: body.clone(), align: 4, lines: vec![(0, forge_ir::pack_loc(0, 31, 1))], ..Default::default() }),
                ];
                if include_cold {
                    let c0 = m.declare_func("cold0", Default::default(), Linkage::Local);
                    let c1 = m.declare_func("cold1", Default::default(), Linkage::Local);
                    debug_funcs.push(forge_ir::DebugFunc { func: c0, name: "cold0".into(), linkage_name: "cold0".into(), file: 0, line: 40 });
                    debug_funcs.push(forge_ir::DebugFunc { func: c1, name: "cold1".into(), linkage_name: "cold1".into(), file: 0, line: 50 });
                    funcs.push((c0, CompiledFunction { code: body.clone(), align: 4, cold: true, lines: vec![(0, forge_ir::pack_loc(0, 41, 1))], ..Default::default() }));
                    funcs.push((c1, CompiledFunction { code: body.clone(), align: 4, cold: true, lines: vec![(0, forge_ir::pack_loc(0, 51, 1))], ..Default::default() }));
                }
                m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
                    producer: "forge".into(),
                    name: "unit.rs".into(),
                    comp_dir: "/src".into(),
                    files: vec!["unit.rs".into()],
                    funcs: debug_funcs,
                    vars: Vec::new(),
                    level: forge_ir::DebugLevel::LineTablesOnly,
                }));

                let opts = ObjectOptions {
                    unwind_info: false,
                    fold_identical: false,
                    function_sections: false,
                    ..Default::default()
                };
                let bytes = write(&triple, &m.decls, &funcs, &opts).unwrap();
                let mut streamed = Vec::new();
                write_to(&triple, &m.decls, &funcs, &opts, &mut streamed).unwrap();
                assert_eq!(streamed, bytes, "{triple_str} cold={include_cold}: streaming mismatch");

                let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
                let line_sec = obj.section_by_name(".debug_line").unwrap();
                let line_relocs = line_sec.relocations().count();
                if include_cold {
                    // One shared sequence for `.text` + one shared sequence for `.text.unlikely.`.
                    assert_eq!(line_relocs, 2, "{triple_str}: expected 2 shared line sequences");
                    let ranges = obj.section_by_name(".debug_ranges").expect("expected .debug_ranges for hot+cold");
                    assert_eq!(ranges.relocations().count(), 4, "{triple_str}: expected 2 ranges (4 relocs)");
                } else {
                    // Single shared sequence for all 3 hot functions; no `.debug_ranges` needed.
                    assert_eq!(line_relocs, 1, "{triple_str}: expected 1 shared line sequence for 3 functions");
                    assert!(obj.section_by_name(".debug_ranges").is_none(), "{triple_str}: unexpected .debug_ranges");
                }
                if !x86 {
                    assert_eq!(line_sec.data().unwrap()[10], 4, "AArch64 shared .debug_line should use min_inst_len = 4");
                }
                if dwarfdump {
                    let p = std::env::temp_dir().join(format!("forge_elf_shared_line_{x86}_{include_cold}_{}.o", std::process::id()));
                    std::fs::write(&p, &bytes).unwrap();
                    let out = std::process::Command::new("llvm-dwarfdump").args(["--verify"]).arg(&p).output().unwrap();
                    let _ = std::fs::remove_file(&p);
                    assert!(
                        out.status.success(),
                        "llvm-dwarfdump --verify failed ({triple_str} cold={include_cold}):\n{}\n{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
        }
    }

    #[test]
    fn aarch64_cfi_n0_uses_def_cfa_register_and_shrink_wrapped_saves_4_bytes() {
        // n == 0 (FP/LR only): uses 2-byte DW_CFA_def_cfa_register(DW_FP) instead of 3-byte DW_CFA_def_cfa(DW_FP, 16).
        let cfi0 = aarch64_cfi(0x0400_0000, 0).unwrap();
        assert_eq!(cfi0, vec![0x41, 0x0e, 16, 0x9d, 2, 0x9e, 1, 0x41, DW_CFA_DEF_CFA_REGISTER, DW_FP]);

        // Shrink-wrapped n == 0 (prologue_offset = 4): unpadded FDE = 17 + 11 = 28 bytes (4 bytes saved vs 32).
        let mut m = forge_ir::Module::default();
        let f0 = m.declare_func("sw0", Default::default(), Linkage::Export);
        let f1 = m.declare_func("sw1", Default::default(), Linkage::Export);
        let sw_cf = CompiledFunction {
            code: code(&[0xD503_201F, 0xA9BF_7BFD, 0x9100_03FD, 0xA8C1_7BFD, 0xD65F_03C0]),
            align: 4,
            unwind: UnwindInfo::CompactUnwindAt { encoding: 0x0400_0000, prologue_offset: 4 },
            ..Default::default()
        };
        let triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let bytes = write(&triple, &m.decls, &[(f0, sw_cf.clone()), (f1, sw_cf)], &ObjectOptions { unwind_info: true, ..Default::default() }).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let eh = obj.section_by_name(".eh_frame").unwrap().data().unwrap();
        let (_, fdes) = parse_and_verify_eh_frame(eh, false);
        assert_eq!(fdes.len(), 2);
        assert_eq!(fdes[0].total_len, 28, "shrink-wrapped n == 0 FDE must pack into 28 bytes");
        assert_eq!(fdes[0].final_cfa, (u64::from(DW_FP), 16));
        assert_eq!(fdes[1].final_cfa, (u64::from(DW_FP), 16));
    }

    #[test]
    fn eh_frame_omits_plain_cie_when_all_functions_have_lsda() {
        let lsda = vec![0xff, 0xff, 0x01, 0x04, 0x00, 0x01, 0x00, 0x00];
        let dwarfdump = std::process::Command::new("llvm-dwarfdump")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());

        for (triple_str, x86) in [("x86_64-unknown-linux-gnu", true), ("aarch64-unknown-linux-gnu", false)] {
            let triple = Triple::parse(triple_str).unwrap();
            let mut m = forge_ir::Module::default();
            let f0 = m.declare_func("u0", Default::default(), Linkage::Export);
            let f1 = m.declare_func("u1", Default::default(), Linkage::Export);
            let body = if x86 { vec![0xC3] } else { code(&[0xD65F_03C0]) };
            let unwind = if x86 { UnwindInfo::CompactUnwind(0x0102_000A) } else { UnwindInfo::CompactUnwind(0x0400_0000) };
            let funcs = vec![
                (f0, CompiledFunction { code: body.clone(), align: 4, unwind: unwind.clone(), lsda: lsda.clone(), ..Default::default() }),
                (f1, CompiledFunction { code: body, align: 4, unwind, lsda: lsda.clone(), ..Default::default() }),
            ];
            let opts = ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() };
            let bytes = write(&triple, &m.decls, &funcs, &opts).unwrap();
            let mut streamed = Vec::new();
            write_to(&triple, &m.decls, &funcs, &opts, &mut streamed).unwrap();
            assert_eq!(streamed, bytes, "{triple_str}: streaming mismatch");

            let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
            // Personality slot lives in Full RELRO `.data.rel.ro.DW.ref.rust_eh_personality`.
            assert!(obj.section_by_name(".data.DW.ref.rust_eh_personality").is_none());
            let slot_sec = obj.section_by_name(".data.rel.ro.DW.ref.rust_eh_personality").unwrap();
            assert_eq!(slot_sec.size(), 8);

            // Only the LSDA "zPLR" CIE is emitted (at offset 0); plain "zR" CIE is omitted.
            let eh = obj.section_by_name(".eh_frame").unwrap().data().unwrap();
            let (cies, fdes) = parse_and_verify_eh_frame(eh, x86);
            assert_eq!(cies.len(), 1, "{triple_str}: plain zR CIE should be omitted");
            assert_eq!(cies[0].offset, 0);
            assert_eq!(cies[0].aug, b"zPLR");
            assert_eq!(fdes.len(), 2);
            assert!(fdes.iter().all(|f| f.cie_offset == 0 && f.aug_len == 4));

            if dwarfdump {
                let p = std::env::temp_dir().join(format!("forge_elf_lsda_only_cie_{x86}_{}.o", std::process::id()));
                std::fs::write(&p, &bytes).unwrap();
                let out = std::process::Command::new("llvm-dwarfdump").args(["--eh-frame"]).arg(&p).output().unwrap();
                let _ = std::fs::remove_file(&p);
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(out.status.success() && stderr.is_empty(), "{triple_str}: {stderr}");
                assert_eq!(stdout.matches(" CIE\n").count(), 1, "{triple_str}:\n{stdout}");
                assert_eq!(stdout.matches(" FDE ").count(), 2, "{triple_str}:\n{stdout}");
            }
        }
    }

    #[test]
    fn rodata_descending_alignment_packing_when_function_sections_disabled() {
        let ir = r#"
data @a1 local rodata align 1 = "X"
data @a16 local rodata align 16 = "0123456789abcdef"
data @a1b local rodata align 1 = "abc"
data @a8 local rodata align 8 = "ABCDEFGH"
data @a4 local rodata align 4 = "WXYZ"
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let opts = ObjectOptions { function_sections: false, unwind_info: false, ..Default::default() };
        let bytes = write(&triple, &m.decls, &[], &opts).unwrap();
        let obj = ElfFile64::<object::Endianness>::parse(&*bytes).unwrap();
        let ro = obj.section_by_name(".rodata").unwrap();
        // Descending alignment: 16 (at 0) + 8 (at 16) + 4 (at 24) + 1 (at 28) + 3 (at 29) = 32 bytes, ZERO padding!
        assert_eq!(ro.align(), 16);
        assert_eq!(ro.data().unwrap(), b"0123456789abcdefABCDEFGHWXYZXabc");
        let addr = |n: &str| obj.symbol_by_name(n).unwrap().address();
        assert_eq!(addr("a16"), 0);
        assert_eq!(addr("a8"), 16);
        assert_eq!(addr("a4"), 24);
        assert_eq!(addr("a1"), 28);
        assert_eq!(addr("a1b"), 29);
    }

    #[test]
    fn shf_merge_links_and_deduplicates_with_lld() {
        let find_lld = || -> Option<std::path::PathBuf> {
            let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
            if !out.status.success() {
                return None;
            }
            let sysroot = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            let lib = sysroot.join("lib").join("rustlib");
            for entry in std::fs::read_dir(&lib).ok()?.flatten() {
                let p = entry.path().join("bin").join("gcc-ld").join("ld.lld");
                if p.is_file() {
                    return Some(p);
                }
            }
            None
        };
        let Some(lld) = find_lld() else {
            return;
        };

        let dir = std::env::temp_dir().join(format!("forge-shf-merge-lld-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for (triple_str, x86, emul) in
            [("x86_64-unknown-linux-gnu", true, "elf_x86_64"), ("aarch64-unknown-linux-gnu", false, "aarch64linux")]
        {
            let triple = Triple::parse(triple_str).unwrap();
            let make_obj = |fn_name: &str| -> Vec<u8> {
                let ir = format!(
                    r#"
data @__forge_alloc.s0 local rodata align 1 = "forge_unique_merge_str_12345"
data @__forge_alloc.c16 local rodata align 16 = "\10\20\30\40\50\60\70\80\90\a0\b0\c0\d0\e0\f0\ff"
func @{fn_name}() export {{
block0:
  return
}}
"#
                );
                let m = forge_ir::parse::parse_module(&ir).unwrap();
                let d = &m.decls;
                let s0 = RelocTarget::Data(d.data_by_name("__forge_alloc.s0").unwrap());
                let c16 = RelocTarget::Data(d.data_by_name("__forge_alloc.c16").unwrap());
                let cf = if x86 {
                    CompiledFunction {
                        code: vec![
                            0x48, 0x8D, 0x05, 0, 0, 0, 0,
                            0x48, 0x8D, 0x05, 0, 0, 0, 0,
                            0x48, 0x8D, 0x05, 0, 0, 0, 0,
                            0xC3,
                        ],
                        relocs: vec![
                            Reloc { offset: 3, kind: K::X86PcRel32, target: s0, addend: 0 },
                            Reloc { offset: 10, kind: K::X86PcRel32, target: c16, addend: 0 },
                            Reloc { offset: 17, kind: K::X86PcRel32, target: c16, addend: 16 },
                        ],
                        align: 16,
                        ..Default::default()
                    }
                } else {
                    CompiledFunction {
                        code: code(&[0x9000_0000, 0x9000_0000, 0x9000_0000, 0xD65F_03C0]),
                        relocs: vec![
                            Reloc { offset: 0, kind: K::Arm64Page21, target: s0, addend: 0 },
                            Reloc { offset: 4, kind: K::Arm64Page21, target: c16, addend: 0 },
                            Reloc { offset: 8, kind: K::Arm64Page21, target: c16, addend: 16 },
                        ],
                        align: 4,
                        ..Default::default()
                    }
                };
                write(&triple, d, &[(d.func_by_name(fn_name).unwrap(), cf)], &ObjectOptions { fold_identical: true, ..Default::default() }).unwrap()
            };

            let pa = dir.join(format!("a-{emul}.o"));
            let pb = dir.join(format!("b-{emul}.o"));
            let pout = dir.join(format!("out-{emul}"));
            std::fs::write(&pa, make_obj("_start")).unwrap();
            std::fs::write(&pb, make_obj("helper")).unwrap();
            let out = std::process::Command::new(&lld)
                .args(["-m", emul, "-e", "_start", "-o"])
                .arg(&pout)
                .arg(&pa)
                .arg(&pb)
                .output()
                .unwrap();
            assert!(out.status.success(), "{triple_str} ld.lld failed: {}", String::from_utf8_lossy(&out.stderr));

            let linked_bytes = std::fs::read(&pout).unwrap();
            let linked = ElfFile64::<object::Endianness>::parse(&*linked_bytes).unwrap();
            let rodata = linked.section_by_name(".rodata").unwrap().data().unwrap();
            let needle_str = b"forge_unique_merge_str_12345\0";
            let needle_c16: [u8; 16] = [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0xff];
            assert_eq!(rodata.windows(needle_str.len()).filter(|w| *w == needle_str).count(), 1, "{triple_str}: expected string merged to 1 copy");
            assert_eq!(rodata.windows(needle_c16.len()).filter(|w| *w == needle_c16).count(), 1, "{triple_str}: expected cst16 merged to 1 copy");
            assert!(!linked.symbols().any(|s| s.name().is_ok_and(|n| n.starts_with(".LC"))), "{triple_str}: .LC* symbols must be stripped by linker");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn x86_64_function_align_floor_is_1_and_aarch64_stays_4() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

        // x86-64 per-function sections: align 1, 4, 8, 16 and cold align 1.
        let mut m = forge_ir::Module::default();
        let f1 = m.declare_func("f_align1", Default::default(), Linkage::Export);
        let f1_dup = m.declare_func("f_align1_dup", Default::default(), Linkage::Export);
        let f1_cold = m.declare_func("f_cold1", Default::default(), Linkage::Export);
        let f4 = m.declare_func("f_align4", Default::default(), Linkage::Export);
        let f8 = m.declare_func("f_align8", Default::default(), Linkage::Export);
        let f16 = m.declare_func("f_align16", Default::default(), Linkage::Export);
        let f16_same_code = m.declare_func("f_align16_same", Default::default(), Linkage::Export);
        let funcs = vec![
            (f1, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (f1_dup, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (f1_cold, CompiledFunction { code: vec![0x0F, 0x0B], align: 1, cold: true, ..Default::default() }),
            (f4, CompiledFunction { code: vec![0xC3], align: 4, ..Default::default() }),
            (f8, CompiledFunction { code: vec![0x90, 0xC3], align: 8, ..Default::default() }),
            (f16, CompiledFunction { code: vec![0x55, 0x5D, 0xC3], align: 16, ..Default::default() }),
            // Identical code to f16, but looser alignment: folding keeps the stricter one.
            (f16_same_code, CompiledFunction { code: vec![0x55, 0x5D, 0xC3], align: 4, ..Default::default() }),
        ];
        let x86_triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let bytes = write(
            &x86_triple,
            &m.decls,
            &funcs,
            &ObjectOptions { unwind_info: true, fold_identical: true, function_sections: true, ..Default::default() },
        )
        .unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(obj.section_by_name(".text.f_align1").unwrap().align(), 1);
        assert_eq!(obj.section_by_name(".text.unlikely.f_cold1").unwrap().align(), 1);
        assert_eq!(obj.section_by_name(".text.f_align4").unwrap().align(), 4);
        assert_eq!(obj.section_by_name(".text.f_align8").unwrap().align(), 8);
        assert_eq!(obj.section_by_name(".text.f_align16").unwrap().align(), 16);
        // f_align1_dup folded into .text.f_align1, f_align16_same into .text.f_align16.
        assert!(obj.section_by_name(".text.f_align16_same").is_none());
        assert!(obj.section_by_name(".text.f_align1_dup").is_none());
        let s1 = obj.symbol_by_name("f_align1").unwrap();
        let s1_dup = obj.symbol_by_name("f_align1_dup").unwrap();
        let s16_same = obj.symbol_by_name("f_align16_same").unwrap();
        assert_eq!(s1.section_index(), s1_dup.section_index());
        assert_ne!(s1.section_index(), s16_same.section_index());
        assert_eq!(obj.symbol_by_name("f_align16").unwrap().section_index(), s16_same.section_index());

        // x86-64 shared .text (function_sections = false): odd-length align-1 functions pack tightly.
        let mut ms = forge_ir::Module::default();
        let sa = ms.declare_func("sa", Default::default(), Linkage::Export);
        let sb = ms.declare_func("sb", Default::default(), Linkage::Export);
        let sc = ms.declare_func("sc", Default::default(), Linkage::Export);
        let shared_only1 = vec![
            (sa, CompiledFunction { code: vec![0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
            (sb, CompiledFunction { code: vec![0x50, 0x58, 0x90, 0x90, 0xC3], align: 1, ..Default::default() }),
        ];
        let bytes_s1 = write(
            &x86_triple,
            &ms.decls,
            &shared_only1,
            &ObjectOptions { unwind_info: false, fold_identical: false, function_sections: false, ..Default::default() },
        )
        .unwrap();
        let obj_s1 = object::File::parse(&*bytes_s1).unwrap();
        let text_s1 = obj_s1.section_by_name(".text").unwrap();
        assert_eq!(text_s1.align(), 1);
        assert_eq!(text_s1.data().unwrap().len(), 8);
        assert_eq!(obj_s1.symbol_by_name("sa").unwrap().address(), 0);
        assert_eq!(obj_s1.symbol_by_name("sb").unwrap().address(), 3);

        // Adding an align-16 function pads from 8 to 16 with int3 and raises .text sh_addralign to 16.
        let mut shared_mixed = shared_only1;
        shared_mixed.push((sc, CompiledFunction { code: vec![0xC3], align: 16, ..Default::default() }));
        let bytes_sm = write(
            &x86_triple,
            &ms.decls,
            &shared_mixed,
            &ObjectOptions { unwind_info: false, fold_identical: false, function_sections: false, ..Default::default() },
        )
        .unwrap();
        let obj_sm = object::File::parse(&*bytes_sm).unwrap();
        let text_sm = obj_sm.section_by_name(".text").unwrap();
        assert_eq!(text_sm.align(), 16);
        assert_eq!(obj_sm.symbol_by_name("sc").unwrap().address(), 16);
        assert!(text_sm.data().unwrap()[8..16].iter().all(|&b| b == 0xCC));

        // AArch64: align 0 and align 1 are still clamped to 4 bytes.
        let mut ma = forge_ir::Module::default();
        let a0 = ma.declare_func("a_align0", Default::default(), Linkage::Export);
        let a1 = ma.declare_func("a_align1", Default::default(), Linkage::Export);
        let a1_cold = ma.declare_func("a_cold1", Default::default(), Linkage::Export);
        let ret_arm = 0xD65F_03C0u32.to_le_bytes().to_vec();
        let arm_funcs = vec![
            (a0, CompiledFunction { code: ret_arm.clone(), align: 0, ..Default::default() }),
            (a1, CompiledFunction { code: ret_arm.clone(), align: 1, ..Default::default() }),
            (a1_cold, CompiledFunction { code: ret_arm, align: 1, cold: true, ..Default::default() }),
        ];
        let arm_triple = Triple::parse("aarch64-unknown-linux-gnu").unwrap();
        let arm_bytes = write(
            &arm_triple,
            &ma.decls,
            &arm_funcs,
            &ObjectOptions { unwind_info: false, fold_identical: false, function_sections: true, ..Default::default() },
        )
        .unwrap();
        let arm_obj = object::File::parse(&*arm_bytes).unwrap();
        assert_eq!(arm_obj.section_by_name(".text.a_align0").unwrap().align(), 4);
        assert_eq!(arm_obj.section_by_name(".text.a_align1").unwrap().align(), 4);
        assert_eq!(arm_obj.section_by_name(".text.unlikely.a_cold1").unwrap().align(), 4);
    }
}
