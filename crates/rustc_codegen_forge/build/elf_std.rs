//! Plan GOT relaxation for the compiler's own prebuilt ELF archives. Decode
//! once, when building the backend. No decoder or archive payload in the plugin.
use iced_x86::{Decoder, DecoderOptions};
use object::read::archive::ArchiveFile;
use object::read::elf::{ElfFile64, SectionHeader};
use object::{LittleEndian as Le, Object, ObjectSymbol, SymbolIndex, SymbolKind, elf};
use std::collections::BTreeMap;
use std::mem::{offset_of, size_of};

use crate::elf_std_evidence::{self as evidence, Edit};

/// Wave27.Object.promote_refines. Accept only complete, unprefixed FF /2
/// and FF /4 or REX.W MOV instructions with a RIP-relative zero disp32.
/// Testing a byte suffix alone would also admit e.g. address-size overrides.
fn instructions(code: &[u8]) -> BTreeMap<u64, u8> {
    let mut sites = BTreeMap::new();
    let mut decoder = Decoder::new(64, code, DecoderOptions::NONE);
    while decoder.can_decode() {
        let start = decoder.position();
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        let kind = match &code[start..decoder.position()] {
            [0xff, 0x15 | 0x25, 0, 0, 0, 0] => elf::R_X86_64_GOTPCRELX,
            [0x48 | 0x4c, 0x8b, m, 0, 0, 0, 0] if m & 0xc7 == 5 => elf::R_X86_64_REX_GOTPCRELX,
            _ => continue,
        };
        sites.insert(insn.next_ip() - 4, kind as u8);
    }
    sites
}

/// The relocations to relax, in archive order, and the offsets of the object
/// files they are in. Neither symbol indices nor addends nor archive member
/// sizes change.
fn plan(archive: &[u8]) -> Option<(Vec<u32>, Vec<Edit>)> {
    let mut edits = Vec::new();
    let mut members = Vec::new();
    for member in ArchiveFile::parse(archive).ok()?.members() {
        let member = member.ok()?;
        if !member.name().ends_with(b".rcgu.o") {
            continue;
        }
        let bytes = member.data(archive).ok()?;
        let start = member.file_range().0;
        let before = edits.len();
        let file = ElfFile64::<Le>::parse(bytes).ok()?;
        if file.elf_header().e_machine.get(Le) != elf::EM_X86_64 || file.elf_header().e_type.get(Le) != elf::ET_REL {
            return None;
        }
        let table = file.elf_section_table();
        for section in table.iter().filter(|s| s.sh_type(Le) == elf::SHT_RELA) {
            let text = table.section(section.info_link(Le)).ok()?;
            if text.sh_type(Le) != elf::SHT_PROGBITS
                || text.sh_flags(Le) != u64::from(elf::SHF_EXECINSTR | elf::SHF_ALLOC)
                || !table.section_name(Le, text).ok()?.starts_with(b".text.")
            {
                continue;
            }
            let (relocs, symbols) = section.rela(Le, bytes).ok()??;
            if symbols != file.elf_symbol_table().section()
                || !relocs.iter().any(|r| r.r_type(Le, false) == elf::R_X86_64_GOTPCREL)
                || !relocs
                    .windows(2)
                    .all(|rs| rs[0].r_offset.get(Le) < rs[1].r_offset.get(Le))
            {
                continue;
            }
            let sites = instructions(text.data(Le, bytes).ok()?);
            for (i, r) in relocs.iter().enumerate() {
                if r.r_type(Le, false) != elf::R_X86_64_GOTPCREL || r.r_addend.get(Le) != -4 {
                    continue;
                }
                let Some(&kind) = sites.get(&r.r_offset.get(Le)) else {
                    continue;
                };
                let sym = file.symbol_by_index(SymbolIndex(r.r_sym(Le, false) as usize)).ok()?;
                // Limit scope to Rust references. Binding is always the
                // linker's decision, never inferred from a mangled name.
                if sym.is_weak()
                    || !matches!(sym.kind(), SymbolKind::Text | SymbolKind::Data | SymbolKind::Unknown)
                    || !sym.name_bytes().ok()?.starts_with(b"_R")
                {
                    continue;
                }
                let at = (start + section.sh_offset(Le)) as usize
                    + i * size_of::<elf::Rela64<Le>>()
                    + offset_of!(elf::Rela64<Le>, r_info);
                let field = start + text.sh_offset(Le) + r.r_offset.get(Le);
                edits.push((u32::try_from(at).ok()?, u32::try_from(field).ok()?, kind));
            }
        }
        if edits.len() > before {
            members.push(u32::try_from(start).ok()?);
        }
    }
    edits.sort_unstable();
    (!edits.is_empty()).then_some((members, edits))
}

#[cfg(not(test))]
pub fn prepare() -> Option<()> {
    use std::fmt::Write;
    use std::path::PathBuf;
    use std::process::Command;
    let lib = Command::new(std::env::var_os("RUSTC")?)
        .args(["--print", "target-libdir"])
        .output()
        .ok()?;
    if !lib.status.success() {
        return None;
    }
    let dir = PathBuf::from(std::str::from_utf8(&lib.stdout).ok()?.trim());
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with("lib") && name.ends_with(".rlib") {
            entries.push(entry.path());
        }
    }
    entries.sort();
    let mut result = String::from("&[\n");
    for path in entries {
        let bytes = std::fs::read(&path).ok()?;
        let Some((members, edits)) = plan(&bytes) else { continue };
        let name = path.file_name()?.to_str()?;
        let id = evidence::digest(&bytes, &members, &edits)?;
        writeln!(result, "({name:?}, {id:?}, &{members:?}, &{edits:?}),").ok()?;
    }
    result.push(']');
    std::fs::write(PathBuf::from(std::env::var_os("OUT_DIR")?).join("elf-std.rs"), result).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::write::{Object as Writer, Relocation, Symbol, SymbolSection};
    use object::{
        Architecture, BinaryFormat, Endianness, ObjectSection, RelocationFlags, SectionKind, SymbolFlags, SymbolScope,
    };

    #[test]
    fn only_whole_canonical_instructions() {
        for code in [
            &[0x67, 0xff, 0x15, 0, 0, 0, 0][..], // addr32
            &[0x64, 0xff, 0x25, 0, 0, 0, 0],     // fs
            &[0xff, 0x35, 0, 0, 0, 0],           // push
            &[0xff, 0x15, 1, 0, 0, 0],           // nonzero field
            &[0x48, 0x8b, 0x80, 0, 0, 0, 0],     // rax base
            &[0x8b, 0x05, 0, 0, 0, 0],           // 32-bit load
            &[0xb8, 0xff, 0x25, 0, 0, 0, 0],     // opcode inside imm32
        ] {
            assert!(instructions(code).is_empty(), "{code:x?}");
        }
    }

    #[test]
    fn only_relocation_types_change_in_an_exact_archive() {
        let mut obj = Writer::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let sec = obj.add_section(vec![], b".text.example".to_vec(), SectionKind::Text);
        obj.set_section_data(
            sec,
            &[
                0xff, 0x15, 0, 0, 0, 0, // call
                0xff, 0x25, 0, 0, 0, 0, // tail jump
                0x4c, 0x8b, 0x3d, 0, 0, 0, 0, // mov r15, [rip + disp32]
                0xff, 0x15, 0, 0, 0, 0, // wrong addend
                0xff, 0x25, 0, 0, 0, 0, // non-Rust symbol
                0xff, 0x15, 0, 0, 0, 0, // weak reference
            ][..],
            1,
        );
        for (offset, name, addend) in [
            (2, "_Rfoo", -4),
            (8, "_Rbar", -4),
            (15, "_Rbaz", -4),
            (21, "_Rwrong", -8),
            (27, "__tls_get_addr", -4),
            (33, "_Rweak", -4),
        ] {
            let symbol = obj.add_symbol(Symbol {
                name: name.as_bytes().to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Unknown,
                scope: SymbolScope::Unknown,
                weak: name == "_Rweak",
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            let flags = RelocationFlags::Elf {
                r_type: elf::R_X86_64_GOTPCREL,
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset,
                    symbol,
                    addend,
                    flags,
                },
            )
            .unwrap();
        }
        let data = obj.write().unwrap();
        let mut archive = format!(
            "!<arch>\n{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "foo.rcgu.o/",
            0,
            0,
            0,
            644,
            data.len()
        )
        .into_bytes();
        archive.extend_from_slice(&data);
        let (members, edits) = plan(&archive).unwrap();
        assert_eq!((members.len(), edits.len()), (1, 3));
        let id = evidence::digest(&archive, &members, &edits).unwrap();
        let relaxed = |archive: &[u8], id: &[u8; 32]| {
            let mut out = Vec::new();
            crate::elf_std::relax(archive, id, &members, &edits, &mut out).then_some(out)
        };
        assert_eq!(relaxed(&archive, &[0; 32]), None);
        let before = archive;
        let archive = relaxed(&before, &id).unwrap();
        assert_eq!(archive.len(), before.len());
        assert_eq!(archive.iter().zip(&before).filter(|(x, y)| x != y).count(), 3);
        // Any change to a relocation, its instruction, the headers or the
        // length is another archive. One the edits do not depend on is kept.
        let other = |at: usize| {
            let mut a = before.clone();
            a[at] ^= 1;
            a
        };
        for &(at, field, _) in &edits {
            let (at, field) = (at as usize, field as usize);
            for at in (at - 8..at + 16).chain(field - 2..field + 4) {
                assert_eq!(relaxed(&other(at), &id), None, "{at}");
            }
        }
        for at in members[0] as usize - 60..members[0] as usize + 64 {
            assert_eq!(relaxed(&other(at), &id), None, "{at}");
        }
        assert_eq!(relaxed(&before[..before.len() - 1], &id), None);
        assert_eq!(relaxed(&[&before[..], &[0]].concat(), &id), None);
        assert_eq!(relaxed(&other(0), &id).unwrap()[1..], archive[1..]);
        let member = ArchiveFile::parse(&*archive)
            .unwrap()
            .members()
            .next()
            .unwrap()
            .unwrap();
        let file = ElfFile64::<Le>::parse(member.data(&*archive).unwrap()).unwrap();
        let actual: Vec<_> = file
            .section_by_name(".text.example")
            .unwrap()
            .relocations()
            .map(|(at, r)| {
                let RelocationFlags::Elf { r_type } = r.flags() else {
                    panic!()
                };
                (at, r_type, r.addend())
            })
            .collect();
        assert_eq!(
            actual,
            [
                (2, elf::R_X86_64_GOTPCRELX, -4),
                (8, elf::R_X86_64_GOTPCRELX, -4),
                (15, elf::R_X86_64_REX_GOTPCRELX, -4),
                (21, elf::R_X86_64_GOTPCREL, -8),
                (27, elf::R_X86_64_GOTPCREL, -4),
                (33, elf::R_X86_64_GOTPCREL, -4),
            ]
        );
    }
}
