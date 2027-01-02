//! What the relaxation of a prebuilt archive depends on, read the same way
//! when the plan is made (the build script) and before each link (the
//! plugin).

/// A relocation to relax: the archive offsets of the low byte of its
/// `r_info` and of the four bytes it fills in, and its new type.
pub type Edit = (u32, u32, u8);

/// A digest of every byte that makes `edits` valid in `archive`: for each of
/// them the whole `Elf64_Rela` and the instruction it applies to, and the
/// archive and ELF headers of the object files they are in (`members`, the
/// offsets of their contents). The rest of the archive is copied as it is, so
/// it does not matter to the edits. Reading all of it, the 20 MB of `std` and
/// what it uses, was the dearest step of linking a small program.
///
/// `None` if an offset is not in `archive`.
pub fn digest(archive: &[u8], members: &[u32], edits: &[Edit]) -> Option<[u8; 32]> {
    // Hashed from one buffer: `blake3` is slow on many short pieces.
    let mut seen = Vec::with_capacity(8 + members.len() * 124 + edits.len() * 31);
    seen.extend_from_slice(&(archive.len() as u64).to_le_bytes());
    for &m in members {
        let m = m as usize;
        seen.extend_from_slice(archive.get(m.checked_sub(60)?..m + 64)?);
    }
    for &(at, field, _) in edits {
        let (at, field) = (at as usize, field as usize);
        seen.extend_from_slice(archive.get(at.checked_sub(8)?..at + 16)?);
        seen.extend_from_slice(archive.get(field.checked_sub(3)?..field + 4)?);
    }
    Some(*blake3::hash(&seen).as_bytes())
}
