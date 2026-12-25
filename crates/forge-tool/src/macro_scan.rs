//! Cross-platform static capability scanner for compiled Rust proc-macro
//! shared libraries (Mach-O, ELF, and PE/COFF).
//!
//! Inspects dynamic/undefined symbol imports (which remain present even when
//! local symbols are stripped with `-C strip=symbols`) and, when a symbol table
//! is present, Rust `std::fs` file-writing/mutating symbols to detect
//! proc-macros that perform external network/socket I/O or mutate the
//! filesystem. Pure proc-macros (including those that only read local files
//! via `std::fs::read`, inspect `CARGO_MANIFEST_DIR`, or invoke read-only
//! helper commands via `std::process::Command`) do not trigger impure status.

use std::collections::HashSet;

/// Marker exported by every Rust `proc-macro` dylib across macOS, Linux, and
/// Windows, even when local symbols are stripped.
const PROC_MACRO_DECLS_MARKER: &[u8] = b"__rustc_proc_macro_decls_";

/// Upper bound on total symbol-table entries inspected across a single binary
/// to prevent quadratic walks on crafted binaries with aliased/overlapping tables.
const MAX_SCANNED_SYMBOLS: usize = 524_288;

/// Returns `true` if `data` contains the exported proc-macro declarations marker.
pub(crate) fn is_proc_macro_dylib_bytes(data: &[u8]) -> bool {
    memchr::memmem::find(data, PROC_MACRO_DECLS_MARKER).is_some()
}

/// Returns `true` if `data` is a compiled Rust proc-macro dylib that exhibits
/// impure capabilities (network/socket I/O or filesystem mutation).
/// Non-proc-macro shared libraries (e.g. regular runtime `dylib` crates) always
/// return `false`.
pub(crate) fn dylib_is_impure(data: &[u8]) -> bool {
    scan(data, &mut |_| true)
}

/// At most this many matched symbols are reported by [`impure_symbols`].
const MAX_REPORTED_SYMBOLS: usize = 4;

/// The imports and `std::fs` symbols that make `data` an impure proc-macro
/// dylib, as `--explain-misses` shows them (`mkdir`, `std::fs::write`):
/// the first few distinct ones, empty when it is pure or not a proc-macro.
pub(crate) fn impure_symbols(data: &[u8]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    scan(data, &mut |sym| {
        if !found.iter().any(|f| f == sym) {
            found.push(sym.to_owned());
        }
        found.len() >= MAX_REPORTED_SYMBOLS
    });
    found
}

/// Runs the scanner of `data`'s format, giving `hit` each matched symbol
/// (readable form) until it returns `true`. Returns whether any matched.
fn scan(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    if !is_proc_macro_dylib_bytes(data) {
        return false;
    }
    let mut any = false;
    let mut hit = |sym: &str| {
        any = true;
        hit(sym)
    };
    if data.starts_with(b"\x7fELF") {
        scan_elf(data, &mut hit);
    } else if data.starts_with(b"MZ") {
        scan_pe(data, &mut hit);
    } else if data.len() >= 4 {
        let le = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let be = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        if matches!(le, 0xfeed_facf | 0xfeed_face) {
            scan_macho(data, &mut hit);
        } else if matches!(be, 0xcafe_babe | 0xcafe_babf) {
            scan_fat_macho(data, &mut hit);
        }
    }
    any
}

/// What a matched defined Rust symbol does, as people know it.
fn rust_symbol_label(sym: &str) -> &'static str {
    const LABELS: &[(&str, &str)] = &[
        ("3std2fs14create_dir_all", "std::fs::create_dir_all"),
        ("3std2fs14remove_dir_all", "std::fs::remove_dir_all"),
        ("3std2fs10create_dir", "std::fs::create_dir"),
        ("3std2fs10remove_dir", "std::fs::remove_dir"),
        ("3std2fs11remove_file", "std::fs::remove_file"),
        ("3std2fs6rename", "std::fs::rename"),
        ("3std2fs4copy", "std::fs::copy"),
        ("3std2fs5write", "std::fs::write"),
    ];
    LABELS.iter().find(|(token, _)| sym.contains(token)).map_or("<std::fs::File as std::io::Write>", |(_, label)| label)
}

/// Normalizes a POSIX imported symbol name by stripping one leading Mach-O `_`,
/// any ELF `@version` suffix, and any Darwin `$...` symbol variant suffix.
fn normalize_posix_symbol(raw: &str) -> &str {
    let s = raw.strip_prefix('_').unwrap_or(raw);
    let s = s.split_once('@').map_or(s, |(base, _)| base);
    s.split_once('$').map_or(s, |(base, _)| base)
}

/// Returns `true` if an undefined/imported POSIX symbol indicates network I/O
/// or filesystem mutation.
fn is_impure_posix_import(raw: &str) -> bool {
    let sym = normalize_posix_symbol(raw);
    matches!(
        sym,
        // Network / Unix sockets and DNS resolution.
        // Intentionally excludes `socketpair`, `sendmsg`, and `recvmsg`:
        // Linux `std::sys::process::unix` uses them for child-process spawn
        // channels, whereas real network sockets still import `socket`,
        // `connect`, or `getaddrinfo`.
        "socket"
            | "connect"
            | "bind"
            | "listen"
            | "accept"
            | "accept4"
            | "sendto"
            | "recvfrom"
            | "getaddrinfo"
            | "gethostbyname"
            | "gethostbyname2"
            | "gethostbyname_r"
            | "gethostbyaddr"
            // Filesystem mutation
            | "mkdir"
            | "mkdirat"
            | "rename"
            | "renameat"
            | "renameat2"
            | "unlink"
            | "unlinkat"
            | "rmdir"
            | "symlink"
            | "symlinkat"
            | "link"
            | "linkat"
            | "truncate"
            | "ftruncate"
            | "creat"
            | "creat64"
            | "mkstemp"
            | "mkdtemp"
    )
}

/// Returns `true` if a Windows PE imported DLL name indicates network/HTTP I/O.
fn is_impure_windows_dll(dll: &str) -> bool {
    let lower = dll.trim();
    lower.eq_ignore_ascii_case("ws2_32.dll")
        || lower.eq_ignore_ascii_case("wsock32.dll")
        || lower.eq_ignore_ascii_case("winhttp.dll")
        || lower.eq_ignore_ascii_case("wininet.dll")
        || lower.eq_ignore_ascii_case("dnsapi.dll")
        || lower.eq_ignore_ascii_case("mswsock.dll")
}

/// Returns `true` if a Windows PE imported symbol indicates network I/O or
/// filesystem mutation.
fn is_impure_windows_import(raw: &str) -> bool {
    let sym = raw.strip_prefix('_').unwrap_or(raw);
    matches!(
        sym,
        // Network / Winsock / WinHTTP / WinINet
        "WSASocketW"
            | "WSASocketA"
            | "WSAConnect"
            | "WSAStartup"
            | "GetAddrInfoW"
            | "GetAddrInfoExW"
            | "WinHttpOpen"
            | "InternetOpenW"
            | "InternetOpenA"
            | "socket"
            | "connect"
            | "bind"
            | "listen"
            | "accept"
            | "sendto"
            | "recvfrom"
            | "getaddrinfo"
            // Filesystem mutation
            | "CreateDirectoryW"
            | "CreateDirectoryA"
            | "CreateDirectoryExW"
            | "RemoveDirectoryW"
            | "RemoveDirectoryA"
            | "DeleteFileW"
            | "DeleteFileA"
            | "MoveFileW"
            | "MoveFileA"
            | "MoveFileExW"
            | "MoveFileExA"
            | "ReplaceFileW"
            | "CreateSymbolicLinkW"
            | "CreateHardLinkW"
    )
}

/// Returns `true` if a defined Rust symbol in a proc-macro dylib indicates
/// file writing/creation/renaming/removal through `std::fs` (which on Unix
/// shares libc `open`/`write` with `libstd` backtrace/stdio and therefore has
/// no distinct undefined libc import on its own).
fn is_impure_rust_defined_symbol(sym: &str) -> bool {
    // Both v0 (`__RNvNvNtCs..._3std2fs5write5inner`, `__RINvNtCs..._3std2fs5write...`)
    // and legacy (`_ZN3std2fs5write...`) mangling include these `std::fs` tokens.
    if sym.contains("3std2fs5write")
        || sym.contains("3std2fs4copy")
        || sym.contains("3std2fs10create_dir")
        || sym.contains("3std2fs14create_dir_all")
        || sym.contains("3std2fs6rename")
        || sym.contains("3std2fs11remove_file")
        || sym.contains("3std2fs10remove_dir")
        || sym.contains("3std2fs14remove_dir_all")
    {
        return true;
    }
    // `<std::fs::File as std::io::Write>::write*` (covers `File::create`,
    // `OpenOptions::write`, and `BufWriter<File>`).
    if sym.contains("3std2fs")
        && sym.contains("4File")
        && (sym.contains("2io5write5Write") || sym.contains("2io5Write"))
    {
        return true;
    }
    // Legacy mangling of `<std::fs::File as ...io::Write>::write*`.
    if sym.contains("std..fs..File") && sym.contains("io..Write") {
        return true;
    }
    false
}

fn cstr_at(buf: &[u8], off: usize) -> Option<&str> {
    let rest = buf.get(off..)?;
    let end = memchr::memchr(0, rest).unwrap_or(rest.len());
    std::str::from_utf8(&rest[..end]).ok()
}

fn read_u16(data: &[u8], off: usize, be: bool) -> Option<u16> {
    let b: [u8; 2] = data.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(if be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
}

fn read_u32(data: &[u8], off: usize, be: bool) -> Option<u32> {
    let b: [u8; 4] = data.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
}

fn read_u64(data: &[u8], off: usize, be: bool) -> Option<u64> {
    let b: [u8; 8] = data.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(if be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
}

// ------------------------------------------------------------------- Mach-O

fn scan_fat_macho(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    let Some(magic) = read_u32(data, 0, true) else { return false };
    let is_fat64 = magic == 0xcafe_babf;
    let Some(nfat) = read_u32(data, 4, true) else { return false };
    let nfat = (nfat as usize).min(64);
    let stride = if is_fat64 { 32 } else { 20 };
    let mut visited = HashSet::new();
    for i in 0..nfat {
        let entry = 8 + i * stride;
        let (off, size) = if is_fat64 {
            let Some(o) = read_u64(data, entry + 8, true).and_then(|v| usize::try_from(v).ok()) else { continue };
            let Some(s) = read_u64(data, entry + 16, true).and_then(|v| usize::try_from(v).ok()) else { continue };
            (o, s)
        } else {
            let Some(o) = read_u32(data, entry + 8, true).map(|v| v as usize) else { continue };
            let Some(s) = read_u32(data, entry + 12, true).map(|v| v as usize) else { continue };
            (o, s)
        };
        if !visited.insert((off, size)) {
            continue;
        }
        if let Some(end) = off.checked_add(size)
            && let Some(slice) = data.get(off..end)
            && scan_macho(slice, hit)
        {
            return true;
        }
    }
    false
}

fn scan_macho(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    const LC_SYMTAB: u32 = 0x2;
    const N_STAB: u8 = 0xe0;
    const N_TYPE: u8 = 0x0e;
    const N_UNDF: u8 = 0x00;
    const N_SECT: u8 = 0x0e;
    const N_EXT: u8 = 0x01;
    const MAX_MACHO_LOAD_COMMANDS: usize = 4_096;

    let Some(magic) = read_u32(data, 0, false) else { return false };
    let is64 = match magic {
        0xfeed_facf => true,
        0xfeed_face => false,
        _ => return false,
    };
    let header_size = if is64 { 32usize } else { 28usize };
    let Some(ncmds) = read_u32(data, 16, false) else { return false };
    let Some(sizeofcmds) = read_u32(data, 20, false) else { return false };
    let Some(cmds_end) = header_size.checked_add(sizeofcmds as usize) else { return false };
    if cmds_end > data.len() {
        return false;
    }

    let mut pos = header_size;
    let mut visited_symtabs = HashSet::new();
    let mut remaining_syms = MAX_SCANNED_SYMBOLS;
    for _ in 0..(ncmds as usize).min(MAX_MACHO_LOAD_COMMANDS) {
        if pos.checked_add(8).is_none_or(|e| e > cmds_end) {
            break;
        }
        let Some(cmd) = read_u32(data, pos, false) else { break };
        let Some(cmdsize) = read_u32(data, pos + 4, false) else { break };
        let cmdsize = cmdsize as usize;
        if cmdsize < 8 || pos.checked_add(cmdsize).is_none_or(|e| e > cmds_end) {
            break;
        }
        if cmd == LC_SYMTAB && cmdsize >= 24 {
            let Some(symoff) = read_u32(data, pos + 8, false).map(|v| v as usize) else { break };
            let Some(nsyms) = read_u32(data, pos + 12, false).map(|v| v as usize) else { break };
            let Some(stroff) = read_u32(data, pos + 16, false).map(|v| v as usize) else { break };
            let Some(strsize) = read_u32(data, pos + 20, false).map(|v| v as usize) else { break };
            if visited_symtabs.insert((symoff, nsyms, stroff, strsize)) {
                let Some(str_end) = stroff.checked_add(strsize) else { break };
                let Some(strtab) = data.get(stroff..str_end) else { break };
                let entry_size = if is64 { 16usize } else { 12usize };
                let Some(sym_end) = nsyms.checked_mul(entry_size).and_then(|n| symoff.checked_add(n)) else { break };
                if sym_end > data.len() {
                    break;
                }
                for i in 0..nsyms {
                    if remaining_syms == 0 {
                        return false;
                    }
                    remaining_syms -= 1;
                    let off = symoff + i * entry_size;
                    let Some(n_strx) = read_u32(data, off, false).map(|v| v as usize) else { continue };
                    if n_strx == 0 {
                        continue;
                    }
                    let n_type = data[off + 4];
                    if (n_type & N_STAB) != 0 {
                        continue;
                    }
                    let Some(name) = cstr_at(strtab, n_strx) else { continue };
                    let kind = n_type & N_TYPE;
                    if kind == N_UNDF && (n_type & N_EXT) != 0 {
                        if is_impure_posix_import(name) && hit(normalize_posix_symbol(name)) {
                            return true;
                        }
                    } else if kind == N_SECT && is_impure_rust_defined_symbol(name) && hit(rust_symbol_label(name)) {
                        return true;
                    }
                }
            }
        }
        pos += cmdsize;
    }
    false
}

// ------------------------------------------------------------------- ELF

fn scan_elf(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    const SHT_SYMTAB: u32 = 2;
    const SHT_DYNSYM: u32 = 11;

    let Some(&class) = data.get(4) else { return false };
    let is64 = match class {
        1 => false,
        2 => true,
        _ => return false,
    };
    let be = match data.get(5) {
        Some(1) => false,
        Some(2) => true,
        _ => return false,
    };
    let (shoff, shentsize, shnum) = if is64 {
        let Some(off) = read_u64(data, 0x28, be).and_then(|v| usize::try_from(v).ok()) else { return false };
        let Some(ent) = read_u16(data, 0x3a, be).map(|v| v as usize) else { return false };
        let Some(num) = read_u16(data, 0x3c, be).map(|v| v as usize) else { return false };
        (off, ent, num)
    } else {
        let Some(off) = read_u32(data, 0x20, be).map(|v| v as usize) else { return false };
        let Some(ent) = read_u16(data, 0x2e, be).map(|v| v as usize) else { return false };
        let Some(num) = read_u16(data, 0x30, be).map(|v| v as usize) else { return false };
        (off, ent, num)
    };
    let min_sh = if is64 { 0x40 } else { 0x28 };
    if shoff == 0 || shentsize < min_sh {
        return false;
    }
    let shnum = if shnum == 0 {
        // Extended section count lives in section 0's sh_size.
        let s0_size = if is64 {
            shoff
                .checked_add(0x20)
                .and_then(|off| read_u64(data, off, be))
                .and_then(|v| usize::try_from(v).ok())
        } else {
            shoff
                .checked_add(0x14)
                .and_then(|off| read_u32(data, off, be))
                .map(|v| v as usize)
        };
        s0_size.unwrap_or(0)
    } else {
        shnum
    };
    let Some(sh_end) = shnum.checked_mul(shentsize).and_then(|n| shoff.checked_add(n)) else { return false };
    if sh_end > data.len() {
        return false;
    }

    let sh_slice = |idx: usize| -> Option<&[u8]> {
        if idx >= shnum {
            return None;
        }
        let base = shoff + idx * shentsize;
        let (offset, size) = if is64 {
            (
                usize::try_from(read_u64(data, base + 0x18, be)?).ok()?,
                usize::try_from(read_u64(data, base + 0x20, be)?).ok()?,
            )
        } else {
            (read_u32(data, base + 0x10, be)? as usize, read_u32(data, base + 0x14, be)? as usize)
        };
        data.get(offset..offset.checked_add(size)?)
    };

    const MAX_ELF_SECTIONS: usize = 16_384;
    let scan_shnum = shnum.min(MAX_ELF_SECTIONS);
    let mut visited_tables = HashSet::new();
    let mut remaining_syms = MAX_SCANNED_SYMBOLS;

    // Scan SHT_DYNSYM before SHT_SYMTAB so undefined dynamic imports are always
    // checked first even if a binary carries an unusually large static symtab.
    for target_type in [SHT_DYNSYM, SHT_SYMTAB] {
        for idx in 0..scan_shnum {
            let base = shoff + idx * shentsize;
            let Some(sh_type) = read_u32(data, base + 4, be) else { continue };
            if sh_type != target_type {
                continue;
            }
            let (sh_offset, sh_size, sh_link, sh_entsize) = if is64 {
                let Some(off) = read_u64(data, base + 0x18, be).and_then(|v| usize::try_from(v).ok()) else { continue };
                let Some(sz) = read_u64(data, base + 0x20, be).and_then(|v| usize::try_from(v).ok()) else { continue };
                let Some(link) = read_u32(data, base + 0x28, be).map(|v| v as usize) else { continue };
                let Some(ent) = read_u64(data, base + 0x38, be).and_then(|v| usize::try_from(v).ok()) else { continue };
                (off, sz, link, ent)
            } else {
                let Some(off) = read_u32(data, base + 0x10, be).map(|v| v as usize) else { continue };
                let Some(sz) = read_u32(data, base + 0x14, be).map(|v| v as usize) else { continue };
                let Some(link) = read_u32(data, base + 0x18, be).map(|v| v as usize) else { continue };
                let Some(ent) = read_u32(data, base + 0x24, be).map(|v| v as usize) else { continue };
                (off, sz, link, ent)
            };
            let min_sym = if is64 { 24 } else { 16 };
            if sh_entsize < min_sym {
                continue;
            }
            if !visited_tables.insert((sh_type, sh_offset, sh_size, sh_link)) {
                continue;
            }
            let Some(symtab) = sh_offset.checked_add(sh_size).and_then(|e| data.get(sh_offset..e)) else { continue };
            let Some(strtab) = sh_slice(sh_link) else { continue };
            let count = symtab.len() / sh_entsize;
            for i in 0..count {
                if remaining_syms == 0 {
                    return false;
                }
                remaining_syms -= 1;
                let off = i * sh_entsize;
                let Some(st_name) = read_u32(symtab, off, be).map(|v| v as usize) else { continue };
                if st_name == 0 {
                    continue;
                }
                let st_shndx = if is64 {
                    read_u16(symtab, off + 6, be).unwrap_or(0)
                } else {
                    read_u16(symtab, off + 14, be).unwrap_or(0)
                };
                let Some(name) = cstr_at(strtab, st_name) else { continue };
                if st_shndx == 0 {
                    if is_impure_posix_import(name) && hit(normalize_posix_symbol(name)) {
                        return true;
                    }
                } else if sh_type == SHT_SYMTAB && is_impure_rust_defined_symbol(name) && hit(rust_symbol_label(name)) {
                    return true;
                }
            }
        }
    }
    false
}

// ------------------------------------------------------------------- PE

fn scan_pe(data: &[u8], hit: &mut dyn FnMut(&str) -> bool) -> bool {
    const MAX_PE_IMPORT_DESCRIPTORS: usize = 512;
    const MAX_PE_IMPORT_THUNKS: usize = 65_536;

    let Some(pe_off) = read_u32(data, 0x3c, false).map(|v| v as usize) else { return false };
    let Some(coff_off) = pe_off.checked_add(4) else { return false };
    if data.get(pe_off..coff_off) != Some(b"PE\0\0") {
        return false;
    }
    let Some(num_sections) = coff_off.checked_add(2).and_then(|o| read_u16(data, o, false)).map(|v| v as usize) else { return false };
    let Some(symtab_off) = coff_off.checked_add(8).and_then(|o| read_u32(data, o, false)).map(|v| v as usize) else { return false };
    let Some(num_syms) = coff_off.checked_add(12).and_then(|o| read_u32(data, o, false)).map(|v| v as usize) else { return false };
    let Some(opt_size) = coff_off.checked_add(16).and_then(|o| read_u16(data, o, false)).map(|v| v as usize) else { return false };
    let Some(opt_off) = coff_off.checked_add(20) else { return false };
    let Some(sec_off) = opt_off.checked_add(opt_size) else { return false };

    let num_sections = num_sections.min(4_096);
    let mut sections: Vec<(u32, u32, u32)> = Vec::with_capacity(num_sections.min(128));
    for i in 0..num_sections {
        let Some(base) = i.checked_mul(40).and_then(|n| sec_off.checked_add(n)) else { break };
        if base.checked_add(40).is_none_or(|e| e > data.len()) {
            break;
        }
        let Some(vsize) = read_u32(data, base + 8, false) else { break };
        let Some(vaddr) = read_u32(data, base + 12, false) else { break };
        let Some(raw_size) = read_u32(data, base + 16, false) else { break };
        let Some(raw_ptr) = read_u32(data, base + 20, false) else { break };
        let span = vsize.max(raw_size);
        sections.push((vaddr, span, raw_ptr));
    }

    let rva_to_off = |rva: u32| -> Option<usize> {
        if rva == 0 {
            return None;
        }
        for &(vaddr, span, raw_ptr) in &sections {
            if rva >= vaddr && rva - vaddr < span {
                let off = (rva - vaddr).checked_add(raw_ptr)? as usize;
                return (off < data.len()).then_some(off);
            }
        }
        None
    };

    // Inspect Import Table (Data Directory #1) and Delay-Load Import Table (#13).
    // Bound both descriptor count and total thunk entries to prevent quadratic
    // walks on crafted PE files where multiple descriptors alias one thunk table.
    let mut remaining_thunks = MAX_PE_IMPORT_THUNKS;
    if opt_size >= 2 {
        let Some(opt_magic) = read_u16(data, opt_off, false) else { return false };
        let (is64, dd_rel) = match opt_magic {
            0x10b => (false, 96usize),
            0x20b => (true, 112usize),
            _ => (false, 0usize),
        };
        if dd_rel > 0 && opt_size >= dd_rel + 16 {
            let num_rvas = opt_off
                .checked_add(dd_rel - 4)
                .and_then(|off| read_u32(data, off, false))
                .unwrap_or(0) as usize;
            // Directory #1: Import Directory
            if num_rvas > 1 {
                let imp_rva = opt_off
                    .checked_add(dd_rel + 8)
                    .and_then(|off| read_u32(data, off, false))
                    .unwrap_or(0);
                if let Some(mut desc_off) = rva_to_off(imp_rva) {
                    for _ in 0..MAX_PE_IMPORT_DESCRIPTORS {
                        if desc_off.checked_add(20).is_none_or(|e| e > data.len()) {
                            break;
                        }
                        let orig_first = read_u32(data, desc_off, false).unwrap_or(0);
                        let name_rva = read_u32(data, desc_off + 12, false).unwrap_or(0);
                        let first_thunk = read_u32(data, desc_off + 16, false).unwrap_or(0);
                        if orig_first == 0 && name_rva == 0 && first_thunk == 0 {
                            break;
                        }
                        if let Some(name_off) = rva_to_off(name_rva)
                            && let Some(dll) = cstr_at(data, name_off)
                            && is_impure_windows_dll(dll)
                            && hit(dll)
                        {
                            return true;
                        }
                        let thunk_rva = if orig_first != 0 { orig_first } else { first_thunk };
                        if let Some(mut thunk_off) = rva_to_off(thunk_rva) {
                            let step = if is64 { 8usize } else { 4usize };
                            while remaining_thunks > 0
                                && thunk_off.checked_add(step).is_some_and(|e| e <= data.len())
                            {
                                remaining_thunks -= 1;
                                let (entry, is_ordinal) = if is64 {
                                    let v = read_u64(data, thunk_off, false).unwrap_or(0);
                                    (v, (v & (1u64 << 63)) != 0)
                                } else {
                                    let v = read_u32(data, thunk_off, false).unwrap_or(0) as u64;
                                    (v, (v & (1u64 << 31)) != 0)
                                };
                                if entry == 0 {
                                    break;
                                }
                                if !is_ordinal {
                                    let hint_name_rva = (entry & 0x7fff_ffff) as u32;
                                    if let Some(hn_off) = rva_to_off(hint_name_rva)
                                        && let Some(sym_off) = hn_off.checked_add(2)
                                        && let Some(sym) = cstr_at(data, sym_off)
                                        && is_impure_windows_import(sym)
                                        && hit(sym.strip_prefix('_').unwrap_or(sym))
                                    {
                                        return true;
                                    }
                                }
                                thunk_off += step;
                            }
                        }
                        desc_off += 20;
                    }
                }
            }
            // Directory #13: Delay-Load Import Directory
            if num_rvas > 13 && opt_size >= dd_rel + 14 * 8 {
                let delay_rva = opt_off
                    .checked_add(dd_rel + 13 * 8)
                    .and_then(|off| read_u32(data, off, false))
                    .unwrap_or(0);
                if let Some(mut desc_off) = rva_to_off(delay_rva) {
                    for _ in 0..MAX_PE_IMPORT_DESCRIPTORS {
                        if desc_off.checked_add(32).is_none_or(|e| e > data.len()) {
                            break;
                        }
                        let gr_attrs = read_u32(data, desc_off, false).unwrap_or(0);
                        let dll_rva = read_u32(data, desc_off + 4, false).unwrap_or(0);
                        let int_rva = read_u32(data, desc_off + 16, false).unwrap_or(0);
                        if dll_rva == 0 && int_rva == 0 {
                            break;
                        }
                        if (gr_attrs & 1) == 0 {
                            desc_off += 32;
                            continue;
                        }
                        if let Some(name_off) = rva_to_off(dll_rva)
                            && let Some(dll) = cstr_at(data, name_off)
                            && is_impure_windows_dll(dll)
                            && hit(dll)
                        {
                            return true;
                        }
                        if let Some(mut thunk_off) = rva_to_off(int_rva) {
                            let step = if is64 { 8usize } else { 4usize };
                            while remaining_thunks > 0
                                && thunk_off.checked_add(step).is_some_and(|e| e <= data.len())
                            {
                                remaining_thunks -= 1;
                                let (entry, is_ordinal) = if is64 {
                                    let v = read_u64(data, thunk_off, false).unwrap_or(0);
                                    (v, (v & (1u64 << 63)) != 0)
                                } else {
                                    let v = read_u32(data, thunk_off, false).unwrap_or(0) as u64;
                                    (v, (v & (1u64 << 31)) != 0)
                                };
                                if entry == 0 {
                                    break;
                                }
                                if !is_ordinal {
                                    let hint_name_rva = (entry & 0x7fff_ffff) as u32;
                                    if let Some(hn_off) = rva_to_off(hint_name_rva)
                                        && let Some(sym_off) = hn_off.checked_add(2)
                                        && let Some(sym) = cstr_at(data, sym_off)
                                        && is_impure_windows_import(sym)
                                        && hit(sym.strip_prefix('_').unwrap_or(sym))
                                    {
                                        return true;
                                    }
                                }
                                thunk_off += step;
                            }
                        }
                        desc_off += 32;
                    }
                }
            }
        }
    }

    // Optional COFF symbol table (present on MinGW/GNU Windows builds): check
    // defined Rust `std::fs` write symbols.
    if symtab_off > 0 && num_syms > 0 {
        let Some(strtab_off) = num_syms.checked_mul(18).and_then(|n| symtab_off.checked_add(n)) else { return false };
        if strtab_off.checked_add(4).is_some_and(|e| e <= data.len()) {
            let strtab_size = read_u32(data, strtab_off, false).unwrap_or(0) as usize;
            let strtab = strtab_off.checked_add(strtab_size).and_then(|e| data.get(strtab_off..e)).unwrap_or(&[]);
            let mut i = 0;
            let mut remaining = MAX_SCANNED_SYMBOLS;
            while i < num_syms && remaining > 0 {
                remaining -= 1;
                let off = symtab_off + i * 18;
                let aux = data[off + 17] as usize;
                let zeroes = read_u32(data, off, false).unwrap_or(0);
                if zeroes == 0 {
                    let str_off = read_u32(data, off + 4, false).unwrap_or(0) as usize;
                    if let Some(name) = cstr_at(strtab, str_off)
                        && is_impure_rust_defined_symbol(name)
                        && hit(rust_symbol_label(name))
                    {
                        return true;
                    }
                }
                i = i.saturating_add(1 + aux);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal valid 64-bit little-endian Mach-O dylib with the given
    /// `(name, is_undefined)` symbols and optional proc-macro decls marker.
    fn synthetic_macho(symbols: &[(&str, bool)], is_proc_macro: bool) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut nlists = Vec::new();
        for &(name, undef) in symbols {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            let n_type: u8 = if undef { 0x01 } else { 0x0e }; // N_EXT|N_UNDF vs N_SECT
            let n_sect: u8 = if undef { 0 } else { 1 };
            nlists.extend_from_slice(&strx.to_le_bytes());
            nlists.push(n_type);
            nlists.push(n_sect);
            nlists.extend_from_slice(&0u16.to_le_bytes());
            nlists.extend_from_slice(&0u64.to_le_bytes());
        }
        if is_proc_macro {
            strtab.extend_from_slice(b"___rustc_proc_macro_decls_deadbeef__\0");
        }
        let header_size = 32usize;
        let cmd_size = 24usize;
        let symoff = (header_size + cmd_size) as u32;
        let stroff = symoff + nlists.len() as u32;
        let mut out = Vec::new();
        // mach_header_64
        out.extend_from_slice(&0xfeed_facfu32.to_le_bytes()); // MH_MAGIC_64
        out.extend_from_slice(&0x0100_000cu32.to_le_bytes()); // CPU_TYPE_ARM64
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes()); // MH_DYLIB
        out.extend_from_slice(&1u32.to_le_bytes()); // ncmds
        out.extend_from_slice(&(cmd_size as u32).to_le_bytes()); // sizeofcmds
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        // LC_SYMTAB
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(cmd_size as u32).to_le_bytes());
        out.extend_from_slice(&symoff.to_le_bytes());
        out.extend_from_slice(&(symbols.len() as u32).to_le_bytes());
        out.extend_from_slice(&stroff.to_le_bytes());
        out.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
        out.extend_from_slice(&nlists);
        out.extend_from_slice(&strtab);
        out
    }

    /// Builds a minimal valid 64-bit little-endian ELF shared object with
    /// `.dynsym` (undefined imports) and `.symtab` (defined symbols).
    fn synthetic_elf(dynsyms: &[&str], defined: &[&str], is_proc_macro: bool) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut dyn_bytes = vec![0u8; 24]; // null symbol
        for &name in dynsyms {
            let st_name = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            dyn_bytes.extend_from_slice(&st_name.to_le_bytes());
            dyn_bytes.push(0x12); // STB_GLOBAL | STT_FUNC
            dyn_bytes.push(0);
            dyn_bytes.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
            dyn_bytes.extend_from_slice(&0u64.to_le_bytes());
            dyn_bytes.extend_from_slice(&0u64.to_le_bytes());
        }
        let mut sym_bytes = vec![0u8; 24]; // null symbol
        for &name in defined {
            let st_name = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            sym_bytes.extend_from_slice(&st_name.to_le_bytes());
            sym_bytes.push(0x02); // STB_LOCAL | STT_FUNC
            sym_bytes.push(0);
            sym_bytes.extend_from_slice(&1u16.to_le_bytes()); // defined in section 1
            sym_bytes.extend_from_slice(&0u64.to_le_bytes());
            sym_bytes.extend_from_slice(&16u64.to_le_bytes());
        }
        if is_proc_macro {
            strtab.extend_from_slice(b"__rustc_proc_macro_decls_deadbeef__\0");
        }

        // Layout: 64-byte ELF header | strtab | dynsym | symtab | 4 section headers (0: null, 1: strtab, 2: dynsym, 3: symtab)
        let str_off = 64usize;
        let dyn_off = str_off + strtab.len();
        let sym_off = dyn_off + dyn_bytes.len();
        let sh_off = sym_off + sym_bytes.len();

        let mut out = vec![0u8; 64];
        out[0..6].copy_from_slice(b"\x7fELF\x02\x01");
        out[6] = 1;
        out[0x28..0x30].copy_from_slice(&(sh_off as u64).to_le_bytes());
        out[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes()); // shentsize
        out[0x3c..0x3e].copy_from_slice(&4u16.to_le_bytes()); // shnum
        out.extend_from_slice(&strtab);
        out.extend_from_slice(&dyn_bytes);
        out.extend_from_slice(&sym_bytes);

        let push_sh = |buf: &mut Vec<u8>, sh_type: u32, off: usize, size: usize, link: u32, entsize: u64| {
            let mut sh = [0u8; 64];
            sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
            sh[0x18..0x20].copy_from_slice(&(off as u64).to_le_bytes());
            sh[0x20..0x28].copy_from_slice(&(size as u64).to_le_bytes());
            sh[0x28..0x2c].copy_from_slice(&link.to_le_bytes());
            sh[0x38..0x40].copy_from_slice(&entsize.to_le_bytes());
            buf.extend_from_slice(&sh);
        };
        push_sh(&mut out, 0, 0, 0, 0, 0);
        push_sh(&mut out, 3, str_off, strtab.len(), 0, 0);
        push_sh(&mut out, 11, dyn_off, dyn_bytes.len(), 1, 24);
        push_sh(&mut out, 2, sym_off, sym_bytes.len(), 1, 24);
        out
    }

    /// Builds a minimal valid PE32+ DLL with a single `.rdata` section holding
    /// an Import Directory for `(dll_name, &[func_names])`.
    fn synthetic_pe(dll_name: &str, funcs: &[&str], is_proc_macro: bool) -> Vec<u8> {
        let pe_off = 0x40usize;
        let opt_size = 240usize; // standard PE32+ optional header with 16 data directories
        let sec_off = pe_off + 4 + 20 + opt_size;
        let rdata_raw = 0x200usize;
        let rdata_rva = 0x1000u32;

        // Build `.rdata`:
        // [0..40]: 2 import descriptors (1 real + 1 null)
        // [40..]: thunk table ((funcs.len() + 1) * 8 bytes)
        // followed by dll_name\0 and hint/name entries
        let mut rdata = vec![0u8; 40 + (funcs.len() + 1) * 8];
        let thunk_rva = rdata_rva + 40;
        let dll_rva = rdata_rva + rdata.len() as u32;
        rdata.extend_from_slice(dll_name.as_bytes());
        rdata.push(0);
        for (i, &func) in funcs.iter().enumerate() {
            let hn_rva = rdata_rva + rdata.len() as u32;
            rdata.extend_from_slice(&0u16.to_le_bytes()); // hint
            rdata.extend_from_slice(func.as_bytes());
            rdata.push(0);
            let slot = 40 + i * 8;
            rdata[slot..slot + 8].copy_from_slice(&(hn_rva as u64).to_le_bytes());
        }
        if is_proc_macro {
            rdata.extend_from_slice(b"__rustc_proc_macro_decls_deadbeef__\0");
        }
        // Fill import descriptor 0
        rdata[0..4].copy_from_slice(&thunk_rva.to_le_bytes());
        rdata[12..16].copy_from_slice(&dll_rva.to_le_bytes());
        rdata[16..20].copy_from_slice(&thunk_rva.to_le_bytes());

        let mut out = vec![0u8; rdata_raw];
        out[0..2].copy_from_slice(b"MZ");
        out[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
        out[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let coff = pe_off + 4;
        out[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        out[coff + 16..coff + 18].copy_from_slice(&(opt_size as u16).to_le_bytes());
        let opt = coff + 20;
        out[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes()); // PE32+
        out[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // Data directory #1 (Import Table) at opt + 112 + 8
        out[opt + 120..opt + 124].copy_from_slice(&rdata_rva.to_le_bytes());
        out[opt + 124..opt + 128].copy_from_slice(&40u32.to_le_bytes());
        // Section header `.rdata`
        out[sec_off..sec_off + 6].copy_from_slice(b".rdata");
        out[sec_off + 8..sec_off + 12].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        out[sec_off + 12..sec_off + 16].copy_from_slice(&rdata_rva.to_le_bytes());
        out[sec_off + 16..sec_off + 20].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        out[sec_off + 20..sec_off + 24].copy_from_slice(&(rdata_raw as u32).to_le_bytes());
        out.extend_from_slice(&rdata);
        out
    }

    #[test]
    fn macho_distinguishes_pure_from_impure_proc_macros() {
        let pure = synthetic_macho(&[("_open", true), ("_read", true), ("_write", true), ("_getenv", true), ("_stat", true)], true);
        assert!(!dylib_is_impure(&pure));

        // Subprocess spawn imports (e.g. `Command::new(...)`) must stay Clean.
        let spawn = synthetic_macho(
            &[
                ("_posix_spawnp", true),
                ("_posix_spawn", true),
                ("_fork", true),
                ("_execve", true),
                ("_socketpair", true),
                ("_sendmsg", true),
                ("_recvmsg", true),
            ],
            true,
        );
        assert!(!dylib_is_impure(&spawn));

        let net = synthetic_macho(&[("_open", true), ("_socket", true), ("_connect", true)], true);
        assert!(dylib_is_impure(&net));

        let mkdir = synthetic_macho(&[("_mkdir", true)], true);
        assert!(dylib_is_impure(&mkdir));

        let fs_write = synthetic_macho(&[("__RNvNvNtCs2kfvueaKveG_3std2fs5write5inner", false)], true);
        assert!(dylib_is_impure(&fs_write));

        let file_write = synthetic_macho(
            &[("__RNvXsb_NtCs2kfvueaKveG_3std2fsNtB5_4FileNtNtNtCsjccnkZYuDsx_4core2io5write5Write5write", false)],
            true,
        );
        assert!(dylib_is_impure(&file_write));

        // Regular runtime dylib (no proc-macro decls marker) is never flagged.
        let non_pm = synthetic_macho(&[("_socket", true), ("_connect", true)], false);
        assert!(!dylib_is_impure(&non_pm));
    }

    /// `--explain-misses` names what matched: imports without their
    /// platform decorations, `std::fs` symbols by their path, each once and
    /// at most a few, and nothing for a pure or non-proc-macro dylib.
    #[test]
    fn impure_symbols_name_what_matched() {
        let pure = synthetic_macho(&[("_open", true), ("_read", true)], true);
        assert!(impure_symbols(&pure).is_empty());
        let mixed = synthetic_macho(
            &[
                ("_open", true),
                ("_mkdir", true),
                ("_connect$UNIX2003", true),
                ("_mkdir", true),
                ("__RNvNvNtCs2kfvueaKveG_3std2fs14create_dir_all5inner", false),
            ],
            true,
        );
        assert_eq!(impure_symbols(&mixed), ["mkdir", "connect", "std::fs::create_dir_all"]);
        let many = synthetic_macho(
            &[("_socket", true), ("_bind", true), ("_listen", true), ("_accept", true), ("_unlink", true)],
            true,
        );
        assert_eq!(impure_symbols(&many), ["socket", "bind", "listen", "accept"]);
        let file_write = synthetic_macho(
            &[("__RNvXsb_NtCs2kfvueaKveG_3std2fsNtB5_4FileNtNtNtCsjccnkZYuDsx_4core2io5write5Write5write", false)],
            true,
        );
        assert_eq!(impure_symbols(&file_write), ["<std::fs::File as std::io::Write>"]);
        let elf = synthetic_elf(&["open@GLIBC_2.2.5", "getaddrinfo@GLIBC_2.2.5"], &[], true);
        assert_eq!(impure_symbols(&elf), ["getaddrinfo"]);
        let non_pm = synthetic_macho(&[("_socket", true)], false);
        assert!(impure_symbols(&non_pm).is_empty());
    }

    #[test]
    fn elf_distinguishes_pure_from_impure_proc_macros() {
        let pure = synthetic_elf(&["open@GLIBC_2.2.5", "read@GLIBC_2.2.5", "write@GLIBC_2.2.5", "getenv@GLIBC_2.2.5"], &[], true);
        assert!(!dylib_is_impure(&pure));

        let spawn = synthetic_elf(
            &[
                "posix_spawn@GLIBC_2.2.5",
                "fork@GLIBC_2.2.5",
                "execvp@GLIBC_2.2.5",
                "socketpair@GLIBC_2.2.5",
                "sendmsg@GLIBC_2.2.5",
                "recvmsg@GLIBC_2.2.5",
            ],
            &[],
            true,
        );
        assert!(!dylib_is_impure(&spawn));

        let net = synthetic_elf(&["socket@GLIBC_2.2.5", "getaddrinfo@GLIBC_2.2.5"], &[], true);
        assert!(dylib_is_impure(&net));

        let fs_mut = synthetic_elf(&["rename@GLIBC_2.2.5"], &[], true);
        assert!(dylib_is_impure(&fs_mut));

        let fs_write = synthetic_elf(&["open@GLIBC_2.2.5"], &["_RNvNvNtCs1234_3std2fs5write5inner"], true);
        assert!(dylib_is_impure(&fs_write));

        let non_pm = synthetic_elf(&["socket@GLIBC_2.2.5"], &[], false);
        assert!(!dylib_is_impure(&non_pm));
    }

    #[test]
    fn pe_distinguishes_pure_from_impure_proc_macros() {
        let pure = synthetic_pe("KERNEL32.dll", &["CreateFileW", "ReadFile", "WriteFile", "GetEnvironmentVariableW"], true);
        assert!(!dylib_is_impure(&pure));

        // Subprocess spawn imports (e.g. `Command::new(...)`) must stay Clean.
        let proc_exec = synthetic_pe("KERNEL32.dll", &["CreateProcessW", "CreateProcessA"], true);
        assert!(!dylib_is_impure(&proc_exec));

        let winsock = synthetic_pe("WS2_32.dll", &["WSAStartup"], true);
        assert!(dylib_is_impure(&winsock));

        let fs_mut = synthetic_pe("KERNEL32.dll", &["CreateDirectoryW"], true);
        assert!(dylib_is_impure(&fs_mut));

        let non_pm = synthetic_pe("WS2_32.dll", &["connect"], false);
        assert!(!dylib_is_impure(&non_pm));
    }

    #[test]
    fn crafted_elf_and_pe_headers_do_not_overflow_or_walk_quadratically() {
        // ELF64 with shnum == 0 and shoff == u64::MAX - 8 (would panic without checked_add).
        let mut crafted_elf64 = vec![0u8; 128];
        crafted_elf64[0..6].copy_from_slice(b"\x7fELF\x02\x01");
        crafted_elf64[0x28..0x30].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
        crafted_elf64[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        crafted_elf64[0x3c..0x3e].copy_from_slice(&0u16.to_le_bytes());
        crafted_elf64.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        assert!(!dylib_is_impure(&crafted_elf64));

        // ELF32 with shnum == 0 and shoff == u32::MAX - 4.
        let mut crafted_elf32 = vec![0u8; 128];
        crafted_elf32[0..6].copy_from_slice(b"\x7fELF\x01\x01");
        crafted_elf32[0x20..0x24].copy_from_slice(&(u32::MAX - 4).to_le_bytes());
        crafted_elf32[0x2e..0x30].copy_from_slice(&40u16.to_le_bytes());
        crafted_elf32[0x30..0x32].copy_from_slice(&0u16.to_le_bytes());
        crafted_elf32.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        assert!(!dylib_is_impure(&crafted_elf32));

        // Crafted PE where 1000 import descriptors all alias a large shared thunk table.
        let pe_off = 0x40usize;
        let opt_size = 240usize;
        let sec_off = pe_off + 4 + 20 + opt_size;
        let rdata_raw = 0x200usize;
        let rdata_rva = 0x1000u32;
        let num_descs = 1000usize;
        let num_thunks = 1000usize;
        let thunk_off = num_descs * 20;
        let str_off = thunk_off + num_thunks * 8;
        let mut rdata = vec![0u8; str_off];
        let dll_rva = rdata_rva + rdata.len() as u32;
        rdata.extend_from_slice(b"KERNEL32.dll\0");
        let hn_rva = rdata_rva + rdata.len() as u32;
        rdata.extend_from_slice(&0u16.to_le_bytes());
        rdata.extend_from_slice(b"ReadFile\0");
        rdata.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        rdata.push(0);
        let thunk_rva = rdata_rva + thunk_off as u32;
        for d in 0..num_descs {
            let base = d * 20;
            rdata[base..base + 4].copy_from_slice(&thunk_rva.to_le_bytes());
            rdata[base + 12..base + 16].copy_from_slice(&dll_rva.to_le_bytes());
            rdata[base + 16..base + 20].copy_from_slice(&thunk_rva.to_le_bytes());
        }
        for t in 0..num_thunks {
            let slot = thunk_off + t * 8;
            rdata[slot..slot + 8].copy_from_slice(&(hn_rva as u64).to_le_bytes());
        }
        let mut pe = vec![0u8; rdata_raw];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
        pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let coff = pe_off + 4;
        pe[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
        pe[coff + 16..coff + 18].copy_from_slice(&(opt_size as u16).to_le_bytes());
        let opt = coff + 20;
        pe[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        pe[opt + 120..opt + 124].copy_from_slice(&rdata_rva.to_le_bytes());
        pe[opt + 124..opt + 128].copy_from_slice(&((num_descs * 20) as u32).to_le_bytes());
        pe[sec_off..sec_off + 6].copy_from_slice(b".rdata");
        pe[sec_off + 8..sec_off + 12].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        pe[sec_off + 12..sec_off + 16].copy_from_slice(&rdata_rva.to_le_bytes());
        pe[sec_off + 16..sec_off + 20].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        pe[sec_off + 20..sec_off + 24].copy_from_slice(&(rdata_raw as u32).to_le_bytes());
        pe.extend_from_slice(&rdata);
        assert!(!dylib_is_impure(&pe));

        // Crafted ELF64 with 8,000 aliased SHT_DYNSYM section headers pointing
        // to the same symbol table stays O(N) instead of quadratic.
        let mut aliased_strtab = vec![0u8];
        let name_off = aliased_strtab.len() as u32;
        aliased_strtab.extend_from_slice(b"read@GLIBC_2.2.5\0");
        aliased_strtab.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        aliased_strtab.push(0);
        let mut aliased_syms = vec![0u8; 24];
        for _ in 0..256 {
            aliased_syms.extend_from_slice(&name_off.to_le_bytes());
            aliased_syms.push(0x12);
            aliased_syms.push(0);
            aliased_syms.extend_from_slice(&0u16.to_le_bytes());
            aliased_syms.extend_from_slice(&0u64.to_le_bytes());
            aliased_syms.extend_from_slice(&0u64.to_le_bytes());
        }
        let str_off = 64usize;
        let sym_off = str_off + aliased_strtab.len();
        let sh_off = sym_off + aliased_syms.len();
        let aliased_shnum = 8_002usize;
        let mut aliased_elf = vec![0u8; 64];
        aliased_elf[0..6].copy_from_slice(b"\x7fELF\x02\x01");
        aliased_elf[6] = 1;
        aliased_elf[0x28..0x30].copy_from_slice(&(sh_off as u64).to_le_bytes());
        aliased_elf[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        aliased_elf[0x3c..0x3e].copy_from_slice(&(aliased_shnum as u16).to_le_bytes());
        aliased_elf.extend_from_slice(&aliased_strtab);
        aliased_elf.extend_from_slice(&aliased_syms);
        let push_sh = |buf: &mut Vec<u8>, sh_type: u32, off: usize, size: usize, link: u32, entsize: u64| {
            let mut sh = [0u8; 64];
            sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
            sh[0x18..0x20].copy_from_slice(&(off as u64).to_le_bytes());
            sh[0x20..0x28].copy_from_slice(&(size as u64).to_le_bytes());
            sh[0x28..0x2c].copy_from_slice(&link.to_le_bytes());
            sh[0x38..0x40].copy_from_slice(&entsize.to_le_bytes());
            buf.extend_from_slice(&sh);
        };
        push_sh(&mut aliased_elf, 0, 0, 0, 0, 0);
        push_sh(&mut aliased_elf, 3, str_off, aliased_strtab.len(), 0, 0);
        for _ in 0..8_000 {
            push_sh(&mut aliased_elf, 11, sym_off, aliased_syms.len(), 1, 24);
        }
        assert!(!dylib_is_impure(&aliased_elf));

        // Crafted Mach-O with 4,000 aliased LC_SYMTAB load commands stays O(N).
        let mut m_strtab = vec![0u8];
        let m_strx = m_strtab.len() as u32;
        m_strtab.extend_from_slice(b"_read\0");
        m_strtab.extend_from_slice(PROC_MACRO_DECLS_MARKER);
        m_strtab.push(0);
        let m_nsyms = 256u32;
        let mut m_nlists = Vec::with_capacity(m_nsyms as usize * 16);
        for _ in 0..m_nsyms {
            m_nlists.extend_from_slice(&m_strx.to_le_bytes());
            m_nlists.push(0x01);
            m_nlists.push(0);
            m_nlists.extend_from_slice(&0u16.to_le_bytes());
            m_nlists.extend_from_slice(&0u64.to_le_bytes());
        }
        let m_ncmds = 4_000u32;
        let cmd_size = 24u32;
        let sizeofcmds = m_ncmds * cmd_size;
        let m_symoff = 32 + sizeofcmds;
        let m_stroff = m_symoff + m_nlists.len() as u32;
        let mut aliased_macho = Vec::new();
        aliased_macho.extend_from_slice(&0xfeed_facfu32.to_le_bytes());
        aliased_macho.extend_from_slice(&0x0100_000cu32.to_le_bytes());
        aliased_macho.extend_from_slice(&0u32.to_le_bytes());
        aliased_macho.extend_from_slice(&6u32.to_le_bytes());
        aliased_macho.extend_from_slice(&m_ncmds.to_le_bytes());
        aliased_macho.extend_from_slice(&sizeofcmds.to_le_bytes());
        aliased_macho.extend_from_slice(&0u32.to_le_bytes());
        aliased_macho.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..m_ncmds {
            aliased_macho.extend_from_slice(&2u32.to_le_bytes());
            aliased_macho.extend_from_slice(&cmd_size.to_le_bytes());
            aliased_macho.extend_from_slice(&m_symoff.to_le_bytes());
            aliased_macho.extend_from_slice(&m_nsyms.to_le_bytes());
            aliased_macho.extend_from_slice(&m_stroff.to_le_bytes());
            aliased_macho.extend_from_slice(&(m_strtab.len() as u32).to_le_bytes());
        }
        aliased_macho.extend_from_slice(&m_nlists);
        aliased_macho.extend_from_slice(&m_strtab);
        assert!(!dylib_is_impure(&aliased_macho));
    }
}
