//! Let the final linker relax ordinary Rust references from prebuilt
//! standard-library objects just like references in Forge's own objects.
//! Only private copies for this link are changed. A different sysroot or
//! an unavailable temporary directory keeps rustc's original inputs.
use crate::{CrateInfo, CrateType, Session};
use rustc_middle::middle::dependency_format::Linkage;
use rustc_session::config::OptLevel;

use crate::elf_std_evidence::{self as evidence, Edit};

/// The file name, [`evidence::digest`], its members and the edits.
type Archive = (&'static str, [u8; 32], &'static [u32], &'static [Edit]);
const ARCHIVES: &[Archive] = include!(concat!(env!("OUT_DIR"), "/elf-std.rs"));

/// Writes `bytes` to `out` with `edits` (in order) made, if it is the archive
/// they were planned for. Otherwise, or if `out` fails, the answer is `false`.
pub(super) fn relax(bytes: &[u8], id: &[u8; 32], members: &[u32], edits: &[Edit], out: &mut impl std::io::Write) -> bool {
    if evidence::digest(bytes, members, edits).as_ref() != Some(id)
        || edits.iter().any(|e| bytes[e.0 as usize] != object::elf::R_X86_64_GOTPCREL as u8)
    {
        return false;
    }
    let mut piece = vec![0u8; bytes.len().min(256 << 10)];
    let mut left = edits;
    let mut start = 0;
    for from in bytes.chunks(256 << 10) {
        let to = &mut piece[..from.len()];
        to.copy_from_slice(from);
        let here = left.partition_point(|e| (e.0 as usize) < start + from.len());
        for &(at, _, kind) in &left[..here] {
            to[at as usize - start] = kind;
        }
        left = &left[here..];
        start += from.len();
        if out.write_all(to).is_err() {
            return false;
        }
    }
    true
}

pub(super) fn link_inputs(sess: &Session, info: &mut CrateInfo) -> Option<impl Drop + use<>> {
    if ARCHIVES.is_empty()
        || sess.target.llvm_target != "x86_64-unknown-linux-gnu"
        || info.crate_types != [CrateType::Executable]
        || sess.opts.optimize == OptLevel::No
        || sess.opts.cg.linker_plugin_lto.enabled()
        || sess.opts.unstable_opts.relax_elf_relocations == Some(false)
    {
        return None;
    }
    let formats = info.dependency_formats.get(&CrateType::Executable)?;
    let dir = rustc_fs_util::TempDirBuilder::new()
        .prefix("forge-elf-")
        .tempdir_in(std::env::temp_dir())
        .ok()?;
    // Linker arguments are strings: a non-UTF-8 temp path could not be
    // passed losslessly, so keep rustc's original inputs instead.
    dir.path().to_str()?;
    for &c in &info.used_crates {
        if formats.get(c) != Some(&Linkage::Static) {
            continue;
        }
        let Some(src) = info.used_crate_source.get_mut(&c) else {
            continue;
        };
        let Some(path) = src.rlib.as_ref() else { continue };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((_, id, members, edits)) = ARCHIVES.iter().find(|entry| entry.0 == name) else {
            continue;
        };
        let Ok(file) = std::fs::File::open(path) else { continue };
        // SAFETY: an archive of the toolchain, which rustc maps the same way.
        let Ok(bytes) = (unsafe { rustc_data_structures::memmap::Mmap::map(file) }) else { continue };
        let replacement = dir.path().join(name);
        let Ok(mut out) = std::fs::File::create(&replacement) else { continue };
        if relax(&bytes, id, members, edits, &mut out) {
            let original = path.to_string_lossy().into_owned();
            retarget_link_args(&mut info.used_libraries, &original, &replacement.to_string_lossy());
            std::sync::Arc::make_mut(src).rlib = Some(replacement);
        }
    }
    Some(dir)
}

/// Under `-C lto`, `lto::relink_upstream_objects` has already passed the
/// original archive paths to the linker as raw arguments. Point those
/// arguments at the relaxed copy too, so the copy is what gets linked.
/// Only an argument that is exactly the original path is changed.
fn retarget_link_args(libs: &mut [rustc_codegen_ssa::NativeLib], original: &str, replacement: &str) {
    use crate::NativeLibKind;
    for lib in libs {
        if matches!(lib.kind, NativeLibKind::LinkArg) && lib.name.as_str() == original {
            lib.name = rustc_span::Symbol::intern(replacement);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::retarget_link_args;
    use crate::NativeLibKind;
    use rustc_span::Symbol;

    fn lib(kind: NativeLibKind, name: &str) -> rustc_codegen_ssa::NativeLib {
        rustc_codegen_ssa::NativeLib { kind, name: Symbol::intern(name), cfg: None, verbatim: false, dll_imports: Vec::new() }
    }

    #[test]
    fn retargets_only_exact_link_args() {
        rustc_span::create_default_session_globals_then(|| {
            let orig = "/sys/lib/libstd-x.rlib";
            let new = "/tmp/forge-elf-1/libstd-x.rlib";
            let mut libs = vec![
                lib(NativeLibKind::LinkArg, "--start-group"),
                lib(NativeLibKind::LinkArg, orig),
                lib(NativeLibKind::LinkArg, "/sys/lib/libstd-x.rlib.bak"),
                lib(NativeLibKind::Unspecified, orig),
                lib(NativeLibKind::LinkArg, orig),
                lib(NativeLibKind::LinkArg, "--end-group"),
            ];
            retarget_link_args(&mut libs, orig, new);
            let names: Vec<_> = libs.iter().map(|l| l.name.as_str().to_owned()).collect();
            assert_eq!(names, ["--start-group", new, "/sys/lib/libstd-x.rlib.bak", orig, new, "--end-group"]);
        });
    }
}
