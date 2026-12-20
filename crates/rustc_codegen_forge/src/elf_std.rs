//! Let the final linker relax ordinary Rust references from prebuilt
//! standard-library objects just like references in Forge's own objects.
//! Only private copies for this link are changed. A different sysroot or
//! an unavailable temporary directory keeps rustc's original inputs.
use crate::{CrateInfo, CrateType, Session};
use rustc_middle::middle::dependency_format::Linkage;
use rustc_session::config::OptLevel;

type Archive = (&'static str, [u8; 32], &'static [(usize, u8)]);
const ARCHIVES: &[Archive] = include!(concat!(env!("OUT_DIR"), "/elf-std.rs"));

pub(super) fn apply(bytes: &mut [u8], id: &[u8; 32], edits: &[(usize, u8)]) -> bool {
    if blake3::hash(bytes).as_bytes() != id {
        return false;
    }
    for &(at, kind) in edits {
        let Some(byte) = bytes.get_mut(at) else { return false };
        if *byte != object::elf::R_X86_64_GOTPCREL as u8 {
            return false;
        }
        *byte = kind;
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
        let Some((_, id, edits)) = ARCHIVES.iter().find(|entry| entry.0 == name) else {
            continue;
        };
        let Ok(mut bytes) = std::fs::read(path) else { continue };
        let replacement = dir.path().join(name);
        if apply(&mut bytes, id, edits) && std::fs::write(&replacement, bytes).is_ok() {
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
