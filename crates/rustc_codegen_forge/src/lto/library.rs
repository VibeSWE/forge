//! Bounded records for the backend's outputs. A local library reuses
//! its object together with its IR sidecar. A Wasm build can also reuse
//! an object without a sidecar, and the result of shrinking a linked
//! module. Rustc still generates metadata and runs the linker.
//!
//! A library's record normally holds the object and the address of its IR
//! sidecar, which the wrapper puts in the store's blobs when it stores the
//! unit. A unit the store does not keep (one that runs an impure
//! proc-macro, say) never gets there, so for it the wrapper asks
//! (`__FORGE_LTO_LOCAL=1`) for a self-contained local record instead:
//! the object and the sidecar in one bounded file, with a format version,
//! both lengths and the sidecar's digest. Such records stay in this
//! machine's `lto/` directory: nothing uploads them, and `forge store gc`
//! collects them with the other backend records.
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub(super) const MAX_RECORD: usize = 256 << 20;
const ENVELOPE: usize = 32 + 32; // input digest, record checksum
const OVERHEAD: usize = ENVELOPE + 32; // also the IR blob address for libraries
/// The format of a self-contained local record, and its version.
const LOCAL_MAGIC: &[u8; 16] = b"forge local lib1";
/// Magic, the sidecar's length and the object's, the sidecar's digest.
const LOCAL_HEADER: usize = 16 + 8 + 8 + 32;

/// Does this rustc keep self-contained local records for its libraries?
/// The wrapper asks for them for the units the store will not keep.
pub(crate) fn local_records() -> bool {
    std::env::var_os("__FORGE_LTO_LOCAL").is_some_and(|v| v == "1")
}

/// A bounded slot for the latest backend result. The input digest and
/// output share one checksum and one atomic rename. A concurrent build
/// with different inputs can evict a result, but cannot supply a hit.
pub(crate) struct Record {
    path: PathBuf,
    input: [u8; 32],
}

impl Record {
    pub(crate) fn read(&self) -> Option<Vec<u8>> {
        let mut file = File::open(&self.path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if !(ENVELOPE..=MAX_RECORD).contains(&len) {
            return None;
        }
        let mut key = [0; 32];
        file.read_exact(&mut key).ok()?;
        if key != self.input {
            return None;
        }
        let mut bytes = vec![0; len - ENVELOPE];
        file.read_exact(&mut bytes).ok()?;
        let mut checksum = [0; 32];
        file.read_exact(&mut checksum).ok()?;
        let mut hash = blake3::Hasher::new();
        if hash.update(&key).update(&bytes).finalize().as_bytes() != &checksum {
            return None;
        }
        let _ = File::options().write(true).open(&self.path)
            .and_then(|f| f.set_modified(std::time::SystemTime::now()));
        Some(bytes)
    }

    pub(crate) fn write(&self, prefix: &[u8], bytes: &[u8]) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        if prefix.len().saturating_add(bytes.len()) > MAX_RECORD - ENVELOPE {
            return;
        }
        let Some(dir) = self.path.parent() else { return };
        if fs::create_dir_all(dir).is_err() {
            return;
        }
        let tmp = self.path.with_extension(format!("rec.tmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let Ok(mut f) = File::create_new(&tmp) else { return };
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.input);
        hasher.update(prefix);
        hasher.update(bytes);
        let result = (|| {
            f.write_all(&self.input)?;
            f.write_all(prefix)?;
            f.write_all(bytes)?;
            f.write_all(hasher.finalize().as_bytes())?;
            drop(f);
            fs::rename(&tmp, &self.path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
    }

    /// The shrinker is a pure function of the linked module. Include all
    /// sections and the compiler identity, even when the file name is reused.
    #[cfg(feature = "backend")]
    pub(crate) fn for_linked_wasm(output: &Path, bytes: &[u8]) -> Option<Self> {
        let root = super::cache_root()?;
        let compiler = std::env::var_os("__FORGE_LTO_CACHE_ID")?;
        Some(Self::linked_wasm(&root, output.file_name()?, compiler.as_encoded_bytes(), bytes))
    }

    #[cfg(feature = "backend")]
    fn linked_wasm(root: &Path, name: &std::ffi::OsStr, compiler: &[u8], bytes: &[u8]) -> Self {
        let mut hash = blake3::Hasher::new_derive_key("forge linked wasm 1");
        hash.update(blake3::hash(compiler).as_bytes());
        let slot = hash.clone().update(name.as_encoded_bytes()).finalize();
        let path = root.join("wasm").join(format!("{slot}.codegen"));
        let input = *hash.update(bytes).finalize().as_bytes();
        Self { path, input }
    }
}

pub(crate) struct Entry {
    record: Record,
    /// The same input, self-contained: the object and the IR sidecar.
    local: Record,
    blobs: PathBuf,
}

/// Where a restored library came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reuse {
    /// The record, with the sidecar from the store's blobs.
    Store,
    /// A self-contained local record.
    Local,
}

impl Reuse {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Reuse::Store => "store",
            Reuse::Local => "local",
        }
    }
}

impl Entry {
    pub(crate) fn for_module(
        module: &forge_ir::Module,
        opts: &crate::backend::CompileOptions,
        name: &str,
        marker: Option<&str>,
        private: &[String],
        assembly_symbols: &[String],
    ) -> Option<Self> {
        let crate::backend::CompileOptions {
            triple, opt_level, verify, threads, function_sections, private_statics, import_redirects, inline_policy, system_alloc, tls, frame_pointers, disable_redzone, static_reloc, no_unique_section_names, fold_identical, pgo, fast_o0, relocatable_jump_tables, unwind_info,
        } = opts;
        if *verify || !cfg!(feature = "backend") {
            return None;
        }
        let root = super::cache_root()?;
        let compiler = std::env::var_os("__FORGE_LTO_CACHE_ID")?;
        let mut slot = super::Key::new();
        slot.field(compiler.as_encoded_bytes());
        slot.field(triple.as_bytes());
        slot.field(name.as_bytes());
        let path = root.join("libraries").join(format!("{}.library", slot.hex()));
        // One slot per crate, compiler and target. Its digest covers the
        // complete input even when different variants share that slot.
        let allocator = system_alloc.as_ref().map(|crate::backend::SystemAlloc { names, malloc_align }| (names, malloc_align));
        // The frame-pointer policy changes the code as the TLS models do.
        let tls = (tls.shared, tls.local_definitions, tls.model as u8, *frame_pointers as u8, *disable_redzone);
        // Deferred lazy libs never read `opts.pgo`.
        let pgo_key: (u8, Vec<u8>, bool) = if marker.is_some() {
            (0, Vec::new(), false)
        } else {
            match pgo {
                crate::backend::PgoMode::Off => (0, Vec::new(), false),
                crate::backend::PgoMode::Gen { output_path, atomic } => (1, output_path.as_bytes().to_vec(), *atomic),
                crate::backend::PgoMode::Use(profile) => (2, profile.content_hash().to_vec(), false),
            }
        };
        let options = (triple, *opt_level as u8, threads, function_sections, private_statics, import_redirects, *inline_policy as u8, allocator, tls, static_reloc, no_unique_section_names, fold_identical, pgo_key, fast_o0, relocatable_jump_tables, unwind_info);
        let input = forge_ir::body_cache::module_digest(
            module,
            ("forge library outputs v4", compiler.as_encoded_bytes(), name, options, marker, private, assembly_symbols),
        )?;
        let local = Record { path: path.with_extension("local"), input };
        Some(Self { record: Record { path, input }, local, blobs: root.parent()?.join("blobs") })
    }

    /// Without an LTO sidecar the compiler inputs are the same, but the
    /// record contains only the object. Keep these slots disjoint.
    pub(crate) fn into_object(mut self) -> Record {
        self.record.path.set_extension("o");
        self.record
    }

    /// The object of this input, with its sidecar written to `sidecar`:
    /// from the record and the store's blobs, else from the local record.
    /// Anything missing, damaged or for another input is a miss.
    pub(crate) fn restore(&self, sidecar: &Path) -> Option<(Vec<u8>, Reuse)> {
        if let Some(object) = self.restore_from_store(sidecar) {
            return Some((object, Reuse::Store));
        }
        self.restore_local(sidecar).map(|object| (object, Reuse::Local))
    }

    fn restore_from_store(&self, sidecar: &Path) -> Option<Vec<u8>> {
        let payload = self.record.read()?;
        let (digest, object) = payload.split_first_chunk::<32>()?;
        // The wrapper places the original sidecar in its BLAKE3 blob
        // store after rustc exits. If the unit was never stored or GC
        // reclaimed it, compile normally.
        let blob = File::open(self.blob_path(digest)).ok()?;
        let size = usize::try_from(blob.metadata().ok()?.len()).ok()?;
        if size > MAX_RECORD {
            return None;
        }
        let mut ir = Vec::with_capacity(size);
        blob.take(size as u64 + 1).read_to_end(&mut ir).ok()?;
        if ir.len() != size || blake3::hash(&ir).as_bytes() != digest {
            return None;
        }
        write_sidecar(sidecar, &ir)?;
        Some(object.to_vec())
    }

    /// The local record: magic, both lengths and the sidecar's digest
    /// must all match what follows, to the byte.
    fn restore_local(&self, sidecar: &Path) -> Option<Vec<u8>> {
        let payload = self.local.read()?;
        let (ir, object) = split_local(&payload)?;
        write_sidecar(sidecar, ir)?;
        Some(object.to_vec())
    }

    fn blob_path(&self, digest: &[u8; 32]) -> PathBuf {
        let hex = blake3::Hash::from_bytes(*digest).to_hex();
        let name = hex.as_str();
        self.blobs.join(&name[..2]).join(name)
    }

    pub(crate) fn publish(&self, sidecar: &Path, object: &[u8]) {
        if object.len() > MAX_RECORD - OVERHEAD {
            return;
        }
        let Ok(file) = File::open(sidecar) else { return };
        let Ok(metadata) = file.metadata() else { return };
        if metadata.len() > MAX_RECORD as u64 {
            return;
        }
        let mut hasher = blake3::Hasher::new();
        let Ok(read) = std::io::copy(&mut file.take(MAX_RECORD as u64 + 1), &mut hasher) else { return };
        if read > MAX_RECORD as u64 {
            return;
        }
        self.publish_with_digest(hasher.finalize().as_bytes(), object);
    }

    pub(crate) fn publish_with_digest(&self, digest: &[u8; 32], object: &[u8]) {
        self.record.write(digest, object);
    }

    /// Keeps the object and the sidecar now at `sidecar` in the local
    /// record. Too large, or a sidecar that cannot be read whole: nothing
    /// is written, and the next build compiles.
    pub(crate) fn publish_local(&self, sidecar: &Path, object: &[u8]) {
        let Ok(file) = File::open(sidecar) else { return };
        let Ok(metadata) = file.metadata() else { return };
        let Ok(size) = usize::try_from(metadata.len()) else { return };
        if size.saturating_add(object.len()).saturating_add(LOCAL_HEADER) > MAX_RECORD - ENVELOPE {
            return;
        }
        let mut ir = Vec::with_capacity(size);
        if file.take(size as u64 + 1).read_to_end(&mut ir).is_err() || ir.len() != size {
            return;
        }
        let mut prefix = Vec::with_capacity(LOCAL_HEADER + ir.len());
        prefix.extend_from_slice(LOCAL_MAGIC);
        prefix.extend_from_slice(&(ir.len() as u64).to_le_bytes());
        prefix.extend_from_slice(&(object.len() as u64).to_le_bytes());
        prefix.extend_from_slice(blake3::hash(&ir).as_bytes());
        prefix.extend_from_slice(&ir);
        self.local.write(&prefix, object);
    }
}

/// The sidecar and the object of a local record's payload, when its
/// header is this format's and describes exactly what follows.
fn split_local(payload: &[u8]) -> Option<(&[u8], &[u8])> {
    let (header, rest) = payload.split_at_checked(LOCAL_HEADER)?;
    let (magic, header) = header.split_first_chunk::<16>()?;
    if magic != LOCAL_MAGIC {
        return None;
    }
    let (ir_len, header) = header.split_first_chunk::<8>()?;
    let (object_len, digest) = header.split_first_chunk::<8>()?;
    let ir_len = usize::try_from(u64::from_le_bytes(*ir_len)).ok()?;
    let object_len = usize::try_from(u64::from_le_bytes(*object_len)).ok()?;
    if ir_len.checked_add(object_len)? != rest.len() {
        return None;
    }
    let (ir, object) = rest.split_at(ir_len);
    (blake3::hash(ir).as_bytes() == digest).then_some((ir, object))
}

/// Writes the sidecar under a temporary name, then renames it into place.
fn write_sidecar(sidecar: &Path, ir: &[u8]) -> Option<()> {
    let tmp = sidecar.with_extension(format!("library.tmp{}", std::process::id()));
    let mut file = File::create_new(&tmp).ok()?;
    let written = file.write_all(ir);
    drop(file);
    if written.and_then(|_| fs::rename(&tmp, sidecar)).is_err() {
        let _ = fs::remove_file(tmp);
        return None;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "backend")]
    fn shrink_cache_checks_inputs_integrity_and_structure() {
        let dir = std::env::temp_dir().join(format!("forge-shrink-cache-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // Same-length modules with padded section sizes and different
        // function signatures. Only an exact input match may hit.
        let a = b"\0asm\x01\0\0\0\x01\x85\0\x01\x60\x01\x7f\0";
        let b = b"\0asm\x01\0\0\0\x01\x85\0\x01\x60\x01\x7e\0";
        let record = |id: &[u8], bytes: &[u8]| Record::linked_wasm(&dir, "lib.wasm".as_ref(), id, bytes);
        let entry = record(b"compiler", a);
        let shrink = || crate::shrink_linked_wasm(a, Some(&entry)).unwrap().unwrap();
        let out = shrink();
        assert_eq!(entry.read().unwrap(), out);
        assert!(record(b"compiler", b).read().is_none());
        assert!(record(b"other", a).read().is_none());
        let mut damaged = fs::read(&entry.path).unwrap();
        damaged[32] ^= 1;
        fs::write(&entry.path, damaged).unwrap();
        assert!(entry.read().is_none());
        assert_eq!(shrink(), out);
        // Valid checksum but missing Type section: recompute and repair.
        entry.write(&[], &a[..8]);
        assert_eq!(shrink(), out);
        assert_eq!(entry.read().unwrap(), out);
        assert_eq!(crate::shrink_linked_wasm(&out, None).unwrap(), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn restore_requires_both_outputs_from_the_expected_input() {
        let dir = std::env::temp_dir().join(format!("forge-library-cache-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let entry = Entry { record: Record { path: dir.join("cache/library"), input: [7; 32] }, local: Record { path: dir.join("cache/local"), input: [7; 32] }, blobs: dir.join("blobs") };
        let sidecar = dir.join("source.forge-lto");
        fs::write(&sidecar, b"first IR").unwrap();
        entry.publish(&sidecar, b"machine code");
        fs::remove_file(&sidecar).unwrap();
        let blob = entry.blob_path(blake3::hash(b"first IR").as_bytes());
        assert!(entry.restore(&sidecar).is_none());
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, b"other IR").unwrap();
        assert!(entry.restore(&sidecar).is_none());
        fs::write(&blob, b"first IR").unwrap();
        let bytes = fs::read(&entry.record.path).unwrap();
        let other = Entry { record: Record { path: entry.record.path.clone(), input: [9; 32] }, local: Record { path: entry.local.path.clone(), input: [9; 32] }, blobs: entry.blobs.clone() };
        assert!(other.restore(&sidecar).is_none());
        for len in [0, OVERHEAD - 1, bytes.len() - 1] {
            fs::write(&entry.record.path, &bytes[..len]).unwrap();
            assert!(entry.restore(&sidecar).is_none());
        }
        let mut corrupt = bytes.clone();
        corrupt[36] ^= 1;
        fs::write(&entry.record.path, corrupt).unwrap();
        assert!(entry.restore(&sidecar).is_none());
        assert!(!sidecar.exists());
        fs::write(&entry.record.path, bytes).unwrap();
        assert_eq!(entry.restore(&sidecar).unwrap(), (b"machine code".to_vec(), Reuse::Store));
        assert_eq!(fs::read(&sidecar).unwrap(), b"first IR");
        fs::remove_dir_all(dir).unwrap();
    }

    /// A unit the store does not keep: the local record alone restores the
    /// object and the sidecar, and anything short of an exact, intact
    /// record for this input is a miss that leaves no sidecar behind.
    #[test]
    fn local_record_restores_without_the_store_and_rejects_damage() {
        let dir = std::env::temp_dir().join(format!("forge-library-local-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let record = |input: [u8; 32]| Entry {
            record: Record { path: dir.join("libraries/slot.library"), input },
            local: Record { path: dir.join("libraries/slot.local"), input },
            blobs: dir.join("blobs"),
        };
        let entry = record([3; 32]);
        let sidecar = dir.join("libdep.forge-lto");
        assert!(entry.restore(&sidecar).is_none());
        fs::write(&sidecar, b"lowered IR").unwrap();
        entry.publish_local(&sidecar, b"optimized object");
        // No store record and no blob: only the local record can serve it.
        assert!(!entry.record.path.exists());
        fs::remove_file(&sidecar).unwrap();
        assert_eq!(entry.restore(&sidecar).unwrap(), (b"optimized object".to_vec(), Reuse::Local));
        assert_eq!(fs::read(&sidecar).unwrap(), b"lowered IR");
        // Other lowered IR (a macro expanded differently) is another input.
        fs::remove_file(&sidecar).unwrap();
        assert!(record([4; 32]).restore(&sidecar).is_none());
        let good = fs::read(&entry.local.path).unwrap();
        // Truncated anywhere, or a flipped byte in the checksum, the
        // header, the sidecar or the object: a miss, and no sidecar.
        for len in [0, 31, 32 + LOCAL_HEADER - 1, good.len() - 33, good.len() - 1] {
            fs::write(&entry.local.path, &good[..len]).unwrap();
            assert!(entry.restore(&sidecar).is_none(), "truncated to {len}");
        }
        for at in [32, 32 + 16, 32 + 24, 32 + 32, 32 + LOCAL_HEADER, good.len() - 33, good.len() - 1] {
            let mut damaged = good.clone();
            damaged[at] ^= 1;
            fs::write(&entry.local.path, damaged).unwrap();
            assert!(entry.restore(&sidecar).is_none(), "byte {at} flipped");
        }
        assert!(!sidecar.exists());
        // A record whose checksum holds but whose header lies about the
        // lengths or the digest is refused too.
        let payload = &good[32..good.len() - 32];
        assert!(split_local(payload).is_some());
        let mut lying = payload.to_vec();
        lying[16] += 1;
        assert!(split_local(&lying).is_none());
        let mut wrong_digest = payload.to_vec();
        wrong_digest[24 + 8] ^= 1;
        assert!(split_local(&wrong_digest).is_none());
        let mut old_format = payload.to_vec();
        old_format[15] = b'0';
        assert!(split_local(&old_format).is_none());
        // Evicted by `forge store gc`: compile again.
        fs::remove_file(&entry.local.path).unwrap();
        assert!(entry.restore(&sidecar).is_none());
        // Restored intact once rewritten.
        fs::write(&entry.local.path, &good).unwrap();
        assert_eq!(entry.restore(&sidecar).unwrap().1, Reuse::Local);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn write_as_with_digest_matches_store_blake3_blob_path_and_restores() {
        let dir = std::env::temp_dir().join(format!("forge-library-blake3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let store_v2 = dir.join("store/v2");
        let lto_root = store_v2.join("lto");
        let sidecar = dir.join("libsample.forge-lto");
        let module = forge_ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();

        let (_id, digest) = crate::lto::write_as_with_digest(
            &sidecar,
            &module,
            &["priv_sym".to_string()],
            &["asm_sym".to_string()],
            2,
            forge_ir::OptSize::None,
            Some("aarch64-apple-darwin"),
            true,
        )
        .unwrap();
        let digest = digest.expect("wire mode must return BLAKE3 digest");

        let on_disk = fs::read(&sidecar).unwrap();
        let expected_hash = blake3::hash(&on_disk);
        assert_eq!(&digest, expected_hash.as_bytes());

        // Match forge-tool's v2/blobs/<hex[..2]>/<hex> store layout exactly.
        let hex = expected_hash.to_hex();
        let expected_blob = store_v2.join("blobs").join(&hex[..2]).join(hex.as_str());
        let entry = Entry {
            record: Record { path: lto_root.join("libraries/sample.library"), input: [0x42; 32] },
            local: Record { path: lto_root.join("libraries/sample.local"), input: [0x42; 32] },
            blobs: lto_root.parent().unwrap().join("blobs"),
        };
        assert_eq!(entry.blob_path(&digest), expected_blob);

        // Simulate forge-tool ingesting the sidecar into v2/blobs/<shard>/<blake3>.
        fs::create_dir_all(expected_blob.parent().unwrap()).unwrap();
        fs::write(&expected_blob, &on_disk).unwrap();

        // Both in-memory digest publishing and on-disk sidecar publishing must hit on restore().
        entry.publish_with_digest(&digest, b"object via digest");
        fs::remove_file(&sidecar).unwrap();
        assert_eq!(entry.restore(&sidecar).map(|(o, _)| o).as_deref(), Some(b"object via digest".as_slice()));
        assert_eq!(fs::read(&sidecar).unwrap(), on_disk);

        entry.publish(&sidecar, b"object via file");
        fs::remove_file(&sidecar).unwrap();
        assert_eq!(entry.restore(&sidecar).map(|(o, _)| o).as_deref(), Some(b"object via file".as_slice()));
        assert_eq!(fs::read(&sidecar).unwrap(), on_disk);

        fs::remove_dir_all(dir).unwrap();
    }
}
