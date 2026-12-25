//! V3 stores the same canonical stream as a solid pack. Only its physical
//! representation changes. The ordered block list lives in the atomic record.
//! GC uses filenames (including suffix) to distinguish blocks from solid packs.
use super::*;

pub(super) const MAX_COMPRESSED: u64 = 128 << 20;
pub(super) const RAW_LIMIT: u64 = 1 << 30;
pub(super) const SUFFIX: &str = ".chunk";
const BLOCK: usize = 1 << 20;
const MAX_ENCODED: u64 = 2 * BLOCK as u64;
// One partial block before each large file, plus the final tail.
pub(super) const MAX_BLOCKS: usize =
    ((RAW_LIMIT + MAX_INCR_FRAMING) as usize / BLOCK) + RAW_LIMIT as usize / BLOCK + 1;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid incremental chunk")
}

fn path(store: &Store, id: &str) -> PathBuf {
    store.incr_pack_path(id).with_extension("chunk")
}

// A hit only predicts savings. It can disappear or be damaged, even empty:
// the encoder stages its own bytes and publish verifies or repairs any
// existing object. Do not judge content here, or damage would steer every
// later session to a solid pack and never be repaired.
pub(super) fn select(store: &Store, k1: &str, raw: u64, files: &[(&str, &Path, u64)]) -> bool {
    if raw < 4 * BLOCK as u64 || !valid_blob_id(k1) {
        return false;
    }
    if raw <= MAX_INCREMENTAL_SESSION_BYTES {
        let blocks: u64 = files.iter().map(|(_, _, len)| len / BLOCK as u64).sum();
        if blocks == 0 || (has_seed(store, k1) && !sample_hits(store, files, blocks, raw)) {
            return false;
        }
    }
    links_available(store).is_ok()
}

// Look at a bounded number of headers, never the entire store. Re-seed
// after eviction or a run of solid packs so future edits can share again.
fn has_seed(store: &Store, k1: &str) -> bool {
    let dir = store.incr_dir(k1);
    if store.check_dirs(&dir).is_err() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.take(8).flatten().any(|entry| {
        let mut header = [0; INCR_RECORD_HEADER_V3.len()];
        entry.file_name().to_str().is_some_and(valid_blob_id)
            && open_regular(&entry.path())
                .and_then(|mut file| file.read_exact(&mut header))
                .is_ok()
            && header == INCR_RECORD_HEADER_V3.as_bytes()
    })
}

// Only full blocks in independently aligned payloads have known offsets.
// Sample evenly spaced midpoints, reading at most 4 MiB or 1/4 of the input.
fn sample_hits(store: &Store, files: &[(&str, &Path, u64)], blocks: u64, raw: u64) -> bool {
    let count = blocks.min(4).min(raw / (4 * BLOCK as u64));
    let mut buf = vec![0; BLOCK];
    let mut seen = std::collections::HashSet::new();
    let mut start = 0;
    let mut i = 0;
    for &(_, file, len) in files {
        let end = start + len / BLOCK as u64;
        while i < count {
            let index = (2 * i + 1) * blocks / (2 * count);
            if index >= end {
                break;
            }
            i += 1;
            let offset = (index - start) * BLOCK as u64;
            if open_regular(file)
                .and_then(|mut f| {
                    f.seek(io::SeekFrom::Start(offset))?;
                    f.read_exact(&mut buf)
                })
                .is_err()
            {
                continue;
            }
            let id = hash::hex_of(&buf);
            let dest = path(store, &id);
            if !seen.insert(id) || (store.check_parent(&dest).is_ok() && open_block(&dest).is_ok())
            {
                return true;
            }
        }
        start = end;
    }
    false
}

const PROBES: u64 = 128;
const PROBE: usize = 64 << 10;
// Refuse above limit + limit / MARGIN. In 3500 random file orders of seven
// real sessions the projection was from 4% below to 15% above the final size.
// A wrong refusal costs a cold build in another checkout. Encoding for nothing
// costs far less. With 1/8, up to 0.5% of the sessions that exactly fill the
// limit were refused, none at 97% of it, and all of those 20% over it.
const MARGIN: u64 = 8;

/// Is this session so far over `limit` that encoding it would be wasted?
/// Compress 8 MiB spread over the input, at most a quarter of it, and
/// project the total. This only ever skips an optional write. Sessions close
/// to the limit, those that share blocks with themselves and those that
/// cannot be read go to the encoder, which enforces the exact limit.
pub(super) fn far_over_budget(files: &[(&str, &Path, u64)], raw: u64, limit: u64) -> bool {
    // Rust sessions compress about 3:1. Do not probe those likely to fit.
    if raw <= limit.saturating_mul(2) || raw < 4 * PROBES * PROBE as u64 {
        return false;
    }
    let Ok(projected) = project(files, raw) else {
        return false;
    };
    projected.is_some_and(|bytes| bytes > limit + limit / MARGIN)
}

// None if probes repeat. V3 stores equal blocks once, so the total could be
// much smaller than any projection.
fn project(files: &[(&str, &Path, u64)], raw: u64) -> io::Result<Option<u64>> {
    let mut encoder = zstd::bulk::Compressor::new(INCR_ZSTD_LEVEL)?;
    let mut seen = std::collections::HashSet::new();
    let mut buf = Vec::with_capacity(PROBE);
    let (mut read, mut encoded) = (0, 0);
    let mut rest = files;
    let mut start = 0;
    let stride = raw / PROBES;
    for i in 0..PROBES {
        // One probe per stride, at a varying place so that no periodic
        // layout can hide between them, and never the same bytes twice.
        let jitter = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        let at = i * stride + (((stride - PROBE as u64) * jitter) >> 32);
        while let Some((&(_, _, len), next)) = rest.split_first()
            && at >= start + len
        {
            start += len;
            rest = next;
        }
        let mut offset = at - start;
        // Blocks start at multiples of BLOCK in a large file. Use the same
        // few places in each so that probes of equal blocks can be equal.
        if rest.first().is_some_and(|f| f.2 >= BLOCK as u64) {
            offset -= offset % PROBE as u64;
        }
        buf.clear();
        for &(_, file, len) in rest {
            let want = (len - offset).min((PROBE - buf.len()) as u64);
            if want != 0 {
                let mut file = open_regular(file)?;
                file.seek(io::SeekFrom::Start(offset))?;
                if file.take(want).read_to_end(&mut buf)? as u64 != want {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            }
            offset = 0;
            if buf.len() == PROBE {
                break;
            }
        }
        let len = encoder.compress(&buf)?.len();
        // Repeated runs of zeros cost nothing and say nothing.
        if len > PROBE / 16 && !seen.insert(blake3::hash(&buf)) {
            return Ok(None);
        }
        read += buf.len() as u64;
        encoded += len as u64;
    }
    Ok(Some(
        (encoded as u128 * raw as u128 / read.max(1) as u128) as u64,
    ))
}

fn links_available(store: &Store) -> io::Result<()> {
    let src = store.tmp_path();
    store.with_store_parent(&src, || create_private_file(&src))?;
    let src = TempFileGuard::new(src);
    let dst = store.tmp_path();
    fs::hard_link(&src.path, &dst)?;
    drop(TempFileGuard::new(dst));
    Ok(())
}

/// Stage each distinct block once. No object is visible before the entire
/// session has passed leak scanning and admission.
pub(super) struct Staged {
    limit: u64,
    stream_bytes: u64,
    order: Vec<String>,
    files: HashMap<String, TempFileGuard>,
    pub(super) bytes: u64,
}

pub(super) struct Encoder<'a> {
    store: &'a Store,
    buf: Vec<u8>,
    staged: Staged,
}

impl<'a> Encoder<'a> {
    pub(super) fn new(store: &'a Store, limit: u64) -> Self {
        Self {
            store,
            buf: Vec::with_capacity(BLOCK),
            staged: Staged {
                limit: limit.min(MAX_COMPRESSED),
                stream_bytes: 0,
                order: Vec::new(),
                files: HashMap::new(),
                bytes: 0,
            },
        }
    }

    pub(super) fn push(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        self.staged.stream_bytes += bytes.len() as u64;
        while !bytes.is_empty() {
            let n = bytes.len().min(BLOCK - self.buf.len());
            self.buf.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if self.buf.len() == BLOCK {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    // Align large payloads independently of changes in preceding files.
    pub(super) fn start_payload(&mut self, len: u64) -> io::Result<()> {
        if len >= BLOCK as u64 {
            self.flush_block()?;
        }
        Ok(())
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let id = hash::hex_of(&self.buf);
        if !self.staged.files.contains_key(&id) {
            let data = zstd::bulk::compress(&self.buf, INCR_ZSTD_LEVEL)?;
            self.staged.bytes += data.len() as u64;
            if self.staged.bytes > self.staged.limit || data.len() as u64 > MAX_ENCODED {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
            let tmp = self.store.tmp_path();
            let mut file = self
                .store
                .with_store_parent(&tmp, || create_private_file(&tmp))?;
            let guard = TempFileGuard::new(tmp);
            file.write_all(&data)?;
            self.staged.files.insert(id.clone(), guard);
        }
        self.staged.order.push(id);
        self.buf.clear();
        Ok(())
    }

    pub(super) fn finish(mut self) -> io::Result<Staged> {
        self.flush_block()?;
        Ok(self.staged)
    }
}

impl Staged {
    /// Link complete files without replacement under shared incr.lock. A
    /// racing publisher may win. Validate its bytes before committing a
    /// reference. Never overwrite an existing object in place. None asks for
    /// a solid pack, which needs neither this link nor an unusable block.
    pub(super) fn publish(
        &self,
        store: &Store,
        pack: &mut IncrementalPack,
    ) -> io::Result<Option<Vec<String>>> {
        let mut bytes = 0;
        for (id, tmp) in &self.files {
            let dest = path(store, id);
            let linked = store.with_store_parent(&dest, || fs::hard_link(&tmp.path, &dest));
            let stored = match linked {
                Ok(()) => Ok(fs::metadata(&tmp.path)?.len()),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    match reuse_or_repair(store, &dest, id, &tmp.path) {
                        Err(e) if !may_persist(&dest, &e) => return Err(e),
                        result => result,
                    }
                }
                Err(e) => Err(e),
            };
            match stored {
                Ok(len) => bytes += len,
                Err(e) if pack.raw_bytes > MAX_INCREMENTAL_SESSION_BYTES => return Err(e),
                Err(_) => return Ok(None),
            }
        }
        if bytes > self.limit {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        pack.compressed_bytes = bytes;
        Ok(Some(self.order.clone()))
    }

    // Only when a block cannot be linked or used. The original source may
    // have changed since leak scanning. Use the private frames, including
    // repeated IDs, and enforce the budget again for the single solid stream.
    pub(super) fn solid(
        &self,
        store: &Store,
        pack: &mut IncrementalPack,
    ) -> io::Result<TempFileGuard> {
        if pack.raw_bytes > MAX_INCREMENTAL_SESSION_BYTES {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        let tmp = store.tmp_path();
        let file = store.with_store_parent(&tmp, || create_private_file(&tmp))?;
        let guard = TempFileGuard::new(tmp);
        let mut encoder =
            zstd::stream::write::Encoder::new(io::BufWriter::new(file), INCR_ZSTD_LEVEL)?;
        encoder.set_pledged_src_size(Some(self.stream_bytes))?;
        for id in &self.order {
            let (raw, _) = read_block(&self.files[id].path, id)?;
            encoder.write_all(&raw)?;
            if encoder.get_ref().get_ref().metadata()?.len() > self.limit {
                return Err(io::ErrorKind::FileTooLarge.into());
            }
        }
        let mut writer = encoder.finish()?;
        writer.flush()?;
        pack.compressed_bytes = writer.get_ref().metadata()?.len();
        if pack.compressed_bytes > self.limit {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        Ok(guard)
    }
}

/// Keep the exact frame that was verified. Reopening its path for a repair
/// could publish different bytes, and moving it would break solid fallback.
struct VerifiedBlock {
    raw: Vec<u8>,
    encoded: Vec<u8>,
}

/// Never follows a link, whatever the platform.
fn open_block(path: &Path) -> io::Result<fs::File> {
    #[cfg(not(unix))]
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(invalid());
    }
    open_regular(path)
}

/// None means a regular file was read successfully but its contents were
/// invalid. An open, metadata or read error never authorizes replacement.
fn inspect(path: &Path, id: &str) -> io::Result<Option<VerifiedBlock>> {
    let file = open_block(path)?;
    let len = file.metadata()?.len();
    if !(1..=MAX_ENCODED).contains(&len) {
        return Ok(None);
    }
    let mut encoded = Vec::with_capacity(len as usize + 1);
    file.take(len + 1).read_to_end(&mut encoded)?;
    if encoded.len() as u64 != len {
        return Err(io::Error::other("incremental chunk changed while reading"));
    }
    if zstd::zstd_safe::find_frame_compressed_size(&encoded).ok() != Some(encoded.len()) {
        return Ok(None);
    }
    let mut decoder = zstd::bulk::Decompressor::new()?;
    decoder.window_log_max(BLOCK.ilog2())?;
    let Ok(raw) = decoder.decompress(&encoded, BLOCK) else {
        return Ok(None);
    };
    if raw.is_empty() || hash::hex_of(&raw) != id {
        return Ok(None);
    }
    Ok(Some(VerifiedBlock { raw, encoded }))
}

/// The caller holds shared incr.lock, which excludes both collectors.
/// Serialize only repairs and recheck after waiting for another writer.
/// Readers may still have the damaged inode open, so replace it atomically.
fn reuse_or_repair(store: &Store, dest: &Path, id: &str, staged: &Path) -> io::Result<u64> {
    if let Some(block) = inspect(dest, id)? {
        return Ok(block.encoded.len() as u64);
    }
    store.check_parent(staged)?;
    let replacement = inspect(staged, id)?.ok_or_else(invalid)?;
    let lock = store.open_control_file("incr-repair.lock")?;
    let Some(_repair) = try_lock_bounded(lock, Duration::from_secs(2))? else {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "incremental chunk repair is busy",
        ));
    };
    store.check_parent(dest)?;
    if let Some(block) = inspect(dest, id)? {
        return Ok(block.encoded.len() as u64);
    }
    store.write_file(dest, &replacement.encoded)?;
    Ok(replacement.encoded.len() as u64)
}

/// Would the next build likely meet this error on `dest` again? Then a
/// solid pack stores the session and the entry stays as it is. Lock
/// contention, a full disk or a lack of descriptors or memory say nothing
/// about the entry. Skip those sessions, and a later build tries again.
/// A device error can be either, and storing a solid pack is safe for both.
fn may_persist(dest: &Path, e: &io::Error) -> bool {
    #[cfg(unix)]
    if e.raw_os_error() == Some(libc::EIO) {
        return true;
    }
    e.kind() == io::ErrorKind::PermissionDenied
        || fs::symlink_metadata(dest).is_ok_and(|m| !m.is_file())
}

// A collector can unlink an object after a read-only audit lists its shard.
// Only inventory tolerates disappearance. A live record still needs every ID.
pub(super) fn audit_entry(entry: &fs::DirEntry, id: &str) -> io::Result<()> {
    let checked = entry.file_type().and_then(|kind| {
        if !kind.is_file() {
            return Err(invalid());
        }
        read_block(&entry.path(), id).map(|_| ())
    });
    match checked {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

fn read_block(path: &Path, id: &str) -> io::Result<(Vec<u8>, u64)> {
    let block = inspect(path, id)?.ok_or_else(invalid)?;
    Ok((block.raw, block.encoded.len() as u64))
}

/// Block and stream digests decide whether the content is right. A repair
/// can leave a frame of another length (zstd version or level), so the total
/// in the record is not compared. The bytes read stay under a fixed budget.
struct Reader<'a> {
    store: &'a Store,
    ids: std::slice::Iter<'a, String>,
    seen: std::collections::HashSet<&'a str>,
    budget: u64,
    block: io::Cursor<Vec<u8>>,
}

impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = self.block.read(buf)?;
        if n != 0 {
            return Ok(n);
        }
        let Some(id) = self.ids.next() else {
            return Ok(0);
        };
        let src = path(self.store, id);
        self.store.check_parent(&src)?;
        let (raw, len) = read_block(&src, id)?;
        if self.seen.insert(id) {
            self.budget = self.budget.checked_sub(len).ok_or_else(invalid)?;
        }
        self.block = io::Cursor::new(raw);
        self.block.read(buf)
    }
}

pub(super) fn decode(
    store: &Store,
    pack: &IncrementalPack,
    ids: &[String],
    sink: PackSink<'_>,
) -> io::Result<()> {
    let reader = Reader {
        store,
        ids: ids.iter(),
        seen: Default::default(),
        budget: MAX_COMPRESSED,
        block: io::Cursor::default(),
    };
    extract_incremental_stream(
        reader,
        &pack.sha,
        Some(pack.raw_bytes),
        Some(pack.file_count),
        RAW_LIMIT,
        sink,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests;
