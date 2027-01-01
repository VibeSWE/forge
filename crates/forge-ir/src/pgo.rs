//! Native Forge PGO binary profile format (`.fprof`) and CFG structural hashing.
//!
//! Layout of a `.fprof` file (little-endian):
//!
//! ```text
//! Header (24 bytes):
//!   [0..4]   magic:          b"FGPR"
//!   [4..8]   version:        u32 = 1
//!   [8..12]  num_funcs:      u32
//!   [12..16] total_counters: u32
//!   [16..20] meta_len:       u32   (byte length of function table)
//!   [20..24] meta_crc32:     u32   (IEEE CRC32 of function table bytes)
//!
//! Metadata table (`meta_len` bytes, `num_funcs` entries):
//!   cfg_hash:       u64
//!   num_blocks:     u32
//!   num_counters:   u32
//!   counter_offset: u32   (index of the first u64 counter)
//!   name_len:       u32
//!   name_bytes:     [u8; name_len] (UTF-8 canonical function symbol name)
//!
//! Counters (`total_counters * 8` bytes):
//!   counters:       [u64; total_counters]
//!
//! Trailer (16 bytes):
//!   counters_fnv64: u64   (word-wise FNV-1a 64-bit hash over `counters`)
//!   trailer_magic:  u64   (FPROF_TRAILER_MAGIC)
//! ```
//!
//! The header + metadata table is constant at compile time, so an instrumented
//! module embeds it directly in read-only data and dumps the `.fprof` file at
//! process exit (header+meta, stack-snapshotted counter chunks, trailer) with
//! zero external runtime library dependencies.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::analysis::{Cfg, reverse_postorder};
use crate::function::Function;
use crate::inst::InstData;

pub const FPROF_MAGIC: [u8; 4] = *b"FGPR";
pub const FPROF_VERSION: u32 = 1;
pub const FPROF_HEADER_SIZE: usize = 24;
pub const FPROF_TRAILER_MAGIC: u64 = 0x4647_5052_454E_4431;
pub const FPROF_TRAILER_SIZE: usize = 16;

pub const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Metadata record for one instrumented function in a `.fprof` metadata blob.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncMetaRecord {
    pub name: String,
    pub cfg_hash: u64,
    pub num_blocks: u32,
    pub num_counters: u32,
    pub counter_offset: u32,
}

/// Deserialized per-function counter profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncProfile {
    pub name: String,
    pub cfg_hash: u64,
    pub num_blocks: u32,
    pub num_counters: u32,
    pub counters: Vec<u64>,
}

/// Merged PGO profile loaded from one `.fprof` file or a directory of `.fprof` files.
#[derive(Clone, Debug, Default)]
pub struct PgoProfile {
    entries: FxHashMap<String, SmallVec<[FuncProfile; 1]>>,
    len: usize,
    content_hash: OnceLock<[u8; 16]>,
    files_loaded: usize,
    files_ignored: usize,
}

/// Standard IEEE CRC32 (polynomial `0xedb88320`, reflected).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Word-wise FNV-1a 64-bit hash over a slice of `u64` counters.
/// Matches the checksum loop emitted in instrumented module flush routines.
#[inline]
pub fn fnv1a_u64_slice(words: &[u64]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for &w in words {
        h ^= w;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// Byte-wise FNV-1a 64-bit hash.
#[inline]
pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

#[inline]
fn fnv_mix_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(FNV1A_PRIME)
}

/// Deterministic structural hash of a function's reachable CFG: the
/// reachable block count, then for each block in RPO its terminator kind,
/// `cold` flag, number of distinct successors, and those successors' RPO
/// indices in CFG order. Repeated edges to one destination are not
/// represented separately.
pub fn cfg_hash(f: &Function) -> u64 {
    if f.layout.is_empty() {
        return FNV1A_OFFSET_BASIS;
    }
    let cfg = Cfg::compute(f);
    cfg_hash_with_cfg(f, &cfg)
}

/// Like [`cfg_hash`], reusing a precomputed [`Cfg`] for `f`.
pub fn cfg_hash_with_cfg(f: &Function, cfg: &Cfg) -> u64 {
    if f.layout.is_empty() {
        return FNV1A_OFFSET_BASIS;
    }
    cfg_hash_with_rpo(f, cfg, &reverse_postorder(f, cfg))
}

/// Hash using the reachable reverse postorder of this same CFG.
pub fn cfg_hash_with_rpo(f: &Function, cfg: &Cfg, rpo: &[crate::Block]) -> u64 {
    if f.layout.is_empty() {
        return FNV1A_OFFSET_BASIS;
    }
    let mut rpo_idx = vec![u32::MAX; f.blocks.len()];
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_idx[b.index()] = idx as u32;
    }
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv_mix_u64(h, rpo.len() as u64);
    for &b in rpo {
        let term_tag: u64 = match f.terminator(b).map(|t| f.inst(t)) {
            None => 0,
            Some(InstData::Jump { .. }) => 1,
            Some(InstData::Brif { .. }) => 2,
            Some(InstData::Switch { .. }) => 3,
            Some(InstData::Return { .. }) => 4,
            Some(InstData::Trap { .. }) => 5,
            Some(InstData::Invoke { .. }) => 6,
            Some(_) => 7,
        };
        h = fnv_mix_u64(h, term_tag);
        h = fnv_mix_u64(h, u64::from(f.blocks[b.index()].cold));
        let succs = cfg.succs(b);
        h = fnv_mix_u64(h, succs.len() as u64);
        for &s in succs {
            h = fnv_mix_u64(h, u64::from(rpo_idx[s.index()]));
        }
    }
    h
}

/// Builds the 24-byte header + metadata table blob for an instrumented module
/// or serialized `.fprof` file.
pub fn build_meta_blob(records: &[FuncMetaRecord], total_counters: u32) -> Vec<u8> {
    let meta_len: usize = records.iter().map(|r| 24 + r.name.len()).sum();
    let mut out = Vec::with_capacity(FPROF_HEADER_SIZE + meta_len);
    out.resize(FPROF_HEADER_SIZE, 0);
    for r in records {
        out.extend_from_slice(&r.cfg_hash.to_le_bytes());
        out.extend_from_slice(&r.num_blocks.to_le_bytes());
        out.extend_from_slice(&r.num_counters.to_le_bytes());
        out.extend_from_slice(&r.counter_offset.to_le_bytes());
        out.extend_from_slice(&(r.name.len() as u32).to_le_bytes());
        out.extend_from_slice(r.name.as_bytes());
    }
    let meta_actual_len = out.len() - FPROF_HEADER_SIZE;
    let meta_crc = crc32_ieee(&out[FPROF_HEADER_SIZE..]);
    out[0..4].copy_from_slice(&FPROF_MAGIC);
    out[4..8].copy_from_slice(&FPROF_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&(records.len() as u32).to_le_bytes());
    out[12..16].copy_from_slice(&total_counters.to_le_bytes());
    out[16..20].copy_from_slice(&(meta_actual_len as u32).to_le_bytes());
    out[20..24].copy_from_slice(&meta_crc.to_le_bytes());
    out
}

impl PgoProfile {
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs a profile directly from entries (merging duplicate `(name, cfg_hash)` keys).
    pub fn from_entries(entries: Vec<FuncProfile>) -> Self {
        let mut p = Self {
            entries: FxHashMap::with_capacity_and_hasher(entries.len(), Default::default()),
            ..Self::default()
        };
        for e in entries {
            p.insert_or_merge(e);
        }
        p.finalize();
        p
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn files_loaded(&self) -> usize {
        self.files_loaded
    }

    pub fn files_ignored(&self) -> usize {
        self.files_ignored
    }

    pub fn content_hash(&self) -> [u8; 16] {
        *self.content_hash.get_or_init(|| self.compute_content_hash())
    }

    pub fn get(&self, name: &str, cfg_hash: u64) -> Option<&FuncProfile> {
        self.entries.get(name)?.iter().find(|e| e.cfg_hash == cfg_hash)
    }

    pub fn has_name(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &FuncProfile> {
        self.entries.values().flat_map(|v| v.iter())
    }

    fn insert_or_merge(&mut self, entry: FuncProfile) {
        if let Some(bucket) = self.entries.get_mut(entry.name.as_str()) {
            if let Some(existing) = bucket.iter_mut().find(|e| e.cfg_hash == entry.cfg_hash) {
                if existing.num_blocks == entry.num_blocks && existing.counters.len() == entry.counters.len() {
                    for (dst, src) in existing.counters.iter_mut().zip(entry.counters.iter()) {
                        *dst = dst.saturating_add(*src);
                    }
                } else {
                    eprintln!(
                        "[forge] pgo: skipping mismatched counter shape for `{}` (hash {:#x})",
                        entry.name, entry.cfg_hash
                    );
                }
            } else {
                bucket.push(entry);
                self.len += 1;
            }
        } else {
            let key = entry.name.clone();
            let mut bucket = SmallVec::new();
            bucket.push(entry);
            self.entries.insert(key, bucket);
            self.len += 1;
        }
    }

    /// Merges all entries from `other` into `self` with saturating counter addition,
    /// using hash-table lookups and insertions; call [`finalize`](Self::finalize)
    /// once after a batch of merges (or let [`content_hash`](Self::content_hash) compute lazily).
    pub fn merge_from(&mut self, other: PgoProfile) {
        self.files_loaded += other.files_loaded;
        self.files_ignored += other.files_ignored;
        for (_, bucket) in other.entries {
            for entry in bucket {
                self.insert_or_merge(entry);
            }
        }
        self.content_hash = OnceLock::new();
    }

    /// Computes and caches the deterministic 128-bit content hash over all merged entries.
    pub fn finalize(&mut self) {
        let hash = self.compute_content_hash();
        self.content_hash = OnceLock::new();
        let _ = self.content_hash.set(hash);
    }

    fn compute_content_hash(&self) -> [u8; 16] {
        let mut sorted: Vec<&FuncProfile> = self.iter().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.cfg_hash.cmp(&b.cfg_hash)));
        let mut h1 = FNV1A_OFFSET_BASIS;
        let mut h2 = 0x8422_2325_cbf2_9ce4u64;
        h1 = fnv_mix_u64(h1, sorted.len() as u64);
        h2 = fnv_mix_u64(h2, sorted.len() as u64);
        for f in sorted {
            let name_h = fnv1a_bytes(f.name.as_bytes());
            h1 = fnv_mix_u64(h1, name_h);
            h1 = fnv_mix_u64(h1, f.cfg_hash);
            h1 = fnv_mix_u64(h1, u64::from(f.num_blocks));
            h1 = fnv_mix_u64(h1, u64::from(f.num_counters));
            h2 = fnv_mix_u64(h2, name_h.rotate_left(17) ^ f.cfg_hash);
            for &c in &f.counters {
                h1 = fnv_mix_u64(h1, c);
                h2 = fnv_mix_u64(h2, c.rotate_left(13) ^ 0x9e37_79b9_7f4a_7c15);
            }
        }
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&h1.to_le_bytes());
        out[8..16].copy_from_slice(&h2.to_le_bytes());
        out
    }

    /// Serializes this profile into the canonical `.fprof` binary format.
    pub fn write_bytes(&self) -> Vec<u8> {
        let mut sorted: Vec<&FuncProfile> = self.iter().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.cfg_hash.cmp(&b.cfg_hash)));
        let mut records = Vec::with_capacity(sorted.len());
        let mut counters = Vec::new();
        for f in sorted {
            let offset = counters.len() as u32;
            counters.extend_from_slice(&f.counters);
            records.push(FuncMetaRecord {
                name: f.name.clone(),
                cfg_hash: f.cfg_hash,
                num_blocks: f.num_blocks,
                num_counters: f.counters.len() as u32,
                counter_offset: offset,
            });
        }
        let mut out = build_meta_blob(&records, counters.len() as u32);
        out.reserve(counters.len() * 8 + FPROF_TRAILER_SIZE);
        for &c in &counters {
            out.extend_from_slice(&c.to_le_bytes());
        }
        let checksum = fnv1a_u64_slice(&counters);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&FPROF_TRAILER_MAGIC.to_le_bytes());
        out
    }

    /// Validates header, metadata CRC32, and counter checksum of a `.fprof` blob,
    /// returning `(num_funcs, total_counters, meta_crc, meta_bytes, counters_raw, meta_matched)`.
    #[allow(clippy::type_complexity)]
    fn validate_blob<'a>(
        bytes: &'a [u8],
        known_meta: Option<(usize, usize, u32, &[u8])>,
    ) -> Result<(usize, usize, u32, &'a [u8], &'a [u8], bool), String> {
        if bytes.len() < FPROF_HEADER_SIZE + FPROF_TRAILER_SIZE {
            return Err(format!("truncated profile ({} bytes)", bytes.len()));
        }
        if bytes[0..4] != FPROF_MAGIC {
            return Err("invalid profile magic (expected FGPR)".to_string());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != FPROF_VERSION {
            return Err(format!("unsupported profile version {version} (expected {FPROF_VERSION})"));
        }
        let num_funcs = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let total_counters = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let meta_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let meta_crc = u32::from_le_bytes(bytes[20..24].try_into().unwrap());

        let counters_bytes_len = total_counters
            .checked_mul(8)
            .ok_or_else(|| "counter array byte length overflow".to_string())?;
        let meta_end = FPROF_HEADER_SIZE
            .checked_add(meta_len)
            .ok_or_else(|| "metadata length overflow".to_string())?;
        let counters_end = meta_end
            .checked_add(counters_bytes_len)
            .ok_or_else(|| "counters range overflow".to_string())?;
        let expected_len = counters_end
            .checked_add(FPROF_TRAILER_SIZE)
            .ok_or_else(|| "profile total length overflow".to_string())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "profile size mismatch: got {} bytes, expected {} bytes",
                bytes.len(),
                expected_len
            ));
        }

        let meta_bytes = &bytes[FPROF_HEADER_SIZE..meta_end];
        let meta_matched = known_meta.is_some_and(|(kf, kc, kcrc, km)| {
            num_funcs == kf && total_counters == kc && meta_crc == kcrc && meta_bytes == km
        });
        if !meta_matched {
            let actual_meta_crc = crc32_ieee(meta_bytes);
            if actual_meta_crc != meta_crc {
                return Err(format!(
                    "metadata CRC32 mismatch: expected {meta_crc:#010x}, got {actual_meta_crc:#010x}"
                ));
            }
            // Every record has at least its 24-byte header. Reject an impossible
            // count before sizing the record vector from the untrusted header.
            let max_records = meta_bytes.len() / 24;
            if num_funcs > max_records {
                return Err(format!(
                    "metadata table of {} bytes cannot hold {num_funcs} records (at most {max_records})",
                    meta_bytes.len()
                ));
            }
        }

        let counters_raw = &bytes[meta_end..counters_end];
        let trailer = &bytes[counters_end..expected_len];
        let expected_counters_hash = u64::from_le_bytes(trailer[0..8].try_into().unwrap());
        let trailer_magic = u64::from_le_bytes(trailer[8..16].try_into().unwrap());
        if trailer_magic != FPROF_TRAILER_MAGIC {
            return Err(format!("invalid trailer magic {trailer_magic:#018x}"));
        }
        let mut actual_counters_hash = FNV1A_OFFSET_BASIS;
        for &chunk in counters_raw.as_chunks::<8>().0 {
            actual_counters_hash ^= u64::from_le_bytes(chunk);
            actual_counters_hash = actual_counters_hash.wrapping_mul(FNV1A_PRIME);
        }
        if actual_counters_hash != expected_counters_hash {
            return Err(format!(
                "counter checksum mismatch: expected {expected_counters_hash:#018x}, got {actual_counters_hash:#018x}"
            ));
        }
        Ok((num_funcs, total_counters, meta_crc, meta_bytes, counters_raw, meta_matched))
    }

    /// Parses metadata records from a validated metadata table and verifies
    /// counter ranges are in bounds and non-overlapping.
    fn parse_meta_records(
        meta_bytes: &[u8],
        num_funcs: usize,
        total_counters: usize,
    ) -> Result<Vec<FuncMetaRecord>, String> {
        let mut records = Vec::with_capacity(num_funcs);
        let mut last_end = 0usize;
        let mut in_order = true;
        let mut cursor = 0usize;
        for idx in 0..num_funcs {
            if cursor + 24 > meta_bytes.len() {
                return Err(format!("truncated metadata record {idx}"));
            }
            let cfg_hash = u64::from_le_bytes(meta_bytes[cursor..cursor + 8].try_into().unwrap());
            let num_blocks = u32::from_le_bytes(meta_bytes[cursor + 8..cursor + 12].try_into().unwrap());
            let num_counters = u32::from_le_bytes(meta_bytes[cursor + 12..cursor + 16].try_into().unwrap());
            let counter_offset = u32::from_le_bytes(meta_bytes[cursor + 16..cursor + 20].try_into().unwrap());
            let name_len = u32::from_le_bytes(meta_bytes[cursor + 20..cursor + 24].try_into().unwrap()) as usize;
            cursor += 24;
            if cursor + name_len > meta_bytes.len() {
                return Err(format!("truncated function name in record {idx}"));
            }
            let name = std::str::from_utf8(&meta_bytes[cursor..cursor + name_len])
                .map_err(|e| format!("invalid UTF-8 function name in record {idx}: {e}"))?
                .to_string();
            cursor += name_len;

            let start = counter_offset as usize;
            let end = start
                .checked_add(num_counters as usize)
                .ok_or_else(|| format!("counter slice overflow in `{name}`"))?;
            if end > total_counters {
                return Err(format!(
                    "counter range {start}..{end} out of bounds (total {total_counters}) for `{name}`"
                ));
            }
            // Fast monotonic non-overlap check; falls back to sorting only when
            // counter offsets are out of order. Empty ranges may share an offset.
            if start < end && in_order {
                if start >= last_end {
                    last_end = end;
                } else {
                    in_order = false;
                }
            }
            records.push(FuncMetaRecord {
                name,
                cfg_hash,
                num_blocks,
                num_counters,
                counter_offset,
            });
        }
        if cursor != meta_bytes.len() {
            return Err(format!(
                "trailing metadata bytes ({} unread bytes)",
                meta_bytes.len() - cursor
            ));
        }
        if !in_order {
            let mut intervals: Vec<(usize, usize, usize)> = records
                .iter()
                .enumerate()
                .filter_map(|(i, r)| {
                    let s = r.counter_offset as usize;
                    let e = s + r.num_counters as usize;
                    (s < e).then_some((s, e, i))
                })
                .collect();
            intervals.sort_unstable_by_key(|&(s, _, _)| s);
            for w in intervals.windows(2) {
                if w[0].1 > w[1].0 {
                    let (s, e, idx) = w[1];
                    return Err(format!(
                        "counter range {s}..{e} for `{}` overlaps another function",
                        records[idx].name
                    ));
                }
            }
        }
        Ok(records)
    }

    /// Parses and integrity-checks a `.fprof` binary blob into raw function records
    /// without constructing an intermediate map or computing a content hash.
    fn parse_records(bytes: &[u8]) -> Result<Vec<FuncProfile>, String> {
        let (num_funcs, total_counters, _, meta_bytes, counters_raw, _) =
            Self::validate_blob(bytes, None)?;
        let meta = Self::parse_meta_records(meta_bytes, num_funcs, total_counters)?;
        let mut all_counters = Vec::with_capacity(total_counters);
        for &chunk in counters_raw.as_chunks::<8>().0 {
            all_counters.push(u64::from_le_bytes(chunk));
        }
        let mut records = Vec::with_capacity(meta.len());
        for r in meta {
            let start = r.counter_offset as usize;
            let end = start + r.num_counters as usize;
            records.push(FuncProfile {
                name: r.name,
                cfg_hash: r.cfg_hash,
                num_blocks: r.num_blocks,
                num_counters: r.num_counters,
                counters: all_counters[start..end].to_vec(),
            });
        }
        Ok(records)
    }

    /// Parses and integrity-checks a `.fprof` binary blob.
    pub fn read_bytes(bytes: &[u8]) -> Result<Self, String> {
        let records = Self::parse_records(bytes)?;
        let mut profile = PgoProfile {
            entries: FxHashMap::with_capacity_and_hasher(records.len(), Default::default()),
            files_loaded: 1,
            ..Default::default()
        };
        for record in records {
            profile.insert_or_merge(record);
        }
        profile.finalize();
        Ok(profile)
    }

    /// Loads a single `.fprof` file, or recursively finds and merges all `*.fprof`
    /// files in a directory. Truncated or corrupt files in a directory are ignored
    /// with a warning to stderr rather than failing the build.
    pub fn load(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("cannot read PGO profile `{}`: {e}", path.display()))?;
        if meta.is_file() {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("cannot read PGO profile `{}`: {e}", path.display()))?;
            return Self::read_bytes(&bytes)
                .map_err(|e| format!("invalid PGO profile `{}`: {e}", path.display()));
        }
        if !meta.is_dir() {
            return Err(format!("PGO profile path `{}` is neither a file nor a directory", path.display()));
        }
        let mut files = Vec::new();
        collect_fprof_files(path, &mut files)?;
        files.sort();
        dedupe_profile_files(&mut files);
        let mut merged = PgoProfile::new();
        // Fast-path state per distinct metadata table (up to 8 CGUs/binaries):
        // subsequent files from the same instrumented CGU share exact metadata
        // bytes, so we sum their raw counter arrays directly without re-parsing
        // metadata or probing the hash map per function (even when a small CGU
        // file sorts before a large CGU file).
        const MAX_FAST_GROUPS: usize = 8;
        struct FastGroup {
            num_funcs: usize,
            total_counters: usize,
            meta_crc: u32,
            meta_bytes: Vec<u8>,
            records: Vec<FuncMetaRecord>,
            counters: Vec<u64>,
        }
        let mut groups: Vec<FastGroup> = Vec::new();
        for file in files {
            match std::fs::read(&file) {
                Ok(bytes) => {
                    let cand_idx = if bytes.len() >= FPROF_HEADER_SIZE {
                        let nf = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
                        let tc = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                        let mc = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
                        groups.iter().position(|g| {
                            g.num_funcs == nf && g.total_counters == tc && g.meta_crc == mc
                        })
                    } else {
                        None
                    };
                    let known = cand_idx.map(|i| {
                        let g = &groups[i];
                        (g.num_funcs, g.total_counters, g.meta_crc, g.meta_bytes.as_slice())
                    });
                    match Self::validate_blob(&bytes, known) {
                        Ok((num_funcs, total_counters, meta_crc, meta_bytes, counters_raw, matched)) => {
                            if matched {
                                let g = &mut groups[cand_idx.unwrap()];
                                for (dst, &chunk) in g.counters.iter_mut().zip(counters_raw.as_chunks::<8>().0) {
                                    *dst = dst.saturating_add(u64::from_le_bytes(chunk));
                                }
                                merged.files_loaded += 1;
                            } else if groups.len() < MAX_FAST_GROUPS {
                                match Self::parse_meta_records(meta_bytes, num_funcs, total_counters) {
                                    Ok(records) => {
                                        let mut counters = Vec::with_capacity(total_counters);
                                        for &chunk in counters_raw.as_chunks::<8>().0 {
                                            counters.push(u64::from_le_bytes(chunk));
                                        }
                                        groups.push(FastGroup {
                                            num_funcs,
                                            total_counters,
                                            meta_crc,
                                            meta_bytes: meta_bytes.to_vec(),
                                            records,
                                            counters,
                                        });
                                        merged.files_loaded += 1;
                                    }
                                    Err(err) => {
                                        eprintln!("[forge] pgo: ignoring corrupt/truncated profile `{}`: {err}", file.display());
                                        merged.files_ignored += 1;
                                    }
                                }
                            } else {
                                match Self::parse_meta_records(meta_bytes, num_funcs, total_counters) {
                                    Ok(meta_records) => {
                                        let mut all_counters = Vec::with_capacity(total_counters);
                                        for &chunk in counters_raw.as_chunks::<8>().0 {
                                            all_counters.push(u64::from_le_bytes(chunk));
                                        }
                                        if merged.entries.capacity() < meta_records.len() {
                                            merged.entries.reserve(meta_records.len() - merged.entries.len());
                                        }
                                        for r in meta_records {
                                            let start = r.counter_offset as usize;
                                            let end = start + r.num_counters as usize;
                                            merged.insert_or_merge(FuncProfile {
                                                name: r.name,
                                                cfg_hash: r.cfg_hash,
                                                num_blocks: r.num_blocks,
                                                num_counters: r.num_counters,
                                                counters: all_counters[start..end].to_vec(),
                                            });
                                        }
                                        merged.files_loaded += 1;
                                    }
                                    Err(err) => {
                                        eprintln!("[forge] pgo: ignoring corrupt/truncated profile `{}`: {err}", file.display());
                                        merged.files_ignored += 1;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("[forge] pgo: ignoring corrupt/truncated profile `{}`: {err}", file.display());
                            merged.files_ignored += 1;
                        }
                    }
                }
                Err(err) => {
                    eprintln!("[forge] pgo: ignoring unreadable profile `{}`: {err}", file.display());
                    merged.files_ignored += 1;
                }
            }
        }
        let total_group_fns: usize = groups.iter().map(|g| g.records.len()).sum();
        if merged.entries.capacity() < total_group_fns {
            merged.entries.reserve(total_group_fns.saturating_sub(merged.entries.len()));
        }
        for g in groups {
            for r in g.records {
                let start = r.counter_offset as usize;
                let end = start + r.num_counters as usize;
                merged.insert_or_merge(FuncProfile {
                    name: r.name,
                    cfg_hash: r.cfg_hash,
                    num_blocks: r.num_blocks,
                    num_counters: r.num_counters,
                    counters: g.counters[start..end].to_vec(),
                });
            }
        }
        merged.finalize();
        Ok(merged)
    }
}

/// Drops the second and later names of one profile file. A file reachable
/// through a symlink or a hard link has several directory entries but one set
/// of counters: merging it once per name multiplies every counter and skews
/// the hot/cold decisions FORGE_PGO_USE makes. `files` is sorted first, so the
/// surviving name is deterministic.
fn dedupe_profile_files(files: &mut Vec<PathBuf>) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut seen = FxHashSet::default();
        files.retain(|path| match std::fs::metadata(path) {
            Ok(meta) => seen.insert((meta.dev(), meta.ino())),
            // Keep it: `load` reports it as unreadable and counts it ignored.
            Err(_) => true,
        });
    }
    #[cfg(not(unix))]
    {
        // Without a portable file identity, resolve the links instead: a
        // symlinked profile still loads once (hard links load once per name).
        let mut seen = FxHashSet::default();
        files.retain(|path| match std::fs::canonicalize(path) {
            Ok(real) => seen.insert(real),
            Err(_) => true,
        });
    }
}

fn collect_fprof_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot list PGO profile directory `{}`: {e}", dir.display()))?;
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[forge] pgo: ignoring unreadable entry in `{}`: {e}", dir.display());
                continue;
            }
        };
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        if name.starts_with(".tmp-") {
            continue;
        }
        // Recurse into real directories only: following a directory symlink can
        // read one profile file twice (inflating every counter) or never end on a
        // symlink cycle. `scripts/release/merge-fprof.py` skips them too.
        let is_dir = path.is_dir();
        if is_dir && !entry.file_type().is_ok_and(|t| t.is_symlink()) {
            collect_fprof_files(&path, out)?;
        } else if !is_dir && path.extension().is_some_and(|ext| ext == "fprof") {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse_module;

    #[test]
    fn fprof_roundtrip_and_corruption_detection() {
        let p = PgoProfile::from_entries(vec![
            FuncProfile {
                name: "hot_fn".into(),
                cfg_hash: 0x1122_3344_5566_7788,
                num_blocks: 4,
                num_counters: 2,
                counters: vec![100, 42],
            },
            FuncProfile {
                name: "cold_fn".into(),
                cfg_hash: 0x99aa_bbcc_ddee_ff00,
                num_blocks: 1,
                num_counters: 1,
                counters: vec![0],
            },
        ]);
        let bytes = p.write_bytes();
        let decoded = PgoProfile::read_bytes(&bytes).expect("valid profile should decode");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded.get("hot_fn", 0x1122_3344_5566_7788).unwrap().counters, vec![100, 42]);
        assert_eq!(decoded.get("cold_fn", 0x99aa_bbcc_ddee_ff00).unwrap().counters, vec![0]);
        assert_eq!(decoded.content_hash(), p.content_hash());

        // Truncated file is rejected.
        assert!(PgoProfile::read_bytes(&bytes[..bytes.len() - 1]).is_err());
        // A header claiming more records than the metadata can hold is
        // rejected without allocating for the claimed count.
        let mut bad_count = bytes.clone();
        bad_count[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(PgoProfile::read_bytes(&bad_count).is_err());
        // Flipped metadata byte is rejected via CRC32.
        let mut bad_meta = bytes.clone();
        bad_meta[FPROF_HEADER_SIZE] ^= 0x01;
        assert!(PgoProfile::read_bytes(&bad_meta).is_err());
        // Flipped counter byte is rejected via counter checksum.
        let mut bad_cnt = bytes.clone();
        let cnt_idx = bytes.len() - FPROF_TRAILER_SIZE - 1;
        bad_cnt[cnt_idx] ^= 0x80;
        assert!(PgoProfile::read_bytes(&bad_cnt).is_err());
    }

    #[test]
    fn directory_merge_sums_saturating_and_ignores_corrupt() {
        let dir = std::env::temp_dir().join(format!("forge-fprof-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        let p1 = PgoProfile::from_entries(vec![FuncProfile {
            name: "f".into(),
            cfg_hash: 0xdeadbeef,
            num_blocks: 2,
            num_counters: 2,
            counters: vec![u64::MAX - 5, 10],
        }]);
        let p2 = PgoProfile::from_entries(vec![FuncProfile {
            name: "f".into(),
            cfg_hash: 0xdeadbeef,
            num_blocks: 2,
            num_counters: 2,
            counters: vec![20, 32],
        }]);
        std::fs::write(dir.join("a.fprof"), p1.write_bytes()).unwrap();
        std::fs::write(sub.join("b.fprof"), p2.write_bytes()).unwrap();
        std::fs::write(dir.join("corrupt.fprof"), b"FGPR\x01\x00\x00\x00truncated").unwrap();
        std::fs::write(dir.join(".tmp-inflight.fprof"), b"partial").unwrap();

        let merged = PgoProfile::load(&dir).expect("directory merge should succeed");
        assert_eq!(merged.files_loaded(), 2);
        assert_eq!(merged.files_ignored(), 1);
        let entry = merged.get("f", 0xdeadbeef).unwrap();
        assert_eq!(entry.counters, vec![u64::MAX, 42]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn directory_load_does_not_double_count_a_file_with_several_names() {
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("forge-fprof-file-alias-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = PgoProfile::from_entries(vec![FuncProfile {
            name: "f".into(),
            cfg_hash: 0xfeed,
            num_blocks: 1,
            num_counters: 1,
            counters: vec![7],
        }]);
        std::fs::write(dir.join("a.fprof"), p.write_bytes()).unwrap();
        // One file, three names: a hard link and a symlink to it.
        std::fs::hard_link(dir.join("a.fprof"), dir.join("b.fprof")).unwrap();
        symlink(dir.join("a.fprof"), dir.join("c.fprof")).unwrap();

        let merged = PgoProfile::load(&dir).expect("directory load should succeed");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(
            merged.files_loaded(),
            1,
            "one file under three names must be loaded once"
        );
        assert_eq!(merged.files_ignored(), 0);
        assert_eq!(merged.get("f", 0xfeed).unwrap().counters, vec![7]);
    }

    #[cfg(unix)]
    #[test]
    fn directory_load_does_not_double_count_symlinked_alias() {
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("forge-fprof-symlink-alias-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let real = dir.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let p = PgoProfile::from_entries(vec![FuncProfile {
            name: "f".into(),
            cfg_hash: 0xfeed,
            num_blocks: 1,
            num_counters: 1,
            counters: vec![7],
        }]);
        std::fs::write(real.join("a.fprof"), p.write_bytes()).unwrap();
        // A symlinked alias to the same directory must not load the profile twice.
        symlink(&real, dir.join("alias")).unwrap();

        let merged = PgoProfile::load(&dir).expect("directory load should succeed");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(merged.files_loaded(), 1);
        assert_eq!(merged.get("f", 0xfeed).unwrap().counters, vec![7]);
    }

    #[cfg(unix)]
    #[test]
    fn directory_load_terminates_on_symlink_cycle() {
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("forge-fprof-symlink-cycle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let real = dir.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let p = PgoProfile::from_entries(vec![FuncProfile {
            name: "f".into(),
            cfg_hash: 0xfeed,
            num_blocks: 1,
            num_counters: 1,
            counters: vec![7],
        }]);
        std::fs::write(real.join("a.fprof"), p.write_bytes()).unwrap();
        // Following this directory symlink would recurse forever.
        symlink(&dir, real.join("loop")).unwrap();

        let merged = PgoProfile::load(&dir).expect("directory load should terminate");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(merged.files_loaded(), 1);
    }

    #[test]
    fn cfg_hash_changes_on_cfg_modification() {
        let m1 = parse_module(
            r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  brif v0, block1, block2
block1:
  v1 = iconst.i32 1
  return v1
block2:
  v2 = iconst.i32 2
  return v2
}
"#,
        )
        .unwrap();
        let m2 = parse_module(
            r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  brif v0, block1, block2
block1:
  jump block2
block2:
  v2 = iconst.i32 2
  return v2
}
"#,
        )
        .unwrap();
        let mut m1 = m1;
        let h1 = cfg_hash(m1.defined_funcs().next().unwrap().1);
        let h2 = cfg_hash(m2.defined_funcs().next().unwrap().1);
        assert_ne!(h1, h2);

        // Flipping a reachable block's `cold` flag must also change `cfg_hash`.
        let f1 = m1.bodies.iter_mut().flatten().next().unwrap();
        let b1 = f1.layout[1];
        f1.blocks[b1.index()].cold = true;
        let h1_cold = cfg_hash(f1);
        assert_ne!(h1, h1_cold);
    }

    /// Assembles a raw `.fprof` blob from metadata records and a counter array.
    fn raw_profile(records: &[FuncMetaRecord], counters: &[u64]) -> Vec<u8> {
        let mut out = build_meta_blob(records, counters.len() as u32);
        for &c in counters {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&fnv1a_u64_slice(counters).to_le_bytes());
        out.extend_from_slice(&FPROF_TRAILER_MAGIC.to_le_bytes());
        out
    }

    fn meta(name: &str, cfg_hash: u64, num_counters: u32, counter_offset: u32) -> FuncMetaRecord {
        FuncMetaRecord {
            name: name.into(),
            cfg_hash,
            num_blocks: 1,
            num_counters,
            counter_offset,
        }
    }

    #[test]
    fn overlapping_counter_ranges_are_rejected() {
        // Disjoint ranges are what every writer emits; a hole is harmless.
        let ok = raw_profile(&[meta("a", 1, 2, 0), meta("b", 2, 1, 3)], &[10, 20, 30, 40]);
        let p = PgoProfile::read_bytes(&ok).unwrap();
        assert_eq!(p.get("a", 1).unwrap().counters, [10, 20]);
        assert_eq!(p.get("b", 2).unwrap().counters, [40]);

        // Empty ranges may share an offset: `write_bytes` emits one per
        // function that has no counters.
        let empty = raw_profile(&[meta("e1", 3, 0, 1), meta("e2", 4, 0, 1)], &[7, 8]);
        PgoProfile::read_bytes(&empty).unwrap();

        // Two records over the same counters would each own them: merging
        // adds one function's counts into the other, and a file with many
        // records could make the parser copy the whole array per record.
        let overlap = raw_profile(&[meta("a", 1, 2, 0), meta("b", 2, 2, 1)], &[10, 20, 30]);
        let err = PgoProfile::read_bytes(&overlap).unwrap_err();
        assert!(err.contains("overlaps"), "{err}");
        // Contained, with the later record first in the table.
        let contained = raw_profile(&[meta("a", 1, 1, 1), meta("b", 2, 3, 0)], &[10, 20, 30]);
        assert!(PgoProfile::read_bytes(&contained).is_err());
    }

    #[test]
    fn multi_file_identical_metadata_fast_merge_matches_full_parse() {
        let dir = std::env::temp_dir().join(format!("forge-fprof-fast-merge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mk = |c1: [u64; 3], c2: [u64; 2], c3: [u64; 1]| {
            PgoProfile::from_entries(vec![
                FuncProfile {
                    name: "alpha".into(),
                    cfg_hash: 0xaaaa,
                    num_blocks: 4,
                    num_counters: 3,
                    counters: c1.to_vec(),
                },
                FuncProfile {
                    name: "beta".into(),
                    cfg_hash: 0xbbbb,
                    num_blocks: 2,
                    num_counters: 2,
                    counters: c2.to_vec(),
                },
                FuncProfile {
                    name: "gamma".into(),
                    cfg_hash: 0xcccc,
                    num_blocks: 1,
                    num_counters: 1,
                    counters: c3.to_vec(),
                },
            ])
        };

        let p1 = mk([u64::MAX - 10, 5, 0], [100, 200], [1]);
        let p2 = mk([25, 7, 3], [50, u64::MAX - 100], [2]);
        let p3 = mk([1, 2, 4], [1, 500], [3]);
        // Also include one file with a different metadata layout to test mixed merging.
        let p_other = PgoProfile::from_entries(vec![
            FuncProfile {
                name: "beta".into(),
                cfg_hash: 0xbbbb,
                num_blocks: 2,
                num_counters: 2,
                counters: vec![9, 1],
            },
            FuncProfile {
                name: "delta".into(),
                cfg_hash: 0xdddd,
                num_blocks: 1,
                num_counters: 1,
                counters: vec![42],
            },
        ]);

        // Place a different-metadata file FIRST alphabetically so multi-group
        // fast-path must match the second CGU's subsequent files as well.
        let blobs = [p_other.write_bytes(), p1.write_bytes(), p2.write_bytes(), p3.write_bytes()];
        for (i, b) in blobs.iter().enumerate() {
            std::fs::write(dir.join(format!("run_{i}.fprof")), b).unwrap();
        }
        // Corrupt counter byte on an otherwise identical-metadata file must be rejected.
        let mut corrupt_cnt = blobs[0].clone();
        let idx = corrupt_cnt.len() - FPROF_TRAILER_SIZE - 1;
        corrupt_cnt[idx] ^= 0x01;
        std::fs::write(dir.join("run_corrupt.fprof"), &corrupt_cnt).unwrap();

        let fast_merged = PgoProfile::load(&dir).expect("fast merge should succeed");
        let _ = std::fs::remove_dir_all(&dir);

        // Build reference via full individual parse + merge_from.
        let mut ref_merged = PgoProfile::new();
        for b in &blobs {
            ref_merged.merge_from(PgoProfile::read_bytes(b).unwrap());
        }
        ref_merged.finalize();

        assert_eq!(fast_merged.files_loaded(), 4);
        assert_eq!(fast_merged.files_ignored(), 1);
        assert_eq!(fast_merged.len(), ref_merged.len());
        assert_eq!(fast_merged.content_hash(), ref_merged.content_hash());
        for f in ref_merged.iter() {
            assert_eq!(
                fast_merged.get(&f.name, f.cfg_hash).unwrap().counters,
                f.counters,
                "counter mismatch for {}",
                f.name
            );
        }
    }
}
