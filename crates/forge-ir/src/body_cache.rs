//! Snapshots of per-function whole-program work. Each caller provides the
//! phase-specific inputs after inlining or before machine code generation.
//! The body key also covers SSA numbering, layout and unused table entries.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

use crate::{FuncId, Function, InstData, Module, ModuleDecls, Symbol};
use bincode::Options;
use rustc_hash::{FxHashMap, FxHashSet};

/// Configuration for a [`with_body_cache_opts`] scope.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BodyCacheOptions {
    /// Allow caching modules whose `decls.whole_program` is `false`
    /// (for example per-CGU O1+ compiles).
    pub allow_non_whole_program: bool,
    /// Allow caching modules with debug info (`decls.debug.is_some()`).
    /// Per-function debug variable slots are hashed into each body key.
    pub allow_debug: bool,
    /// Minimum number of defined functions required before opening a snapshot.
    pub min_funcs: usize,
    /// Minimum IR instruction count in a function before computing its key.
    pub min_insts: usize,
}

impl Default for BodyCacheOptions {
    fn default() -> Self {
        Self {
            allow_non_whole_program: false,
            allow_debug: false,
            min_funcs: 512,
            min_insts: 32,
        }
    }
}

/// Hit and miss counts for one cached phase (`early`, `bodies`, or `codegen`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseStats {
    pub hits: usize,
    pub misses: usize,
}

impl PhaseStats {
    pub fn total(self) -> usize {
        self.hits + self.misses
    }
}

/// Per-phase hit/miss counts recorded during a [`with_body_cache_opts`] scope.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BodyCacheStats {
    pub early: PhaseStats,
    pub bodies: PhaseStats,
    pub codegen: PhaseStats,
}

impl BodyCacheStats {
    pub fn any_activity(self) -> bool {
        self.early.total() > 0 || self.bodies.total() > 0 || self.codegen.total() > 0
    }
}

#[derive(Default)]
struct PhaseCounters {
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl PhaseCounters {
    fn snapshot(&self) -> PhaseStats {
        PhaseStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

#[derive(Default)]
struct ScopeCounters {
    early: PhaseCounters,
    bodies: PhaseCounters,
    codegen: PhaseCounters,
}

impl ScopeCounters {
    fn for_ext(&self, ext: &str) -> Option<&PhaseCounters> {
        match ext {
            "early" => Some(&self.early),
            "bodies" => Some(&self.bodies),
            "codegen" => Some(&self.codegen),
            _ => None,
        }
    }

    fn snapshot(&self) -> BodyCacheStats {
        BodyCacheStats {
            early: self.early.snapshot(),
            bodies: self.bodies.snapshot(),
            codegen: self.codegen.snapshot(),
        }
    }
}

struct Scope {
    path: PathBuf,
    opts: BodyCacheOptions,
    counters: Arc<ScopeCounters>,
    prefetched: FxHashMap<String, JoinHandle<Option<FxHashMap<FuncId, Entry>>>>,
    pending_publishes: FxHashMap<String, JoinHandle<()>>,
}

impl Scope {
    fn new(path: PathBuf, opts: BodyCacheOptions, counters: Arc<ScopeCounters>) -> Self {
        let mut prefetched = FxHashMap::default();
        // Prefetch existing phase snapshots in the background while earlier
        // phases run so edit builds do not stall on disk I/O + LZ4 + bincode.
        for ext in ["early", "bodies", "codegen"] {
            let p = path.with_extension(ext);
            if p.is_file()
                && let Ok(handle) = std::thread::Builder::new()
                    .name(format!("forge-cache-read-{ext}"))
                    .spawn(move || read_snapshot(&p))
            {
                prefetched.insert(ext.to_string(), handle);
            }
        }
        Self {
            path,
            opts,
            counters,
            prefetched,
            pending_publishes: FxHashMap::default(),
        }
    }

    fn finish(self) {
        for (_, h) in self.prefetched {
            let _ = h.join();
        }
        for (_, h) in self.pending_publishes {
            let _ = h.join();
        }
    }
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

/// The rustc driver supplies a store generation for this compiler, target,
/// crate and set of dependency modules. Other optimizer callers run normally.
pub fn with_body_cache<R>(path: Option<PathBuf>, f: impl FnOnce() -> R) -> R {
    with_body_cache_opts(path, BodyCacheOptions::default(), f).0
}

/// Like [`with_body_cache`], with explicit [`BodyCacheOptions`] and per-phase
/// hit/miss statistics returned once all background snapshot writes complete.
pub fn with_body_cache_opts<R>(
    path: Option<PathBuf>,
    opts: BodyCacheOptions,
    f: impl FnOnce() -> R,
) -> (R, BodyCacheStats) {
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(current) = SCOPE.replace(self.0.take()) {
                current.finish();
            }
        }
    }
    let counters = Arc::new(ScopeCounters::default());
    let next = path.map(|p| Scope::new(p, opts, Arc::clone(&counters)));
    let restore = Restore(SCOPE.replace(next));
    let out = f();
    drop(restore);
    (out, counters.snapshot())
}

type Digest = [u8; 32];
#[derive(serde::Serialize, serde::Deserialize)]
struct Entry {
    key: Digest,
    #[serde(with = "serde_bytes")]
    body: Vec<u8>,
}
const MAX_BYTES: u64 = 256 << 20;
// 0xff is reserved by bincode's variable-length integer encoding, so no
// legacy snapshot (which starts with a map length) has this prefix.
const PACKED: &[u8] = b"\xffLZ4";

#[derive(Default)]
struct Changes {
    bytes: usize,
    entries: BTreeMap<FuncId, Entry>,
    // Keep the same prefix of function IDs regardless of worker completion order.
    cutoff: Option<FuncId>,
}

impl Changes {
    fn insert(&mut self, id: FuncId, entry: Entry, budget: usize) {
        // Upper bounds for bincode's u32 ID, digest and byte-string length.
        let cost = |e: &Entry| 5 + 32 + 9 + e.body.len();
        if self.cutoff.is_some_and(|first| id >= first) || cost(&entry) > budget {
            return;
        }
        self.bytes += cost(&entry);
        if let Some(old) = self.entries.insert(id, entry) {
            self.bytes -= cost(&old);
        }
        while self.bytes > budget {
            let (evicted, old) = self.entries.pop_last().unwrap();
            self.cutoff = Some(evicted);
            self.bytes -= cost(&old);
        }
    }
}

// Reserve the map length in the serialized snapshot.
const ENTRY_BUDGET: usize = MAX_BYTES as usize - 9;

pub struct FunctionCache {
    path: PathBuf,
    extension: String,
    min_insts: usize,
    counters: Arc<ScopeCounters>,
    phase_hits: AtomicUsize,
    common: blake3::Hasher,
    /// Lazily computed per-`DataId` hashes (only referenced data decls are hashed).
    data: Vec<OnceLock<Digest>>,
    previous: FxHashMap<FuncId, Entry>,
    changed: Mutex<Changes>,
}

fn hash_value(value: &impl serde::Serialize) -> Digest {
    use std::io::{BufWriter, Write};
    let mut digest = blake3::Hasher::new();
    let mut writer = BufWriter::with_capacity(4096, &mut digest);
    bincode::DefaultOptions::new()
        .serialize_into(&mut writer, value)
        .expect("in-memory IR serialization");
    writer.flush().expect("blake3 flush");
    drop(writer);
    *digest.finalize().as_bytes()
}

fn hash_data_decl(d: &crate::DataDecl) -> Digest {
    if d.kind == crate::DataKind::Zeroed {
        let crate::DataDecl {
            name,
            linkage,
            kind: _,
            align,
            bytes,
            relocs,
            used,
            compiler_used,
            section,
        } = d;
        // Zero-initialized data ignores contents except length; hash the length
        // tag without allocating a full scratch copy of `bytes`.
        return hash_value(&(
            "forge-zeroed-data-v1",
            name,
            *linkage,
            *align,
            bytes.len() as u64,
            relocs,
            section.as_deref(),
            *used,
            *compiler_used,
        ));
    }
    let mut buf = Vec::with_capacity(32 + d.name.len() + d.bytes.len() + d.relocs.len() * 20);
    let mut w = crate::wire::Writer::new(&mut buf);
    crate::wire::write_data_decl(&mut w, d);
    *blake3::hash(&buf).as_bytes()
}

fn hash_function_with(f: &Function, buf: &mut Vec<u8>) -> Digest {
    buf.clear();
    let mut w = crate::wire::Writer::new(buf);
    crate::wire::write_function(&mut w, f, true);
    let digest = *blake3::hash(buf).as_bytes();
    trim_hash_buffer(buf);
    digest
}

fn trim_hash_buffer(buf: &mut Vec<u8>) {
    if buf.capacity() > (4 << 20) {
        buf.clear();
        buf.shrink_to(64 << 10);
    }
}

#[derive(Default)]
struct KeyScratch {
    buf: Vec<u8>,
    seen: FxHashSet<crate::DataId>,
    work: Vec<crate::DataId>,
}

struct RetainScratch<'a>(&'a mut KeyScratch);

impl Drop for RetainScratch<'_> {
    fn drop(&mut self) {
        const MAX_RETAINED_IDS: usize = 64 << 10;
        let scratch = &mut *self.0;
        trim_hash_buffer(&mut scratch.buf);
        if scratch.seen.capacity() > MAX_RETAINED_IDS {
            scratch.seen = FxHashSet::default();
        }
        if scratch.work.capacity() > MAX_RETAINED_IDS {
            scratch.work = Vec::new();
        }
    }
}

thread_local! {
    static KEY_SCRATCH: RefCell<KeyScratch> = RefCell::new(KeyScratch::default());
}

/// Fingerprint the original IR, including SSA numbering and unused entries
/// that the text printer can omit. Parallelizes per-function hashing for
/// large modules while remaining independent of thread count.
pub fn module_digest(module: &Module, context: impl serde::Serialize) -> Option<[u8; 32]> {
    let mut digest = blake3::Hasher::new();
    digest.update(b"forge-module-digest-v2");
    let ctx_bytes = bincode::DefaultOptions::new().with_fixint_encoding().serialize(&context).ok()?;
    digest.update(&(ctx_bytes.len() as u64).to_le_bytes());
    digest.update(&ctx_bytes);

    let defined: Vec<(usize, &Function)> = module
        .bodies
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.as_ref().map(|f| (i, f)))
        .collect();
    if defined.len() >= 64 && crate::threads::limit() > 1 {
        const CHUNK: usize = 32;
        let chunks: Vec<&[(usize, &Function)]> = defined.chunks(CHUNK).collect();
        let num_chunks = chunks.len();
        let slots: Vec<Mutex<Vec<(usize, Digest)>>> =
            (0..num_chunks).map(|_| Mutex::new(Vec::new())).collect();
        let decls_slot: Mutex<Option<Vec<u8>>> = Mutex::new(None);
        // Task 0 encodes `module.decls` concurrently with body hashing chunks.
        let total_tasks = num_chunks + 1;
        let next = AtomicUsize::new(0);
        crate::threads::run(total_tasks, || {
            let mut buf = Vec::with_capacity(8192);
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= total_tasks {
                    break;
                }
                if k == 0 {
                    let mut decls_buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
                    {
                        let mut w = crate::wire::Writer::new(&mut decls_buf);
                        crate::wire::write_module_decls(&mut w, &module.decls);
                    }
                    *decls_slot.lock().unwrap() = Some(decls_buf);
                } else {
                    let idx_chunk = k - 1;
                    let chunk = chunks[idx_chunk];
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(idx, f) in chunk {
                        out.push((idx, hash_function_with(f, &mut buf)));
                    }
                    *slots[idx_chunk].lock().unwrap() = out;
                }
            }
        });
        let decls_buf = decls_slot.into_inner().unwrap().unwrap();
        digest.update(&(decls_buf.len() as u64).to_le_bytes());
        digest.update(&decls_buf);
        drop(decls_buf);

        digest.update(&(module.bodies.len() as u64).to_le_bytes());
        let mut body_digests: Vec<Option<Digest>> = vec![None; module.bodies.len()];
        for slot in slots {
            for (idx, d) in slot.into_inner().unwrap() {
                body_digests[idx] = Some(d);
            }
        }
        for slot in body_digests {
            match slot {
                Some(d) => {
                    digest.update(&[1]);
                    digest.update(&d);
                }
                None => {
                    digest.update(&[0]);
                }
            }
        }
    } else {
        let mut decls_buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
        {
            let mut w = crate::wire::Writer::new(&mut decls_buf);
            crate::wire::write_module_decls(&mut w, &module.decls);
        }
        digest.update(&(decls_buf.len() as u64).to_le_bytes());
        digest.update(&decls_buf);
        drop(decls_buf);

        digest.update(&(module.bodies.len() as u64).to_le_bytes());
        let mut buf = Vec::with_capacity(4096);
        for body in &module.bodies {
            match body {
                Some(f) => {
                    digest.update(&[1]);
                    digest.update(&hash_function_with(f, &mut buf));
                }
                None => {
                    digest.update(&[0]);
                }
            }
        }
    }
    Some(*digest.finalize().as_bytes())
}

impl FunctionCache {
    pub fn open<C: serde::Serialize>(
        module: &Module,
        extension: &str,
        context: impl FnOnce() -> C,
    ) -> Option<Self> {
        let (path, opts, counters, prefetched) = SCOPE.with_borrow_mut(|scope| {
            let scope = scope.as_mut()?;
            // Wait if an earlier publish for this same extension is still running.
            if let Some(h) = scope.pending_publishes.remove(extension) {
                let _ = h.join();
            }
            let prefetched = scope.prefetched.remove(extension);
            Some((
                scope.path.with_extension(extension),
                scope.opts,
                Arc::clone(&scope.counters),
                prefetched,
            ))
        })?;
        struct Prefetch(Option<JoinHandle<Option<FxHashMap<FuncId, Entry>>>>);
        impl Drop for Prefetch {
            fn drop(&mut self) {
                if let Some(h) = self.0.take() {
                    let _ = h.join();
                }
            }
        }
        let mut prefetched = Prefetch(prefetched);
        if (!opts.allow_non_whole_program && !module.decls.whole_program)
            || (!opts.allow_debug && module.decls.debug.is_some())
            || module.defined_funcs().count() < opts.min_funcs
        {
            return None;
        }
        let d = &module.decls;
        // The declaration and summary of every callee, including those an
        // indirect call may resolve to while being optimized.
        let mut common = blake3::Hasher::new();
        common.update(b"forge-fn-cache-v9");
        common.update(path.file_name()?.as_encoded_bytes());
        common.update(&hash_value(&context()));
        let mut common_buf = Vec::with_capacity(64 + d.home.len() * 4 + d.funcs.len() * 64);
        {
            let mut w = crate::wire::Writer::new(&mut common_buf);
            let flags = (d.unwind as u8)
                | ((d.unreachable_traps as u8) << 1)
                | ((d.no_trap_after_noreturn as u8) << 2)
                | ((d.personality.is_some() as u8) << 3)
                | ((d.ptr_32 as u8) << 4)
                | ((d.wasm_simd() as u8) << 5)
                | ((d.commute_float_nans as u8) << 6)
                | ((d.msvc_eh as u8) << 7);
            w.u8(flags);
            // The flags byte above is full. Bit 0: x86-64-specific cost
            // decisions (`tagsplit` in the early pipeline, the vectorizers
            // in the late one, both cached per function). Bit 1: aarch64
            // target (arch-dependent target-feature implications). Bit 2:
            // whole-program visibility mode. Bit 3: no synthesized memory
            // routine calls (`no_builtins`).
            w.u8((d.x86_64 as u8) | ((d.aarch64 as u8) << 1) | ((d.whole_program as u8) << 2) | ((d.no_builtins as u8) << 3));
            if let Some(p) = d.personality {
                w.varu32(p.0);
            }
            // Every wasm feature (`simd128` is also bit 5 of the flags): a
            // body optimized for one set is not another set's.
            w.u8(d.wasm_features.bits());
            w.u32_slice(&d.home);
            w.len(d.funcs.len());
            for f in &d.funcs {
                crate::wire::write_func_decl(&mut w, f);
                w.varu32(f.nocapture);
            }
        }
        common.update(blake3::hash(&common_buf).as_bytes());
        let data = (0..d.datas.len()).map(|_| OnceLock::new()).collect();
        let previous = match prefetched.0.take() {
            Some(h) => h.join().ok().flatten().unwrap_or_default(),
            None => read_snapshot(&path).unwrap_or_default(),
        };
        Some(Self {
            path,
            extension: extension.to_string(),
            min_insts: opts.min_insts,
            counters,
            phase_hits: AtomicUsize::new(0),
            common,
            data,
            previous,
            changed: Default::default(),
        })
    }

    fn note_hit(&self) {
        self.phase_hits.fetch_add(1, Ordering::Relaxed);
        if let Some(c) = self.counters.for_ext(&self.extension) {
            c.hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn note_miss(&self) {
        if let Some(c) = self.counters.for_ext(&self.extension) {
            c.misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn saturating_dec(counter: &AtomicUsize) -> bool {
        let mut cur = counter.load(Ordering::Relaxed);
        while let Some(next) = cur.checked_sub(1) {
            match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
        false
    }

    fn convert_hit_to_miss(&self) {
        if Self::saturating_dec(&self.phase_hits)
            && let Some(c) = self.counters.for_ext(&self.extension)
        {
            Self::saturating_dec(&c.hits);
            c.misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn key(&self, f: &Function, decls: &ModuleDecls) -> Option<Digest> {
        if f.insts.len() < self.min_insts || f.pgo_entry_count.is_some() || !f.pgo_block_counts.is_empty() {
            return None;
        }
        let key = |scratch: &mut KeyScratch| {
            let guard = RetainScratch(scratch);
            let scratch = &mut *guard.0;
            let mut h = self.common.clone();
            h.update(&hash_function_with(f, &mut scratch.buf));
            // Codegen pins debug-variable stack slots and emits `debug_slots`
            // based on `decls.debug.vars` for this function. Hash those exact
            // inputs so debug-variable changes invalidate the cached body/code.
            if let Some(dbg) = decls.debug.as_deref()
                && !dbg.vars.is_empty()
                && let Some(fid) = decls.func_by_name(&f.name)
                && dbg.has_vars_for(fid)
            {
                let mut var_count = 0u64;
                dbg.for_each_var(fid, |_| var_count += 1);
                h.update(&[1]);
                h.update(&var_count.to_le_bytes());
                dbg.for_each_var(fid, |dv| match dv.slot {
                    Some(slot) => {
                        h.update(&[1]);
                        h.update(&slot.to_le_bytes());
                    }
                    None => {
                        h.update(&[0]);
                    }
                });
            } else {
                h.update(&[0]);
            }
            // Late passes can read the data a symbol_addr names, and fold a
            // load of a relocation into a new symbol_addr. Include the entire
            // reachable data graph, even when a particular pass reads less.
            scratch.seen.clear();
            scratch.work.clear();
            for d in &f.insts {
                if let InstData::SymbolAddr {
                    sym: Symbol::Data(id),
                    ..
                }
                | InstData::TlsAddr { data: id } = d
                    && scratch.seen.insert(*id)
                {
                    scratch.work.push(*id);
                }
            }
            while let Some(id) = scratch.work.pop() {
                h.update(&id.0.to_le_bytes());
                // Removed instructions can retain a reference to a stripped
                // trailing data declaration. Such a body is simply uncached.
                let slot = self.data.get(id.index())?;
                let digest = slot.get_or_init(|| hash_data_decl(decls.data(id)));
                h.update(digest);
                for r in &decls.data(id).relocs {
                    if let Symbol::Data(dep) = r.target
                        && scratch.seen.insert(dep)
                    {
                        scratch.work.push(dep);
                    }
                }
            }
            Some(*h.finalize().as_bytes())
        };
        KEY_SCRATCH.try_with(|scratch| key(&mut scratch.borrow_mut()))
            .unwrap_or_else(|_| key(&mut KeyScratch::default()))
    }

    /// Restore a generic bincode-serialized cache payload (e.g. `CompiledFunction`).
    /// For [`Function`] bodies, use [`Self::restore_function`] or
    /// [`Self::restore_with_function`] so fields skipped by `Function`'s legacy
    /// serde layout (`ptr_32`, `stack_protector`, `opt_size`) are preserved.
    pub fn restore<T: serde::de::DeserializeOwned>(&self, id: FuncId, key: Digest) -> Option<T> {
        let Some(saved) = self.previous.get(&id).filter(|s| s.key == key) else {
            self.note_miss();
            return None;
        };
        let mut slice = saved.body.as_slice();
        let Some(value) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_BYTES)
            .deserialize_from(&mut slice)
            .ok()
            .filter(|_| slice.is_empty())
        else {
            self.note_miss();
            return None;
        };
        self.note_hit();
        Some(value)
    }

    /// Record a generic bincode-serialized cache payload (e.g. `CompiledFunction`).
    /// For [`Function`] bodies, use [`Self::record_function`] or
    /// [`Self::record_with_function`].
    pub fn record(&self, id: FuncId, key: Digest, f: &impl serde::Serialize) {
        let mut body = Vec::new();
        if bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .serialize_into(&mut body, f)
            .is_ok()
        {
            self.changed.lock().unwrap().insert(id, Entry { key, body }, ENTRY_BUDGET);
        }
    }

    /// Restore a [`Function`] encoded in the lossless wire format.
    pub fn restore_function(&self, id: FuncId, key: Digest) -> Option<Function> {
        let Some(saved) = self.previous.get(&id).filter(|s| s.key == key) else {
            self.note_miss();
            return None;
        };
        let mut r = crate::wire::Reader::new(&saved.body);
        let Some((mut f, _)) = crate::wire::read_function(&mut r, None)
            .ok()
            .filter(|_| r.is_empty())
        else {
            self.note_miss();
            return None;
        };
        // A body recorded before pool ownership may share lists or tables;
        // the copies draw on what is left of the reader's allocation budget.
        if f.try_unshare_pool_entries(r.allocation_left()).is_err() {
            self.note_miss();
            return None;
        }
        self.note_hit();
        Some(f)
    }

    /// Record a [`Function`] in the lossless wire format (preserving `ptr_32`,
    /// `stack_protector`, `opt_size`, etc.).
    pub fn record_function(&self, id: FuncId, key: Digest, f: &Function) {
        let mut body = Vec::new();
        let mut w = crate::wire::Writer::new(&mut body);
        crate::wire::write_function(&mut w, f, true);
        self.changed.lock().unwrap().insert(id, Entry { key, body }, ENTRY_BUDGET);
    }

    /// Restore `(meta, Function)` encoded as `[u32 meta_len][bincode meta][wire function]`.
    pub fn restore_with_function<M: serde::de::DeserializeOwned>(&self, id: FuncId, key: Digest) -> Option<(M, Function)> {
        let Some(saved) = self.previous.get(&id).filter(|s| s.key == key) else {
            self.note_miss();
            return None;
        };
        let Some((len_bytes, rest)) = saved.body.split_first_chunk::<4>() else {
            self.note_miss();
            return None;
        };
        let meta_len = u32::from_le_bytes(*len_bytes) as usize;
        let Some((meta_bytes, func_bytes)) = rest.split_at_checked(meta_len) else {
            self.note_miss();
            return None;
        };
        let mut slice = meta_bytes;
        let Some(meta) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_BYTES)
            .deserialize_from(&mut slice)
            .ok()
            .filter(|_| slice.is_empty())
        else {
            self.note_miss();
            return None;
        };
        let mut r = crate::wire::Reader::new(func_bytes);
        let Some((mut f, _)) = crate::wire::read_function(&mut r, None)
            .ok()
            .filter(|_| r.is_empty())
        else {
            self.note_miss();
            return None;
        };
        // A body recorded before pool ownership may share lists or tables;
        // the copies draw on what is left of the reader's allocation budget.
        if f.try_unshare_pool_entries(r.allocation_left()).is_err() {
            self.note_miss();
            return None;
        }
        self.note_hit();
        Some((meta, f))
    }

    /// Record `(meta, Function)` as `[u32 meta_len][bincode meta][wire function]`.
    pub fn record_with_function<M: serde::Serialize>(&self, id: FuncId, key: Digest, meta: &M, f: &Function) {
        if self.previous.get(&id).is_some_and(|saved| saved.key == key) {
            // The caller rejected a hit returned by `restore_with_function`
            // (for example, queried callee summaries changed).
            self.convert_hit_to_miss();
        }
        let mut body = vec![0u8; 4];
        if bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .serialize_into(&mut body, meta)
            .is_err()
        {
            return;
        }
        let Ok(meta_len) = u32::try_from(body.len() - 4) else {
            return;
        };
        body[..4].copy_from_slice(&meta_len.to_le_bytes());
        let mut w = crate::wire::Writer::new(&mut body);
        crate::wire::write_function(&mut w, f, true);
        self.changed.lock().unwrap().insert(id, Entry { key, body }, ENTRY_BUDGET);
    }

    pub fn publish(self) {
        let changes = self.changed.into_inner().unwrap();
        // A handful of misses costs less to redo than replacing a large snapshot.
        if changes.entries.len() <= self.previous.len() / 100 && changes.cutoff.is_none() {
            if self.phase_hits.load(Ordering::Relaxed) > 0 {
                let now = std::time::SystemTime::now();
                let _ = std::fs::File::options()
                    .write(true)
                    .open(&self.path)
                    .and_then(|f| f.set_modified(now));
            }
            return;
        }
        let path = self.path;
        let previous = self.previous;
        let extension = self.extension;
        let fallback = SCOPE.with_borrow_mut(|scope| {
            let Some(scope) = scope.as_mut() else {
                return Some((path, changes, previous));
            };
            if let Some(prev) = scope.pending_publishes.remove(&extension) {
                let _ = prev.join();
            }
            match std::thread::Builder::new()
                .name(format!("forge-cache-write-{extension}"))
                .spawn(move || publish_sync(path, changes, previous))
            {
                Ok(handle) => {
                    scope.pending_publishes.insert(extension, handle);
                    None
                }
                Err(_) => None,
            }
        });
        if let Some((path, changes, previous)) = fallback {
            publish_sync(path, changes, previous);
        }
    }
}

fn publish_sync(path: PathBuf, mut changes: Changes, previous: FxHashMap<FuncId, Entry>) {
    use std::io::Write;
    for (id, entry) in previous {
        if !changes.entries.contains_key(&id) {
            changes.insert(id, entry, ENTRY_BUDGET);
        }
    }
    let Ok(bytes) = bincode::DefaultOptions::new()
        .with_limit(MAX_BYTES)
        .serialize(&changes.entries)
    else {
        return;
    };
    drop(changes);
    let Some(dir) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tmp = path.with_extension(format!(
        "tmp{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let save = || -> std::io::Result<()> {
        let mut out = std::fs::File::create_new(&tmp)?;
        let payload = pack_snapshot(bytes);
        out.write_all(blake3::hash(&payload).as_bytes())?;
        out.write_all(&payload)?;
        drop(out);
        std::fs::rename(&tmp, &path)
    };
    if save().is_err() {
        let _ = std::fs::remove_file(tmp);
    }
}

fn pack_snapshot(bytes: Vec<u8>) -> Vec<u8> {
    if bytes.len() < 16 << 10 {
        return bytes;
    }
    let mut packed = Vec::with_capacity(
        PACKED.len() + 4 + lz4_flex::block::get_maximum_output_size(bytes.len()),
    );
    packed.extend_from_slice(PACKED);
    packed.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    let header = packed.len();
    packed.resize(packed.capacity(), 0);
    let Ok(len) = lz4_flex::block::compress_into(&bytes, &mut packed[header..]) else {
        return bytes;
    };
    packed.truncate(header + len);
    if packed.len() < bytes.len() { packed } else { bytes }
}

fn read_snapshot(path: &std::path::Path) -> Option<FxHashMap<FuncId, Entry>> {
    use std::io::Read;
    let file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if !(32..=MAX_BYTES + 32).contains(&len) {
        return None;
    }
    let mut bytes = Vec::with_capacity(len as usize);
    file.take(len).read_to_end(&mut bytes).ok()?;
    let (digest, payload) = bytes.split_at_checked(32)?;
    if digest != blake3::hash(payload).as_bytes() {
        return None;
    }
    if let Some(block) = payload.strip_prefix(PACKED) {
        let (size, data) = lz4_flex::block::uncompressed_size(block).ok()?;
        if size as u64 > MAX_BYTES || size > data.len().saturating_mul(255) {
            return None;
        }
        let decoded = lz4_flex::block::decompress(data, size).ok()?;
        if decoded.len() != size {
            return None;
        }
        drop(bytes);
        bincode::DefaultOptions::new()
            .with_limit(MAX_BYTES)
            .deserialize(&decoded)
            .ok()
    } else {
        bincode::DefaultOptions::new()
            .with_limit(MAX_BYTES)
            .deserialize(payload)
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataKind, DataReloc, Linkage, Signature};

    #[test]
    fn bounded_snapshots_ignore_worker_completion_order() {
        fn snapshot(order: &[u32], budget: usize) -> (Vec<u32>, Vec<u8>) {
            let mut changes = Changes::default();
            for &id in order {
                let body = vec![id as u8; [14, 5, 25, 1][id as usize]];
                changes.insert(FuncId(id), Entry { key: [0; 32], body }, budget);
            }
            let ids = changes.entries.keys().map(|id| id.0).collect();
            let bytes = bincode::DefaultOptions::new().serialize(&changes.entries).unwrap();
            assert!(bytes.len() <= budget + 9);
            (ids, bytes)
        }
        for budget in [130, 1024] {
            let forward = snapshot(&[0, 1, 2, 3], budget);
            assert_eq!(forward.0, if budget == 130 { vec![0, 1] } else { vec![0, 1, 2, 3] });
            assert_eq!(forward, snapshot(&[3, 2, 1, 0], budget));
            assert_eq!(forward, snapshot(&[2, 0, 3, 1], budget));
        }
    }

    #[test]
    fn packed_and_legacy_snapshots_restore_the_same_entry() {
        let dir = std::env::temp_dir().join(format!("forge-packed-snapshot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.early");
        let id = FuncId::new(7);
        let body = vec![42; 128 << 10];
        let mut entries = FxHashMap::default();
        entries.insert(id, Entry { key: [11; 32], body: body.clone() });
        let raw = bincode::DefaultOptions::new().serialize(&entries).unwrap();
        let packed = pack_snapshot(raw.clone());
        assert!(packed.starts_with(PACKED));
        assert!(packed.len() < raw.len() / 2);
        let write = |payload: &[u8]| {
            let digest = blake3::hash(payload);
            std::fs::write(&path, [digest.as_bytes().as_slice(), payload].concat()).unwrap();
        };
        for payload in [&raw, &packed] {
            write(payload);
            assert_eq!(read_snapshot(&path).unwrap()[&id].body, body);
        }
        write(&packed[..packed.len() / 2]);
        assert!(read_snapshot(&path).is_none());
        write(&[PACKED, &u32::MAX.to_le_bytes(), &[0; 8]].concat());
        assert!(read_snapshot(&path).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn snapshot_matches_the_function_and_its_transitive_inputs() {
        let dir =
            std::env::temp_dir().join(format!("forge-body-cache-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.bodies");
        let _ = std::fs::remove_file(&path);
        with_body_cache(Some(path.clone()), || {
            let mut m = Module::new();
            m.decls.whole_program = true;
            for i in 0..512 {
                let name = format!("f{i}");
                let id = m.declare_func(&name, Signature::default(), Linkage::Local);
                m.define_func(id, Function::new(name, Signature::default()));
            }
            let table = m.declare_data("table", Linkage::Local, DataKind::ReadOnly);
            let byte = m.declare_data("byte", Linkage::Local, DataKind::ReadOnly);
            let other = m.declare_data("other", Linkage::Local, DataKind::ReadOnly);
            m.decls.define_data(
                table,
                8,
                vec![0; 8],
                vec![DataReloc {
                    offset: 0,
                    target: Symbol::Data(byte),
                    addend: 0,
                }],
            );
            m.decls.define_data(byte, 1, vec![42], vec![]);
            let id = FuncId::new(0);
            let f = m.bodies[0].as_mut().unwrap();
            f.insts.resize(
                32,
                InstData::SymbolAddr {
                    sym: Symbol::Data(table),
                    offset: 0,
                },
            );
            let snapshot =
                |m: &Module, settings: u32| FunctionCache::open(m, "bodies", || settings).unwrap();
            let key = |c: &FunctionCache, m: &Module| c.key(m.body(id).unwrap(), &m.decls).unwrap();
            let c = snapshot(&m, 3);
            let original = key(&c, &m);
            c.record_function(id, original, m.body(id).unwrap());
            c.publish();

            let c = snapshot(&m, 3);
            let restored = c.restore_function(id, original).unwrap();
            assert_eq!(hash_value(&restored), hash_value(m.body(id).unwrap()));
            m.decls.define_data(other, 1, vec![17], vec![]);
            assert_eq!(original, key(&snapshot(&m, 3), &m));
            m.decls.datas[byte.index()].bytes[0] += 1;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.decls.datas[byte.index()].bytes[0] -= 1;
            assert_ne!(original, key(&snapshot(&m, 2), &m));
            m.decls.funcs[1].nounwind = true;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.decls.funcs[1].nounwind = false;
            m.decls.funcs[1].nocapture = 1;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.decls.funcs[1].nocapture = 0;
            m.bodies[0].as_mut().unwrap().opt_cap = 1;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_cap = 0;
            m.bodies[0].as_mut().unwrap().opt_size = crate::OptSize::Size;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_size = crate::OptSize::None;
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[0] ^= 1;
            std::fs::write(&path, &bytes).unwrap();
            assert!(snapshot(&m, 3).restore_function(id, original).is_none());
            std::fs::write(&path, &bytes[..12]).unwrap();
            assert!(read_snapshot(&path).is_none());
            let invalid = crate::DataId::new(m.decls.datas.len());
            m.bodies[0]
                .as_mut()
                .unwrap()
                .insts
                .push(InstData::TlsAddr { data: invalid });
            assert!(snapshot(&m, 3).key(m.body(id).unwrap(), &m.decls).is_none());
            m.decls.debug = Some(Default::default());
            assert!(FunctionCache::open(&m, "bodies", || 3).is_none());
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn async_publish_and_prefetch_roundtrip_across_scopes() {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-async-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("unit.bodies");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("early"));
        let _ = std::fs::remove_file(path.with_extension("codegen"));

        let mut m = Module::new();
        m.decls.whole_program = true;
        for i in 0..512 {
            let name = format!("f{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Local);
            m.define_func(id, Function::new(name, Signature::default()));
        }
        let id = FuncId::new(0);
        m.bodies[0].as_mut().unwrap().insts.resize(32, InstData::Trap { code: crate::TrapCode(1) });

        let mut keys = [Digest::default(); 3];
        with_body_cache(Some(path.clone()), || {
            for (i, ext) in ["early", "bodies", "codegen"].iter().enumerate() {
                let c = FunctionCache::open(&m, ext, || i as u8).unwrap();
                let k = c.key(m.body(id).unwrap(), &m.decls).unwrap();
                keys[i] = k;
                c.record(id, k, &vec![i as u8; 16]);
                c.publish();
            }
        });
        // Second scope triggers background prefetch of all three extensions.
        with_body_cache(Some(path.clone()), || {
            for (i, ext) in ["early", "bodies", "codegen"].iter().enumerate() {
                let c = FunctionCache::open(&m, ext, || i as u8).unwrap();
                let restored: Vec<u8> = c.restore(id, keys[i]).unwrap();
                assert_eq!(restored, vec![i as u8; 16]);
            }
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The wasm features of the module are part of the body key: a body
    /// optimized for one set (the vectorizers under `simd128`, say) is not
    /// restored for a module of another set.
    #[test]
    fn function_cache_key_covers_wasm_features() {
        use crate::WasmFeatures;
        let dir = std::env::temp_dir().join(format!("forge-body-cache-wasm-features-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wasm32.bodies");
        let _ = std::fs::remove_file(&path);

        let mut m = Module::new();
        m.decls.whole_program = true;
        m.decls.ptr_32 = true;
        for i in 0..512 {
            let name = format!("f{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Local);
            m.define_func(id, Function::new_with_ptr(name, Signature::default(), true));
        }
        let id = FuncId::new(0);
        m.bodies[0].as_mut().unwrap().insts.resize(32, InstData::Trap { code: crate::TrapCode(1) });
        let key = |m: &Module| {
            with_body_cache(Some(path.clone()), || {
                FunctionCache::open(m, "bodies", || 3u8).unwrap().key(m.body(id).unwrap(), &m.decls).unwrap()
            })
        };

        let base = key(&m);
        assert_eq!(base, key(&m));
        let mut seen = vec![base];
        for (feature, name, _) in WasmFeatures::ALL {
            let mut with = m.clone();
            with.decls.wasm_features.insert(feature);
            let k = key(&with);
            assert!(!seen.contains(&k), "{name} must change the body key");
            seen.push(k);
        }

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn function_cache_preserves_ptr_32_and_metadata() {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-ptr32-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wasm32.bodies");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("early"));

        let mut m = Module::new();
        m.decls.whole_program = true;
        m.decls.ptr_32 = true;
        for i in 0..512 {
            let name = format!("f{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Local);
            m.define_func(id, Function::new_with_ptr(name, Signature::default(), true));
        }
        let id = FuncId::new(0);
        {
            let f = m.bodies[0].as_mut().unwrap();
            f.stack_protector = crate::StackProtector::Strong;
            f.opt_size = crate::OptSize::Size;
            f.opt_cap = 2;
            f.insts.resize(32, InstData::Trap { code: crate::TrapCode(1) });
            f.results.resize(32, crate::Results::default());
        }

        let meta = vec![(FuncId::new(1), (0x1234u64, true))];
        let (mut key_bodies, mut key_early) = (Digest::default(), Digest::default());
        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            key_bodies = bodies.key(m.body(id).unwrap(), &m.decls).unwrap();
            bodies.record_function(id, key_bodies, m.body(id).unwrap());
            bodies.publish();

            let early = FunctionCache::open(&m, "early", || 3u8).unwrap();
            key_early = early.key(m.body(id).unwrap(), &m.decls).unwrap();
            early.record_with_function(id, key_early, &meta, m.body(id).unwrap());
            early.publish();
        });

        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            let restored = bodies.restore_function(id, key_bodies).unwrap();
            assert!(restored.ptr_32, "ptr_32 must survive FunctionCache round-trip");
            assert_eq!(restored.stack_protector, crate::StackProtector::Strong);
            assert_eq!(restored.opt_size, crate::OptSize::Size);
            assert_eq!(restored.opt_cap, 2);

            let early = FunctionCache::open(&m, "early", || 3u8).unwrap();
            let (restored_meta, restored_early) =
                early.restore_with_function::<Vec<(FuncId, (u64, bool))>>(id, key_early).unwrap();
            assert_eq!(restored_meta, meta);
            assert!(restored_early.ptr_32, "ptr_32 must survive FunctionCache early round-trip");
            assert_eq!(restored_early.stack_protector, crate::StackProtector::Strong);
            assert_eq!(restored_early.opt_size, crate::OptSize::Size);
            assert_eq!(restored_early.opt_cap, 2);
        });

        // PGO block counts without entry count must also opt out of caching.
        m.bodies[0].as_mut().unwrap().pgo_block_counts.push(10);
        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            assert!(bodies.key(m.body(id).unwrap(), &m.decls).is_none());
        });

        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Every module-level flag the optimizer reads is part of the body key:
    /// `x86_64`, for one, changes cost decisions (`tagsplit`, the
    /// vectorizers). A store reused under another flag must not hand out a
    /// body optimized under the first: that is a stale hit.
    #[test]
    fn function_cache_key_covers_every_module_flag() {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-flags-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("unit.bodies");
        let _ = std::fs::remove_file(&path);

        let mut m = Module::new();
        m.decls.whole_program = true;
        for i in 0..512 {
            let name = format!("f{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Local);
            m.define_func(id, Function::new(name, Signature::default()));
        }
        let id = FuncId::new(0);
        m.bodies[0].as_mut().unwrap().insts.resize(32, InstData::Trap { code: crate::TrapCode(1) });
        let open = |m: &Module| {
            with_body_cache(Some(path.clone()), || FunctionCache::open(m, "bodies", || 3u8).unwrap())
        };
        let key = |c: &FunctionCache, m: &Module| c.key(m.body(id).unwrap(), &m.decls).unwrap();

        // Record the body under the base module. `open` returns the cache out of
        // its scope, so this publish is synchronous.
        let c = open(&m);
        let base = key(&c, &m);
        c.record_function(id, base, m.body(id).unwrap());
        c.publish();

        // Every flag the optimizer reads from the module, flipped one at a time
        // on the same body: each must give the body another key, or the body
        // recorded above is restored for a module it was not optimized for.
        type Flip = (&'static str, fn(&mut Module));
        let flips: [Flip; 11] = [
            ("unwind", |m| m.decls.unwind = true),
            ("unreachable_traps", |m| m.decls.unreachable_traps = true),
            ("no_builtins", |m| m.decls.no_builtins = true),
            ("no_trap_after_noreturn", |m| m.decls.no_trap_after_noreturn = true),
            ("commute_float_nans", |m| m.decls.commute_float_nans = true),
            ("personality", |m| m.decls.personality = Some(FuncId::new(1))),
            ("ptr_32", |m| m.decls.ptr_32 = true),
            ("wasm_simd", |m| m.decls.wasm_features.insert(crate::WasmFeatures::SIMD128)),
            ("msvc_eh", |m| m.decls.msvc_eh = true),
            ("x86_64", |m| m.decls.x86_64 = true),
            ("aarch64", |m| m.decls.aarch64 = true),
        ];
        for (name, flip) in flips {
            let mut changed = m.clone();
            flip(&mut changed);
            let c = open(&changed);
            let k = key(&c, &changed);
            assert_ne!(base, k, "{name} must change the body key");
            assert!(c.restore_function(id, k).is_none(), "{name}: restored a body recorded for another module");
        }

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn per_cgu_opts_support_non_whole_program_debug_vars_and_stats() {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-cgu-opts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cgu.fcache");

        let mut m = Module::new();
        m.decls.whole_program = false;
        for i in 0..16 {
            let name = format!("f{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Export);
            let mut f = Function::new(name, Signature::default());
            f.insts.resize(32, InstData::Trap { code: crate::TrapCode(1) });
            f.results.resize(32, crate::Results::default());
            m.define_func(id, f);
        }
        let id0 = FuncId::new(0);
        let id1 = FuncId::new(1);
        let opts = BodyCacheOptions {
            allow_non_whole_program: true,
            allow_debug: true,
            min_funcs: 16,
            min_insts: 32,
        };

        // Default whole-program options still refuse non-whole-program modules.
        with_body_cache(Some(path.clone()), || {
            assert!(FunctionCache::open(&m, "bodies", || 1u8).is_none());
        });

        // Cold build records entries and counts misses.
        let (k0, cold_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = early.key(m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(early.restore_with_function::<u64>(id0, k_early).is_none());
            early.record_with_function(id0, k_early, &7u64, m.body(id0).unwrap());
            early.publish();

            let bodies = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k_bodies = bodies.key(m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(bodies.restore_function(id0, k_bodies).is_none());
            bodies.record_function(id0, k_bodies, m.body(id0).unwrap());
            bodies.publish();

            let codegen = FunctionCache::open(&m, "codegen", || 1u8).unwrap();
            let k_cg = codegen.key(m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(codegen.restore::<Vec<u8>>(id0, k_cg).is_none());
            codegen.record(id0, k_cg, &vec![1u8, 2, 3]);
            codegen.publish();
            k_bodies
        });
        assert_eq!(cold_stats.early, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(cold_stats.bodies, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(cold_stats.codegen, PhaseStats { hits: 0, misses: 1 });

        // Warm build hits and counts hits; rejecting a restored early entry
        // via `record_with_function` flips that hit back into a miss.
        let (_, warm_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = early.key(m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(early.restore_with_function::<u64>(id0, k_early).is_some());
            early.record_with_function(id0, k_early, &8u64, m.body(id0).unwrap());
            early.publish();

            let bodies = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k_bodies = bodies.key(m.body(id0).unwrap(), &m.decls).unwrap();
            assert_eq!(k_bodies, k0);
            assert!(bodies.restore_function(id0, k_bodies).is_some());
            bodies.publish();

            let codegen = FunctionCache::open(&m, "codegen", || 1u8).unwrap();
            let k_cg = codegen.key(m.body(id0).unwrap(), &m.decls).unwrap();
            assert_eq!(codegen.restore::<Vec<u8>>(id0, k_cg).unwrap(), vec![1u8, 2, 3]);
            codegen.publish();
        });
        assert_eq!(warm_stats.early, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(warm_stats.bodies, PhaseStats { hits: 1, misses: 0 });
        assert_eq!(warm_stats.codegen, PhaseStats { hits: 1, misses: 0 });

        // Calling `record_with_function` for an existing key without a prior hit
        // (e.g. after a corrupt decode miss) must never underflow `hits`.
        let (_, no_underflow_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = early.key(m.body(id0).unwrap(), &m.decls).unwrap();
            early.record_with_function(id0, k_early, &9u64, m.body(id0).unwrap());
            early.publish();
        });
        assert_eq!(no_underflow_stats.early, PhaseStats { hits: 0, misses: 0 });

        // Flipping `whole_program` changes the key.
        let mut wp = m.clone();
        wp.decls.whole_program = true;
        let (k_wp, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&wp, "bodies", || 1u8).unwrap();
            c.key(wp.body(id0).unwrap(), &wp.decls).unwrap()
        });
        assert_ne!(k0, k_wp, "whole_program flag must change FunctionCache key");

        // Adding debug vars for `id1` leaves `id0`'s key intact, while adding
        // or changing debug vars for `id0` invalidates `id0`'s key.
        let mut with_dbg = m.clone();
        with_dbg.decls.debug = Some(Box::new(crate::DebugInfo {
            vars: vec![crate::DebugVar {
                func: id1,
                name: "x".into(),
                type_name: "u64".into(),
                type_size: 8,
                type_kind: crate::DebugTypeKind::Unsigned,
                file: 0,
                line: 1,
                arg: false,
                slot: Some(0),
                offset: 0,
            }],
            ..Default::default()
        }));
        let (k_dbg_other, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&with_dbg, "bodies", || 1u8).unwrap();
            c.key(with_dbg.body(id0).unwrap(), &with_dbg.decls).unwrap()
        });
        assert_eq!(k0, k_dbg_other, "debug vars on another function must not affect id0");

        with_dbg.decls.debug.as_mut().unwrap().vars.insert(
            0,
            crate::DebugVar {
                func: id0,
                name: "y".into(),
                type_name: "u64".into(),
                type_size: 8,
                type_kind: crate::DebugTypeKind::Unsigned,
                file: 0,
                line: 2,
                arg: false,
                slot: Some(1),
                offset: 0,
            },
        );
        let (k_dbg_self, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&with_dbg, "bodies", || 1u8).unwrap();
            c.key(with_dbg.body(id0).unwrap(), &with_dbg.decls).unwrap()
        });
        assert_ne!(k0, k_dbg_self, "debug vars on id0 must change id0's key");

        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A body recorded before pool ownership (two returns sharing `[v]`)
    /// comes back with a list per return: it verifies, and a pass may
    /// rewrite either in place.
    #[test]
    fn restored_bodies_own_their_lists() {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-pools-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.bodies");
        let _ = std::fs::remove_file(&path);
        let opts = BodyCacheOptions { min_funcs: 0, min_insts: 0, ..BodyCacheOptions::default() };
        with_body_cache_opts(Some(path.clone()), opts, || {
            let mut m = crate::parse::parse_module(
                r#"
func @f(i8, i64, i64) -> i64 export {
block0(c: i8, x: i64, y: i64):
  v = select c, x, y
  brif c, block1, block2
block1:
  return v
block2:
  return v
}
"#,
            )
            .unwrap();
            m.decls.whole_program = true;
            let id = FuncId::new(0);
            let f = m.bodies[0].as_mut().unwrap();
            let rets: Vec<_> = f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(f.inst(i), InstData::Return { .. })).collect();
            f.insts[rets[1].index()] = f.insts[rets[0].index()];
            assert!(f.first_shared_pool_entry().is_some());
            let (bodies, early) = (FunctionCache::open(&m, "bodies", || 1).unwrap(), FunctionCache::open(&m, "early", || 1).unwrap());
            let key = bodies.key(m.body(id).unwrap(), &m.decls).unwrap();
            let key_early = early.key(m.body(id).unwrap(), &m.decls).unwrap();
            bodies.record_function(id, key, m.body(id).unwrap());
            early.record_with_function(id, key_early, &7u32, m.body(id).unwrap());
            bodies.publish();
            early.publish();
            let (bodies, early) = (FunctionCache::open(&m, "bodies", || 1).unwrap(), FunctionCache::open(&m, "early", || 1).unwrap());
            let restored = [bodies.restore_function(id, key).unwrap(), early.restore_with_function::<u32>(id, key_early).unwrap().1];
            for f in restored {
                assert_eq!(f.first_shared_pool_entry(), None, "{f}");
                crate::verify::verify_function(&f, Some(&m.decls)).unwrap();
            }
            // The copy draws on the reader's budget: with just enough left to
            // decode the body, there is none for the second return's list.
            let mut enc = Vec::new();
            crate::wire::write_function(&mut crate::wire::Writer::new(&mut enc), m.body(id).unwrap(), true);
            let mut r = crate::wire::Reader::new(&enc);
            crate::wire::read_function(&mut r, None).unwrap();
            let decoded = crate::wire::MAX_DECODE_BYTES - r.allocation_left();
            let restore = |budget: usize| {
                crate::wire::TEST_DECODE_BUDGET.with(|b| b.set(Some(budget)));
                let got = (
                    bodies.restore_function(id, key).is_some(),
                    early.restore_with_function::<u32>(id, key_early).is_some(),
                );
                crate::wire::TEST_DECODE_BUDGET.with(|b| b.set(None));
                got
            };
            assert_eq!(restore(decoded), (false, false));
            assert_eq!(restore(decoded + std::mem::size_of::<crate::Value>()), (true, true));
        });
        std::fs::remove_dir_all(dir).unwrap();
    }
}
