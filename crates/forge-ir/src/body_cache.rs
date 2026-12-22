//! Snapshots of per-function whole-program work. Each caller provides the
//! phase-specific inputs after inlining or before machine code generation.
//! The body key also covers SSA numbering, layout and unused table entries.
//!
//! Keys and stored bodies name module symbols by local index: the first
//! occurrence order of the functions, data objects and debug files a body
//! references, with each symbol's name and declaration in the key. A
//! renumbered module (an unrelated function inserted before the others, a
//! file interned first) keeps every other key, and a hit is renamed back
//! through the current module's ids. An output that names a symbol outside
//! its input's table is not recorded.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

use crate::{DataId, FuncId, Function, InstData, Module, ModuleDecls, Symbol};
use bincode::Options;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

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
    prefetched: FxHashMap<String, JoinHandle<Option<Snapshot>>>,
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

/// The BLAKE3 digest of a [`CacheKey`] (and of other cache inputs).
pub type Digest = [u8; 32];
/// The first 16 bytes of a symbol's declaration digest in a [`SymTab`].
type DeclDigest = [u8; 16];

/// The local symbol table of a cache entry: by local index, the name and
/// declaration digest of every function and data object a body references
/// (directly, or through the relocations of the data it references), and
/// the debug file names of its locations. A stored body names symbols by
/// these local indices only, so it does not depend on where a module put
/// each symbol: an unrelated function or file inserted before them leaves
/// the entry valid.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct SymTab {
    funcs: Vec<(Box<str>, DeclDigest)>,
    datas: Vec<(Box<str>, DeclDigest)>,
    files: Vec<Box<str>>,
}

impl SymTab {
    /// Upper bound of the table's bincode (varint) encoding.
    fn encoded_bound(&self) -> usize {
        let syms = |v: &[(Box<str>, DeclDigest)]| v.iter().map(|(n, _)| 9 + n.len() + 16).sum::<usize>();
        27 + syms(&self.funcs) + syms(&self.datas) + self.files.iter().map(|n| 9 + n.len()).sum::<usize>()
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Entry {
    key: Digest,
    syms: SymTab,
    #[serde(with = "serde_bytes")]
    body: Vec<u8>,
}

/// The key of one function in one phase (see [`FunctionCache::key`]): its
/// digest, and the module ids of its local symbol table, by local index.
/// A restored body is renamed back through these ids, so a renumbered
/// module gets its own ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub digest: Digest,
    funcs: SmallVec<[FuncId; 8]>,
    datas: SmallVec<[DataId; 4]>,
    files: SmallVec<[u32; 4]>,
    syms: SymTab,
}

impl CacheKey {
    /// The local index of `id` in the key's function table.
    pub fn local_func(&self, id: FuncId) -> Option<u32> {
        self.funcs.iter().position(|&g| g == id).map(|i| i as u32)
    }

    /// The functions of the key's table, by local index.
    pub fn funcs(&self) -> &[FuncId] {
        &self.funcs
    }

    /// The function of local index `i`.
    pub fn func(&self, i: u32) -> Option<FuncId> {
        self.funcs.get(i as usize).copied()
    }

    /// Local symbol (in a stored body) to module symbol.
    fn globalize(&self, r: SymRef) -> Option<SymRef> {
        Some(match r {
            SymRef::Func(g) => SymRef::Func(*self.funcs.get(g.index())?),
            SymRef::Data(d) => SymRef::Data(*self.datas.get(d.index())?),
            SymRef::File(t) => SymRef::File(*self.files.get(t.checked_sub(1)? as usize)?),
        })
    }
}

/// A module-level name in a body or in its compiled code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SymRef {
    Func(FuncId),
    Data(DataId),
    /// The debug file index of a nonzero packed location
    /// ([`pack_loc`](crate::pack_loc)).
    File(u32),
}

/// The cached outputs of a phase: renaming every module-level name they
/// hold. `f` returns the new name, or `None` to give up (a name outside the
/// table, or of another kind): then `map_syms` returns `None`, and the
/// value may be partly renamed (callers discard it).
pub trait SymRemap {
    fn map_syms(&mut self, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<()>;
}

/// Renames the debug file of a packed location; `0` (no location) stays.
pub fn remap_loc(loc: u64, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<u64> {
    if loc == 0 {
        return Some(0);
    }
    let (file, line, col) = crate::unpack_loc(loc);
    let SymRef::File(file) = f(SymRef::File(file))? else { return None };
    let out = crate::pack_loc(file, line, col);
    // An oversized file index would make the location unknown.
    (out != 0 && crate::unpack_loc(out) == (file, line, col)).then_some(out)
}

#[inline]
fn map_func(id: FuncId, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<FuncId> {
    match f(SymRef::Func(id))? {
        SymRef::Func(g) => Some(g),
        _ => None,
    }
}

#[inline]
fn map_data(id: DataId, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<DataId> {
    match f(SymRef::Data(id))? {
        SymRef::Data(d) => Some(d),
        _ => None,
    }
}

/// Renames a function id of compiled output (see [`SymRemap`]).
pub fn remap_func(id: FuncId, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<FuncId> {
    map_func(id, f)
}

/// Renames a data id of compiled output (see [`SymRemap`]).
pub fn remap_data(id: DataId, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<DataId> {
    map_data(id, f)
}

impl SymRemap for Function {
    fn map_syms(&mut self, f: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<()> {
        for inst in &mut self.insts {
            match inst {
                InstData::Call { callee, .. } => *callee = map_func(*callee, f)?,
                InstData::SymbolAddr { sym, .. } => {
                    *sym = match *sym {
                        Symbol::Func(g) => Symbol::Func(map_func(g, f)?),
                        Symbol::Data(d) => Symbol::Data(map_data(d, f)?),
                    }
                }
                InstData::TlsAddr { data } => *data = map_data(*data, f)?,
                _ => {}
            }
        }
        for loc in &mut self.locs {
            *loc = remap_loc(*loc, f)?;
        }
        Some(())
    }
}

/// Every module-level name of `f`, in the order [`SymRemap`] renames them
/// (instructions, then the files of nonzero locations), until `g` refuses.
fn for_each_ref(f: &Function, mut g: impl FnMut(SymRef) -> bool) -> bool {
    for inst in &f.insts {
        let ok = match *inst {
            InstData::Call { callee, .. } => g(SymRef::Func(callee)),
            InstData::SymbolAddr { sym: Symbol::Func(id), .. } => g(SymRef::Func(id)),
            InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => g(SymRef::Data(id)),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    f.locs.iter().all(|&l| l == 0 || g(SymRef::File(crate::unpack_loc(l).0)))
}

/// The local symbol table being built for a key, or rebuilt from one: local
/// indices in first-occurrence order, per namespace.
#[derive(Default)]
struct Locals {
    funcs: Vec<FuncId>,
    datas: Vec<DataId>,
    files: Vec<u32>,
    func_ix: FxHashMap<FuncId, u32>,
    data_ix: FxHashMap<DataId, u32>,
    file_ix: FxHashMap<u32, u32>,
}

impl Locals {
    fn clear(&mut self) {
        self.funcs.clear();
        self.datas.clear();
        self.files.clear();
        self.func_ix.clear();
        self.data_ix.clear();
        self.file_ix.clear();
    }

    fn from_key(k: &CacheKey) -> Self {
        let mut l = Self::default();
        k.funcs.iter().for_each(|&g| l.add_func(g));
        k.datas.iter().for_each(|&d| l.add_data(d));
        k.files.iter().for_each(|&f| l.add_file(f));
        l
    }

    fn add_func(&mut self, id: FuncId) {
        if let std::collections::hash_map::Entry::Vacant(v) = self.func_ix.entry(id) {
            v.insert(self.funcs.len() as u32);
            self.funcs.push(id);
        }
    }

    fn add_data(&mut self, id: DataId) {
        if let std::collections::hash_map::Entry::Vacant(v) = self.data_ix.entry(id) {
            v.insert(self.datas.len() as u32);
            self.datas.push(id);
        }
    }

    fn add_file(&mut self, file: u32) {
        if let std::collections::hash_map::Entry::Vacant(v) = self.file_ix.entry(file) {
            v.insert(self.files.len() as u32);
            self.files.push(file);
        }
    }

    fn contains(&self, r: SymRef) -> bool {
        match r {
            SymRef::Func(g) => self.func_ix.contains_key(&g),
            SymRef::Data(d) => self.data_ix.contains_key(&d),
            SymRef::File(f) => self.file_ix.contains_key(&f),
        }
    }

    /// Module symbol to local symbol. A file becomes its local index plus
    /// one, so that a location stays nonzero (a location of file 0, line 0
    /// and column 0 is none).
    fn localize(&self, r: SymRef) -> Option<SymRef> {
        Some(match r {
            SymRef::Func(g) => SymRef::Func(FuncId(*self.func_ix.get(&g)?)),
            SymRef::Data(d) => SymRef::Data(DataId(*self.data_ix.get(&d)?)),
            SymRef::File(f) => SymRef::File(*self.file_ix.get(&f)? + 1),
        })
    }
}

/// Encodes a body with the local names of `Locals` (every name of the body
/// must be in it, see [`for_each_ref`]).
impl crate::wire::IdMap for Locals {
    #[inline]
    fn func(&self, id: FuncId) -> FuncId {
        FuncId(self.func_ix.get(&id).copied().unwrap_or(u32::MAX))
    }
    #[inline]
    fn data(&self, id: DataId) -> DataId {
        DataId(self.data_ix.get(&id).copied().unwrap_or(u32::MAX))
    }
    #[inline]
    fn loc(&self, loc: u64) -> u64 {
        remap_loc(loc, &mut |r| self.localize(r)).unwrap_or(u64::MAX)
    }
}

const MAX_BYTES: u64 = 256 << 20;
// 0xff is reserved by bincode's variable-length integer encoding, so no
// legacy snapshot (which starts with a map length) has this prefix.
const PACKED: &[u8] = b"\xffLZ4";

#[derive(Default)]
struct Changes {
    bytes: usize,
    entries: BTreeMap<Digest, Entry>,
    // Keep the same prefix of keys regardless of worker completion order.
    cutoff: Option<Digest>,
}

impl Changes {
    // Upper bounds for bincode's map key, entry key, symbol table and
    // byte-string length.
    fn cost(e: &Entry) -> usize {
        32 + 32 + e.syms.encoded_bound() + 9 + e.body.len()
    }

    fn insert(&mut self, entry: Entry, budget: usize) {
        let id = entry.key;
        let cost = Self::cost(&entry);
        if self.cutoff.is_some_and(|first| id >= first) || cost > budget {
            return;
        }
        self.bytes += cost;
        if let Some(old) = self.entries.insert(id, entry) {
            self.bytes -= Self::cost(&old);
        }
        while self.bytes > budget {
            let (evicted, old) = self.entries.pop_last().unwrap();
            self.cutoff = Some(evicted);
            self.bytes -= Self::cost(&old);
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
    /// Lazily computed per-`FuncId` declaration digests (declaration and
    /// `nocapture`; only referenced functions are hashed).
    funcs: Vec<OnceLock<Digest>>,
    /// Lazily computed per-`DataId` declaration digests (all but the
    /// targets of the relocations, which a key names by local index).
    data: Vec<OnceLock<Digest>>,
    previous: FxHashMap<Digest, Entry>,
    changed: Mutex<Changes>,
    /// Keys of previous entries restored this time: what `publish` keeps
    /// before older entries.
    used: Mutex<FxHashSet<Digest>>,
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

/// A data object's declaration without the identity of its relocation
/// targets (a key adds their local indices). Zero-initialized data ignores
/// its contents except their length.
fn data_decl_digest(d: &crate::DataDecl) -> Digest {
    let zeroed = d.kind == crate::DataKind::Zeroed;
    let contents = if zeroed { hash_value(&(d.bytes.len() as u64)) } else { *blake3::hash(&d.bytes).as_bytes() };
    let relocs: Vec<(u32, bool, i64)> =
        d.relocs.iter().map(|r| (r.offset, matches!(r.target, Symbol::Func(_)), r.addend)).collect();
    hash_value(&(
        "forge-data-decl-v2",
        &d.name,
        d.linkage,
        d.kind,
        d.align,
        zeroed,
        contents,
        relocs,
        d.section.as_deref(),
        d.used,
        d.compiler_used,
    ))
}

/// A function's declaration as every caller and pass sees it: signature,
/// linkage, attributes (`nounwind`, `noreturn`, `cold`, ...), target
/// features, and the `nocapture` mask the wire format leaves out.
fn func_decl_digest(d: &crate::FuncDecl) -> Digest {
    let mut buf = Vec::with_capacity(64 + d.name.len());
    let mut w = crate::wire::Writer::new(&mut buf);
    crate::wire::write_func_decl(&mut w, d);
    w.varu32(d.nocapture);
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
    locals: Locals,
}

struct RetainScratch<'a>(&'a mut KeyScratch);

impl Drop for RetainScratch<'_> {
    fn drop(&mut self) {
        const MAX_RETAINED_IDS: usize = 64 << 10;
        let scratch = &mut *self.0;
        trim_hash_buffer(&mut scratch.buf);
        let l = &scratch.locals;
        if l.func_ix.capacity() + l.data_ix.capacity() + l.file_ix.capacity() > MAX_RETAINED_IDS {
            scratch.locals = Locals::default();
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
        struct Prefetch(Option<JoinHandle<Option<Snapshot>>>);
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
        // Module-wide settings only: the declarations a body depends on are
        // in its own key (see `key`), named by symbol, not by position.
        let mut common = blake3::Hasher::new();
        common.update(b"forge-fn-cache-v12");
        common.update(path.file_name()?.as_encoded_bytes());
        common.update(&hash_value(&context()));
        let mut common_buf = Vec::with_capacity(128);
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
            // routine calls (`no_builtins`). Bit 4: debug info.
            w.u8((d.x86_64 as u8)
                | ((d.aarch64 as u8) << 1)
                | ((d.whole_program as u8) << 2)
                | ((d.no_builtins as u8) << 3)
                | ((d.debug.is_some() as u8) << 4));
            if let Some(p) = d.personality {
                // By name and declaration: the same routine at another id.
                let pd = d.funcs.get(p.index())?;
                w.str(&pd.name);
                w.bytes(&func_decl_digest(pd));
            }
            // Every wasm feature (`simd128` is also bit 5 of the flags): a
            // body optimized for one set is not another set's.
            w.u8(d.wasm_features.bits());
            // The one fact a pass looks up by a name the body need not
            // mention (`forge_opt::alias`): whether `errno` can be one of
            // the module's own objects, which decides if a call of `logf`
            // may write them.
            w.u8(d.errno_accessors_defined());
        }
        common.update(blake3::hash(&common_buf).as_bytes());
        let funcs = (0..d.funcs.len()).map(|_| OnceLock::new()).collect();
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
            funcs,
            data,
            previous,
            changed: Default::default(),
            used: Default::default(),
        })
    }

    fn note_hit(&self, k: &CacheKey) {
        self.used.lock().unwrap().insert(k.digest);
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

    /// The caller rejected the entry `restore_*` returned for `k` (for
    /// example, a queried callee summary changed): count it as a miss.
    pub fn reject_hit(&self, k: &CacheKey) {
        if self.saved(k).is_some() {
            self.convert_hit_to_miss();
        }
    }

    fn func_digest(&self, id: FuncId, decls: &ModuleDecls) -> Option<&Digest> {
        let slot = self.funcs.get(id.index())?;
        let d = decls.funcs.get(id.index())?;
        Some(slot.get_or_init(|| func_decl_digest(d)))
    }

    fn data_digest(&self, id: DataId, decls: &ModuleDecls) -> Option<&Digest> {
        let slot = self.data.get(id.index())?;
        let d = decls.datas.get(id.index())?;
        Some(slot.get_or_init(|| data_decl_digest(d)))
    }

    /// The key of `f` (function `fid` of `decls`) in this phase, with
    /// `extra` the caller's per-function inputs; `None` leaves the function
    /// uncached. It covers the body with every module id replaced by its
    /// local index (first occurrence order, per namespace: called and
    /// addressed functions and data, the functions and data the
    /// relocations of that data reach, debug files), the declaration of
    /// every local symbol and of `fid`, the debug variables of `fid`, the
    /// local file names, and the module settings of [`Self::open`]. No
    /// other declaration enters it: inserting, removing or reordering
    /// unrelated symbols keeps the key.
    pub fn key(&self, fid: FuncId, f: &Function, decls: &ModuleDecls, extra: &[u8]) -> Option<CacheKey> {
        if f.insts.len() < self.min_insts || f.pgo_entry_count.is_some() || !f.pgo_block_counts.is_empty() {
            return None;
        }
        let key = |scratch: &mut KeyScratch| {
            let guard = RetainScratch(scratch);
            let KeyScratch { buf, locals } = &mut *guard.0;
            locals.clear();
            let (nf, nd) = (decls.funcs.len(), decls.datas.len());
            let debug = decls.debug.as_deref();
            // Removed instructions can retain a reference to a stripped
            // trailing declaration. Such a body is simply uncached.
            let in_bounds = for_each_ref(f, |r| {
                let ok = match r {
                    SymRef::Func(g) => g.index() < nf,
                    SymRef::Data(d) => d.index() < nd,
                    SymRef::File(file) => debug.is_some_and(|dbg| (file as usize) < dbg.files.len()),
                };
                if ok {
                    match r {
                        SymRef::Func(g) => locals.add_func(g),
                        SymRef::Data(d) => locals.add_data(d),
                        SymRef::File(file) => locals.add_file(file),
                    }
                }
                ok
            });
            if !in_bounds {
                return None;
            }
            // Late passes can read the data a symbol_addr names, and fold a
            // load of a relocation into a new symbol_addr. Include the entire
            // reachable data graph, even when a particular pass reads less.
            let mut next = 0;
            while let Some(&id) = locals.datas.get(next) {
                next += 1;
                for r in &decls.data(id).relocs {
                    match r.target {
                        Symbol::Func(g) if g.index() < nf => locals.add_func(g),
                        Symbol::Data(dep) if dep.index() < nd => locals.add_data(dep),
                        _ => return None,
                    }
                }
            }
            let mut h = self.common.clone();
            buf.clear();
            {
                let mut w = crate::wire::Writer::new(buf);
                crate::wire::write_function_mapped(&mut w, f, true, &*locals);
            }
            h.update(&(buf.len() as u64).to_le_bytes());
            h.update(buf);
            let mut syms = SymTab {
                funcs: Vec::with_capacity(locals.funcs.len()),
                datas: Vec::with_capacity(locals.datas.len()),
                files: Vec::with_capacity(locals.files.len()),
            };
            h.update(&(locals.funcs.len() as u64).to_le_bytes());
            for &g in &locals.funcs {
                let digest = self.func_digest(g, decls)?;
                h.update(digest);
                h.update(&[decls.from_another_module(fid, g) as u8]);
                syms.funcs.push((decls.func(g).name.as_str().into(), digest[..16].try_into().unwrap()));
            }
            h.update(&(locals.datas.len() as u64).to_le_bytes());
            for &id in &locals.datas {
                let digest = self.data_digest(id, decls)?;
                h.update(digest);
                for r in &decls.data(id).relocs {
                    let local = match r.target {
                        Symbol::Func(g) => locals.func_ix[&g] << 1,
                        Symbol::Data(dep) => (locals.data_ix[&dep] << 1) | 1,
                    };
                    h.update(&local.to_le_bytes());
                }
                syms.datas.push((decls.data(id).name.as_str().into(), digest[..16].try_into().unwrap()));
            }
            // The function's own declaration (alignment, coldness, its
            // `nocapture` and attributes as a recursive callee).
            h.update(self.func_digest(fid, decls)?);
            // Codegen pins debug-variable stack slots and emits `debug_slots`
            // based on `decls.debug.vars` for this function. Hash those exact
            // inputs so debug-variable changes invalidate the cached body/code.
            if let Some(dbg) = debug
                && !dbg.vars.is_empty()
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
            h.update(&(locals.files.len() as u64).to_le_bytes());
            for &file in &locals.files {
                let name = debug?.files.get(file as usize)?;
                h.update(&(name.len() as u64).to_le_bytes());
                h.update(name.as_bytes());
                syms.files.push(name.as_str().into());
            }
            h.update(&(extra.len() as u64).to_le_bytes());
            h.update(extra);
            Some(CacheKey {
                digest: *h.finalize().as_bytes(),
                funcs: SmallVec::from_slice(&locals.funcs),
                datas: SmallVec::from_slice(&locals.datas),
                files: SmallVec::from_slice(&locals.files),
                syms,
            })
        };
        KEY_SCRATCH.try_with(|scratch| key(&mut scratch.borrow_mut()))
            .unwrap_or_else(|_| key(&mut KeyScratch::default()))
    }

    /// The previous entry of `k`, if it names the same symbols.
    fn saved(&self, k: &CacheKey) -> Option<&Entry> {
        self.previous.get(&k.digest).filter(|s| s.key == k.digest && s.syms == k.syms)
    }

    /// `body` with the module names of `k` (stored bodies name symbols by
    /// local index); a local name outside the table is a miss.
    fn globalize<T: SymRemap>(k: &CacheKey, mut value: T) -> Option<T> {
        value.map_syms(&mut |r| k.globalize(r))?;
        Some(value)
    }

    fn insert(&self, k: &CacheKey, body: Vec<u8>) {
        let entry = Entry { key: k.digest, syms: k.syms.clone(), body };
        self.changed.lock().unwrap().insert(entry, ENTRY_BUDGET);
    }

    fn decode_function(bytes: &[u8]) -> Option<Function> {
        let mut r = crate::wire::Reader::new(bytes);
        let (mut f, _) = crate::wire::read_function(&mut r, None).ok().filter(|_| r.is_empty())?;
        // A body recorded before pool ownership may share lists or tables;
        // the copies draw on what is left of the reader's allocation budget.
        f.try_unshare_pool_entries(r.allocation_left()).ok()?;
        Some(f)
    }

    /// Encodes `f` with the local names of `k`, or `None` when it names a
    /// symbol outside `k`'s table: what a pass made of a body may then
    /// depend on more than the key covers, and it is not recorded.
    fn encode_function(k: &CacheKey, f: &Function, body: &mut Vec<u8>) -> Option<()> {
        let locals = Locals::from_key(k);
        if !for_each_ref(f, |r| locals.contains(r)) {
            return None;
        }
        let mut w = crate::wire::Writer::new(body);
        crate::wire::write_function_mapped(&mut w, f, true, &locals);
        Some(())
    }

    fn decode_meta<M: serde::de::DeserializeOwned>(bytes: &[u8]) -> Option<M> {
        let mut slice = bytes;
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_BYTES)
            .deserialize_from(&mut slice)
            .ok()
            .filter(|_| slice.is_empty())
    }

    /// Restore a generic bincode-serialized cache payload (e.g. `CompiledFunction`),
    /// with the module names of `k`.
    /// For [`Function`] bodies, use [`Self::restore_function`] or
    /// [`Self::restore_with_function`] so fields skipped by `Function`'s legacy
    /// serde layout (`ptr_32`, `stack_protector`, `opt_size`) are preserved.
    pub fn restore<T: serde::de::DeserializeOwned + SymRemap>(&self, k: &CacheKey) -> Option<T> {
        let value = self
            .saved(k)
            .and_then(|saved| Self::decode_meta::<T>(&saved.body))
            .and_then(|v| Self::globalize(k, v));
        match value {
            Some(v) => {
                self.note_hit(k);
                Some(v)
            }
            None => {
                self.note_miss();
                None
            }
        }
    }

    /// Record a generic bincode-serialized cache payload (e.g. `CompiledFunction`),
    /// unless it names a symbol outside `k`'s table.
    /// For [`Function`] bodies, use [`Self::record_function`] or
    /// [`Self::record_with_function`].
    pub fn record<T: serde::Serialize + SymRemap + Clone>(&self, k: &CacheKey, value: &T) {
        let locals = Locals::from_key(k);
        let mut local = value.clone();
        if local.map_syms(&mut |r| locals.localize(r)).is_none() {
            return;
        }
        let mut body = Vec::new();
        if bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .serialize_into(&mut body, &local)
            .is_ok()
        {
            self.insert(k, body);
        }
    }

    /// Restore a [`Function`] encoded in the lossless wire format.
    pub fn restore_function(&self, k: &CacheKey) -> Option<Function> {
        let value = self
            .saved(k)
            .and_then(|saved| Self::decode_function(&saved.body))
            .and_then(|f| Self::globalize(k, f));
        match value {
            Some(f) => {
                self.note_hit(k);
                Some(f)
            }
            None => {
                self.note_miss();
                None
            }
        }
    }

    /// Record a [`Function`] in the lossless wire format (preserving `ptr_32`,
    /// `stack_protector`, `opt_size`, etc.), unless it names a symbol outside
    /// `k`'s table.
    pub fn record_function(&self, k: &CacheKey, f: &Function) {
        let mut body = Vec::new();
        if Self::encode_function(k, f, &mut body).is_some() {
            self.insert(k, body);
        }
    }

    /// Restore `(meta, Function)` encoded as `[u32 meta_len][bincode meta][wire function]`.
    /// `meta` is returned as stored: local indices in it are the caller's to
    /// resolve through `k` (see [`CacheKey::func`]).
    pub fn restore_with_function<M: serde::de::DeserializeOwned>(&self, k: &CacheKey) -> Option<(M, Function)> {
        let value = self.saved(k).and_then(|saved| {
            let (len_bytes, rest) = saved.body.split_first_chunk::<4>()?;
            let (meta_bytes, func_bytes) = rest.split_at_checked(u32::from_le_bytes(*len_bytes) as usize)?;
            let meta = Self::decode_meta::<M>(meta_bytes)?;
            let f = Self::globalize(k, Self::decode_function(func_bytes)?)?;
            Some((meta, f))
        });
        match value {
            Some(v) => {
                self.note_hit(k);
                Some(v)
            }
            None => {
                self.note_miss();
                None
            }
        }
    }

    /// Record `(meta, Function)` as `[u32 meta_len][bincode meta][wire function]`,
    /// unless the function names a symbol outside `k`'s table.
    pub fn record_with_function<M: serde::Serialize>(&self, k: &CacheKey, meta: &M, f: &Function) {
        // The caller rejected a hit returned by `restore_with_function`
        // (for example, queried callee summaries changed).
        self.reject_hit(k);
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
        if Self::encode_function(k, f, &mut body).is_some() {
            self.insert(k, body);
        }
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
        let used = self.used.into_inner().unwrap();
        let path = self.path;
        let previous = self.previous;
        let extension = self.extension;
        let fallback = SCOPE.with_borrow_mut(|scope| {
            let Some(scope) = scope.as_mut() else {
                return Some((path, changes, previous, used));
            };
            if let Some(prev) = scope.pending_publishes.remove(&extension) {
                let _ = prev.join();
            }
            match std::thread::Builder::new()
                .name(format!("forge-cache-write-{extension}"))
                .spawn(move || publish_sync(path, changes, previous, &used))
            {
                Ok(handle) => {
                    scope.pending_publishes.insert(extension, handle);
                    None
                }
                Err(_) => None,
            }
        });
        if let Some((path, changes, previous, used)) = fallback {
            publish_sync(path, changes, previous, &used);
        }
    }
}

type Snapshot = FxHashMap<Digest, Entry>;

/// Room for older entries beyond the size of the current ones.
const HISTORY_FLOOR: usize = 16 << 20;

/// Writes the entries recorded or restored this time, then, while they take
/// no more room than those (or `floor`), older entries (the previous
/// build's, for a change that is undone): a key is a content digest, so
/// entries of functions that changed or went away are not replaced in place.
fn select_entries(mut changes: Changes, previous: Snapshot, used: &FxHashSet<Digest>, floor: usize) -> Changes {
    let mut older = Vec::new();
    for (id, entry) in previous {
        if changes.entries.contains_key(&id) {
            continue;
        }
        if used.contains(&id) {
            changes.insert(entry, ENTRY_BUDGET);
        } else {
            older.push(entry);
        }
    }
    if changes.cutoff.is_none() {
        let room = (ENTRY_BUDGET - changes.bytes).min(changes.bytes.max(floor));
        let mut kept = Changes::default();
        for entry in older {
            kept.insert(entry, room);
        }
        changes.bytes += kept.bytes;
        changes.entries.append(&mut kept.entries);
    }
    changes
}

fn publish_sync(path: PathBuf, changes: Changes, previous: Snapshot, used: &FxHashSet<Digest>) {
    use std::io::Write;
    let changes = select_entries(changes, previous, used, HISTORY_FLOOR);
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

fn read_snapshot(path: &std::path::Path) -> Option<Snapshot> {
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

    /// A payload without symbols, for the generic `record`/`restore`.
    #[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
    struct Raw(Vec<u8>);

    impl SymRemap for Raw {
        fn map_syms(&mut self, _: &mut dyn FnMut(SymRef) -> Option<SymRef>) -> Option<()> {
            Some(())
        }
    }

    fn wire(f: &Function) -> Vec<u8> {
        let mut buf = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut buf), f, true);
        buf
    }

    fn entry(id: u8, len: usize) -> Entry {
        Entry { key: [id; 32], syms: SymTab::default(), body: vec![id; len] }
    }

    #[test]
    fn bounded_snapshots_ignore_worker_completion_order() {
        fn snapshot(order: &[u8], budget: usize) -> (Vec<u8>, Vec<u8>) {
            let mut changes = Changes::default();
            for &id in order {
                changes.insert(entry(id, [14, 5, 25, 1][id as usize]), budget);
            }
            let ids = changes.entries.keys().map(|id| id[0]).collect();
            let bytes = bincode::DefaultOptions::new().serialize(&changes.entries).unwrap();
            assert!(bytes.len() <= budget + 9);
            (ids, bytes)
        }
        for budget in [230, 1024] {
            let forward = snapshot(&[0, 1, 2, 3], budget);
            assert_eq!(forward.0, if budget == 230 { vec![0, 1] } else { vec![0, 1, 2, 3] });
            assert_eq!(forward, snapshot(&[3, 2, 1, 0], budget));
            assert_eq!(forward, snapshot(&[2, 0, 3, 1], budget));
        }
    }

    /// Entries restored or recorded this time come first; older ones fill
    /// at most as much room again (a key is a content digest, so the
    /// entries of changed functions are not replaced in place).
    #[test]
    fn publish_keeps_used_entries_before_older_ones() {
        let mut previous = Snapshot::default();
        for id in 1..=4u8 {
            previous.insert([id; 32], entry(id, 100));
        }
        let mut changes = Changes::default();
        changes.insert(entry(9, 100), ENTRY_BUDGET);
        let used: FxHashSet<Digest> = [[3u8; 32]].into_iter().collect();
        let kept = select_entries(changes, previous, &used, 0);
        let ids: Vec<u8> = kept.entries.keys().map(|k| k[0]).collect();
        // 9 (recorded) and 3 (restored): 2 entries of room for older ones,
        // the smallest keys first.
        assert_eq!(ids, [1, 2, 3, 9]);
    }

    #[test]
    fn packed_and_legacy_snapshots_restore_the_same_entry() {
        let dir = std::env::temp_dir().join(format!("forge-packed-snapshot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.early");
        let key = [7u8; 32];
        let body = vec![42; 128 << 10];
        let mut entries = BTreeMap::new();
        let syms = SymTab { funcs: vec![("f".into(), [1; 16])], datas: vec![], files: vec!["a.rs".into()] };
        entries.insert(key, Entry { key, syms: syms.clone(), body: body.clone() });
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
            let read = read_snapshot(&path).unwrap();
            assert_eq!(read[&key].body, body);
            assert_eq!(read[&key].syms, syms);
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
                vec![0; 16],
                vec![
                    DataReloc { offset: 0, target: Symbol::Data(byte), addend: 0 },
                    DataReloc { offset: 8, target: Symbol::Func(FuncId::new(2)), addend: 0 },
                ],
            );
            m.decls.define_data(byte, 1, vec![42], vec![]);
            let id = FuncId::new(0);
            let f = m.bodies[0].as_mut().unwrap();
            f.insts.resize(31, InstData::SymbolAddr { sym: Symbol::Data(table), offset: 0 });
            f.insts.push(InstData::Call { callee: FuncId::new(1), args: Default::default() });
            let snapshot =
                |m: &Module, settings: u32| FunctionCache::open(m, "bodies", || settings).unwrap();
            let key = |c: &FunctionCache, m: &Module| c.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();
            let c = snapshot(&m, 3);
            let original = key(&c, &m);
            // `f1` (called), `f2` (a relocation of `table`), `table`, `byte`.
            assert_eq!(original.funcs.as_slice(), [FuncId::new(1), FuncId::new(2)]);
            assert_eq!(original.datas.as_slice(), [table, byte]);
            c.record_function(&original, m.body(id).unwrap());
            c.publish();

            let c = snapshot(&m, 3);
            let restored = c.restore_function(&original).unwrap();
            assert_eq!(wire(&restored), wire(m.body(id).unwrap()));
            // Another extra input, another key.
            assert_ne!(original.digest, c.key(id, m.body(id).unwrap(), &m.decls, &[1]).unwrap().digest);
            m.decls.define_data(other, 1, vec![17], vec![]);
            assert_eq!(original, key(&snapshot(&m, 3), &m));
            m.decls.datas[byte.index()].bytes[0] += 1;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.decls.datas[byte.index()].bytes[0] -= 1;
            assert_ne!(original, key(&snapshot(&m, 2), &m));
            // The declarations of the symbols the body references, its own,
            // and no other.
            for g in [1, 2, 0] {
                m.decls.funcs[g].nounwind = true;
                assert_ne!(original, key(&snapshot(&m, 3), &m), "f{g} nounwind");
                m.decls.funcs[g].nounwind = false;
                m.decls.funcs[g].nocapture = 1;
                assert_ne!(original, key(&snapshot(&m, 3), &m), "f{g} nocapture");
                m.decls.funcs[g].nocapture = 0;
            }
            m.decls.funcs[3].nounwind = true;
            m.decls.funcs[3].nocapture = 1;
            assert_eq!(original, key(&snapshot(&m, 3), &m), "an unrelated declaration");
            m.decls.funcs[3].nounwind = false;
            m.decls.funcs[3].nocapture = 0;
            m.bodies[0].as_mut().unwrap().opt_cap = 1;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_cap = 0;
            m.bodies[0].as_mut().unwrap().opt_size = crate::OptSize::Size;
            assert_ne!(original, key(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_size = crate::OptSize::None;
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[0] ^= 1;
            std::fs::write(&path, &bytes).unwrap();
            assert!(snapshot(&m, 3).restore_function(&original).is_none());
            std::fs::write(&path, &bytes[..12]).unwrap();
            assert!(read_snapshot(&path).is_none());
            let invalid = crate::DataId::new(m.decls.datas.len());
            m.bodies[0]
                .as_mut()
                .unwrap()
                .insts
                .push(InstData::TlsAddr { data: invalid });
            assert!(snapshot(&m, 3).key(id, m.body(id).unwrap(), &m.decls, &[]).is_none());
            m.decls.debug = Some(Default::default());
            assert!(FunctionCache::open(&m, "bodies", || 3).is_none());
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    const SMALL: BodyCacheOptions =
        BodyCacheOptions { allow_non_whole_program: true, allow_debug: true, min_funcs: 1, min_insts: 1 };

    /// `caller` calls `callee` and takes the address of `tbl`, whose
    /// relocation names `target`; `unrelated` symbols go first.
    fn renumbered(unrelated: usize) -> (Module, FuncId) {
        let mut m = Module::new();
        let sig = Signature { params: vec![crate::AbiParam::new(crate::Type::I64)], returns: vec![crate::AbiParam::new(crate::Type::I64)], ..Signature::default() };
        for i in 0..unrelated {
            let id = m.declare_func(&format!("unrelated{i}"), sig.clone(), Linkage::Export);
            m.define_func(id, Function::new(format!("unrelated{i}"), sig.clone()));
            m.declare_data(&format!("unrelated_data{i}"), Linkage::Local, DataKind::ReadOnly);
        }
        let callee = m.declare_func("callee", sig.clone(), Linkage::Import);
        let target = m.declare_func("target", sig.clone(), Linkage::Import);
        let tbl = m.declare_data("tbl", Linkage::Local, DataKind::ReadOnly);
        m.decls.define_data(tbl, 8, vec![0; 8], vec![DataReloc { offset: 0, target: Symbol::Func(target), addend: 0 }]);
        let caller = m.declare_func("caller", sig.clone(), Linkage::Export);
        let mut f = Function::new("caller".to_string(), sig);
        f.insts.push(InstData::Call { callee, args: Default::default() });
        f.insts.push(InstData::SymbolAddr { sym: Symbol::Data(tbl), offset: 0 });
        f.insts.push(InstData::SymbolAddr { sym: Symbol::Func(callee), offset: 0 });
        m.define_func(caller, f);
        (m, caller)
    }

    fn cache_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unrelated_insert_keeps_the_key_and_restores_symbols_by_name() {
        let dir = cache_dir("renumber");
        let path = dir.join("unit.fcache");
        let (m, caller) = renumbered(0);
        let ((), cold) = with_body_cache_opts(Some(path.clone()), SMALL, || {
            let c = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k = c.key(caller, m.body(caller).unwrap(), &m.decls, &[]).unwrap();
            assert!(c.restore_function(&k).is_none());
            c.record_function(&k, m.body(caller).unwrap());
            c.publish();
        });
        assert_eq!(cold.bodies, PhaseStats { hits: 0, misses: 1 });
        let original = with_body_cache_opts(Some(path.clone()), SMALL, || {
            FunctionCache::open(&m, "bodies", || 1u8).unwrap().key(caller, m.body(caller).unwrap(), &m.decls, &[]).unwrap()
        }).0;

        // Three functions and data objects inserted at index 0: every id moves.
        let (m2, caller2) = renumbered(3);
        assert_ne!(caller, caller2);
        let (restored, warm) = with_body_cache_opts(Some(path.clone()), SMALL, || {
            let c = FunctionCache::open(&m2, "bodies", || 1u8).unwrap();
            let k = c.key(caller2, m2.body(caller2).unwrap(), &m2.decls, &[]).unwrap();
            assert_eq!(k.digest, original.digest, "an unrelated insert must keep the key");
            assert_ne!(k.funcs, original.funcs);
            c.restore_function(&k).unwrap()
        });
        assert_eq!(warm.bodies, PhaseStats { hits: 1, misses: 0 });
        let callee2 = m2.decls.func_by_name("callee").unwrap();
        let tbl2 = m2.decls.data_by_name("tbl").unwrap();
        assert!(matches!(restored.insts[0], InstData::Call { callee, .. } if callee == callee2));
        assert!(matches!(restored.insts[1], InstData::SymbolAddr { sym: Symbol::Data(d), .. } if d == tbl2));
        assert!(matches!(restored.insts[2], InstData::SymbolAddr { sym: Symbol::Func(g), .. } if g == callee2));
        assert_eq!(wire(&restored), wire(m2.body(caller2).unwrap()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn callee_declaration_changes_miss() {
        let dir = cache_dir("callee-decl");
        let path = dir.join("unit.fcache");
        let (m, caller) = renumbered(1);
        let key = |m: &Module| {
            with_body_cache_opts(Some(path.clone()), SMALL, || {
                let c = FunctionCache::open(m, "bodies", || 1u8).unwrap();
                let k = c.key(caller, m.body(caller).unwrap(), &m.decls, &[]).unwrap();
                let hit = c.restore_function(&k).is_some();
                if !hit {
                    c.record_function(&k, m.body(caller).unwrap());
                }
                c.publish();
                (k.digest, hit)
            })
            .0
        };
        let (base, hit) = key(&m);
        assert!(!hit);
        assert_eq!(key(&m), (base, true));
        type Change = (&'static str, fn(&mut crate::FuncDecl));
        let changes: [Change; 6] = [
            ("sig", |d| d.sig.returns[0] = crate::AbiParam::new(crate::Type::I32)),
            ("linkage", |d| d.linkage = Linkage::Local),
            ("target_features", |d| d.target_features = Some(crate::TargetFeatures::from_sorted_unique(vec!["avx2".into()]))),
            ("nocapture", |d| d.nocapture = 1),
            ("nounwind", |d| d.nounwind = true),
            ("noreturn", |d| d.noreturn = true),
        ];
        for name in ["callee", "target"] {
            for (what, change) in changes {
                let mut changed = m.clone();
                let g = changed.decls.func_by_name(name).unwrap();
                change(&mut changed.decls.funcs[g.index()]);
                let (k, hit) = key(&changed);
                assert_ne!(k, base, "{name} {what} must change the key");
                assert!(!hit, "{name} {what}: restored a body recorded for another declaration");
            }
        }
        // `from_another_module` of a callee is part of the key.
        let mut merged = m.clone();
        merged.decls.home = vec![0; merged.decls.funcs.len()];
        let callee = merged.decls.func_by_name("callee").unwrap();
        merged.decls.home[callee.index()] = 1;
        assert_ne!(key(&merged).0, base);
        // A declaration the body does not reach is not.
        let mut unrelated = m.clone();
        unrelated.decls.funcs[0].nounwind = true;
        unrelated.decls.funcs[0].linkage = Linkage::Local;
        assert_eq!(key(&unrelated), (base, true));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Callee summaries (`fnattr`) are not declarations: the optimizer
    /// stores the ones its passes queried, by local index, and checks them
    /// on a hit (see `forge_opt::inline::run_early`).
    #[test]
    fn queried_summary_change_is_rejected_by_validation() {
        let dir = cache_dir("queries");
        let path = dir.join("unit.fcache");
        let (m, caller) = renumbered(0);
        type Queries = Vec<(u32, (u128, bool))>;
        let run = |m: &Module, caller: FuncId, summary: u128| {
            with_body_cache_opts(Some(path.clone()), SMALL, || {
                let c = FunctionCache::open(m, "early", || 1u8).unwrap();
                let k = c.key(caller, m.body(caller).unwrap(), &m.decls, &[]).unwrap();
                let callee = m.decls.func_by_name("callee").unwrap();
                let facts = |id: FuncId| if id == callee { (summary, true) } else { (0, false) };
                if let Some((queries, _)) = c.restore_with_function::<Queries>(&k)
                    && queries.iter().all(|&(i, before)| k.func(i).is_some_and(|g| facts(g) == before))
                {
                    return true;
                }
                let queries: Queries = vec![(k.local_func(callee).unwrap(), facts(callee))];
                c.record_with_function(&k, &queries, m.body(caller).unwrap());
                c.publish();
                false
            })
        };
        assert_eq!(run(&m, caller, 5), (false, BodyCacheStats { early: PhaseStats { hits: 0, misses: 1 }, ..Default::default() }));
        assert!(run(&m, caller, 5).0);
        // Renumbered: the query is checked against the callee of the same name.
        let (m2, caller2) = renumbered(2);
        assert!(run(&m2, caller2, 5).0);
        let (hit, stats) = run(&m2, caller2, 6);
        assert!(!hit, "a changed callee summary must reject the entry");
        assert_eq!(stats.early, PhaseStats { hits: 0, misses: 1 });
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn debug_file_shift_hits_with_remapped_locations() {
        let dir = cache_dir("files");
        let path = dir.join("unit.fcache");
        let with_files = |files: &[&str], file: u32| {
            let (mut m, caller) = renumbered(0);
            m.decls.debug = Some(Box::new(crate::DebugInfo { files: files.iter().map(|s| s.to_string()).collect(), ..Default::default() }));
            let f = m.bodies[caller.index()].as_mut().unwrap();
            // Line 0 and column 0 in a nonzero file is still a location.
            f.locs = vec![crate::pack_loc(file, 10, 3), 0, crate::pack_loc(file, 0, 0)];
            (m, caller)
        };
        let run = |m: &Module, caller: FuncId| {
            with_body_cache_opts(Some(path.clone()), SMALL, || {
                let c = FunctionCache::open(m, "bodies", || 1u8).unwrap();
                let k = c.key(caller, m.body(caller).unwrap(), &m.decls, &[]).unwrap();
                let restored = c.restore_function(&k);
                if restored.is_none() {
                    c.record_function(&k, m.body(caller).unwrap());
                }
                c.publish();
                (k.digest, restored)
            })
            .0
        };
        let (m, caller) = with_files(&["a.rs", "b.rs"], 1);
        let (base, restored) = run(&m, caller);
        assert!(restored.is_none());
        // Another function's file interned first: `b.rs` is now file 2.
        let (m2, caller2) = with_files(&["n.rs", "a.rs", "b.rs"], 2);
        let (k2, restored) = run(&m2, caller2);
        assert_eq!(k2, base, "a debug file-table shift must keep the key");
        let restored = restored.expect("hit after a file-table shift");
        assert_eq!(restored.locs, [crate::pack_loc(2, 10, 3), 0, crate::pack_loc(2, 0, 0)]);
        assert_eq!(restored.locs, m2.body(caller2).unwrap().locs);
        // Another file name: another key.
        let (m3, caller3) = with_files(&["a.rs", "c.rs"], 1);
        assert_ne!(run(&m3, caller3).0, base);
        // A location without debug info, or past the file table: uncached.
        let (mut m4, caller4) = with_files(&["a.rs"], 1);
        with_body_cache_opts(Some(path.clone()), SMALL, || {
            let c = FunctionCache::open(&m4, "bodies", || 1u8).unwrap();
            assert!(c.key(caller4, m4.body(caller4).unwrap(), &m4.decls, &[]).is_none());
        });
        m4.decls.debug = None;
        with_body_cache_opts(Some(path.clone()), SMALL, || {
            let c = FunctionCache::open(&m4, "bodies", || 1u8).unwrap();
            assert!(c.key(caller4, m4.body(caller4).unwrap(), &m4.decls, &[]).is_none());
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An output that names a symbol outside its input's table may depend
    /// on more than the key covers: it is not recorded.
    #[test]
    fn output_naming_an_unknown_symbol_is_not_recorded() {
        let dir = cache_dir("unknown");
        let path = dir.join("unit.fcache");
        let (m, caller) = renumbered(2);
        let outside = m.decls.func_by_name("unrelated0").unwrap();
        let outside_data = m.decls.data_by_name("unrelated_data0").unwrap();
        let outputs: [fn(&mut Function, FuncId, DataId); 2] = [
            |f, g, _| f.insts.push(InstData::Call { callee: g, args: Default::default() }),
            |f, _, d| f.insts.push(InstData::TlsAddr { data: d }),
        ];
        for add in outputs {
            let _ = std::fs::remove_dir_all(&dir);
            with_body_cache_opts(Some(path.clone()), SMALL, || {
                let c = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
                let k = c.key(caller, m.body(caller).unwrap(), &m.decls, &[]).unwrap();
                let mut out = m.body(caller).unwrap().clone();
                add(&mut out, outside, outside_data);
                c.record_function(&k, &out);
                c.record_with_function(&k, &0u8, &out);
                assert!(c.changed.lock().unwrap().entries.is_empty());
                c.publish();
            });
            assert!(!path.with_extension("bodies").exists());
        }
        let _ = std::fs::remove_dir_all(dir);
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

        let mut keys = Vec::new();
        with_body_cache(Some(path.clone()), || {
            for (i, ext) in ["early", "bodies", "codegen"].iter().enumerate() {
                let c = FunctionCache::open(&m, ext, || i as u8).unwrap();
                let k = c.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();
                c.record(&k, &Raw(vec![i as u8; 16]));
                keys.push(k);
                c.publish();
            }
        });
        // Second scope triggers background prefetch of all three extensions.
        with_body_cache(Some(path.clone()), || {
            for (i, ext) in ["early", "bodies", "codegen"].iter().enumerate() {
                let c = FunctionCache::open(&m, ext, || i as u8).unwrap();
                let restored: Raw = c.restore(&keys[i]).unwrap();
                assert_eq!(restored, Raw(vec![i as u8; 16]));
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
                FunctionCache::open(m, "bodies", || 3u8).unwrap().key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap().digest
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

        let meta = vec![(1u32, (0x1234u64, true))];
        let (mut key_bodies, mut key_early) = (None, None);
        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            let k = bodies.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();
            bodies.record_function(&k, m.body(id).unwrap());
            bodies.publish();
            key_bodies = Some(k);

            let early = FunctionCache::open(&m, "early", || 3u8).unwrap();
            let k = early.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();
            early.record_with_function(&k, &meta, m.body(id).unwrap());
            early.publish();
            key_early = Some(k);
        });

        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            let restored = bodies.restore_function(key_bodies.as_ref().unwrap()).unwrap();
            assert!(restored.ptr_32, "ptr_32 must survive FunctionCache round-trip");
            assert_eq!(restored.stack_protector, crate::StackProtector::Strong);
            assert_eq!(restored.opt_size, crate::OptSize::Size);
            assert_eq!(restored.opt_cap, 2);

            let early = FunctionCache::open(&m, "early", || 3u8).unwrap();
            let (restored_meta, restored_early) =
                early.restore_with_function::<Vec<(u32, (u64, bool))>>(key_early.as_ref().unwrap()).unwrap();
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
            assert!(bodies.key(id, m.body(id).unwrap(), &m.decls, &[]).is_none());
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
        let key = |c: &FunctionCache, m: &Module| c.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();

        // Record the body under the base module. `open` returns the cache out of
        // its scope, so this publish is synchronous.
        let c = open(&m);
        let base = key(&c, &m);
        c.record_function(&base, m.body(id).unwrap());
        c.publish();

        // Every flag the optimizer reads from the module, flipped one at a time
        // on the same body: each must give the body another key, or the body
        // recorded above is restored for a module it was not optimized for.
        type Flip = (&'static str, fn(&mut Module));
        let flips: [Flip; 14] = [
            ("unwind", |m| m.decls.unwind = true),
            ("unreachable_traps", |m| m.decls.unreachable_traps = true),
            ("no_builtins", |m| m.decls.no_builtins = true),
            ("no_trap_after_noreturn", |m| m.decls.no_trap_after_noreturn = true),
            ("commute_float_nans", |m| m.decls.commute_float_nans = true),
            ("personality", |m| m.decls.personality = Some(FuncId::new(1))),
            ("personality name", |m| {
                m.decls.personality = Some(FuncId::new(1));
                m.decls.funcs[1].name = "other_personality".into();
            }),
            ("personality decl", |m| {
                m.decls.personality = Some(FuncId::new(1));
                m.decls.funcs[1].nounwind = true;
            }),
            ("ptr_32", |m| m.decls.ptr_32 = true),
            ("wasm_simd", |m| m.decls.wasm_features.insert(crate::WasmFeatures::SIMD128)),
            ("msvc_eh", |m| m.decls.msvc_eh = true),
            ("x86_64", |m| m.decls.x86_64 = true),
            ("aarch64", |m| m.decls.aarch64 = true),
            ("debug", |m| m.decls.debug = Some(Default::default())),
        ];
        let mut personality = None;
        for (name, flip) in flips {
            let mut changed = m.clone();
            flip(&mut changed);
            let c = if name == "debug" {
                with_body_cache_opts(Some(path.clone()), BodyCacheOptions { allow_debug: true, ..Default::default() }, || {
                    FunctionCache::open(&changed, "bodies", || 3u8).unwrap()
                })
                .0
            } else {
                open(&changed)
            };
            let k = key(&c, &changed);
            assert_ne!(base, k, "{name} must change the body key");
            assert!(c.restore_function(&k).is_none(), "{name}: restored a body recorded for another module");
            if name.starts_with("personality") {
                assert!(personality.replace(k.digest) != Some(k.digest), "{name} must change the personality key");
            }
        }
        // Each `errno` accessor by name, only when the module defines it.
        let mut keys = vec![base.digest];
        for name in crate::ERRNO_ACCESSORS {
            let mut defines = m.clone();
            defines.decls.funcs[9].name = name.into();
            defines.decls.rebuild_indices();
            let k = key(&open(&defines), &defines);
            assert!(!keys.contains(&k.digest), "defining {name} must change the body key");
            keys.push(k.digest);
            defines.decls.funcs[9].linkage = Linkage::Import;
            assert_eq!(base, key(&open(&defines), &defines), "importing {name} says nothing about the module");
        }
        // The personality routine by name and declaration, not by id.
        let mut moved = m.clone();
        moved.decls.personality = Some(FuncId::new(1));
        let k1 = key(&open(&moved), &moved);
        let mut renamed = m.clone();
        renamed.decls.funcs.swap(1, 2);
        renamed.decls.rebuild_indices();
        renamed.decls.personality = Some(FuncId::new(2));
        assert_eq!(k1, key(&open(&renamed), &renamed));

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
        let key = |c: &FunctionCache, m: &Module| c.key(id0, m.body(id0).unwrap(), &m.decls, &[]).unwrap();

        // Default whole-program options still refuse non-whole-program modules.
        with_body_cache(Some(path.clone()), || {
            assert!(FunctionCache::open(&m, "bodies", || 1u8).is_none());
        });

        // Cold build records entries and counts misses.
        let (k0, cold_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = key(&early, &m);
            assert!(early.restore_with_function::<u64>(&k_early).is_none());
            early.record_with_function(&k_early, &7u64, m.body(id0).unwrap());
            early.publish();

            let bodies = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k_bodies = key(&bodies, &m);
            assert!(bodies.restore_function(&k_bodies).is_none());
            bodies.record_function(&k_bodies, m.body(id0).unwrap());
            bodies.publish();

            let codegen = FunctionCache::open(&m, "codegen", || 1u8).unwrap();
            let k_cg = key(&codegen, &m);
            assert!(codegen.restore::<Raw>(&k_cg).is_none());
            codegen.record(&k_cg, &Raw(vec![1u8, 2, 3]));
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
            let k_early = key(&early, &m);
            assert!(early.restore_with_function::<u64>(&k_early).is_some());
            early.record_with_function(&k_early, &8u64, m.body(id0).unwrap());
            early.publish();

            let bodies = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k_bodies = key(&bodies, &m);
            assert_eq!(k_bodies, k0);
            assert!(bodies.restore_function(&k_bodies).is_some());
            bodies.publish();

            let codegen = FunctionCache::open(&m, "codegen", || 1u8).unwrap();
            let k_cg = key(&codegen, &m);
            assert_eq!(codegen.restore::<Raw>(&k_cg).unwrap(), Raw(vec![1u8, 2, 3]));
            codegen.publish();
        });
        assert_eq!(warm_stats.early, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(warm_stats.bodies, PhaseStats { hits: 1, misses: 0 });
        assert_eq!(warm_stats.codegen, PhaseStats { hits: 1, misses: 0 });

        // Calling `record_with_function` for an existing key without a prior hit
        // (e.g. after a corrupt decode miss) must never underflow `hits`.
        let (_, no_underflow_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = key(&early, &m);
            early.record_with_function(&k_early, &9u64, m.body(id0).unwrap());
            early.publish();
        });
        assert_eq!(no_underflow_stats.early, PhaseStats { hits: 0, misses: 0 });

        // Flipping `whole_program` changes the key.
        let mut wp = m.clone();
        wp.decls.whole_program = true;
        let (k_wp, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&wp, "bodies", || 1u8).unwrap();
            key(&c, &wp)
        });
        assert_ne!(k0, k_wp, "whole_program flag must change FunctionCache key");

        // Adding debug vars for `id1` leaves `id0`'s key intact, while adding
        // or changing debug vars for `id0` invalidates `id0`'s key.
        let debug_var = |func, name: &str, line, slot| crate::DebugVar {
            func,
            name: name.into(),
            type_name: "u64".into(),
            type_size: 8,
            type_kind: crate::DebugTypeKind::Unsigned,
            file: 0,
            line,
            arg: false,
            slot: Some(slot),
            offset: 0,
        };
        let mut with_dbg = m.clone();
        with_dbg.decls.debug = Some(Box::new(crate::DebugInfo { vars: vec![debug_var(id1, "x", 1, 0)], ..Default::default() }));
        let mut empty_dbg = m.clone();
        empty_dbg.decls.debug = Some(Default::default());
        let (k_dbg_empty, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&empty_dbg, "bodies", || 1u8).unwrap();
            key(&c, &empty_dbg)
        });
        assert_ne!(k0, k_dbg_empty, "debug info must change the key");
        let (k_dbg_other, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&with_dbg, "bodies", || 1u8).unwrap();
            key(&c, &with_dbg)
        });
        assert_eq!(k_dbg_empty, k_dbg_other, "debug vars on another function must not affect id0");

        with_dbg.decls.debug.as_mut().unwrap().vars.insert(0, debug_var(id0, "y", 2, 1));
        let (k_dbg_self, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&with_dbg, "bodies", || 1u8).unwrap();
            key(&c, &with_dbg)
        });
        assert_ne!(k_dbg_empty, k_dbg_self, "debug vars on id0 must change id0's key");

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
            let key = bodies.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();
            let key_early = early.key(id, m.body(id).unwrap(), &m.decls, &[]).unwrap();
            bodies.record_function(&key, m.body(id).unwrap());
            early.record_with_function(&key_early, &7u32, m.body(id).unwrap());
            bodies.publish();
            early.publish();
            let (bodies, early) = (FunctionCache::open(&m, "bodies", || 1).unwrap(), FunctionCache::open(&m, "early", || 1).unwrap());
            let restored = [bodies.restore_function(&key).unwrap(), early.restore_with_function::<u32>(&key_early).unwrap().1];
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
                    bodies.restore_function(&key).is_some(),
                    early.restore_with_function::<u32>(&key_early).is_some(),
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
