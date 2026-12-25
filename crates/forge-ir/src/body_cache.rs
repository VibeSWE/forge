//! Snapshots of per-function work: the optimizer's early and late
//! pipelines and machine code generation, each keyed by everything it
//! reads. A function's key covers its IR (SSA numbering, layout and unused
//! table entries included), the phase's settings, the module flags, and
//! the declarations the function reaches: the functions and data it names,
//! what those data name in turn, and the module's personality routine.
//!
//! The key and the saved work name those symbols by their position in the
//! function's own table ([`BodyKey`]), never by their module ID. A function
//! added or removed elsewhere renumbers the IDs of the module but not that
//! table, so the other functions keep their entries, and a restored body
//! names the symbols of the module being compiled.
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use crate::wire::SymbolPositions;
use crate::{DataId, FuncId, Function, InstData, Module, ModuleDecls, Symbol, HOME_SHARED};
use bincode::Options;
use rustc_hash::FxHashMap;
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

type Snapshot = FxHashMap<Digest, Saved>;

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

type Digest = [u8; 32];

/// What a snapshot file holds for one key.
#[derive(serde::Serialize, serde::Deserialize)]
struct Entry {
    key: Digest,
    #[serde(with = "serde_bytes")]
    body: Vec<u8>,
}

/// A saved entry, as loaded.
struct Saved {
    body: Vec<u8>,
    /// A key of this build asked for it: it stays when the snapshot is
    /// rewritten. The others belong to functions that changed or are gone.
    used: AtomicBool,
}

const MAX_BYTES: u64 = 256 << 20;
// 0xff is reserved by bincode's variable-length integer encoding, so no
// legacy snapshot (which starts with a map length) has this prefix.
const PACKED: &[u8] = b"\xffLZ4";
/// The format of the keys and of the entries: a snapshot without it, or
/// with another one, is empty (every lookup misses).
const FORMAT: &[u8] = b"forge-fn-cache-v9\0";

#[derive(Default)]
struct Changes {
    bytes: usize,
    entries: BTreeMap<Digest, Vec<u8>>,
    // Keep the same prefix of keys regardless of worker completion order.
    cutoff: Option<Digest>,
}

impl Changes {
    fn insert(&mut self, key: Digest, body: Vec<u8>, budget: usize) {
        // Upper bounds for bincode's digest and byte-string length.
        let cost = |body: &Vec<u8>| 32 + 9 + body.len();
        if self.cutoff.is_some_and(|first| key >= first) || cost(&body) > budget {
            return;
        }
        self.bytes += cost(&body);
        if let Some(old) = self.entries.insert(key, body) {
            self.bytes -= cost(&old);
        }
        while self.bytes > budget {
            let (evicted, old) = self.entries.pop_last().unwrap();
            self.cutoff = Some(evicted);
            self.bytes -= cost(&old);
        }
    }
}

// Reserve the format tag and the entry count in the serialized snapshot.
const ENTRY_BUDGET: usize = MAX_BYTES as usize - 9 - FORMAT.len();

/// The key of one function's work and the symbols it names.
///
/// Position 0 is the function itself, then the personality routine (when
/// the module has one), then every other symbol in the order the body first
/// names it, then the symbols the relocations of those data name. The
/// digest covers the declaration of each one and nothing else of the
/// module's symbol tables; [`FunctionCache`] saves and restores the work
/// with symbols written as these positions.
pub struct BodyKey {
    digest: Digest,
    symbols: Vec<Symbol>,
    positions: SymbolPositions,
    /// The work looked up a symbol by name that the table lacks (see
    /// [`Self::track`]): its result is not recorded.
    escaped: Cell<bool>,
}

impl BodyKey {
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The symbols the key covers, by position.
    pub fn symbols(&self) -> &[Symbol] {
        &self.symbols
    }

    /// The position of `sym` in the table, if the key covers it.
    pub fn position(&self, sym: Symbol) -> Option<u32> {
        self.positions.get(&sym).copied()
    }

    /// Whether the key covers `sym`.
    pub fn covers(&self, sym: Symbol) -> bool {
        self.positions.contains_key(&sym)
    }

    /// The symbol at `position` in the current module.
    pub fn symbol(&self, position: u32) -> Option<Symbol> {
        self.symbols.get(position as usize).copied()
    }

    /// Marks the work done for this key as having read something the key
    /// does not cover: nothing is recorded for it.
    pub fn escape(&self) {
        self.escaped.set(true);
    }

    pub fn escaped(&self) -> bool {
        self.escaped.get()
    }

    /// Runs `work`, the computation whose result is recorded under this
    /// key. A symbol it looks up by name ([`ModuleDecls::func_by_name`],
    /// [`ModuleDecls::data_by_name`]) is a declaration the key may not
    /// cover: when the key lacks it, or the name is not declared, the result
    /// is not recorded.
    pub fn track<R>(&self, work: impl FnOnce() -> R) -> R {
        struct Restore(Option<Vec<Option<Symbol>>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                LOOKUPS.with_borrow_mut(|l| *l = self.0.take());
            }
        }
        let guard = Restore(LOOKUPS.with_borrow_mut(|l| l.replace(Vec::new())));
        let out = work();
        let found = LOOKUPS.with_borrow_mut(|l| l.take()).unwrap_or_default();
        drop(guard);
        if found.iter().any(|s| s.is_none_or(|s| !self.covers(s))) {
            self.escape();
        }
        out
    }

    /// The symbol a positional `sym` (as saved) stands for in this module.
    fn resolve(&self, sym: Symbol) -> Option<Symbol> {
        let (position, func) = match sym {
            Symbol::Func(id) => (id.0, true),
            Symbol::Data(id) => (id.0, false),
        };
        self.symbol(position).filter(|s| matches!(s, Symbol::Func(_)) == func)
    }

    /// `sym` as a position, of the same kind.
    fn to_position(&self, sym: Symbol) -> Option<Symbol> {
        let position = self.position(sym)?;
        Some(match sym {
            Symbol::Func(_) => Symbol::Func(FuncId(position)),
            Symbol::Data(_) => Symbol::Data(DataId(position)),
        })
    }
}

thread_local! {
    /// The results of name lookups made inside [`BodyKey::track`].
    static LOOKUPS: RefCell<Option<Vec<Option<Symbol>>>> = const { RefCell::new(None) };
}

/// Notes a name lookup for the innermost [`BodyKey::track`].
#[inline]
pub(crate) fn note_lookup(found: Option<Symbol>) {
    let _ = LOOKUPS.try_with(|l| {
        if let Ok(mut l) = l.try_borrow_mut()
            && let Some(l) = l.as_mut()
        {
            l.push(found);
        }
    });
}

/// A cached value that names module symbols. [`FunctionCache::record`]
/// saves it with each symbol replaced by its position in the [`BodyKey`],
/// and [`FunctionCache::restore`] maps the positions back.
pub trait SymbolRefs {
    /// Replaces every symbol the value names with `map` of it. Returns
    /// `false` as soon as `map` returns `None` (the value is then partly
    /// mapped and must be dropped).
    fn map_symbols(&mut self, map: &mut dyn FnMut(Symbol) -> Option<Symbol>) -> bool;
}

/// Plain bytes name no symbol.
impl SymbolRefs for Vec<u8> {
    fn map_symbols(&mut self, _: &mut dyn FnMut(Symbol) -> Option<Symbol>) -> bool {
        true
    }
}

impl SymbolRefs for Function {
    fn map_symbols(&mut self, map: &mut dyn FnMut(Symbol) -> Option<Symbol>) -> bool {
        for inst in &mut self.insts {
            match inst {
                InstData::SymbolAddr { sym, .. } => match map(*sym) {
                    Some(s) => *sym = s,
                    None => return false,
                },
                InstData::TlsAddr { data } => match map(Symbol::Data(*data)) {
                    Some(Symbol::Data(d)) => *data = d,
                    _ => return false,
                },
                InstData::Call { callee, .. } => match map(Symbol::Func(*callee)) {
                    Some(Symbol::Func(g)) => *callee = g,
                    _ => return false,
                },
                _ => {}
            }
        }
        true
    }
}

/// The symbols an instruction names.
#[inline]
fn inst_symbol(inst: &InstData) -> Option<Symbol> {
    match *inst {
        InstData::SymbolAddr { sym, .. } => Some(sym),
        InstData::TlsAddr { data } => Some(Symbol::Data(data)),
        InstData::Call { callee, .. } => Some(Symbol::Func(callee)),
        _ => None,
    }
}

/// A [`BodyKey`]'s symbols while it is built.
struct Table {
    symbols: Vec<Symbol>,
    positions: SymbolPositions,
    nf: usize,
    nd: usize,
}

impl Table {
    /// Gives `s` the next position unless it has one. `None` for a symbol
    /// the module does not declare.
    fn add(&mut self, s: Symbol) -> Option<()> {
        let declared = match s {
            Symbol::Func(g) => g.index() < self.nf,
            Symbol::Data(d) => d.index() < self.nd,
        };
        if !declared {
            return None;
        }
        let symbols = &mut self.symbols;
        self.positions.entry(s).or_insert_with(|| {
            symbols.push(s);
            symbols.len() as u32 - 1
        });
        Some(())
    }
}

/// Summary facts of a callee that a phase reads (see
/// [`FunctionCache::key_with_state`]).
pub type CalleeFacts<'a> = &'a dyn Fn(FuncId) -> (u128, bool);

pub struct FunctionCache {
    path: PathBuf,
    extension: String,
    min_insts: usize,
    counters: Arc<ScopeCounters>,
    phase_hits: AtomicUsize,
    common: blake3::Hasher,
    /// Lazily computed digests of the declarations, by ID. Only those some
    /// key reaches are computed. A data digest leaves out the symbols its
    /// relocations name, which each key hashes by position.
    funcs: Vec<OnceLock<Digest>>,
    data: Vec<OnceLock<Digest>>,
    previous: Snapshot,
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

fn hash_func_decl(d: &crate::FuncDecl) -> Digest {
    let mut buf = Vec::with_capacity(64 + d.name.len());
    let mut w = crate::wire::Writer::new(&mut buf);
    crate::wire::write_func_decl(&mut w, d);
    w.varu32(d.nocapture);
    *blake3::hash(&buf).as_bytes()
}

/// The data declaration with each relocation's target written as its kind
/// only: the key adds the targets by position.
fn hash_data_shape(d: &crate::DataDecl) -> Digest {
    let none = SymbolPositions::default();
    let mut buf = Vec::with_capacity(32 + d.name.len() + d.bytes.len() + d.relocs.len() * 20);
    let mut w = crate::wire::Writer::positional(&mut buf, &none);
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

thread_local! {
    static KEY_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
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
        // What every key of the phase shares: the module flags. The
        // declarations are per key, those its function reaches.
        let mut common = blake3::Hasher::new();
        common.update(FORMAT);
        common.update(path.file_name()?.as_encoded_bytes());
        common.update(&hash_value(&context()));
        let flags = (d.unwind as u8)
            | ((d.unreachable_traps as u8) << 1)
            | ((d.no_trap_after_noreturn as u8) << 2)
            | ((d.personality.is_some() as u8) << 3)
            | ((d.ptr_32 as u8) << 4)
            | ((d.wasm_simd() as u8) << 5)
            | ((d.commute_float_nans as u8) << 6)
            | ((d.msvc_eh as u8) << 7);
        // The flags byte above is full. Bit 0: x86-64-specific cost
        // decisions (`tagsplit` in the early pipeline, the vectorizers in
        // the late one, both cached per function). Bit 1: aarch64 target
        // (arch-dependent target-feature implications). Bit 2: whole-program
        // visibility mode. Bit 3: unordered zeros in `fmin` and `fmax`.
        // Bit 4: the module records where each body comes from (`home`).
        // Bit 5: the target has dot products (the vectorizer uses them).
        let flags2 = (d.x86_64 as u8)
            | ((d.aarch64 as u8) << 1)
            | ((d.whole_program as u8) << 2)
            | ((d.unordered_float_zeros as u8) << 3)
            | ((!d.home.is_empty() as u8) << 4)
            | ((d.dot_product as u8) << 5);
        // Bit 0: `#![no_builtins]` (no pass may make library calls). The
        // next byte: the `errno` accessors the module defines, which alias
        // analysis asks about. (`stack_slots` reads a function's debug
        // variables, which its own key holds.)
        let flags3 = d.no_builtins as u8;
        // Every wasm feature (`simd128` is also bit 5 of the flags): a body
        // optimized for one set is not another set's.
        common.update(&[flags, flags2, flags3, d.errno_accessors_defined(), d.wasm_features.bits()]);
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

    /// The key of `f`, the body of function `fid`. See [`BodyKey`].
    pub fn key(&self, fid: FuncId, f: &Function, decls: &ModuleDecls) -> Option<BodyKey> {
        self.key_with_state(fid, f, decls, 0, None)
    }

    /// [`Self::key`] of work that also reads `state`, a value its caller
    /// derives for this function outside `f` (the passes known clean, say),
    /// and, through `facts`, what is known of each function the key covers
    /// (its summary). `None` when the function is not cached: too small,
    /// profiled, or naming a symbol the module does not declare.
    pub fn key_with_state(
        &self,
        fid: FuncId,
        f: &Function,
        decls: &ModuleDecls,
        state: u128,
        facts: Option<CalleeFacts<'_>>,
    ) -> Option<BodyKey> {
        if f.insts.len() < self.min_insts || f.pgo_entry_count.is_some() || !f.pgo_block_counts.is_empty() {
            return None;
        }
        // Removed instructions can retain a reference to a stripped trailing
        // declaration. Such a body is simply uncached.
        let (nf, nd) = (self.funcs.len().min(decls.funcs.len()), self.data.len().min(decls.datas.len()));
        let mut table = Table { symbols: Vec::with_capacity(16), positions: SymbolPositions::default(), nf, nd };
        table.add(Symbol::Func(fid))?;
        if let Some(p) = decls.personality {
            table.add(Symbol::Func(p))?;
        }
        for inst in &f.insts {
            if let Some(s) = inst_symbol(inst) {
                table.add(s)?;
            }
        }
        // Late passes can read the data a symbol_addr names, and fold a
        // load of a relocation into a new symbol_addr (of a function too,
        // which a call can then name). Include the whole reachable data
        // graph, even when a particular pass reads less.
        let mut next = 0;
        while let Some(&s) = table.symbols.get(next) {
            next += 1;
            if let Symbol::Data(d) = s {
                for r in &decls.data(d).relocs {
                    table.add(r.target)?;
                }
            }
        }
        let Table { symbols, positions, .. } = table;
        let mut h = self.common.clone();
        h.update(&state.to_le_bytes());
        h.update(&(symbols.len() as u64).to_le_bytes());
        // The body, naming each symbol by position.
        let mut hash_body = |buf: &mut Vec<u8>| {
            buf.clear();
            crate::wire::write_function(&mut crate::wire::Writer::positional(buf, &positions), f, true);
            h.update(&(buf.len() as u64).to_le_bytes());
            h.update(buf);
            trim_hash_buffer(buf);
        };
        if KEY_SCRATCH.try_with(|buf| hash_body(&mut buf.borrow_mut())).is_err() {
            hash_body(&mut Vec::new());
        }
        // Each symbol's declaration. Where a body comes from is compared
        // between functions only: number those origins in order of use.
        let mut homes: SmallVec<[u32; 8]> = SmallVec::new();
        for &s in &symbols {
            match s {
                Symbol::Func(g) => {
                    h.update(&[0]);
                    h.update(self.funcs[g.index()].get_or_init(|| hash_func_decl(decls.func(g))));
                    match decls.home.get(g.index()).copied() {
                        None => h.update(&[0]),
                        Some(home) if home >= HOME_SHARED => h.update(&[1]).update(&home.to_le_bytes()),
                        Some(home) => {
                            let class = homes.iter().position(|&x| x == home).unwrap_or_else(|| {
                                homes.push(home);
                                homes.len() - 1
                            });
                            h.update(&[2]).update(&(class as u32).to_le_bytes())
                        }
                    };
                    if let Some(facts) = facts {
                        let (summary, flag) = facts(g);
                        h.update(&summary.to_le_bytes()).update(&[flag as u8]);
                    }
                }
                Symbol::Data(d) => {
                    let decl = decls.data(d);
                    h.update(&[1]);
                    h.update(self.data[d.index()].get_or_init(|| hash_data_shape(decl)));
                    for r in &decl.relocs {
                        h.update(&positions[&r.target].to_le_bytes());
                    }
                }
            }
        }
        // The relative order of the IDs of each kind: a pass that orders
        // the symbols it meets by ID (a sorted list of callees) sees the
        // same order under every key that matches.
        let mut by_id: SmallVec<[(bool, u32, u32); 32]> = symbols
            .iter()
            .enumerate()
            .map(|(position, s)| match *s {
                Symbol::Func(g) => (false, g.0, position as u32),
                Symbol::Data(d) => (true, d.0, position as u32),
            })
            .collect();
        by_id.sort_unstable();
        for (_, _, position) in by_id {
            h.update(&position.to_le_bytes());
        }
        // Codegen pins debug-variable stack slots and emits `debug_slots`
        // based on `decls.debug.vars` for this function. Hash those exact
        // inputs so debug-variable changes invalidate the cached body/code.
        if let Some(dbg) = decls.debug.as_deref()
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
        Some(BodyKey {
            digest: *h.finalize().as_bytes(),
            symbols,
            positions,
            escaped: Cell::new(false),
        })
    }

    /// The saved entry of `key`, marked as used by this build.
    fn saved(&self, key: &BodyKey) -> Option<&[u8]> {
        let saved = self.previous.get(&key.digest)?;
        saved.used.store(true, Ordering::Relaxed);
        Some(&saved.body)
    }

    /// Whether `f` names only symbols `key` covers.
    fn covers_function(key: &BodyKey, f: &Function) -> bool {
        f.insts.iter().filter_map(inst_symbol).all(|s| key.covers(s))
    }

    /// Restore a generic bincode-serialized cache payload (e.g. `CompiledFunction`).
    /// For [`Function`] bodies, use [`Self::restore_function`] or
    /// [`Self::restore_with_function`] so fields skipped by `Function`'s legacy
    /// serde layout (`ptr_32`, `stack_protector`, `opt_size`) are preserved.
    pub fn restore<T: serde::de::DeserializeOwned + SymbolRefs>(&self, key: &BodyKey) -> Option<T> {
        let Some(saved) = self.saved(key) else {
            self.note_miss();
            return None;
        };
        let mut slice = saved;
        let Some(mut value) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_BYTES)
            .deserialize_from::<_, T>(&mut slice)
            .ok()
            .filter(|_| slice.is_empty())
        else {
            self.note_miss();
            return None;
        };
        if !value.map_symbols(&mut |s| key.resolve(s)) {
            self.note_miss();
            return None;
        }
        self.note_hit();
        Some(value)
    }

    /// Record a generic bincode-serialized cache payload (e.g. `CompiledFunction`).
    /// For [`Function`] bodies, use [`Self::record_function`] or
    /// [`Self::record_with_function`]. Nothing is recorded when the value
    /// names a symbol the key does not cover.
    pub fn record<T: serde::Serialize + SymbolRefs + Clone>(&self, key: &BodyKey, value: &T) {
        if key.escaped() {
            return;
        }
        let mut value = value.clone();
        if !value.map_symbols(&mut |s| key.to_position(s)) {
            return;
        }
        let mut body = Vec::new();
        if bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .serialize_into(&mut body, &value)
            .is_ok()
        {
            self.changed.lock().unwrap().insert(key.digest, body, ENTRY_BUDGET);
        }
    }

    /// Decodes a saved [`Function`], naming the symbols of this module.
    fn read_function(key: &BodyKey, bytes: &[u8]) -> Option<Function> {
        let mut r = crate::wire::Reader::new(bytes);
        let (mut f, _) = crate::wire::read_function(&mut r, None).ok().filter(|_| r.is_empty())?;
        f.map_symbols(&mut |s| key.resolve(s)).then_some(f)
    }

    /// Encodes `f` with its symbols as positions, if `key` covers them.
    fn write_function(key: &BodyKey, f: &Function, body: &mut Vec<u8>) -> bool {
        if key.escaped() || !Self::covers_function(key, f) {
            return false;
        }
        crate::wire::write_function(&mut crate::wire::Writer::positional(body, &key.positions), f, true);
        true
    }

    /// Restore a [`Function`] encoded in the lossless wire format.
    pub fn restore_function(&self, key: &BodyKey) -> Option<Function> {
        let Some(f) = self.saved(key).and_then(|saved| Self::read_function(key, saved)) else {
            self.note_miss();
            return None;
        };
        self.note_hit();
        Some(f)
    }

    /// Record a [`Function`] in the lossless wire format (preserving `ptr_32`,
    /// `stack_protector`, `opt_size`, etc.).
    pub fn record_function(&self, key: &BodyKey, f: &Function) {
        let mut body = Vec::new();
        if Self::write_function(key, f, &mut body) {
            self.changed.lock().unwrap().insert(key.digest, body, ENTRY_BUDGET);
        }
    }

    /// Restore `(meta, Function)` encoded as `[u32 meta_len][bincode meta][wire function]`.
    /// `meta` names no symbol by ID: a caller saves [`BodyKey::position`]s.
    pub fn restore_with_function<M: serde::de::DeserializeOwned>(&self, key: &BodyKey) -> Option<(M, Function)> {
        let restored = self.saved(key).and_then(|saved| {
            let (len_bytes, rest) = saved.split_first_chunk::<4>()?;
            let meta_len = u32::from_le_bytes(*len_bytes) as usize;
            let (meta_bytes, func_bytes) = rest.split_at_checked(meta_len)?;
            let mut slice = meta_bytes;
            let meta = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(MAX_BYTES)
                .deserialize_from(&mut slice)
                .ok()
                .filter(|_| slice.is_empty())?;
            Some((meta, Self::read_function(key, func_bytes)?))
        });
        match restored {
            Some(restored) => {
                self.note_hit();
                Some(restored)
            }
            None => {
                self.note_miss();
                None
            }
        }
    }

    /// Record `(meta, Function)` as `[u32 meta_len][bincode meta][wire function]`.
    pub fn record_with_function<M: serde::Serialize>(&self, key: &BodyKey, meta: &M, f: &Function) {
        if self.previous.contains_key(&key.digest) {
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
        if Self::write_function(key, f, &mut body) {
            self.changed.lock().unwrap().insert(key.digest, body, ENTRY_BUDGET);
        }
    }

    pub fn publish(self) {
        let changes = self.changed.into_inner().unwrap();
        let unused = self.previous.values().filter(|s| !s.used.load(Ordering::Relaxed)).count();
        // A handful of misses costs less to redo than replacing a large
        // snapshot; so do a few entries no function of this build uses.
        if changes.entries.len() <= self.previous.len() / 100
            && changes.cutoff.is_none()
            && unused <= self.previous.len() / 4
        {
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

fn publish_sync(path: PathBuf, mut changes: Changes, previous: Snapshot) {
    use std::io::Write;
    // Keep what this build used; drop entries of functions that changed or
    // are gone.
    for (key, saved) in previous {
        if saved.used.into_inner() && !changes.entries.contains_key(&key) {
            changes.insert(key, saved.body, ENTRY_BUDGET);
        }
    }
    let entries: Vec<Entry> = std::mem::take(&mut changes.entries)
        .into_iter()
        .map(|(key, body)| Entry { key, body })
        .collect();
    let mut bytes = FORMAT.to_vec();
    if bincode::DefaultOptions::new()
        .with_limit(MAX_BYTES)
        .serialize_into(&mut bytes, &entries)
        .is_err()
    {
        return;
    }
    drop(entries);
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
    let decoded;
    let payload = if let Some(block) = payload.strip_prefix(PACKED) {
        let (size, data) = lz4_flex::block::uncompressed_size(block).ok()?;
        if size as u64 > MAX_BYTES || size > data.len().saturating_mul(255) {
            return None;
        }
        decoded = lz4_flex::block::decompress(data, size).ok()?;
        if decoded.len() != size {
            return None;
        }
        &decoded
    } else {
        payload
    };
    // A snapshot of another format (one keyed by function ID, before
    // `FORMAT`) restores nothing.
    let entries: Vec<Entry> = bincode::DefaultOptions::new()
        .with_limit(MAX_BYTES)
        .deserialize(payload.strip_prefix(FORMAT)?)
        .ok()?;
    Some(
        entries
            .into_iter()
            .map(|e| (e.key, Saved { body: e.body, used: AtomicBool::new(false) }))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataKind, DataReloc, Linkage, Signature, ValueList};
    use std::fmt::Write as _;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("forge-body-cache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn wire(f: &Function) -> Vec<u8> {
        let mut bytes = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), f, true);
        bytes
    }

    #[test]
    fn bounded_snapshots_ignore_worker_completion_order() {
        fn snapshot(order: &[u8], budget: usize) -> (Vec<u8>, Vec<u8>) {
            let mut changes = Changes::default();
            for &id in order {
                let body = vec![id; [14, 5, 25, 1][id as usize]];
                changes.insert([id; 32], body, budget);
            }
            let ids = changes.entries.keys().map(|k| k[0]).collect();
            let entries: Vec<Entry> = changes.entries.into_iter().map(|(key, body)| Entry { key, body }).collect();
            let bytes = bincode::DefaultOptions::new().serialize(&entries).unwrap();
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
        let dir = scratch("packed");
        let path = dir.join("test.early");
        let key = [11; 32];
        let body = vec![42; 128 << 10];
        let entries = vec![Entry { key, body: body.clone() }];
        let raw = [FORMAT, &bincode::DefaultOptions::new().serialize(&entries).unwrap()].concat();
        let packed = pack_snapshot(raw.clone());
        assert!(packed.starts_with(PACKED));
        assert!(packed.len() < raw.len() / 2);
        let write = |payload: &[u8]| {
            let digest = blake3::hash(payload);
            std::fs::write(&path, [digest.as_bytes().as_slice(), payload].concat()).unwrap();
        };
        for payload in [&raw, &packed] {
            write(payload);
            assert_eq!(read_snapshot(&path).unwrap()[&key].body, body);
        }
        write(&packed[..packed.len() / 2]);
        assert!(read_snapshot(&path).is_none());
        write(&[PACKED, &u32::MAX.to_le_bytes(), &[0; 8]].concat());
        assert!(read_snapshot(&path).is_none());
        // A snapshot of the format before `FORMAT` (entries by function ID)
        // restores nothing, packed or not.
        let mut legacy = FxHashMap::default();
        legacy.insert(FuncId::new(7), Entry { key, body: body.clone() });
        let legacy = bincode::DefaultOptions::new().serialize(&legacy).unwrap();
        for payload in [pack_snapshot(legacy.clone()), legacy] {
            write(&payload);
            assert!(read_snapshot(&path).is_none());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn snapshot_matches_the_function_and_its_transitive_inputs() {
        let dir = scratch("transitive");
        let path = dir.join("test.bodies");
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
            // `f0` calls `f1`; `f2` is unrelated.
            f.insts.push(InstData::Call { callee: FuncId::new(1), args: ValueList::EMPTY });
            let snapshot =
                |m: &Module, settings: u32| FunctionCache::open(m, "bodies", || settings).unwrap();
            let key = |c: &FunctionCache, m: &Module| c.key(id, m.body(id).unwrap(), &m.decls).unwrap();
            let digest = |c: &FunctionCache, m: &Module| key(c, m).digest();
            let c = snapshot(&m, 3);
            let original = key(&c, &m);
            c.record_function(&original, m.body(id).unwrap());
            c.publish();

            let c = snapshot(&m, 3);
            let restored = c.restore_function(&original).unwrap();
            assert_eq!(wire(&restored), wire(m.body(id).unwrap()));
            let original = original.digest();
            m.decls.define_data(other, 1, vec![17], vec![]);
            assert_eq!(original, digest(&snapshot(&m, 3), &m));
            m.decls.datas[byte.index()].bytes[0] += 1;
            assert_ne!(original, digest(&snapshot(&m, 3), &m));
            m.decls.datas[byte.index()].bytes[0] -= 1;
            assert_ne!(original, digest(&snapshot(&m, 2), &m));
            m.decls.funcs[1].nounwind = true;
            assert_ne!(original, digest(&snapshot(&m, 3), &m));
            m.decls.funcs[1].nounwind = false;
            m.decls.funcs[1].nocapture = 1;
            assert_ne!(original, digest(&snapshot(&m, 3), &m));
            m.decls.funcs[1].nocapture = 0;
            // A function the body does not reach is not part of its key.
            m.decls.funcs[2].nounwind = true;
            m.decls.funcs[2].nocapture = 1;
            assert_eq!(original, digest(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_cap = 1;
            assert_ne!(original, digest(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_cap = 0;
            m.bodies[0].as_mut().unwrap().opt_size = crate::OptSize::Size;
            assert_ne!(original, digest(&snapshot(&m, 3), &m));
            m.bodies[0].as_mut().unwrap().opt_size = crate::OptSize::None;
            let key_now = key(&snapshot(&m, 3), &m);
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[0] ^= 1;
            std::fs::write(&path, &bytes).unwrap();
            assert!(snapshot(&m, 3).restore_function(&key_now).is_none());
            std::fs::write(&path, &bytes[..12]).unwrap();
            assert!(read_snapshot(&path).is_none());
            let invalid = crate::DataId::new(m.decls.datas.len());
            m.bodies[0]
                .as_mut()
                .unwrap()
                .insts
                .push(InstData::TlsAddr { data: invalid });
            assert!(snapshot(&m, 3).key(id, m.body(id).unwrap(), &m.decls).is_none());
            m.decls.debug = Some(Default::default());
            assert!(FunctionCache::open(&m, "bodies", || 3).is_none());
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn async_publish_and_prefetch_roundtrip_across_scopes() {
        let dir = scratch("async");
        let path = dir.join("unit.bodies");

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
                let k = c.key(id, m.body(id).unwrap(), &m.decls).unwrap();
                keys[i] = k.digest();
                c.record(&k, &vec![i as u8; 16]);
                c.publish();
            }
        });
        // Second scope triggers background prefetch of all three extensions.
        with_body_cache(Some(path.clone()), || {
            for (i, ext) in ["early", "bodies", "codegen"].iter().enumerate() {
                let c = FunctionCache::open(&m, ext, || i as u8).unwrap();
                let k = c.key(id, m.body(id).unwrap(), &m.decls).unwrap();
                assert_eq!(k.digest(), keys[i]);
                let restored: Vec<u8> = c.restore(&k).unwrap();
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
        let dir = scratch("wasm-features");
        let path = dir.join("wasm32.bodies");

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
                FunctionCache::open(m, "bodies", || 3u8).unwrap().key(id, m.body(id).unwrap(), &m.decls).unwrap().digest()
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
        let dir = scratch("ptr32");
        let path = dir.join("wasm32.bodies");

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

        let meta = vec![(1u32, (0x1234u128, true))];
        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            let key_bodies = bodies.key(id, m.body(id).unwrap(), &m.decls).unwrap();
            bodies.record_function(&key_bodies, m.body(id).unwrap());
            bodies.publish();

            let early = FunctionCache::open(&m, "early", || 3u8).unwrap();
            let key_early = early.key(id, m.body(id).unwrap(), &m.decls).unwrap();
            early.record_with_function(&key_early, &meta, m.body(id).unwrap());
            early.publish();
        });

        with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            let key_bodies = bodies.key(id, m.body(id).unwrap(), &m.decls).unwrap();
            let restored = bodies.restore_function(&key_bodies).unwrap();
            assert!(restored.ptr_32, "ptr_32 must survive FunctionCache round-trip");
            assert_eq!(restored.stack_protector, crate::StackProtector::Strong);
            assert_eq!(restored.opt_size, crate::OptSize::Size);
            assert_eq!(restored.opt_cap, 2);

            let early = FunctionCache::open(&m, "early", || 3u8).unwrap();
            let key_early = early.key(id, m.body(id).unwrap(), &m.decls).unwrap();
            let (restored_meta, restored_early) =
                early.restore_with_function::<Vec<(u32, (u128, bool))>>(&key_early).unwrap();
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
            assert!(bodies.key(id, m.body(id).unwrap(), &m.decls).is_none());
        });

        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Every module-level flag the optimizer reads is part of the body key:
    /// `x86_64`, for one, changes cost decisions (`tagsplit`, the
    /// vectorizers). A store reused under another flag must not hand out a
    /// body optimized under the first: that is a stale hit.
    #[test]
    fn function_cache_key_covers_every_module_flag() {
        let dir = scratch("flags");
        let path = dir.join("unit.bodies");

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
        let key = |c: &FunctionCache, m: &Module| c.key(id, m.body(id).unwrap(), &m.decls).unwrap();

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
        let flips: [Flip; 13] = [
            ("unwind", |m| m.decls.unwind = true),
            ("unreachable_traps", |m| m.decls.unreachable_traps = true),
            ("no_trap_after_noreturn", |m| m.decls.no_trap_after_noreturn = true),
            ("commute_float_nans", |m| m.decls.commute_float_nans = true),
            ("unordered_float_zeros", |m| m.decls.unordered_float_zeros = true),
            ("personality", |m| m.decls.personality = Some(FuncId::new(1))),
            ("ptr_32", |m| m.decls.ptr_32 = true),
            ("wasm_simd", |m| m.decls.wasm_features.insert(crate::WasmFeatures::SIMD128)),
            ("msvc_eh", |m| m.decls.msvc_eh = true),
            ("x86_64", |m| m.decls.x86_64 = true),
            ("aarch64", |m| m.decls.aarch64 = true),
            ("dot_product", |m| m.decls.dot_product = true),
            ("home", |m| m.decls.home = vec![0; m.decls.funcs.len()]),
        ];
        for (name, flip) in flips {
            let mut changed = m.clone();
            flip(&mut changed);
            let c = open(&changed);
            let k = key(&c, &changed);
            assert_ne!(base.digest(), k.digest(), "{name} must change the body key");
            assert!(c.restore_function(&k).is_none(), "{name}: restored a body recorded for another module");
        }

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn per_cgu_opts_support_non_whole_program_debug_vars_and_stats() {
        let dir = scratch("cgu-opts");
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
            let k_early = early.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(early.restore_with_function::<u64>(&k_early).is_none());
            early.record_with_function(&k_early, &7u64, m.body(id0).unwrap());
            early.publish();

            let bodies = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k_bodies = bodies.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(bodies.restore_function(&k_bodies).is_none());
            bodies.record_function(&k_bodies, m.body(id0).unwrap());
            bodies.publish();

            let codegen = FunctionCache::open(&m, "codegen", || 1u8).unwrap();
            let k_cg = codegen.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(codegen.restore::<Vec<u8>>(&k_cg).is_none());
            codegen.record(&k_cg, &vec![1u8, 2, 3]);
            codegen.publish();
            k_bodies.digest()
        });
        assert_eq!(cold_stats.early, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(cold_stats.bodies, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(cold_stats.codegen, PhaseStats { hits: 0, misses: 1 });

        // Warm build hits and counts hits; rejecting a restored early entry
        // via `record_with_function` flips that hit back into a miss.
        let (_, warm_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = early.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(early.restore_with_function::<u64>(&k_early).is_some());
            early.record_with_function(&k_early, &8u64, m.body(id0).unwrap());
            early.publish();

            let bodies = FunctionCache::open(&m, "bodies", || 1u8).unwrap();
            let k_bodies = bodies.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert_eq!(k_bodies.digest(), k0);
            assert!(bodies.restore_function(&k_bodies).is_some());
            bodies.publish();

            let codegen = FunctionCache::open(&m, "codegen", || 1u8).unwrap();
            let k_cg = codegen.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert_eq!(codegen.restore::<Vec<u8>>(&k_cg).unwrap(), vec![1u8, 2, 3]);
            codegen.publish();
        });
        assert_eq!(warm_stats.early, PhaseStats { hits: 0, misses: 1 });
        assert_eq!(warm_stats.bodies, PhaseStats { hits: 1, misses: 0 });
        assert_eq!(warm_stats.codegen, PhaseStats { hits: 1, misses: 0 });

        // Calling `record_with_function` for an existing key without a prior hit
        // (e.g. after a corrupt decode miss) must never underflow `hits`.
        let (_, no_underflow_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let early = FunctionCache::open(&m, "early", || 1u8).unwrap();
            let k_early = early.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            early.record_with_function(&k_early, &9u64, m.body(id0).unwrap());
            early.publish();
        });
        assert_eq!(no_underflow_stats.early, PhaseStats { hits: 0, misses: 0 });

        // Flipping `whole_program` changes the key.
        let mut wp = m.clone();
        wp.decls.whole_program = true;
        let (k_wp, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&wp, "bodies", || 1u8).unwrap();
            c.key(id0, wp.body(id0).unwrap(), &wp.decls).unwrap().digest()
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
            c.key(id0, with_dbg.body(id0).unwrap(), &with_dbg.decls).unwrap().digest()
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
            c.key(id0, with_dbg.body(id0).unwrap(), &with_dbg.decls).unwrap().digest()
        });
        assert_ne!(k0, k_dbg_self, "debug vars on id0 must change id0's key");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn per_cgu_body_cache_isolates_opt_target_features_and_debuginfo() {
        let dir = scratch("isolation");
        let path = dir.join("cgu-iso.fcache");

        let mut m = Module::new();
        m.decls.whole_program = false;
        for i in 0..16 {
            let name = format!("fn_{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Export);
            let mut f = Function::new(name, Signature::default());
            f.insts.resize(32, InstData::Trap { code: crate::TrapCode(1) });
            f.results.resize(32, crate::Results::default());
            m.define_func(id, f);
        }
        let id0 = FuncId::new(0);
        let opts = BodyCacheOptions {
            allow_non_whole_program: true,
            allow_debug: true,
            min_funcs: 16,
            min_insts: 32,
        };

        // Populate a baseline O1 entry with no extra target features and no debuginfo.
        let (base_key, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&m, "codegen", || (1u8, "base-features", 0u8)).unwrap();
            let k = c.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert!(c.restore::<Vec<u8>>(&k).is_none());
            c.record(&k, &vec![0xAAu8, 0xBB, 0xCC]);
            c.publish();
            k.digest()
        });

        // Different opt-level (`extra` parameter), target features, or debuginfo
        // must produce distinct keys and never return the stale baseline payload.
        for (label, extra) in [
            ("opt-level O2", (2u8, "base-features", 0u8)),
            ("target-feature +crc", (1u8, "base-features,+crc", 0u8)),
            ("debuginfo=2", (1u8, "base-features", 2u8)),
        ] {
            let (changed_key, stats) = with_body_cache_opts(Some(path.clone()), opts, || {
                let c = FunctionCache::open(&m, "codegen", || extra).unwrap();
                let k = c.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
                assert!(
                    c.restore::<Vec<u8>>(&k).is_none(),
                    "{label} must never restore stale cached body"
                );
                k.digest()
            });
            assert_ne!(base_key, changed_key, "{label} must produce a distinct body key");
            assert_eq!(stats.codegen.hits, 0, "{label} must have 0 cache hits");
        }

        // Different module-level arch / feature flags must also isolate keys.
        let mut with_wasm_simd = m.clone();
        with_wasm_simd.decls.wasm_features.insert(crate::WasmFeatures::SIMD128);
        let (simd_key, _) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&with_wasm_simd, "codegen", || (1u8, "base-features", 0u8)).unwrap();
            let k = c.key(id0, with_wasm_simd.body(id0).unwrap(), &with_wasm_simd.decls).unwrap();
            assert!(c.restore::<Vec<u8>>(&k).is_none());
            k.digest()
        });
        assert_ne!(base_key, simd_key, "target SIMD feature change must change body key");

        // Same config still hits cleanly.
        let (_, hit_stats) = with_body_cache_opts(Some(path.clone()), opts, || {
            let c = FunctionCache::open(&m, "codegen", || (1u8, "base-features", 0u8)).unwrap();
            let k = c.key(id0, m.body(id0).unwrap(), &m.decls).unwrap();
            assert_eq!(k.digest(), base_key);
            assert_eq!(c.restore::<Vec<u8>>(&k).unwrap(), vec![0xAA, 0xBB, 0xCC]);
        });
        assert_eq!(hit_stats.codegen.hits, 1);

        let _ = std::fs::remove_dir_all(dir);
    }

    /// A module whose `@f` reaches `@callee` (a call), `@table` (whose
    /// relocations name `@vfn` and `@byte`) and `@counter` (thread-local),
    /// after `pad_funcs` functions and `pad_data` data objects that nothing
    /// reaches: they move up the ID of every symbol of `@f`. `swap` declares
    /// `@vfn` before `@callee`, which reverses the order of their IDs.
    fn reach_module(pad_funcs: usize, pad_data: usize, swap: bool) -> (Module, FuncId) {
        let mut ir = String::new();
        for i in 0..pad_data {
            writeln!(ir, "data @pad_data{i} local rodata align 1 = \"p\"").unwrap();
        }
        for i in 0..pad_funcs {
            writeln!(ir, "func @pad{i}(i64) -> i64 local {{\nblock0(x: i64):\n  y = call @unrelated(x)\n  return y\n}}").unwrap();
        }
        let (first, second) = if swap { ("vfn", "callee") } else { ("callee", "vfn") };
        writeln!(ir, "decl @{first}(i64) -> i64 import\ndecl @{second}(i64) -> i64 import").unwrap();
        ir.push_str(concat!(
            "decl @unrelated(i64) -> i64 import\n",
            "data @byte local rodata align 1 = \"*\"\n",
            "data @table local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @vfn reloc 8 @byte+1\n",
            "data @counter local tls align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\n",
            "data @other local rodata align 1 = \"o\"\n",
            "func @f(i64) -> i64 export {\nblock0(v0: i64):\n",
            "  t = symbol_addr @table\n  c = tls_addr @counter\n  r = call @callee(v0)\n",
        ));
        let mut last = "r".to_string();
        for i in 0..32 {
            writeln!(ir, "  s{i} = iadd {last}, v0").unwrap();
            last = format!("s{i}");
        }
        writeln!(ir, "  return {last}\n}}").unwrap();
        for i in 0..512 {
            writeln!(ir, "func @filler{i}() local {{\nblock0:\n  return\n}}").unwrap();
        }
        let mut m = crate::parse::parse_module(&ir).unwrap();
        m.decls.whole_program = true;
        let f = m.decls.func_by_name("f").unwrap();
        (m, f)
    }

    fn func(m: &Module, name: &str) -> FuncId {
        m.decls.func_by_name(name).unwrap()
    }

    fn data(m: &Module, name: &str) -> crate::DataId {
        m.decls.data_by_name(name).unwrap()
    }

    /// The key of a body covers every declaration it reaches and no other:
    /// changing one it reaches (directly, through data, as the personality
    /// routine, in its summary facts, its origin) misses; changing or
    /// adding one it does not reach hits.
    #[test]
    fn body_key_covers_reachable_declarations_only() {
        let dir = scratch("reachable");
        let path = dir.join("unit.bodies");
        let (base, fid) = reach_module(0, 0, false);
        let key = |m: &Module, state: u128, facts: Option<CalleeFacts<'_>>| {
            with_body_cache(Some(path.clone()), || {
                let c = FunctionCache::open(m, "bodies", || 3u8).unwrap();
                c.key_with_state(fid, m.body(fid).unwrap(), &m.decls, state, facts).unwrap().digest()
            })
        };
        let original = key(&base, 0, None);
        type Edit = (&'static str, fn(&mut Module));
        let reached: &[Edit] = &[
            ("callee nounwind", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].nounwind = true }),
            ("callee cold", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].cold = true }),
            ("callee noreturn", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].noreturn = true }),
            ("callee nocapture", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].nocapture = 1 }),
            ("callee align", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].align = 16 }),
            ("callee linkage", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].linkage = Linkage::WeakImport }),
            ("callee signature", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].sig.params.clear() }),
            ("callee inline hint", |m| { let g = func(m, "callee"); m.decls.funcs[g.index()].inline = crate::InlineHint::Never }),
            ("callee target features", |m| {
                let g = func(m, "callee");
                m.decls.funcs[g.index()].target_features = crate::TargetFeatures::new(vec!["avx2".into()]);
            }),
            ("function through data", |m| { let g = func(m, "vfn"); m.decls.funcs[g.index()].nounwind = true }),
            ("data bytes through data", |m| { let d = data(m, "byte"); m.decls.datas[d.index()].bytes[0] = b'+' }),
            ("data bytes", |m| { let d = data(m, "table"); m.decls.datas[d.index()].bytes[15] = 1 }),
            ("relocation addend", |m| { let d = data(m, "table"); m.decls.datas[d.index()].relocs[1].addend = 2 }),
            ("relocation target", |m| {
                let (d, g) = (data(m, "table"), func(m, "unrelated"));
                m.decls.datas[d.index()].relocs[0].target = Symbol::Func(g);
            }),
            ("thread-local alignment", |m| { let d = data(m, "counter"); m.decls.datas[d.index()].align = 16 }),
            ("thread-local kind", |m| { let d = data(m, "counter"); m.decls.datas[d.index()].kind = DataKind::Writable }),
            ("data name", |m| { let d = data(m, "byte"); m.decls.datas[d.index()].name = "byte2".into() }),
            ("personality routine", |m| m.decls.personality = Some(func(m, "unrelated"))),
            ("callee and vfn IDs in the other order", |m| *m = reach_module(0, 0, true).0),
        ];
        for (name, edit) in reached {
            let mut m = base.clone();
            edit(&mut m);
            assert_ne!(original, key(&m, 0, None), "{name} must change the key");
        }
        let unreached: &[Edit] = &[
            ("unrelated nounwind", |m| { let g = func(m, "unrelated"); m.decls.funcs[g.index()].nounwind = true }),
            ("unrelated data", |m| { let d = data(m, "other"); m.decls.datas[d.index()].bytes[0] = b'x' }),
            ("filler body", |m| { let g = func(m, "filler7"); m.bodies[g.index()].as_mut().unwrap().opt_cap = 1 }),
            ("new declarations", |m| {
                m.declare_func("late", Signature::default(), Linkage::Import);
                m.declare_data("late_data", Linkage::Local, DataKind::ReadOnly);
            }),
        ];
        for (name, edit) in unreached {
            let mut m = base.clone();
            edit(&mut m);
            assert_eq!(original, key(&m, 0, None), "{name} must keep the key");
        }
        // Origins (`home`, after a merge) count by which reached functions
        // share one, not by their numbers.
        let callee = func(&base, "callee");
        let unrelated = func(&base, "unrelated");
        let with_home = |home: &dyn Fn(FuncId) -> u32| {
            let mut m = base.clone();
            m.decls.home = (0..m.decls.funcs.len()).map(|i| home(FuncId::new(i))).collect();
            key(&m, 0, None)
        };
        let same = with_home(&|_| 3);
        assert_eq!(same, with_home(&|_| 9), "renumbered origins must keep the key");
        assert_eq!(same, with_home(&|g| if g == unrelated { 4 } else { 3 }), "an unreached origin must keep the key");
        assert_ne!(same, with_home(&|g| if g == callee { 4 } else { 3 }), "a callee from another module must change the key");
        assert_ne!(same, with_home(&|g| if g == callee { HOME_SHARED } else { 3 }), "a shared callee must change the key");
        // The state the caller derives, and the facts of reached functions.
        assert_ne!(original, key(&base, 1, None), "state must change the key");
        let plain = |_: FuncId| (0u128, false);
        let facts_base = key(&base, 0, Some(&plain));
        let callee_facts = |g: FuncId| (u128::from(g == callee), false);
        assert_ne!(facts_base, key(&base, 0, Some(&callee_facts)), "a callee's summary must change the key");
        let callee_nounwind = |g: FuncId| (0, g == callee);
        assert_ne!(facts_base, key(&base, 0, Some(&callee_nounwind)), "a callee's nounwind must change the key");
        let unrelated_facts = |g: FuncId| (u128::from(g == unrelated), g == unrelated);
        assert_eq!(facts_base, key(&base, 0, Some(&unrelated_facts)), "an unreached summary must keep the key");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Functions and data declared ahead of a body (every ID it names moves)
    /// leave its key alone, and the saved body comes back naming the IDs of
    /// the module that restores it: positional symbols, both ways, for wire
    /// bodies and for any [`SymbolRefs`] value.
    #[test]
    fn shifted_ids_keep_keys_and_restore_current_symbols() {
        #[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Debug)]
        struct Refs(Vec<Symbol>);
        impl SymbolRefs for Refs {
            fn map_symbols(&mut self, map: &mut dyn FnMut(Symbol) -> Option<Symbol>) -> bool {
                self.0.iter_mut().all(|s| map(*s).map(|m| *s = m).is_some())
            }
        }
        let refs = |m: &Module| {
            Refs(vec![
                Symbol::Func(func(m, "callee")),
                Symbol::Data(data(m, "counter")),
                Symbol::Func(func(m, "vfn")),
                Symbol::Data(data(m, "byte")),
            ])
        };
        let dir = scratch("shifted");
        let path = dir.join("unit.bodies");
        let (before, f0) = reach_module(0, 0, false);
        let saved = with_body_cache(Some(path.clone()), || {
            let bodies = FunctionCache::open(&before, "bodies", || 3u8).unwrap();
            let k = bodies.key(f0, before.body(f0).unwrap(), &before.decls).unwrap();
            assert_eq!(k.symbol(0), Some(Symbol::Func(f0)));
            bodies.record_function(&k, before.body(f0).unwrap());
            bodies.publish();
            let codegen = FunctionCache::open(&before, "codegen", || 3u8).unwrap();
            let kc = codegen.key(f0, before.body(f0).unwrap(), &before.decls).unwrap();
            codegen.record(&kc, &refs(&before));
            codegen.publish();
            k.digest()
        });
        for (pad_funcs, pad_data) in [(1, 0), (0, 1), (5, 3), (40, 7)] {
            let (after, f1) = reach_module(pad_funcs, pad_data, false);
            assert_ne!(refs(&after), refs(&before), "some ID moves");
            let (_, stats) = with_body_cache_opts(Some(path.clone()), BodyCacheOptions::default(), || {
                let bodies = FunctionCache::open(&after, "bodies", || 3u8).unwrap();
                let k = bodies.key(f1, after.body(f1).unwrap(), &after.decls).unwrap();
                assert_eq!(k.digest(), saved, "{pad_funcs} + {pad_data} declarations ahead");
                let restored = bodies.restore_function(&k).unwrap();
                assert_eq!(wire(&restored), wire(after.body(f1).unwrap()));
                let codegen = FunctionCache::open(&after, "codegen", || 3u8).unwrap();
                let kc = codegen.key(f1, after.body(f1).unwrap(), &after.decls).unwrap();
                assert_eq!(codegen.restore::<Refs>(&kc), Some(refs(&after)));
            });
            assert_eq!(stats.bodies, PhaseStats { hits: 1, misses: 0 });
            assert_eq!(stats.codegen, PhaseStats { hits: 1, misses: 0 });
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Work that names, or looks up by name, a symbol the key does not
    /// cover is not recorded: the key would not see that symbol change.
    #[test]
    fn work_outside_the_key_is_not_recorded() {
        let dir = scratch("escape");
        let path = dir.join("unit.bodies");
        let (m, fid) = reach_module(0, 0, false);
        let unrelated = func(&m, "unrelated");
        let body = m.body(fid).unwrap();
        let mut outside = body.clone();
        outside.insts.push(InstData::Call { callee: unrelated, args: ValueList::EMPTY });
        type Work = (&'static str, bool, fn(&Module));
        let cases: &[Work] = &[
            ("own name", true, |m| assert!(m.decls.func_by_name("f").is_some())),
            ("reached data", true, |m| assert!(m.decls.data_by_name("byte").is_some())),
            ("unreached function", false, |m| assert!(m.decls.func_by_name("unrelated").is_some())),
            ("unreached data", false, |m| assert!(m.decls.data_by_name("other").is_some())),
            ("missing name", false, |m| assert!(m.decls.func_by_name("absent").is_none())),
        ];
        for (name, recorded, work) in cases {
            let _ = std::fs::remove_file(&path);
            with_body_cache(Some(path.clone()), || {
                let c = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
                let k = c.key(fid, body, &m.decls).unwrap();
                k.track(|| work(&m));
                assert_eq!(!k.escaped(), *recorded, "{name}");
                c.record_function(&k, body);
                c.publish();
            });
            let hit = with_body_cache(Some(path.clone()), || {
                let c = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
                c.restore_function(&c.key(fid, body, &m.decls).unwrap()).is_some()
            });
            assert_eq!(hit, *recorded, "{name}");
        }
        // Lookups outside `track` are not the work's.
        let _ = std::fs::remove_file(&path);
        with_body_cache(Some(path.clone()), || {
            let c = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            let k = c.key(fid, body, &m.decls).unwrap();
            assert!(m.decls.func_by_name("unrelated").is_some());
            assert!(!k.escaped());
            // A result naming a symbol outside the key.
            c.record_function(&k, &outside);
            c.publish();
        });
        let hit = with_body_cache(Some(path.clone()), || {
            let c = FunctionCache::open(&m, "bodies", || 3u8).unwrap();
            c.restore_function(&c.key(fid, body, &m.decls).unwrap()).is_some()
        });
        assert!(!hit, "a body naming a symbol outside its key was recorded");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A rewritten snapshot keeps what this build used and drops the rest:
    /// entries for bodies that changed or are gone do not pile up.
    #[test]
    fn rewritten_snapshots_drop_unused_entries() {
        let dir = scratch("unused");
        let path = dir.join("unit.bodies");
        let saved = |used| Saved { body: vec![1, 2, 3], used: AtomicBool::new(used) };
        let mut previous = Snapshot::default();
        previous.insert([1; 32], saved(true));
        previous.insert([2; 32], saved(false));
        let mut changes = Changes::default();
        changes.insert([3; 32], vec![4], ENTRY_BUDGET);
        publish_sync(path.clone(), changes, previous);
        let mut keys: Vec<_> = read_snapshot(&path).unwrap().into_keys().map(|k| k[0]).collect();
        keys.sort_unstable();
        assert_eq!(keys, [1, 3]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
