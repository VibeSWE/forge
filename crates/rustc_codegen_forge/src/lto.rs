//! Whole-program mode (`FORGE_LTO=1`; `forge` sets `FORGE_LTO=auto` for
//! release profiles), Forge's equivalent of fat LTO.
//!
//! * A library (an `rlib`, also when the same compilation makes a
//!   `staticlib` or a `cdylib` of it) writes its crate module next to the
//!   rlib (`lib<name>.forge-lto`), with the names of the functions only Rust code
//!   can reference: the module as it is between the optimizer's two phases
//!   (inlined into, through the early pipeline, each body marked
//!   `pre_opt`), so that the executable does not redo that work. With
//!   `FORGE_LTO_RAW=1`, the module before the optimizer ran.
//! * An executable loads the modules of all its Rust dependencies, links
//!   them with its own into one module, makes local every function that
//!   only Rust code references (not the entry point, `#[no_mangle]`, std's
//!   internal symbols, what assembly names), then optimizes and compiles
//!   that module with Forge's per-function parallelism. Its own code
//!   inlines the libraries' functions; a library's body only takes a callee
//!   that became local with one call site; constant propagation,
//!   dead-function removal and identical-code folding cross crates. The
//!   dependencies' own objects stay in their rlibs: the linker only loads
//!   an archive member for an undefined symbol, and the module defines
//!   everything they did.
//!
//! * A Rust `dylib`, with `FORGE_DYLIB_LTO=1`, does what an executable does
//!   with the crates it links statically (its dependency format; the
//!   dylibs it links dynamically stay boundaries), under its export
//!   contract ([`Exports`]: what rustc lists for the linker as the dylib's
//!   exported symbols, metadata symbol included). When `FORGE_DYLIB_EXPORTS`
//!   is set to a non-empty comma-separated list of exact symbol names or
//!   trailing-`*` prefixes (e.g. `__rustc_codegen_backend,rust_metadata_*`),
//!   the dylib's export contract and linker export list are restricted to
//!   matching symbols (while opaque-boundary pins stay protected). Those
//!   names are roots of the walk that selects bodies, and are never made
//!   local; every other function only Rust code references is.
//!
//! * A WebAssembly `cdylib` does what an executable does, under the
//!   contract of its exports (`#[no_mangle]`, `#[export_name]`, what its
//!   dependencies export): those names stay roots and keep their linkage.
//!
//! * The C that `forge cc`, and the Zig that `forge zig`, compiled for the
//!   build script of a library or of the program takes part as well
//!   ([`c_ir`]), unless `FORGE_LTO_NATIVE=0`.
//!
//! * `-C lto` (cargo's `lto = true`, "fat" or "thin") turns the mode on for
//!   the crate that links, as `FORGE_LTO=1` does, but quietly falls back
//!   like `FORGE_LTO=auto`; cargo builds its dependencies with
//!   `-C linker-plugin-lto`, which makes a library write its module (its
//!   CGUs then become one, see `partition_mono_items`). rustc links no Rust
//!   object of an rlib under `-C lto`: the ones whose code the step did not
//!   merge are linked again from their rlibs ([`relink_upstream_objects`]).
//!
//! Crates without such a file (the prebuilt std, LLVM-compiled crates) are
//! boundaries. For a non-sysroot boundary whose rlib holds native relocatable
//! objects (not bitcode-only archives or deferred stubs), Forge scans its
//! archive members for undefined external references
//! ([`scan_opaque_rlib_refs`]), pins those symbols in [`Exports`] so the
//! merged module keeps them defined and writable, and runs whole-program LTO
//! across the remaining Forge-built crates while linking the opaque rlib
//! alongside. Only if an opaque boundary cannot be scanned (e.g. a
//! bitcode-only `-C linker-plugin-lto` archive) does the executable (or dylib)
//! fall back to building without the whole-program step.

pub(crate) mod c_ir;
pub(crate) mod library;
mod pruned;
pub(crate) mod record;

use std::path::{Path, PathBuf};

use rustc_hir::def_id::LOCAL_CRATE;
use rustc_middle::ty::TyCtxt;
use crate::CrateType;

use crate::backend::ir;

const MAGIC: &str = "forge-lto 2";
const MAGIC_BIN: &str = "forge-lto 3";
/// Older wire formats that still decode: 7, and 8 (`ro_slice_loads`,
/// `no_builtins`). 9 has what 8 has, C++ ODR linkages/aliases, and bodies
/// only this forge or a newer one compiles (`Popcnt.i8x32`, a `vreduce` by
/// `imul`, ...), which a reader of 8 must not take.
const MAGIC_WIRE_OLD: [&str; 2] = ["forge-lto 7", "forge-lto 8"];
const MAGIC_WIRE: &str = "forge-lto 7";
/// The same format, for a module that has what only `forge-lto 9` can say.
const MAGIC_WIRE_CXX: &str = "forge-lto 9";
pub(crate) const GENERATED_ASM_EXT: &str = "forge-helpers.asm.o";

#[derive(Clone, Debug)]
pub(crate) struct AssemblyHelper {
    pub module: PathBuf,
    pub bytes: Box<[u8]>,
}

/// What the whole-program mode asks of a module.
#[derive(Clone, Debug, Default)]
pub(crate) enum Role {
    #[default]
    None,
    /// Write the crate module to this path.
    Write(PathBuf),
    /// Link the modules at these paths into the crate module.
    ///
    /// `exports` is `None` for an executable with no opaque boundary pins:
    /// nothing outside the program names a function only Rust code references.
    /// A Rust `dylib` (or wasm `cdylib`) gives the names other images link
    /// against ([`Exports`]), and an executable or dylib with opaque
    /// non-sysroot dependencies unions in the symbols those opaque rlibs
    /// reference: they stay roots of the reachability walk, keep their
    /// linkage, and are not frozen or localized.
    Link {
        paths: Vec<PathBuf>,
        helpers: Vec<AssemblyHelper>,
        localize_statics: bool,
        exports: Option<Exports>,
        opaque_crates: usize,
        is_dylib: bool,
    },
}

/// A single pattern in `FORGE_DYLIB_EXPORTS`.
///
/// Exact match (`name`) or trailing-`*` prefix match (`prefix*`, including bare
/// `*` as the empty prefix matching every symbol) against canonical
/// (target-independent, without Mach-O's leading `_`) symbol names.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ExportPattern {
    Exact(String),
    Prefix(String),
}

impl ExportPattern {
    fn matches(&self, canonical_name: &str) -> bool {
        match self {
            ExportPattern::Exact(exact) => canonical_name == exact,
            ExportPattern::Prefix(prefix) => canonical_name.starts_with(prefix.as_str()),
        }
    }
}

impl std::fmt::Display for ExportPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExportPattern::Exact(exact) => f.write_str(exact),
            ExportPattern::Prefix(prefix) => write!(f, "{prefix}*"),
        }
    }
}

/// Filter parsed from `FORGE_DYLIB_EXPORTS`.
///
/// Syntax: comma-separated list of canonical symbol names (exact match) or
/// trailing-`*` prefixes (e.g. `__rustc_codegen_backend,rust_metadata_*`; bare
/// `*` is accepted as `Prefix("")` and matches every symbol). Leading and
/// trailing whitespace around each segment is trimmed and empty segments are
/// ignored. Empty or whitespace-only values disable filtering (`Ok(None)`). Any
/// malformed entry - wildcard `*` anywhere other than a single trailing `*`,
/// unsupported glob characters (`?`, `[`, `]`), embedded whitespace or control
/// characters, or a non-empty value with no patterns (e.g. `","`) - returns
/// `Err(...)` rather than being silently ignored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DylibExportFilter {
    patterns: Vec<ExportPattern>,
}

impl DylibExportFilter {
    pub(crate) fn parse(raw: &str) -> Result<Option<Self>, String> {
        if raw.trim().is_empty() {
            return Ok(None);
        }
        let mut patterns = Vec::new();
        for seg in raw.split(',') {
            let s = seg.trim();
            if s.is_empty() {
                continue;
            }
            if s.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(format!(
                    "FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (whitespace and control characters are not allowed)"
                ));
            }
            if s.contains('?') || s.contains('[') || s.contains(']') {
                return Err(format!(
                    "FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (only exact names and a single trailing `*` prefix wildcard are supported)"
                ));
            }
            if let Some(prefix) = s.strip_suffix('*') {
                if prefix.contains('*') {
                    return Err(format!(
                        "FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (only a single trailing `*` prefix wildcard is supported)"
                    ));
                }
                patterns.push(ExportPattern::Prefix(prefix.to_string()));
            } else if s.contains('*') {
                return Err(format!(
                    "FORGE_DYLIB_EXPORTS: invalid symbol pattern `{s}` (`*` is only allowed as a trailing prefix wildcard)"
                ));
            } else {
                patterns.push(ExportPattern::Exact(s.to_string()));
            }
        }
        if patterns.is_empty() {
            return Err(format!("FORGE_DYLIB_EXPORTS: value `{raw}` contains no symbol patterns"));
        }
        patterns.sort_unstable();
        patterns.dedup();
        Ok(Some(Self { patterns }))
    }

    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        let Some(raw) = std::env::var_os("FORGE_DYLIB_EXPORTS") else {
            return Ok(None);
        };
        let raw = raw
            .into_string()
            .map_err(|_| "FORGE_DYLIB_EXPORTS: value is not valid UTF-8".to_string())?;
        Self::parse(&raw)
    }

    pub(crate) fn matches(&self, canonical_name: &str) -> bool {
        self.patterns.iter().any(|p| p.matches(canonical_name))
    }

    pub(crate) fn matches_exported_symbol(&self, e: &rustc_codegen_ssa::SymbolExport, darwin: bool) -> bool {
        self.match_exported_symbol(e, darwin, None)
    }

    fn match_name(&self, canonical_name: &str, matched: Option<&mut [bool]>) -> bool {
        match matched {
            Some(hits) => {
                let mut any = false;
                for (p, hit) in self.patterns.iter().zip(hits.iter_mut()) {
                    if p.matches(canonical_name) {
                        *hit = true;
                        any = true;
                    }
                }
                any
            }
            None => self.matches(canonical_name),
        }
    }

    fn match_exported_symbol(
        &self,
        e: &rustc_codegen_ssa::SymbolExport,
        darwin: bool,
        mut matched: Option<&mut [bool]>,
    ) -> bool {
        let name = crate::canonical_symbol_name_for_target(&e.name, darwin);
        let link = e.link_name.as_deref().map(|n| crate::canonical_symbol_name_for_target(n, darwin));
        // Evaluate both without short-circuiting so patterns matching only
        // `link_name` are still marked matched when `name` matched another.
        let hit_name = self.match_name(name, matched.as_deref_mut());
        let hit_link = link.is_some_and(|l| self.match_name(l, matched));
        hit_name || hit_link
    }

    pub(crate) fn key_into(&self, k: &mut Key) {
        k.field(b"dylib export filter 1");
        k.field(&(self.patterns.len() as u64).to_le_bytes());
        for p in &self.patterns {
            match p {
                ExportPattern::Exact(s) => {
                    k.field(b"exact");
                    k.field(s.as_bytes());
                }
                ExportPattern::Prefix(s) => {
                    k.field(b"prefix");
                    k.field(s.as_bytes());
                }
            }
        }
    }
}

/// Validates `FORGE_DYLIB_EXPORTS` syntax if set.
pub(crate) fn check_dylib_exports() -> Result<(), String> {
    DylibExportFilter::from_env().map(|_| ())
}

/// Symbols that must remain visible across the whole-program boundary:
///
/// * For a Rust `dylib` or wasm `cdylib`, its export contract
///   (`CrateInfo::exported_symbols`, metadata symbol included; optionally
///   narrowed by `FORGE_DYLIB_EXPORTS` for a Rust `dylib`).
/// * For partial whole-program LTO with opaque non-sysroot dependencies
///   (e.g. LLVM-fallback rlibs), every undefined external symbol referenced
///   by those opaque rlibs.
///
/// Sorted and deduplicated: it is part of the cache keys.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Exports {
    names: Vec<String>,
    /// Number of symbols from a `dylib`/`cdylib` export contract (`Some` iff
    /// linking a `dylib`/`cdylib`).
    dylib_exports: Option<usize>,
    /// Number of unique symbols pinned for opaque non-sysroot boundary crates.
    opaque_pins: usize,
    /// Active `FORGE_DYLIB_EXPORTS` filter, if any.
    filter: Option<DylibExportFilter>,
}

impl Exports {
    /// Export contract of a `dylib` or `cdylib`.
    pub(crate) fn new(names: impl IntoIterator<Item = String>) -> Exports {
        let names = Self::normalize(names);
        let count = names.len();
        Exports { names, dylib_exports: Some(count), opaque_pins: 0, filter: None }
    }

    /// Boundary pins for an executable with opaque non-sysroot crates.
    pub(crate) fn opaque_boundary(names: impl IntoIterator<Item = String>) -> Exports {
        let names = Self::normalize(names);
        let count = names.len();
        Exports { names, dylib_exports: None, opaque_pins: count, filter: None }
    }

    /// Records the `FORGE_DYLIB_EXPORTS` filter used to construct this contract.
    fn with_filter(mut self, filter: DylibExportFilter) -> Exports {
        self.filter = Some(filter);
        self
    }

    /// Narrows a `dylib` export contract to symbols matching `filter`.
    ///
    /// Apply before [`Self::with_opaque_boundary`] so opaque-boundary pins are
    /// never dropped by the dylib export filter.
    #[cfg(test)]
    pub(crate) fn filter_with(self, filter: DylibExportFilter) -> Exports {
        let names: Vec<String> = self.names.into_iter().filter(|n| filter.matches(n)).collect();
        let dylib_exports = self.dylib_exports.map(|_| names.len());
        Exports { names, dylib_exports, opaque_pins: self.opaque_pins, filter: Some(filter) }
    }

    /// Unions opaque-boundary pins into an existing `dylib`/`cdylib` export contract.
    pub(crate) fn with_opaque_boundary(self, boundary_refs: impl IntoIterator<Item = String>) -> Exports {
        let pins = Self::normalize(boundary_refs);
        let opaque_pins = pins.len();
        let names = Self::normalize(self.names.into_iter().chain(pins));
        Exports { names, dylib_exports: self.dylib_exports, opaque_pins, filter: self.filter }
    }

    fn normalize(names: impl IntoIterator<Item = String>) -> Vec<String> {
        let mut names: Vec<String> = names.into_iter().filter(|n| !n.is_empty()).collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.names.binary_search_by(|n| n.as_str().cmp(name)).is_ok()
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    pub(crate) fn dylib_export_count(&self) -> Option<usize> {
        self.dylib_exports
    }

    pub(crate) fn opaque_pin_count(&self) -> usize {
        self.opaque_pins
    }

    /// Adds the contract to a cache key.
    pub(crate) fn key_into(&self, k: &mut Key) {
        k.field(b"dylib exports 1");
        k.field(&(self.names.len() as u64).to_le_bytes());
        for n in &self.names {
            k.field(n.as_bytes());
        }
        if let Some(filter) = &self.filter {
            filter.key_into(k);
        }
    }
}

/// Whether the whole-program step may make the definition `name` local:
/// only Rust code references it (`private`), no assembly names it, and,
/// in a Rust `dylib`, it is not part of the export contract.
pub(crate) fn internalizable<S: std::hash::BuildHasher>(
    name: &str,
    private: &std::collections::HashSet<String, S>,
    asm_syms: &std::collections::HashSet<String, S>,
    exports: Option<&Exports>,
) -> bool {
    private.contains(name) && !asm_syms.contains(name) && !exports.is_some_and(|e| e.contains(name))
}

/// The largest zeroed static [`freeze_unwritten_statics`] moves to
/// read-only data.
const MAX_FROZEN_ZEROED: usize = 256;

/// Makes read-only the statics of a whole program that nothing writes
/// (LLVM's `globalopt` does the same): a Rust-private, writable or zeroed
/// static whose address is only ever the address of a plain or atomic
/// load, or the source of a copy, in a function the program can run, and
/// is held by no data it can reach. Its loads then fold to its contents,
/// and what they guarded goes: std's alloc-error `HOOK` (never set: the
/// default hook is called directly), `Backtrace`'s and `std_detect`'s
/// caches on wasm. The atomic loads of such a static become plain loads:
/// no store publishes anything through it (except in a module with the
/// wasm32 `atomics` feature, where every atomic access is kept). Returns
/// how many statics changed.
pub(crate) fn freeze_unwritten_statics<S: std::hash::BuildHasher>(
    m: &mut ir::Module,
    private: &std::collections::HashSet<String, S>,
    asm_syms: &std::collections::HashSet<String, S>,
    exports: Option<&Exports>,
) -> usize {
    use ir::{DataKind, InstData, Linkage, MemFlags, MemOpKind, Symbol};
    if crate::env_flag("FORGE_NO_FREEZE_STATICS") {
        return 0;
    }
    let datas = &m.decls.datas;
    let mut frozen: Vec<bool> = datas
        .iter()
        .map(|d| {
            // (A large zeroed one would take its size in the file.)
            (d.kind == DataKind::Writable || (d.kind == DataKind::Zeroed && d.bytes.len() <= MAX_FROZEN_ZEROED))
                && d.section.is_none()
                && matches!(d.linkage, Linkage::Local | Linkage::Hidden | Linkage::Export)
                && (d.linkage == Linkage::Local || internalizable(&d.name, private, asm_syms, exports))
        })
        .collect();
    // What the program can run (LLVM's `globaldce` before `globalopt`): a
    // store in a function nothing calls (std's `set_output_capture`, for
    // the test harness) writes nothing.
    let (live_f, live_d) = live(m);
    // An address held in data can be loaded and written through.
    for (_, d) in datas.iter().enumerate().filter(|(i, _)| live_d[*i]) {
        for r in &d.relocs {
            if let Symbol::Data(t) = r.target {
                frozen[t.index()] = false;
            }
        }
    }
    if !frozen.contains(&true) {
        return 0;
    }
    // Every use of each address must only read through it.
    let bad = ir::threads::par_map(m.bodies.len(), 64, |i| {
        let mut bad = Vec::new();
        let Some(f) = m.bodies[i].as_ref().filter(|_| live_f[i]) else { return bad };
        let target = |v: ir::Value| match *f.inst(f.value_inst(v)?) {
            InstData::SymbolAddr { sym: Symbol::Data(d), .. } if frozen[d.index()] => Some(d),
            _ => None,
        };
        for (_, inst) in f.layout_insts() {
            let reads = |v: ir::Value| match *f.inst(inst) {
                // A volatile load is an access the program performs, not
                // a read to fold (LLVM's `globalopt` keeps those too).
                InstData::Load { addr, flags, .. } => !flags.contains(MemFlags::VOLATILE) && f.resolve(addr) == f.resolve(v),
                InstData::AtomicLoad { addr, .. } => f.resolve(addr) == f.resolve(v),
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, len] } => {
                    let v = f.resolve(v);
                    f.resolve(src) == v && f.resolve(dst) != v && f.resolve(len) != v
                }
                _ => false,
            };
            f.for_each_arg(inst, |v| {
                if let Some(d) = target(v)
                    && !reads(v)
                {
                    bad.push(d);
                }
            });
        }
        bad
    });
    for d in bad.into_iter().flatten() {
        frozen[d.index()] = false;
    }
    let mut count = 0;
    for (d, _) in frozen.iter().enumerate().filter(|(_, f)| **f) {
        let dd = &mut m.decls.datas[d];
        if dd.kind == DataKind::Zeroed {
            dd.bytes.iter_mut().for_each(|b| *b = 0);
        }
        dd.kind = DataKind::ReadOnly;
        // Constant folding only reads a definition no other object can
        // replace; only Rust code names it.
        if dd.linkage == Linkage::Export {
            dd.linkage = Linkage::Hidden;
        }
        count += 1;
    }
    if count == 0 {
        return 0;
    }
    // With wasm32 `atomics` an atomic access stays one, whatever it reads:
    // the memory may be shared, and no pass decides otherwise there.
    if m.decls.wasm_features.contains(ir::WasmFeatures::ATOMICS) {
        return count;
    }
    ir::threads::par_map_mut(&mut m.bodies, 64, |_, f| {
        let Some(f) = f else { return };
        let loads: Vec<_> = f
            .layout_insts()
            .filter_map(|(_, inst)| match *f.inst(inst) {
                InstData::AtomicLoad { ty, addr, .. } => match *f.inst(f.value_inst(addr)?) {
                    InstData::SymbolAddr { sym: Symbol::Data(d), .. } if frozen[d.index()] => Some((inst, ty, addr)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        for (inst, ty, addr) in loads {
            *f.inst_mut(inst) = InstData::Load { ty, flags: MemFlags::NOTRAP.with(MemFlags::ALIGNED), addr, offset: 0 };
        }
    });
    count
}

/// The functions and data the roots of a whole program reach (what
/// another object can name, the personality routine, Mach-O
/// initializers): through calls, addresses taken and relocations.
fn live(m: &ir::Module) -> (Vec<bool>, Vec<bool>) {
    use ir::Symbol;
    let decls = &m.decls;
    let mut live_f = vec![false; decls.funcs.len()];
    let mut live_d = vec![false; decls.datas.len()];
    let mut work = Vec::new();
    let personality = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality"));
    for (i, d) in decls.funcs.iter().enumerate() {
        if d.is_root() || personality.is_some_and(|p| p.index() == i) {
            work.push(Symbol::Func(ir::FuncId::new(i)));
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if d.is_root() {
            work.push(Symbol::Data(ir::DataId::new(i)));
        }
    }
    let named = ir::threads::par_map(m.bodies.len(), 64, |i| {
        let mut named = Vec::new();
        if let Some(f) = &m.bodies[i] {
            // (The catch types of its landing pads included.)
            f.for_each_symbol(|s| named.push(s));
        }
        named
    });
    while let Some(sym) = work.pop() {
        match sym {
            Symbol::Func(g) => {
                if !std::mem::replace(&mut live_f[g.index()], true) {
                    work.extend(named.get(g.index()).into_iter().flatten().copied());
                }
            }
            Symbol::Data(d) => {
                if !std::mem::replace(&mut live_d[d.index()], true) {
                    work.extend(decls.datas[d.index()].relocs.iter().map(|r| r.target));
                }
            }
        }
    }
    (live_f, live_d)
}

pub(crate) fn enabled() -> bool {
    std::env::var("FORGE_LTO").is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "local"))
}

/// `-C lto` (`yes`, `fat`, `thin`): what cargo passes the crate that links
/// for a profile with `lto = true`, "fat" or "thin". The whole-program
/// mode is on for it, as with `FORGE_LTO=1`, but a dependency without
/// Forge IR only means building without the step (as `FORGE_LTO=auto`).
pub(crate) fn cli_requested(sess: &rustc_session::Session) -> bool {
    use rustc_session::config::LtoCli;
    matches!(sess.opts.cg.lto, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin)
}

/// The crate types `-C lto` is supported for: an executable (or rlib), a
/// single-type `cdylib`, and a single-type `staticlib`.
///
/// Under `-C lto` rustc links no Rust object of an rlib and omits
/// `symbols.o`:
/// * An executable links unmerged rlibs via [`relink_upstream_objects`].
/// * A `wasm32` `cdylib` passes `--export` flags to `wasm-ld`.
/// * A native `cdylib` merges every non-sysroot static dependency into
///   whole-program LTO under its export contract ([`Exports`]); if any
///   non-sysroot dependency remains unmerged, linking fails cleanly rather
///   than silently dropping unreferenced `#[no_mangle]`, `#[export_name]`,
///   `#[used]`, or constructor items.
/// * A `staticlib` has no linker invocation, so [`upstream_archive_objects`]
///   adds unmerged upstream Rust objects (from `lib.rmeta-link`) as modules of
///   its archive.
///
/// Multi-type lists combining `staticlib` or `cdylib` with other crate types
/// (such as `["staticlib", "cdylib"]` or `["staticlib", "rlib"]`) are rejected
/// because whole-program LTO and archive completion only run for single-type
/// `staticlib` and `cdylib` crates.
pub(crate) fn check_cli_crate_types(sess: &rustc_session::Session, types: &[CrateType]) -> Result<(), String> {
    if !cli_requested(sess) {
        return Ok(());
    }
    check_cli_crate_types_list(types)
}

fn check_cli_crate_types_list(types: &[CrateType]) -> Result<(), String> {
    if types == [CrateType::StaticLib]
        || types == [CrateType::Cdylib]
        || types.iter().all(|&t| matches!(t, CrateType::Executable | CrateType::Rlib))
    {
        return Ok(());
    }
    if let Some(t) = types
        .iter()
        .find(|&&t| !matches!(t, CrateType::Executable | CrateType::Rlib | CrateType::Cdylib | CrateType::StaticLib))
    {
        return Err(format!(
            "rustc_codegen_forge: `-C lto` is supported for executables, single-type cdylibs and single-type staticlibs only, not for a `{t}`; \
             build without it (cargo: `lto = false`) or with `FORGE_LTO=1`",
        ));
    }
    let list = types.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
    Err(format!(
        "rustc_codegen_forge: `-C lto` is supported for executables, single-type cdylibs and single-type staticlibs only, not for multi-type crate `[{list}]`; \
         build without it (cargo: `lto = false`) or with `FORGE_LTO=1`",
    ))
}

fn native_cdylib_unmerged_error(dep: &str) -> String {
    format!(
        "rustc_codegen_forge: `-C lto` on a native `cdylib` requires every non-sysroot static dependency to merge into LTO, \
         but {dep} cannot be merged (unreferenced `#[no_mangle]`, `#[export_name]`, `#[used]`, or constructor items would be dropped without rustc's `symbols.o`); \
         build without `-C lto` (cargo: `lto = false`) or with `FORGE_LTO=1`",
    )
}

/// Raw LLVM bitcode stream magic (`"BC\xc0\xde"`).
const LLVM_BITCODE_MAGIC: &[u8; 4] = b"BC\xc0\xde";
/// Wrapped LLVM bitcode magic (little-endian `0x0B17C0DE`).
const LLVM_BITCODE_WRAPPER_MAGIC: &[u8; 4] = &[0xde, 0xc0, 0x17, 0x0b];

/// The inverse of [`crate::asm_symbol_name`].
pub(crate) use forge_lto::symbols::canonical_name as object_symbol_to_canonical;

/// Scans an opaque `.rlib` (e.g. an LLVM-fallback dependency or a crate with
/// unmergeable assembly) and collects every undefined external symbol it
/// references, normalized to canonical Forge IR symbol names and excluding
/// symbols strongly defined within the `.rlib` itself.
///
/// Returns `Err(())` if the archive cannot be scanned soundly - for example,
/// a bitcode-only `-C linker-plugin-lto` archive, a thin archive, a deferred
/// Forge stub `.rlib`, an unsupported object format, or a corrupt member - so
/// the caller can gracefully fall back to building without whole-program LTO.
pub(crate) fn scan_opaque_rlib_refs(rlib: &Path, target: &rustc_target::spec::Target) -> Result<Vec<String>, ()> {
    let format = match target.binary_format {
        rustc_target::spec::BinaryFormat::Elf => object::BinaryFormat::Elf,
        rustc_target::spec::BinaryFormat::MachO => object::BinaryFormat::MachO,
        rustc_target::spec::BinaryFormat::Coff => object::BinaryFormat::Coff,
        _ => return Err(()),
    };
    scan_opaque_rlib_refs_for(rlib, format, target.is_like_darwin)
}

fn is_llvm_bitcode(bytes: &[u8]) -> bool {
    bytes.starts_with(LLVM_BITCODE_MAGIC) || bytes.starts_with(LLVM_BITCODE_WRAPPER_MAGIC)
}

fn scan_opaque_rlib_refs_for(rlib: &Path, format: object::BinaryFormat, darwin: bool) -> Result<Vec<String>, ()> {
    use object::read::{ReadCache, archive::ArchiveFile};
    use object::{Object as _, ObjectKind, ObjectSymbol as _, SymbolKind, SymbolSection};

    let f = std::fs::File::open(rlib).map_err(|_| ())?;
    let file = ReadCache::new(f);
    let archive = ArchiveFile::parse(&file).map_err(|_| ())?;
    if archive.is_thin() {
        return Err(());
    }

    let mut strong_defs = rustc_hash::FxHashSet::<String>::default();
    let mut undef_refs = rustc_hash::FxHashSet::<String>::default();

    for member in archive.members() {
        let member = member.map_err(|_| ())?;
        let name = member.name();
        if name == b"lib.rmeta"
            || name == b"rust.metadata.bin"
            || name == b"/"
            || name == b"//"
            || name == b"/SYM64/"
            || name.starts_with(b"__.SYMDEF")
        {
            continue;
        }
        let bytes = member.data(&file).map_err(|_| ())?;
        if is_llvm_bitcode(bytes) || bytes.starts_with(b"!<arch>\n") || bytes.starts_with(b"!<thin>\n") {
            return Err(());
        }
        // Windows COFF short import library entries (Sig1=0, Sig2=0xFFFF,
        // Version=0) carry no undefined references back into Rust crates.
        // AnonObject headers with Version >= 1 (e.g. MSVC `/GL` LTCG or
        // BigObj) fall through to `object::File::parse` so LTCG `.obj`
        // members are rejected instead of silently skipped.
        if format == object::BinaryFormat::Coff
            && bytes.starts_with(&[0x00, 0x00, 0xff, 0xff, 0x00, 0x00])
        {
            continue;
        }
        let is_object_member = name.ends_with(b".o") || name.ends_with(b".obj") || name.ends_with(b".bc");
        let obj = match object::File::parse(bytes) {
            Ok(obj) if obj.format() == format && obj.kind() == ObjectKind::Relocatable => obj,
            _ if is_object_member => return Err(()),
            _ => continue,
        };
        for sym in obj.symbols() {
            if matches!(sym.kind(), SymbolKind::File | SymbolKind::Section) {
                continue;
            }
            let name_bytes = sym.name_bytes().map_err(|_| ())?;
            if name_bytes.is_empty() {
                continue;
            }
            let is_undef_ref = (sym.is_undefined() || sym.section() == SymbolSection::Undefined)
                && !sym.is_definition()
                && !sym.is_local();
            let Ok(raw_name) = std::str::from_utf8(name_bytes) else {
                if is_undef_ref {
                    return Err(());
                }
                continue;
            };
            let canonical = object_symbol_to_canonical(raw_name, darwin);
            if sym.is_definition() {
                // A deferred Forge stub carries no real native objects, so its
                // archive does not contain the crate's true external references.
                if canonical.starts_with(DEFERRED_SYMBOL_PREFIX) {
                    return Err(());
                }
                if !sym.is_local() && !sym.is_weak() && !sym.is_common() {
                    strong_defs.insert(canonical);
                }
            } else if is_undef_ref {
                if format == object::BinaryFormat::Coff
                    && let Some(stripped) = canonical.strip_prefix("__imp_")
                {
                    undef_refs.insert(stripped.to_string());
                }
                undef_refs.insert(canonical);
            }
        }
    }

    let mut refs: Vec<String> = undef_refs.into_iter().filter(|n| !strong_defs.contains(n)).collect();
    refs.sort_unstable();
    Ok(refs)
}

/// Read the generated assembly member separately, or reject any assembly
/// that cannot accompany the merged Rust module.
fn assembly_helper(rlib: &Path, ir: &Path, allow_helpers: bool) -> Result<Option<Box<[u8]>>, ()> {
    use object::read::{ReadCache, archive::ArchiveFile};
    use std::io::{BufRead, Read};
    let mut line = String::new();
    let f = std::fs::File::open(ir).map_err(|_| ())?;
    std::io::BufReader::new(f).take(1024).read_line(&mut line).map_err(|_| ())?;
    if parse_header(line.trim_end_matches('\n')).is_none_or(|h| h.asm > 0) {
        return Err(());
    }
    let f = std::fs::File::open(rlib).map_err(|_| ())?;
    let file = ReadCache::new(f);
    let archive = ArchiveFile::parse(&file).map_err(|_| ())?;
    let mut helper = None;
    for member in archive.members() {
        let member = member.map_err(|_| ())?;
        if !member.name().ends_with(b".asm.o") {
            continue;
        }
        if !allow_helpers || !member.name().ends_with(GENERATED_ASM_EXT.as_bytes()) || helper.is_some() {
            return Err(());
        }
        let bytes = member.data(&file).map_err(|_| ())?;
        if !self_contained_helpers(bytes) {
            return Err(());
        }
        helper = Some(bytes.into());
    }
    Ok(helper)
}

fn self_contained_helpers(bytes: &[u8]) -> bool {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget, SectionFlags, SymbolKind, elf};
    let Ok(file) = object::File::parse(bytes) else { return false };
    if file.format() != object::BinaryFormat::Elf || file.architecture() != object::Architecture::X86_64
        || file.kind() != object::ObjectKind::Relocatable
    {
        return false;
    }
    let mut text = rustc_hash::FxHashSet::default();
    for sym in file.symbols() {
        if matches!(sym.kind(), SymbolKind::File | SymbolKind::Section) {
            continue;
        }
        if sym.kind() != SymbolKind::Text || !sym.is_weak() || !sym.is_definition() {
            return false;
        }
        let Ok(name) = sym.name() else { return false };
        let Some(index) = sym.section_index() else { return false };
        let Ok(section) = file.section_by_index(index) else { return false };
        if !name.starts_with("__forge_asm_x86_") || section.name().ok().and_then(|s| s.strip_prefix(".text.")) != Some(name)
            || !matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_GROUP) != 0)
        {
            return false;
        }
        text.insert(index);
    }
    // A helper must have no references into the Rust code or data being
    // merged. Its unwind records may refer back to its own text sections.
    // Some assemblers (including Zig cc) emit DWARF even in release builds.
    // References between those non-allocated sections, or back to the
    // helper's own code, do not require keeping the enclosing rlib opaque.
    let is_debug = |section: &object::Section<'_, '_>| {
        matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) == 0)
            && section.name().is_ok_and(|s| s.starts_with(".debug_"))
    };
    !text.is_empty() && file.sections().all(|section| {
        let name = section.name().ok();
        let alloc = matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) != 0);
        (!alloc || section.size() == 0 || text.contains(&section.index()) || matches!(name, Some(".eh_frame" | ".note.gnu.property")))
            && section.relocations().all(|(_, reloc)| {
                let target = match reloc.target() {
                    RelocationTarget::Section(index) => Some(index),
                    RelocationTarget::Symbol(index) => file.symbol_by_index(index).ok().and_then(|s| s.section_index()),
                    _ => None,
                };
                let Some(index) = target else { return false };
                if name == Some(".eh_frame") {
                    return text.contains(&index);
                }
                is_debug(&section) && (text.contains(&index) || file.section_by_index(index).is_ok_and(|s| is_debug(&s)))
            })
    })
}

/// Whether `FORGE_LTO=0` explicitly disabled whole-program LTO sidecars.
fn explicitly_disabled() -> bool {
    std::env::var("FORGE_LTO").is_ok_and(|v| v == "0")
}

/// Whether a library writes its module for a dependent that asked for LTO:
/// cargo builds the dependencies of a `lto = true` profile with
/// `-C linker-plugin-lto` (only for that dependent) or with bitcode
/// embedded (for it and others), and every other one with
/// `-C embed-bitcode=no`. Direct `rustc --crate-type=rlib` invocations
/// default to `-C embed-bitcode=yes`, matching LLVM so a downstream crate
/// compiled with `-C lto=thin`/`fat` can inline across the rlib boundary.
fn bitcode_requested(sess: &rustc_session::Session) -> bool {
    sess.opts.cg.linker_plugin_lto.enabled()
        || (sess.opts.cg.embed_bitcode && !explicitly_disabled())
}

/// Automatic mode and `-C lto` can link native objects when a module is
/// unavailable. Explicit `FORGE_LTO=1` requires the recorded modules.
pub(crate) fn lenient() -> bool {
    auto() || !enabled()
}

/// `FORGE_DYLIB_LTO=1`: a Rust `dylib` (with `FORGE_LTO` on) links the
/// modules of the crates it links statically, like an executable, under
/// its export contract ([`Exports`]).
pub(crate) fn dylib_enabled() -> bool {
    crate::env_flag("FORGE_DYLIB_LTO")
}

/// The export contract of this `dylib` or `cdylib` (see [`Exports`]).
fn dylib_exports(tcx: TyCtxt<'_>, crate_type: CrateType, filter: Option<&DylibExportFilter>) -> Exports {
    let info = rustc_codegen_ssa::CrateInfo::new(tcx, tcx.sess.target.cpu.to_string());
    let listed = info.exported_symbols.get(&crate_type).into_iter().flatten();
    let darwin = tcx.sess.target.is_like_darwin;
    let mut names = Vec::new();
    for e in listed {
        if filter.is_none_or(|f| f.matches_exported_symbol(e, darwin)) {
            names.push(crate::canonical_symbol_name_for_target(&e.name, darwin).to_string());
            if let Some(link) = e.link_name.as_deref() {
                names.push(crate::canonical_symbol_name_for_target(link, darwin).to_string());
            }
        }
    }
    // (Listed already, outside wasm: the metadata section must survive unless
    // excluded by `FORGE_DYLIB_EXPORTS`.)
    let metadata = rustc_middle::middle::exported_symbols::metadata_symbol_name(tcx);
    if filter.is_none_or(|f| f.matches(&metadata)) {
        names.push(metadata);
    }
    let exports = Exports::new(names);
    match filter {
        Some(f) => exports.with_filter(f.clone()),
        None => exports,
    }
}

const LINKED_DROP_MAGIC: &[u8] = b"forge-linked-drop 1\n";

/// Sidecar next to a merged dylib's `.o` file recording the canonical names of
/// symbols from merged crates that whole-program LTO internalized or pruned.
///
/// Stored alongside the emitted object (and alongside its LTO cache entry) so
/// `link()` can remove ONLY those symbols from `CrateInfo::linked_symbols`
/// across normal builds, LTO cache hits, and `-Zno-link` / `-Zlink-only` split
/// builds without touching `#[used]` constructors, opaque dependencies, or
/// `std` internal symbols.
pub(crate) fn linked_drop_path(object: &Path) -> PathBuf {
    let mut os = object.as_os_str().to_os_string();
    os.push(".forge-linked-drop");
    PathBuf::from(os)
}

/// Companion file next to a cached whole-program `.o` in `__FORGE_LTO_CACHE`.
pub(crate) fn cache_linked_drop_path(object: &Path) -> PathBuf {
    object.with_extension("linked-drop")
}

pub(crate) fn encode_linked_drop(names: &[String]) -> Vec<u8> {
    let cap = LINKED_DROP_MAGIC.len() + names.iter().map(|n| n.len() + 1).sum::<usize>();
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(LINKED_DROP_MAGIC);
    for name in names {
        out.extend_from_slice(name.as_bytes());
        out.push(b'\n');
    }
    out
}

pub(crate) fn write_linked_drop_bytes(path: &Path, payload: &[u8]) -> Result<(), String> {
    if payload.len() <= LINKED_DROP_MAGIC.len() {
        let _ = std::fs::remove_file(path);
        return Ok(());
    }
    std::fs::write(path, payload).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

pub(crate) fn cache_put_linked_drop(path: &Path, payload: &[u8]) -> bool {
    path.parent().is_some_and(|dir| std::fs::create_dir_all(dir).is_ok()) && store_object(path, payload).is_ok()
}

pub(crate) fn cache_get_linked_drop(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    let len = bytes.len().checked_sub(32)?;
    let (payload, digest) = bytes.split_at_checked(len)?;
    if blake3::hash(payload).as_bytes() != digest || !payload.starts_with(LINKED_DROP_MAGIC) {
        return None;
    }
    Some(payload.to_vec())
}

fn parse_linked_drop(bytes: &[u8]) -> Option<Vec<String>> {
    let rest = bytes.strip_prefix(LINKED_DROP_MAGIC)?;
    let text = std::str::from_utf8(rest).ok()?;
    Some(text.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect())
}

fn read_linked_drop_sidecars(
    sess: &rustc_session::Session,
    compiled_modules: &rustc_codegen_ssa::CompiledModules,
) -> (rustc_hash::FxHashSet<String>, Vec<(PathBuf, PathBuf)>) {
    let mut dropped = rustc_hash::FxHashSet::default();
    let mut sidecars = Vec::new();
    for m in compiled_modules.modules.iter().chain(compiled_modules.allocator_module.iter()) {
        let Some(obj_path) = m.object.as_deref() else { continue };
        let drop_path = linked_drop_path(obj_path);
        match std::fs::read(&drop_path) {
            Ok(bytes) => {
                let Some(names) = parse_linked_drop(&bytes) else {
                    sess.dcx().fatal(format!(
                        "rustc_codegen_forge: corrupt linked-symbol drop sidecar {}",
                        drop_path.display()
                    ));
                };
                dropped.extend(names);
                sidecars.push((obj_path.to_path_buf(), drop_path));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                sess.dcx().fatal(format!(
                    "rustc_codegen_forge: cannot read {}: {e}",
                    drop_path.display()
                ));
            }
        }
    }
    (dropped, sidecars)
}

/// Prepares `crate_info.linked_symbols` and `crate_info.exported_symbols` for
/// a `CrateType::Dylib` before `rustc_codegen_ssa::back::link::link_binary`
/// generates `symbols.o` and the linker's export list (`-exported_symbols_list`
/// on Mach-O, `--version-script` on ELF, `.def` on COFF):
///
/// 1. Removes from `crate_info.linked_symbols[&CrateType::Dylib]` ONLY the
///    symbols that whole-program LTO internalized or pruned from merged crates
///    (read from the `.forge-linked-drop` sidecar next to the merged `.o`).
///    Symbols from unmerged/opaque dependencies (e.g. `#[used]` constructors),
///    `std` internal symbols, weak lang items, and fallback builds are left
///    untouched.
/// 2. When `FORGE_DYLIB_LTO=1` and `FORGE_DYLIB_EXPORTS` are set, filters
///    `crate_info.exported_symbols[&CrateType::Dylib]` to matching symbols and
///    warns once per pattern that matched no exported symbols - covering
///    merged, fallback, LTO-cache-hit, and `-Zno-link` / `-Zlink-only` builds.
///
/// Returns `(object_path, drop_sidecar_path)` pairs so the caller can remove
/// each sidecar after `link_binary` iff `link_binary` removed its `.o` file.
pub(crate) fn filter_dylib_link_exports(
    sess: &rustc_session::Session,
    info: &mut rustc_codegen_ssa::CrateInfo,
    compiled_modules: &rustc_codegen_ssa::CompiledModules,
) -> Vec<(PathBuf, PathBuf)> {
    if info.crate_types != [CrateType::Dylib] {
        return Vec::new();
    }
    let darwin = sess.target.is_like_darwin;
    let (dropped_linked, drop_sidecars) = read_linked_drop_sidecars(sess, compiled_modules);
    if !dropped_linked.is_empty()
        && let Some(syms) = info.linked_symbols.get_mut(&CrateType::Dylib)
    {
        syms.retain(|(name, _)| !dropped_linked.contains(crate::canonical_symbol_name_for_target(name, darwin)));
    }
    if !dylib_enabled() {
        return drop_sidecars;
    }
    let filter = match DylibExportFilter::from_env() {
        Ok(Some(f)) => f,
        Ok(None) => return drop_sidecars,
        Err(e) => sess.dcx().fatal(e),
    };
    let mut matched = vec![false; filter.patterns.len()];
    if let Some(syms) = info.exported_symbols.get_mut(&CrateType::Dylib) {
        syms.retain(|e| filter.match_exported_symbol(e, darwin, Some(&mut matched)));
    }
    for (pattern, &hit) in filter.patterns.iter().zip(&matched) {
        if !hit {
            sess.dcx().warn(format!(
                "FORGE_DYLIB_EXPORTS: pattern `{pattern}` matched no exported symbols in crate `{}` \
                 (FORGE_DYLIB_EXPORTS uses canonical symbol names without a Mach-O leading `_`)",
                info.local_crate_name,
            ));
        }
    }
    drop_sidecars
}

/// `FORGE_LTO=auto`, what `forge` sets for a release build whose profile
/// does not ask for LTO: the mode is on for executables, not for test
/// harnesses (a package can have dozens, each one the whole program
/// again). Forge warns if a library loses a recorded module.
/// Only for the targets where the mode is measured and tested
/// ([`auto_target`]); elsewhere `FORGE_LTO=1` asks for it.
pub(crate) fn auto() -> bool {
    std::env::var("FORGE_LTO").is_ok_and(|v| v == "auto")
}

/// Targets supported by automatic release whole-program compilation.
fn auto_target(target: &rustc_target::spec::Target) -> bool {
    deferred_target(target) || target.arch == rustc_target::spec::Arch::Wasm32
}

/// Targets where the frontend can also defer native rlib code generation.
fn deferred_target(target: &rustc_target::spec::Target) -> bool {
    use rustc_abi::Endian;
    use rustc_target::spec::{Arch, Env, Os};
    target.is_like_darwin
        || crate::is_win64(target)
        || (matches!(target.os, Os::Linux)
            && matches!(target.env, Env::Gnu | Env::Musl)
            && matches!(target.arch, Arch::AArch64 | Arch::X86_64)
            && target.pointer_width == 64
            && target.options.endian == Endian::Little)
}

fn sidecar(rlib: &Path) -> PathBuf {
    rlib.with_extension("forge-lto")
}

/// The role of this crate's (whole-crate) module.
pub(crate) fn role(tcx: TyCtxt<'_>) -> Role {
    let types = tcx.crate_types();
    // A library: an rlib, alone or with the other forms cargo's
    // `crate-type` asks of the same compilation (`["staticlib", "rlib"]`,
    // `["cdylib", "rlib"]`: one object for all of them). What a Rust
    // dependent links is the rlib, and the module goes next to it.
    let library = types.contains(&CrateType::Rlib) && !types.contains(&CrateType::Executable);
    if library {
        let name = tcx.crate_name(LOCAL_CRATE);
        // A module left by an earlier build must not outlive this rlib.
        if let rustc_session::config::OutFileName::Real(p) =
            rustc_session::output::filename_for_input(tcx.sess, CrateType::Rlib, name, tcx.output_filenames(()))
        {
            let _ = std::fs::remove_file(sidecar(&p));
            let _ = std::fs::remove_file(c_ir::beside(&p));
        }
    }
    let bitcode_lib = library && bitcode_requested(tcx.sess);
    let asked = enabled() || cli_requested(tcx.sess) || bitcode_lib;
    if !asked
        || (!bitcode_lib && tcx.sess.opts.optimize == rustc_session::config::OptLevel::No)
        || tcx.sess.opts.incremental.is_some()
    {
        return Role::None;
    }
    if auto() && !auto_target(&tcx.sess.target) {
        return Role::None;
    }
    if library {
        if tcx.is_compiler_builtins(LOCAL_CRATE) || rustc_attr_ir::find_attr!(tcx, crate, NoBuiltins) {
            return Role::None;
        }
        let name = tcx.crate_name(LOCAL_CRATE);
        let out = rustc_session::output::filename_for_input(tcx.sess, CrateType::Rlib, name, tcx.output_filenames(()));
        return match out {
            rustc_session::config::OutFileName::Real(p) => {
                if deferred_library(tcx) {
                    let name = format!("{}_{:x}", tcx.crate_name(LOCAL_CRATE), tcx.stable_crate_id(LOCAL_CRATE).as_u64());
                    *STUB.lock().unwrap() = Some(stub_marker(&name));
                }
                Role::Write(sidecar(&p))
            }
            _ => Role::None,
        };
    }
    let dylib = types == [CrateType::Dylib] && dylib_enabled();
    let drops_upstream = drops_upstream_objects(tcx.sess);
    // A WebAssembly `cdylib` (a module whose exports JavaScript or a host
    // calls) is a whole program under the contract of its exports. A native
    // `cdylib` only enters whole-program LTO when rustc drops upstream Rust
    // objects and `symbols.o` (fat LTO, or thin LTO without
    // `-C linker-plugin-lto`).
    let wasm = tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
    let cdylib = types == [CrateType::Cdylib] && (wasm || drops_upstream);
    let native_cdylib_cli_lto = cdylib && !wasm;
    // A `staticlib` when rustc drops upstream Rust objects (fat LTO, or thin
    // LTO without `-C linker-plugin-lto`): rustc bundles no Rust object of an
    // rlib into the archive, so the whole-program step is what puts the
    // dependencies' code in the crate's own object.
    let staticlib = types == [CrateType::StaticLib] && drops_upstream;
    if !dylib && !cdylib && !staticlib && (types != [CrateType::Executable] || (auto() && tcx.sess.opts.test)) {
        return Role::None;
    }
    let crate_type = if dylib { CrateType::Dylib } else if cdylib { CrateType::Cdylib } else if staticlib { CrateType::StaticLib } else { CrateType::Executable };
    use rustc_middle::middle::dependency_format::Linkage;
    let formats = tcx.dependency_formats(());
    let Some(list) = formats.get(&crate_type) else { return Role::None };
    let mut deps = Vec::new();
    let mut helpers = Vec::new();
    let mut boundary_refs = Vec::new();
    let mut opaque_crates = 0usize;
    let allow_helpers = tcx.sess.target.os == rustc_target::spec::Os::Linux
        && tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
        && tcx.sess.opts.output_types.should_link()
        && !tcx.sess.opts.output_types.contains_key(&rustc_session::config::OutputType::Object)
        && drops_upstream_objects(tcx.sess);
    let sysroot_libs = tcx.sess.opts.sysroot.path().join("lib").join("rustlib");
    let include_native = !staticlib && c_ir::enabled(tcx.sess);
    let rlibs = tcx.crates(()).iter().copied()
        .filter(|&cnum| matches!(list.get(cnum), Some(Linkage::Static)))
        .filter_map(|cnum| {
            let src = tcx.used_crate_source(cnum);
            let rlib = src.rlib.as_ref()?;
            (!rlib.starts_with(&sysroot_libs)).then(|| (cnum, rlib.clone(), tcx.stable_crate_id(cnum).as_u64()))
        })
        .collect();
    let damaged = record::verify(tcx, rlibs, include_native);
    for &cnum in tcx.crates(()) {
        match list.get(cnum) {
            Some(Linkage::Static) => {}
            Some(Linkage::NotLinked) | None => continue,
            // A dylib's dynamic dependencies (and the crates they carry)
            // are other images, linked before this one: they resolve none
            // of its symbols, and it only declares theirs.
            Some(Linkage::Dynamic | Linkage::IncludedFromDylib) if dylib => continue,
            Some(_) => return note(tcx, "a dependency is linked dynamically"),
        }
        let src = tcx.used_crate_source(cnum);
        let Some(rlib) = src.rlib.as_ref() else { continue };
        let ir = sidecar(rlib);
        if !damaged.contains(&cnum) && record::available(&ir) {
            if cli_requested(tcx.sess) {
                match assembly_helper(rlib, &ir, allow_helpers) {
                    Ok(Some(bytes)) => {
                        helpers.push(AssemblyHelper { module: ir.clone(), bytes });
                        deps.push(ir);
                    }
                    Ok(None) => deps.push(ir),
                    Err(()) => {
                        if native_cdylib_cli_lto {
                            tcx.dcx().fatal(native_cdylib_unmerged_error(&format!(
                                "crate `{}` (contains unmergeable assembly)",
                                tcx.crate_name(cnum),
                            )));
                        }
                        match scan_opaque_rlib_refs(rlib, &tcx.sess.target) {
                            Ok(refs) => {
                                if forge_ir::time::enabled() {
                                    forge_ir::time::print(format_args!(
                                        "LTO: keeping crate `{}` opaque (assembly; {} boundary refs)",
                                        tcx.crate_name(cnum),
                                        refs.len()
                                    ));
                                }
                                boundary_refs.extend(refs);
                                opaque_crates += 1;
                            }
                            Err(()) => return note(tcx, &format!("crate `{}` has assembly", tcx.crate_name(cnum))),
                        }
                    }
                }
            } else {
                deps.push(ir);
            }
        } else if !(rlib.starts_with(&sysroot_libs) || tcx.is_compiler_builtins(cnum)) {
            if native_cdylib_cli_lto {
                tcx.dcx().fatal(native_cdylib_unmerged_error(&format!(
                    "crate `{}` (missing Forge LTO IR)",
                    tcx.crate_name(cnum),
                )));
            }
            match scan_opaque_rlib_refs(rlib, &tcx.sess.target) {
                Ok(refs) => {
                    if forge_ir::time::enabled() {
                        forge_ir::time::print(format_args!(
                            "LTO: keeping crate `{}` opaque (no Forge IR; {} boundary refs)",
                            tcx.crate_name(cnum),
                            refs.len()
                        ));
                    }
                    boundary_refs.extend(refs);
                    opaque_crates += 1;
                }
                Err(()) => return note(tcx, &format!("crate `{}` has no Forge IR", tcx.crate_name(cnum))),
            }
        }
    }
    // (A staticlib's archive holds every object of the libraries it bundles.)
    if include_native {
        let c: Vec<PathBuf> = deps.iter().map(|p| c_ir::beside(p)).filter(|p| record::available(p)).collect();
        deps.extend(c);
        if !dylib
            && let rustc_session::config::OutFileName::Real(output) =
                rustc_session::output::filename_for_input(tcx.sess, crate_type, tcx.crate_name(LOCAL_CRATE), tcx.output_filenames(()))
        {
            deps.extend(c_ir::write_own(tcx, &output));
        }
    }
    deps.sort();
    helpers.sort_unstable_by(|a, b| a.module.cmp(&b.module));
    if deps.is_empty() { return Role::None; }
    if dylib || cdylib {
        // Statics keep their linkage: the export contract names data too,
        // and a dylib's import cells are not this step's to fold.
        let filter = if dylib {
            match DylibExportFilter::from_env() {
                Ok(f) => f,
                Err(e) => tcx.dcx().fatal(e),
            }
        } else {
            None
        };
        let mut exports = dylib_exports(tcx, crate_type, filter.as_ref());
        if opaque_crates > 0 {
            exports = exports.with_opaque_boundary(boundary_refs);
        }
        return Role::Link { paths: deps, helpers, localize_statics: false, exports: Some(exports), opaque_crates, is_dylib: dylib };
    }
    let localize_statics = crate::is_win64(&tcx.sess.target)
        && tcx.sess.opts.debuginfo == rustc_session::config::DebugInfo::None
        && tcx.sess.opts.cg.link_dead_code != Some(true)
        && !tcx.sess.opts.unstable_opts.export_executable_symbols
        && tcx.sess.opts.cg.link_args.is_empty();
    let exports = (!boundary_refs.is_empty()).then(|| Exports::opaque_boundary(boundary_refs));
    Role::Link { paths: deps, helpers, localize_statics, exports, opaque_crates, is_dylib: false }
}

// ---- libraries without native code ----
//
// Under `forge` (`FORGE_LTO=auto`, or profile-driven `FORGE_LTO=1` with
// `FORGE_LAZY_LIBS=1`) the executable compiles the libraries'
// bodies again from their modules, and the objects in the rlibs are never
// loaded: making them was close to half of a library's backend time. So a
// plain rlib stops once its module is written, and its object is a stub
// that only defines a marker symbol. The module says so in its header, the
// rlib by that symbol in its symbol table.
//
// Whatever links such an rlib without the whole-program step (a test
// harness, a proc-macro, a dylib, a cdylib, a staticlib, an executable
// that fell back to its dependencies' objects) compiles the module into
// the object the library would have made ([`native_object`], kept next
// to the rlib for the next link) and links it as one of its own objects.
//
// Only when `forge`'s wrapper says so for this unit (`__FORGE_LAZY_LIB`):
// it knows that no crate compiled by another backend can link the rlib
// (proc-macros and build scripts are LLVM's; see its
// `Invocation::deferred_side`). So not under plain cargo, not when the mode
// is asked for by name (`FORGE_LTO=1` without `FORGE_LAZY_LIBS=1`), not for
// host code, and `FORGE_LAZY_LIBS=0` turns it off. Nor when the same
// compilation makes another form of the library, or the object itself is
// asked for (`--emit=obj`).

/// The marker symbol of this library's stub object, when its native code
/// is deferred.
static STUB: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

use crate::backend::{deferred_symbol, DEFERRED_SYMBOL_PREFIX};

fn stub_marker(name: &str) -> String {
    format!("{DEFERRED_SYMBOL_PREFIX}{name}")
}

/// See [`STUB`].
pub(crate) fn stub() -> Option<String> {
    STUB.lock().unwrap().clone()
}

fn deferred_mode_allows(lto: Option<&str>, lazy_libs: Option<&str>) -> bool {
    let is_auto = lto == Some("auto");
    let is_enabled = lto.is_some_and(|v| !matches!(v, "" | "0" | "local"));
    (is_auto && lazy_libs != Some("0")) || (is_enabled && lazy_libs == Some("1"))
}

fn deferred_library(tcx: TyCtxt<'_>) -> bool {
    use rustc_session::config::OutputType;
    let lto_env = std::env::var("FORGE_LTO").ok();
    let lazy_env = std::env::var("FORGE_LAZY_LIBS").ok();
    deferred_mode_allows(lto_env.as_deref(), lazy_env.as_deref())
        && deferred_target(&tcx.sess.target)
        && std::env::var_os("__FORGE_LAZY_LIB").is_some()
        && !tcx.sess.opts.cg.save_temps
        && tcx.crate_types() == [CrateType::Rlib]
        && tcx.sess.opts.optimize != rustc_session::config::OptLevel::No
        && !crate::env_flag("FORGE_LTO_RAW")
        && tcx.sess.opts.output_types.keys().all(|t| matches!(t, OutputType::Exe | OutputType::Metadata | OutputType::DepInfo))
}

/// Empty identity denotes the old header, in which only the stub's crate
/// name and stable id were recorded in the archive.
fn deferred_identity(path: &Path) -> Option<String> {
    use std::io::{BufRead, Read};
    let mut line = String::new();
    std::io::BufReader::new(std::fs::File::open(path).ok()?).take(1024).read_line(&mut line).ok()?;
    parse_header(line.strip_suffix('\n')?)?.deferred.map(str::to_owned)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Text,
    Bin,
    Wire,
}

struct Header<'a> {
    format: Format,
    private: usize,
    asm: usize,
    level: u8,
    opt_size: ir::OptSize,
    // Some("") denotes a deferred sidecar predating content identities.
    deferred: Option<&'a str>,
    target: Option<&'a str>,
}

fn format_opt_level(level: u8, opt_size: ir::OptSize) -> &'static str {
    match opt_size {
        ir::OptSize::Size => {
            debug_assert_eq!(level, 2, "size opt-level expects base level 2, got {level}");
            "s"
        }
        ir::OptSize::MinSize => {
            debug_assert_eq!(level, 2, "minsize opt-level expects base level 2, got {level}");
            "z"
        }
        ir::OptSize::None => match level {
            0 => "0",
            1 => "1",
            2 => "2",
            _ => "3",
        },
    }
}

/// How the header of a module in the wire format starts.
fn wire_magic(decls: &ir::ModuleDecls) -> &'static str {
    if decls.needs_wire_9() { MAGIC_WIRE_CXX } else { MAGIC_WIRE }
}

fn header_of(bytes: &[u8]) -> Option<Header<'_>> {
    parse_header(std::str::from_utf8(bytes.split(|&b| b == b'\n').next()?).ok()?)
}

fn parse_header(line: &str) -> Option<Header<'_>> {
    let (format, rest) = if let Some(r) = std::iter::once(MAGIC_WIRE)
        .chain(std::iter::once(MAGIC_WIRE_CXX))
        .chain(MAGIC_WIRE_OLD)
        .find_map(|magic| line.strip_prefix(magic))
    {
        (Format::Wire, r)
    } else if let Some(r) = line.strip_prefix(MAGIC_BIN) {
        (Format::Bin, r)
    } else {
        (Format::Text, line.strip_prefix(MAGIC)?)
    };
    let mut fields = rest.strip_prefix(' ')?.split_ascii_whitespace();
    let private = fields.next()?.parse().ok()?;
    let asm = fields.next()?.parse().ok()?;
    let (level, opt_size) = match fields.next()? {
        "s" => (2, ir::OptSize::Size),
        "z" => (2, ir::OptSize::MinSize),
        s => (s.parse::<u8>().ok().filter(|&n| n <= 3)?, ir::OptSize::None),
    };
    let (deferred, target) = match fields.next() {
        None | Some("0") => (None, None),
        Some("1") => {
            let field = fields.next();
            let (id, target) = if let Some(id) = field.and_then(|s| s.strip_prefix("id=")) {
                if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
                (id, Some(fields.next()?))
            } else {
                ("", field)
            };
            let target = match target {
                Some(t) => Some(t.strip_prefix("target=").filter(|t| !t.is_empty() && !t.contains('='))?),
                None => None,
            };
            (Some(id), target)
        }
        _ => return None,
    };
    if fields.next().is_some() { return None; }
    Some(Header { format, private, asm, level, opt_size, deferred, target })
}

// The rlib's symbol table selects the sidecar generation required by this
// rustc invocation. Keep it through prefetch, native fallback and cache hits:
// the target directory can receive another complete sidecar in the meantime.
static ARCHIVE_IDS: std::sync::OnceLock<rustc_hash::FxHashMap<PathBuf, String>> = std::sync::OnceLock::new();

fn archive_id(path: &Path) -> Option<&'static str> {
    ARCHIVE_IDS.get()?.get(path).map(String::as_str)
}

/// The dependencies this crate links statically whose rlibs carry no
/// native code: (crate name, module). Empty for a crate that links
/// nothing (an rlib).
pub(crate) fn deferred_deps(tcx: TyCtxt<'_>) -> Vec<(String, PathBuf)> {
    use rustc_middle::middle::dependency_format::Linkage;
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    if !deferred_target(&tcx.sess.target) || !tcx.sess.opts.output_types.should_link() || tcx.crate_types() == [CrateType::Rlib] {
        return out;
    }
    let mut archive_ids = rustc_hash::FxHashMap::default();
    let formats = tcx.dependency_formats(());
    for ty in tcx.crate_types().iter().filter(|t| **t != CrateType::Rlib) {
        let Some(list) = formats.get(ty) else { continue };
        for &cnum in tcx.crates(()) {
            if !matches!(list.get(cnum), Some(Linkage::Static)) {
                continue;
            }
            let src = tcx.used_crate_source(cnum);
            let Some(rlib) = src.rlib.as_ref() else { continue };
            let ir = sidecar(rlib);
            if rlib.starts_with(tcx.sess.opts.sysroot.path()) || out.iter().any(|(_, p)| *p == ir) {
                continue;
            }
            let marker = stub_marker(&format!("{}_{:x}", tcx.crate_name(cnum), tcx.stable_crate_id(cnum).as_u64()));
            if let Some(actual) = deferred_symbol(rlib, Some(&marker)) {
                let Some(id) = deferred_identity(&ir).filter(|id| {
                    if id.is_empty() { actual == marker } else { actual == format!("{marker}_{id}") }
                }) else {
                    lost_deferred(tcx, cnum, &ir, "is missing or does not match its library");
                };
                archive_ids.insert(ir.clone(), id);
                out.push((tcx.crate_name(cnum).to_string(), ir));
            }
        }
    }
    let _ = ARCHIVE_IDS.set(archive_ids);
    out.sort();
    out
}

fn lost_deferred(tcx: TyCtxt<'_>, cnum: rustc_hir::def_id::CrateNum, path: &Path, why: &str) -> ! {
    let msg = format!(
        "FORGE_LTO: the deferred module of crate `{}` {why}: {}. Rebuild the dependency",
        tcx.crate_name(cnum), path.display(),
    );
    // The wrapper normally retries with native libraries on a repair.
    // An explicit LTO build must surface the original link failure.
    if !lenient() {
        tcx.dcx().fatal(msg);
    }
    missing_native_code(tcx.sess, msg);
}

/// Rustdoc links doctests outside the rustc wrapper. Notify the owning Forge
/// invocation directly so it can rebuild the producers with native code.
pub(crate) fn missing_native_code(sess: &rustc_session::Session, why: String) -> ! {
    use std::io::Write;
    if let Some(log) = std::env::var_os("__FORGE_SESSION")
        && let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(log) {
        let _ = f.write_all(b"repair\tdeferred library\n");
    }
    sess.dcx().fatal(why)
}

/// Writes at `out` the object of the library whose module is at `module`
/// (an rlib without native code): what the library's own compilation
/// would have made of it. Kept next to the module under a name that holds
/// the module and compiler configuration digests, for other links.
///
/// Cargo links several crates at once (the tests of a package), and each
/// needs the same libraries: a lock file next to the module makes one of
/// them compile it. Without `wait`, a module another process is compiling
/// is left for later (`Ok(false)`): there are others to compile meanwhile.
pub(crate) fn native_object(module: &Path, base: &crate::backend::CompileOptions, out: &Path, wait: bool, config: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    let scan = scan(module, true)?;
    let inline_policy = match scan.opt_size {
        ir::OptSize::None => crate::backend::InlinePolicy::Default,
        ir::OptSize::Size => crate::backend::InlinePolicy::Size,
        ir::OptSize::MinSize => crate::backend::InlinePolicy::MinSize,
    };
    let mut key = Key::new();
    key.field(scan.raw_bytes());
    key.field(base.triple.as_bytes());
    // A PIE test binary and a cdylib can link the same deferred rlib.
    // Both are PIC, but local-exec TLS relocations only work in the former.
    key.field(&[base.tls.shared as u8, base.tls.local_definitions as u8, base.tls.model as u8]);
    key.field(&[base.verify as u8, base.function_sections as u8, base.section_groups as u8, inline_policy as u8, base.static_reloc as u8, base.no_unique_section_names as u8, base.fold_identical as u8, base.share_bodies as u8, base.relocatable_jump_tables as u8, base.unwind_info as u8]);
    key_pgo_into(&base.pgo, &mut key);
    // The configuration includes the plugin identity and backend flags.
    // Outside the Forge driver no such identity is available.
    if let Some(id) = config {
        key.field(id.as_encoded_bytes());
    }
    let kept = module.with_extension(format!("forge-native-{}.o", key.hex()));
    let take = || config.is_some() && cache_get(&kept, out).is_some();
    if take() {
        return Ok(true);
    }
    // A lock that cannot be had (a filesystem without them) only costs
    // work done twice: the object is renamed into place whole.
    let lock = std::fs::File::options().create(true).truncate(false).write(true).open(module.with_extension("forge-native.lock")).ok();
    if let Some(l) = &lock {
        if wait {
            let _ = l.lock();
        } else if matches!(l.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
            return Ok(false);
        }
        if take() {
            return Ok(true);
        }
    }
    let target = scan.target.clone();
    let level = scan.level;
    let m = scan.into_module().map_err(|e| format!("{}: {e}", module.display()))?;
    let mut opts = base.clone();
    if let Some(target) = target {
        opts.triple = target;
    }
    opts.opt_level = match level {
        0 => crate::backend::OptLevel::O0,
        1 => crate::backend::OptLevel::O1,
        2 => crate::backend::OptLevel::O2,
        _ => crate::backend::OptLevel::O3,
    };
    opts.inline_policy = inline_policy;
    // What a library is compiled with (see `driver::compile_options`).
    opts.import_redirects = Vec::new();
    opts.system_alloc = None;
    opts.forge_alloc = None;
    opts.threads = 0;
    let bytes = crate::backend::compile_module(m, &opts).map_err(|e| format!("forge failed to compile {}: {e}", module.display()))?;
    std::fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    if config.is_none() {
        return Ok(true);
    }
    // The objects of the module's earlier versions go; errors here are
    // not errors of the build.
    if let (Some(dir), Some(stem)) = (module.parent(), module.file_stem().and_then(|s| s.to_str())) {
        let prefix = format!("{stem}.forge-native-");
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if e.path() != kept && e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".o")) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
    }
    let _ = store_object(&kept, &bytes);
    drop(lock);
    Ok(true)
}

fn note(tcx: TyCtxt<'_>, why: &str) -> Role {
    if lenient() {
        return Role::None;
    }
    tcx.sess.dcx().warn(format!("FORGE_LTO: {why}: building without the whole-program step"));
    Role::None
}

/// Writes `module` (with the names of the functions only Rust code
/// references, and the ones assembly names) to `path`.
pub(crate) fn write(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    opt_size: ir::OptSize,
) -> Result<(), String> {
    write_as(path, module, private, asm_syms, level, opt_size, None).map(drop)
}

fn module_identity(header: &str, target: &str, private: &[String], asm_syms: &[String], text: &str) -> String {
    let mut key = Key::new();
    key.field(header.as_bytes());
    key.field(target.as_bytes());
    for name in private.iter().chain(asm_syms) {
        key.field(name.as_bytes());
    }
    key.field(text.as_bytes());
    key.hex()
}

fn module_identity_bin<'a>(
    header: &str,
    target: &str,
    names: impl Iterator<Item = &'a [u8]>,
    payload: &[u8],
) -> String {
    use std::fmt::Write as _;
    let mut h = blake3::Hasher::new();
    let mut feed = |data: &[u8]| {
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(data);
    };
    feed(header.as_bytes());
    feed(target.as_bytes());
    for name in names {
        feed(name);
    }
    feed(payload);
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest.as_bytes()[..16] {
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

/// Return the identity to include in the archive symbol. The header also
/// records the producer's target for native fallback.
pub(crate) fn write_as(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    opt_size: ir::OptSize,
    deferred_target: Option<&str>,
) -> Result<String, String> {
    write_as_with_digest(path, module, private, asm_syms, level, opt_size, deferred_target, false).map(|(id, _)| id)
}

fn blake3_two_slices(a: &[u8], b: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(a);
    hasher.update(b);
    *hasher.finalize().as_bytes()
}

/// Like [`write_as`], optionally computing the on-disk BLAKE3 digest in memory
/// so the library cache can publish without re-reading the written sidecar.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_as_with_digest(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    opt_size: ir::OptSize,
    deferred_target: Option<&str>,
    compute_digest: bool,
) -> Result<(String, Option<[u8; 32]>), String> {
    use std::fmt::Write as _;
    let level_tag = format_opt_level(level, opt_size);
    let text_mode = text_sidecar_fits(crate::env_flag("FORGE_LTO_TEXT"), module, private, asm_syms);
    let compute_digest = compute_digest || (deferred_target.is_none() && record::active());
    let mut id = String::new();
    let tmp = path.with_extension(format!("forge-lto.tmp{}", std::process::id()));
    if text_mode {
        let text = ir::print::module_to_string(module);
        let mut header = format!("{MAGIC} {} {} {level_tag}", private.len(), asm_syms.len());
        if let Some(target) = deferred_target {
            id = module_identity(&header, target, private, asm_syms, &text);
            write!(header, " 1 id={id} target={target}").unwrap();
        }
        header.push('\n');
        for n in private.iter().chain(asm_syms) {
            header.push_str(n);
            header.push('\n');
        }
        let mut framed = Vec::new();
        forge_ir::sidecar::write_body(&mut framed, &text).map_err(|e| format!("cannot encode {}: {e}", path.display()))?;
        return save_module(path, &tmp, header.as_bytes(), &framed, id, compute_digest);
    }
    let payload = forge_ir::sidecar::encode_wire_module(module)
        .map_err(|e| format!("cannot encode {}: {e}", path.display()))?;
    let mut framed = Vec::new();
    forge_ir::sidecar::append_binary_body(&mut framed, &payload)
        .map_err(|e| format!("cannot compress {}: {e}", path.display()))?;
    drop(payload);
    let mut header = format!("{} {} {} {level_tag}", wire_magic(&module.decls), private.len(), asm_syms.len());
    if let Some(target) = deferred_target {
        id = module_identity_bin(
            &header,
            target,
            private.iter().chain(asm_syms).map(|s| s.as_bytes()),
            &framed,
        );
        write!(header, " 1 id={id} target={target}").unwrap();
    }
    header.push('\n');
    let extra_name_bytes: usize = private.iter().chain(asm_syms).map(|n| n.len() + 1).sum();
    header.reserve(extra_name_bytes);
    for n in private.iter().chain(asm_syms) {
        header.push_str(n);
        header.push('\n');
    }
    save_module(path, &tmp, header.as_bytes(), &framed, id, compute_digest)
}

fn save_module(
    path: &Path,
    tmp: &Path,
    header: &[u8],
    framed: &[u8],
    id: String,
    compute_digest: bool,
) -> Result<(String, Option<[u8; 32]>), String> {
    use std::io::Write as _;
    let digest = compute_digest.then(|| blake3_two_slices(header, framed));
    let save = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(tmp)?;
        f.write_all(header)?;
        f.write_all(framed)?;
        std::fs::rename(tmp, path)
    };
    if let Err(e) = save() {
        let _ = std::fs::remove_file(tmp);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    if let Some(digest) = digest {
        record::written(path, header, digest);
    }
    Ok((id, digest.filter(|_| header.len().saturating_add(framed.len()) <= library::MAX_RECORD)))
}

pub(crate) struct Loaded {
    pub module: ir::Module,
    pub private: Vec<String>,
    pub asm_syms: Vec<String>,
    /// The crate's optimization level (1 to 3).
    pub level: u8,
    /// The crate's size optimization level (`None`, `Size` for `-Os`, `MinSize` for `-Oz`).
    pub opt_size: ir::OptSize,
}

// ---- reading the dependencies' modules ----
//
// A program uses a part of what its dependencies define (carnet's perf
// bench: a third of the functions of its 362 crates), and the optimizer
// drops the rest as soon as it has the whole module. Parsing those bodies
// and linking them into the module was most of the cost of reading: so
// the text of each module is only cut into its top-level items at first
// (`scan`, while rustc works on the executable's own code), what the
// program can reach is marked on the names (`Scans::live`: the same walk
// as the optimizer's, on a graph that can only be larger), and a function
// that is not reached is parsed as its declaration.

/// A symbol a module's text names.
struct Sym {
    /// Hash of the name (two names with one hash are one node: more is
    /// reached, never less).
    hash: u64,
    /// The module's own (a `local` symbol that is not a mangled function:
    /// `merge_modules` makes one function of the local copies of those).
    own: bool,
    /// Defined here, and another object can name it once the program is
    /// linked: not a function the whole-program step makes local.
    root: bool,
}

/// A function a module defines: `text[start..end]` is the item, from
/// `func` to the line of its `}`; `brace` is where ` {` begins.
struct FuncItem {
    sym: u32,
    start: usize,
    brace: usize,
    end: usize,
    /// The symbols the body names.
    refs: Vec<u32>,
}

enum ScanPayload {
    Text {
        text: String,
        /// Where the module itself begins in `text`.
        ir: usize,
    },
    Binary {
        wire: bool,
        bytes: Vec<u8>,
        /// Where the binary payload (`[index_len][BinIndex][bodies]`) begins in `bytes`.
        body_start: usize,
        /// Where the concatenated body bytes begin in `bytes` (set when `index` is `Some`).
        bodies_offset: usize,
        index: Option<Box<forge_ir::sidecar::BinIndex>>,
    },
}

struct Scan {
    payload: ScanPayload,
    private: Vec<String>,
    asm_syms: Vec<String>,
    level: u8,
    opt_size: ir::OptSize,
    target: Option<String>,
    syms: Vec<Sym>,
    funcs: Vec<FuncItem>,
    /// Per `FuncId` symbol table index (binary scans only), used to compact
    /// globally dead function declarations out of each loaded module.
    func_sym: Vec<u32>,
    /// The data objects defined here: the symbol, what its relocations name.
    datas: Vec<(u32, Vec<u32>)>,
}

impl Scan {
    fn raw_bytes(&self) -> &[u8] {
        match &self.payload {
            ScanPayload::Text { text, .. } => text.as_bytes(),
            ScanPayload::Binary { bytes, .. } => bytes,
        }
    }

    fn raw_len(&self) -> usize {
        self.raw_bytes().len()
    }

    fn into_module(self) -> Result<ir::Module, String> {
        self.into_module_inner(true)
    }

    pub(super) fn into_module_for_merge(self) -> Result<ir::Module, String> {
        self.into_module_inner(false)
    }

    fn into_module_inner(self, rebuild_indices: bool) -> Result<ir::Module, String> {
        match self.payload {
            ScanPayload::Text { text, ir } => ir::parse::parse_module(&text[ir..]).map_err(|e| e.to_string()),
            ScanPayload::Binary { wire, bytes, body_start, bodies_offset, index } => {
                if let Some(index) = index {
                    let raw_bodies = bytes.get(bodies_offset..).ok_or_else(|| "truncated binary LTO module".to_string())?;
                    if wire {
                        forge_ir::sidecar::decode_wire_indexed_module(*index, raw_bodies, None, rebuild_indices)
                    } else {
                        forge_ir::sidecar::decode_indexed_module(*index, raw_bodies, None)
                    }
                } else if wire {
                    let (index, raw_bodies) = forge_ir::sidecar::decode_wire_index_in(&bytes, body_start)
                        .map_err(|e| e.to_string())?;
                    forge_ir::sidecar::decode_wire_indexed_module(index, raw_bodies, None, rebuild_indices)
                } else {
                    forge_ir::sidecar::decode_binary_module(&bytes[body_start..])
                }.map_err(|e| e.to_string())
            }
        }
    }
}

#[inline]
fn name_hash(name: &str) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write(name.as_bytes());
    h.finish()
}

/// The symbol at the start of `s` (what follows an `@`), as the lexer cuts it.
fn sym_at(s: &str) -> &str {
    let end = s.bytes().position(|c| matches!(c, b' ' | b'\t' | b'\n' | b'(' | b')' | b',' | b'+' | b'-' | b'\r')).unwrap_or(s.len());
    &s[..end]
}

/// Whether the text sidecar cannot carry `name` back: it writes one name per
/// line and [`sym_at`] stops at a delimiter, so a name holding one reads back
/// shorter (or empty). An empty name has no text form either.
fn text_name_unrepresentable(name: &str) -> bool {
    name.is_empty() || name.contains([' ', '\t', '\n', '(', ')', ',', '+', '-', '\r'])
}

/// Whether the text sidecar can carry the module back: `FORGE_LTO_TEXT` asks
/// for text, but it writes names unquoted, one per line, and the text reader
/// stops a name at a delimiter. A module with such a name takes the binary
/// sidecar instead of a file the reader cannot read back.
fn text_sidecar_fits(
    text: bool,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
) -> bool {
    text && module
        .decls
        .funcs
        .iter()
        .map(|f| f.name.as_str())
        .chain(module.decls.datas.iter().map(|d| d.name.as_str()))
        .chain(private.iter().chain(asm_syms).map(String::as_str))
        .all(|n| !text_name_unrepresentable(n))
}

fn intern<'a>(table: &mut rustc_hash::FxHashMap<&'a str, u32>, syms: &mut Vec<Sym>, name: &'a str) -> u32 {
    *table.entry(name).or_insert_with(|| {
        syms.push(Sym { hash: name_hash(name), own: false, root: false });
        syms.len() as u32 - 1
    })
}

/// The symbols `line` names, added to `out`.
fn refs_in<'a>(table: &mut rustc_hash::FxHashMap<&'a str, u32>, syms: &mut Vec<Sym>, mut line: &'a str, out: &mut Vec<u32>) {
    while let Some(at) = line.find('@') {
        line = &line[at + 1..];
        let name = sym_at(line);
        out.push(intern(table, syms, name));
        line = &line[name.len()..];
    }
}

/// The linkage in what follows the name of a `decl`, `func` or `data` line.
fn linkage_of(after_name: &str) -> Option<ir::Linkage> {
    after_name.split_ascii_whitespace().find_map(ir::Linkage::from_name)
}

fn name_count(private: usize, asm: usize, remaining_bytes: usize) -> Option<usize> {
    // Each declared name needs at least its newline.
    private.checked_add(asm).filter(|&count| count <= remaining_bytes)
}

fn scan(path: &Path, eager: bool) -> Result<Scan, String> {
    let (bytes, _) = read_bytes(path, false)?;
    scan_bytes_inner(path, bytes, eager, true)
}

/// The key describes exactly the bytes passed to the scanner, including
/// when another compiler replaces the path while we are reading it.
fn read_bytes(path: &Path, keyed: bool) -> Result<(Vec<u8>, Option<String>), String> {
    read_bytes_for(path, keyed, archive_id(path))
}

fn check_lto_magic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if !bytes.starts_with(b"forge-lto ") {
        return Err(format!("{}: not a Forge LTO module", path.display()));
    }
    Ok(())
}

fn verify_wire_deferred(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let bad = || format!("{}: invalid deferred Forge LTO header", path.display());
    let Some(nl) = bytes.iter().position(|&b| b == b'\n') else {
        return Ok(());
    };
    let Ok(header_str) = std::str::from_utf8(&bytes[..nl]) else {
        return Ok(());
    };
    let Some(h) = parse_header(header_str) else {
        return Ok(());
    };
    if h.format != Format::Wire {
        return Ok(());
    }
    let Some(id) = h.deferred.filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let rest = &bytes[nl + 1..];
    let count = name_count(h.private, h.asm, rest.len()).ok_or_else(bad)?;
    let names_len = if count == 0 {
        0
    } else {
        let mut pos = 0usize;
        for _ in 0..count {
            let nl = rest[pos..].iter().position(|&b| b == b'\n').ok_or_else(bad)?;
            pos += nl + 1;
        }
        pos
    };
    let (names, payload) = rest.split_at(names_len);
    let name_slices = names.split(|&b| b == b'\n').take(count);
    let prefix = header_str.split_once(" 1 id=").ok_or_else(bad)?.0;
    let target = h.target.ok_or_else(bad)?;
    let expected = module_identity_bin(prefix, target, name_slices, payload);
    if id != expected {
        return Err(format!("{}: deferred module contents do not match the header", path.display()));
    }
    Ok(())
}

fn read_bytes_for(
    path: &Path,
    keyed: bool,
    expected: Option<&str>,
) -> Result<(Vec<u8>, Option<String>), String> {
    let err = |e| format!("cannot read {}: {e}", path.display());
    let (bytes, deferred_checked) = record::read(path).map_err(err)?;
    let key = if keyed || expected.is_some() {
        let id = header_of(&bytes).and_then(|h| h.deferred);
        if expected.is_some() && id != expected {
            return Err(format!("{}: deferred module no longer matches its rlib", path.display()));
        }
        keyed.then(|| match id {
            Some(id) if !id.is_empty() => format!("deferred-{id}"),
            _ => record::key(path).unwrap_or_else(|| file_key(&bytes)),
        })
    } else { None };
    check_lto_magic(path, &bytes)?;
    if !deferred_checked {
        verify_wire_deferred(path, &bytes)?;
    }
    let bytes = forge_ir::sidecar::decode(bytes).map_err(err)?;
    Ok((bytes, key))
}

#[cfg(test)]
fn scan_text(path: &Path, text: String, eager: bool) -> Result<Scan, String> {
    scan_bytes_inner(path, text.into_bytes(), eager, false)
}

fn scan_bytes(path: &Path, bytes: Vec<u8>, eager: bool) -> Result<Scan, String> {
    scan_bytes_inner(path, bytes, eager, false)
}

fn scan_bytes_inner(
    path: &Path,
    bytes: Vec<u8>,
    eager: bool,
    wire_deferred_verified: bool,
) -> Result<Scan, String> {
    check_lto_magic(path, &bytes)?;
    let bad = || format!("{}: invalid Forge LTO module", path.display());
    let nl = bytes.iter().position(|&b| b == b'\n').ok_or_else(bad)?;
    let header_str = std::str::from_utf8(&bytes[..nl]).map_err(|_| bad())?;
    let Header { format, private: np, asm: na, level, opt_size, deferred, target } = parse_header(header_str).ok_or_else(bad)?;
    if format == Format::Text {
        let text = String::from_utf8(bytes).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        return scan_text_inner(path, text, eager);
    }
    let wire = format == Format::Wire;
    let mut pos = nl + 1;
    let count = name_count(np, na, bytes.len() - pos).ok_or_else(bad)?;
    let mut names = Vec::new();
    for _ in 0..count {
        let end = bytes[pos..].iter().position(|&b| b == b'\n').map(|n| pos + n).ok_or_else(bad)?;
        let name = std::str::from_utf8(&bytes[pos..end]).map_err(|_| bad())?;
        names.push(name.to_string());
        pos = end + 1;
    }
    let asm_syms = names.split_off(np);
    let private = names;
    let body_start = pos;
    if let Some(id) = deferred.filter(|s| !s.is_empty()) {
        if wire {
            if !wire_deferred_verified {
                return Err(format!("{}: unverified deferred wire module", path.display()));
            }
        } else {
            let prefix = header_str.split_once(" 1 id=").ok_or_else(bad)?.0;
            let expected = module_identity_bin(
                prefix,
                target.ok_or_else(bad)?,
                private.iter().chain(&asm_syms).map(|s| s.as_bytes()),
                &bytes[body_start..],
            );
            if id != expected {
                return Err(format!("{}: deferred module contents do not match the header", path.display()));
            }
        }
    }
    let target = target.map(str::to_owned);
    if eager {
        return Ok(Scan {
            payload: ScanPayload::Binary { wire, bytes, body_start, bodies_offset: 0, index: None },
            private,
            asm_syms,
            level,
            opt_size,
            target,
            syms: Vec::new(),
            funcs: Vec::new(),
            func_sym: Vec::new(),
            datas: Vec::new(),
        });
    }
    let (index, raw_bodies) = if wire {
        forge_ir::sidecar::decode_wire_index_in(&bytes, body_start)
    } else {
        forge_ir::sidecar::decode_binary_index(&bytes[body_start..])
    }
    .map_err(|e| format!("{}: cannot decode Forge LTO index: {e}", path.display()))?;
    let bodies_offset = bytes.len() - raw_bodies.len();
    let internal: rustc_hash::FxHashSet<&str> = private.iter().map(|n| n.as_str()).collect();
    let mut table: rustc_hash::FxHashMap<&str, u32> = Default::default();
    let mut syms: Vec<Sym> = Vec::with_capacity(index.decls.funcs.len() + index.decls.datas.len());
    let mut func_sym: Vec<u32> = Vec::with_capacity(index.decls.funcs.len());
    for d in &index.decls.funcs {
        let id = intern(&mut table, &mut syms, &d.name);
        syms[id as usize].own = d.linkage == ir::Linkage::Local && !ir::is_rust_mangled(&d.name);
        func_sym.push(id);
    }
    let mut data_sym: Vec<u32> = Vec::with_capacity(index.decls.datas.len());
    let mut datas = Vec::new();
    for d in &index.decls.datas {
        let id = intern(&mut table, &mut syms, &d.name);
        let s = &mut syms[id as usize];
        s.own = d.linkage == ir::Linkage::Local;
        s.root |= d.linkage.is_definition() && d.is_root();
        data_sym.push(id);
    }
    for (di, d) in index.decls.datas.iter().enumerate() {
        if d.linkage.is_definition() {
            let refs = d.relocs.iter().map(|r| match r.target {
                ir::Symbol::Func(f) => func_sym.get(f.index()).copied().ok_or_else(bad),
                ir::Symbol::Data(da) => data_sym.get(da.index()).copied().ok_or_else(bad),
            }).collect::<Result<_, _>>()?;
            datas.push((data_sym[di], refs));
        }
    }
    let mut funcs = Vec::with_capacity(index.funcs.len());
    for entry in &index.funcs {
        let fi = entry.id.index();
        let d = index.decls.funcs.get(fi).ok_or_else(bad)?;
        let sid = func_sym[fi];
        let s = &mut syms[sid as usize];
        s.root |= match d.linkage {
            ir::Linkage::Local => false,
            ir::Linkage::Hidden | ir::Linkage::Export => !internal.contains(d.name.as_str()),
            _ => d.is_root(),
        };
        let mut refs = Vec::with_capacity(entry.func_refs.len() + entry.data_refs.len());
        for &fr in &entry.func_refs {
            refs.push(*func_sym.get(fr.index()).ok_or_else(bad)?);
        }
        for &dr in &entry.data_refs {
            refs.push(*data_sym.get(dr.index()).ok_or_else(bad)?);
        }
        funcs.push(FuncItem { sym: sid, start: 0, brace: 0, end: 0, refs });
    }
    // The symbols of a COMDAT group with a key of its own are in the object
    // together: each one needs the next.
    let mut groups: rustc_hash::FxHashMap<&str, Vec<u32>> = Default::default();
    for (d, &sid) in index.decls.funcs.iter().zip(&func_sym).filter(|(d, _)| d.comdat.is_some()) {
        groups.entry(d.group().unwrap_or(&d.name)).or_default().push(sid);
    }
    for (d, &sid) in index.decls.datas.iter().zip(&data_sym).filter(|(d, _)| d.comdat.is_some()) {
        groups.entry(d.group().unwrap_or(&d.name)).or_default().push(sid);
    }
    for (key, mut group) in groups {
        group.extend(table.get(key));
        datas.extend(group.iter().zip(group.iter().cycle().skip(1)).map(|(&sid, &next)| (sid, vec![next])));
    }
    if let Some(p) = index.decls.personality {
        let sid = *func_sym.get(p.index()).ok_or_else(bad)?;
        syms[sid as usize].root = true;
    }
    for name in &asm_syms {
        let id = intern(&mut table, &mut syms, name);
        syms[id as usize].root = true;
    }
    Ok(Scan {
        payload: ScanPayload::Binary { wire, bytes, body_start, bodies_offset, index: Some(Box::new(index)) },
        private,
        asm_syms,
        level,
        opt_size,
        target,
        syms,
        funcs,
        func_sym,
        datas,
    })
}

fn scan_text_inner(path: &Path, text: String, eager: bool) -> Result<Scan, String> {
    let bad = || format!("{}: invalid Forge LTO text", path.display());
    let (header, mut rest) = text.split_once('\n').ok_or_else(bad)?;
    let Header { private: np, asm: na, level, opt_size, deferred, target, .. } = parse_header(header).ok_or_else(bad)?;
    let count = name_count(np, na, rest.len()).ok_or_else(bad)?;
    // Grow from the names actually read instead of reserving a count from disk.
    let mut names = Vec::new();
    for _ in 0..count {
        let (n, r) = rest.split_once('\n').ok_or_else(bad)?;
        names.push(n.to_string());
        rest = r;
    }
    let asm_syms = names.split_off(np);
    let private = names;
    if let Some(id) = deferred.filter(|s| !s.is_empty()) {
        let prefix = header.split_once(" 1 id=").ok_or_else(bad)?.0;
        let expected = module_identity(prefix, target.ok_or_else(bad)?, &private, &asm_syms, rest);
        if id != expected {
            return Err(format!("{}: deferred module contents do not match the header", path.display()));
        }
    }
    let target = target.map(str::to_owned);
    let ir = text.len() - rest.len();

    let mut scan = Scan {
        payload: ScanPayload::Text { text, ir },
        private,
        asm_syms,
        level,
        opt_size,
        target,
        syms: Vec::new(),
        funcs: Vec::new(),
        func_sym: Vec::new(),
        datas: Vec::new(),
    };
    if eager {
        return Ok(scan);
    }
    let ScanPayload::Text { text, .. } = &scan.payload else { unreachable!() };
    // The names this module's functions keep for other objects.
    let internal: rustc_hash::FxHashSet<&str> = scan.private.iter().map(|n| n.as_str()).collect();
    let mut table: rustc_hash::FxHashMap<&str, u32> = Default::default();
    let syms = &mut scan.syms;
    let mut pos = ir;
    while pos < text.len() {
        let end = text[pos..].find('\n').map_or(text.len(), |n| pos + n);
        let line = &text[pos..end];
        let mut next = (end + 1).min(text.len());
        if let Some(r) = line.strip_prefix("func @").or_else(|| line.strip_prefix("decl @")) {
            let name = sym_at(r);
            let link = linkage_of(&r[name.len()..]).ok_or_else(bad)?;
            let id = intern(&mut table, syms, name);
            let defined = line.starts_with("func");
            let s = &mut syms[id as usize];
            s.own = link == ir::Linkage::Local && !ir::is_rust_mangled(name);
            if defined {
                s.root = match link {
                    ir::Linkage::Local => false,
                    ir::Linkage::Hidden | ir::Linkage::Export => !internal.contains(name),
                    _ => !link.is_discardable(),
                };
                let brace = line.strip_suffix(" {").ok_or_else(bad)?.len() + pos;
                // Source from one body can be scanned for names at once.
                // Only a line containing exactly "}" terminates the body.
                let after = &text[end..];
                let close = after.find("\n}\n").map(|n| end + n + 3)
                    .or_else(|| after.ends_with("\n}").then_some(text.len())).ok_or_else(bad)?;
                let mut refs = Vec::new();
                refs_in(&mut table, syms, &text[next..close], &mut refs);
                refs.sort_unstable();
                refs.dedup();
                scan.funcs.push(FuncItem { sym: id, start: pos, brace, end: close, refs });
                next = close;
            }
        } else if let Some(r) = line.strip_prefix("data @") {
            let name = sym_at(r);
            let mut fields = r[name.len()..].split_ascii_whitespace();
            let link = fields.next().and_then(ir::Linkage::from_name).ok_or_else(bad)?;
            let kind = fields.next().ok_or_else(bad)?;
            let id = intern(&mut table, syms, name);
            let s = &mut syms[id as usize];
            s.own = link == ir::Linkage::Local;
            s.root = link.is_definition()
                && ((link != ir::Linkage::Local && !link.is_discardable()) || [ir::DataKind::MachOInitFuncs.name(), ir::DataKind::MachOConstInitFuncs.name()].contains(&kind));
            if link.is_definition() {
                // The relocations follow the contents (a string, with `\`
                // escapes).
                let mut tail = &r[name.len()..];
                if kind != ir::DataKind::Zeroed.name()
                    && let Some(q) = tail.find('"')
                {
                    let b = tail.as_bytes();
                    let mut i = q + 1;
                    while i < b.len() && b[i] != b'"' {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                    tail = tail.get(i..).unwrap_or("");
                }
                // A `section "..."` attribute ends the line; its string names
                // no symbol.
                if let Some(at) = tail.rfind(" section \"") {
                    tail = &tail[..at];
                    syms[id as usize].root = true;
                }
                if let Some(before) = tail.strip_suffix(" used") {
                    tail = before;
                    syms[id as usize].root = true;
                }
                let mut refs = Vec::new();
                refs_in(&mut table, syms, tail, &mut refs);
                scan.datas.push((id, refs));
            }
        } else if let Some(r) = line.strip_prefix("personality @") {
            let id = intern(&mut table, syms, sym_at(r));
            syms[id as usize].root = true;
        }
        pos = next;
    }
    // Assembly is linked as a separate object. A sym operand can name a
    // function defined in another sidecar without any IR declaration here.
    for name in &scan.asm_syms {
        let id = intern(&mut table, syms, name);
        syms[id as usize].root = true;
    }
    Ok(scan)
}

/// The modules of a program's dependencies, scanned.
pub(crate) struct Scans {
    files: Vec<Scan>,
    /// Per file and symbol, its node.
    nodes: Vec<Vec<u32>>,
    /// The node of a name that is not a module's own.
    by_name: rustc_hash::FxHashMap<u64, u32>,
    /// Per node: the functions (file, index) and data objects that define it.
    defs: Vec<SmallVec<[(u32, u32, bool); 1]>>,
    roots: Vec<u32>,
}

use smallvec::SmallVec;

/// `f(index, item)` for every item, on the threads this rustc was given
/// (`ir::threads`), the results in the order of the items (`None`: `f`
/// panicked). The items are the dependencies' modules, one file each: a
/// thread per file was three times 370 threads for carnet's bench, each one
/// new to the allocator.
fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(usize, T) -> R + Sync) -> Vec<Option<R>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let n = items.len();
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let out: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            let Some(item) = items[k].lock().unwrap().take() else { continue };
            if let Ok(r) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(k, item))) {
                *out[k].lock().unwrap() = Some(r);
            }
        }
    };
    ir::threads::run(n, work);
    out.into_iter().map(|m| m.into_inner().ok().flatten()).collect()
}

fn make_scans(files: Vec<Scan>) -> Scans {
    let mut by_name: rustc_hash::FxHashMap<u64, u32> = Default::default();
    let mut nodes: Vec<Vec<u32>> = Vec::with_capacity(files.len());
    let mut n = 0u32;
    let mut roots = Vec::new();
    for f in &files {
        let mut of = Vec::with_capacity(f.syms.len());
        for s in &f.syms {
            let id = if s.own {
                n += 1;
                n - 1
            } else {
                *by_name.entry(s.hash).or_insert_with(|| {
                    n += 1;
                    n - 1
                })
            };
            if s.root {
                roots.push(id);
            }
            of.push(id);
        }
        nodes.push(of);
    }
    let mut defs: Vec<SmallVec<[(u32, u32, bool); 1]>> = vec![SmallVec::new(); n as usize];
    for (fi, f) in files.iter().enumerate() {
        for (k, item) in f.funcs.iter().enumerate() {
            defs[nodes[fi][item.sym as usize] as usize].push((fi as u32, k as u32, true));
        }
        for (k, (sym, _)) in f.datas.iter().enumerate() {
            defs[nodes[fi][*sym as usize] as usize].push((fi as u32, k as u32, false));
        }
    }
    Scans { files, nodes, by_name, defs, roots }
}

impl Scans {
    /// The nodes the program reaches: from the roots of the modules and
    /// from `own`, the names the executable's own module declares.
    fn live(&self, own: &mut dyn Iterator<Item = &str>) -> Vec<bool> {
        let mut live = vec![false; self.defs.len()];
        let mut work: Vec<u32> = Vec::new();
        for &r in &self.roots {
            if !std::mem::replace(&mut live[r as usize], true) {
                work.push(r);
            }
        }
        for name in own {
            if let Some(&r) = self.by_name.get(&name_hash(name))
                && !std::mem::replace(&mut live[r as usize], true)
            {
                work.push(r);
            }
        }
        while let Some(x) = work.pop() {
            for &(fi, k, func) in &self.defs[x as usize] {
                let f = &self.files[fi as usize];
                let refs = if func { &f.funcs[k as usize].refs } else { &f.datas[k as usize].1 };
                for &r in refs {
                    let y = self.nodes[fi as usize][r as usize];
                    if !std::mem::replace(&mut live[y as usize], true) {
                        work.push(y);
                    }
                }
            }
        }
        live
    }

    /// Parses the modules, in parallel: the functions the program reaches
    /// (see [`Scans::live`]) with their bodies, the others as declarations.
    /// `FORGE_LTO_NO_PRUNE=1` (a debugging aid) parses every body;
    /// `FORGE_LTO_PRUNE=1` takes this path whatever the size of the
    /// modules (see [`EAGER_MAX`]).
    #[cfg(test)]
    fn load(self, own: &[&str], snapshot: Option<pruned::Location>) -> Result<Vec<Loaded>, String> {
        self.load_with(own, snapshot, false)
    }

    fn load_with(self, own: &[&str], snapshot: Option<pruned::Location>, keep_dylib_exports: bool) -> Result<Vec<Loaded>, String> {
        let live = if crate::env_flag("FORGE_LTO_NO_PRUNE") || crate::env_flag("FORGE_LTO_NO_INTERNALIZE") { None } else { Some(self.live(&mut own.iter().copied())) };
        self.parse(live, snapshot.map(|s| (s, pruned::root_key(own))), keep_dylib_exports)
    }

    fn parse(self, live: Option<Vec<bool>>, snapshot: Option<(pruned::Location, [u8; 32])>, keep_dylib_exports: bool) -> Result<Vec<Loaded>, String> {
        let (live, nodes) = (&live, &self.nodes);
        let stream = snapshot.and_then(|(loc, roots)| loc.begin(roots, self.files.len()));
        let modules = par_map(self.files, |fi, f| {
            let dead = |item: &FuncItem| live.as_ref().is_some_and(|l| !l[nodes[fi][item.sym as usize] as usize]);
            let Scan { payload, private, asm_syms, level, opt_size, funcs, func_sym, .. } = f;
            let res: Result<Loaded, String> = (|| match payload {
                ScanPayload::Text { text, ir } => {
                    let mut pruned = String::new();
                    let ir_text = if funcs.iter().any(dead) {
                        let mut at = ir;
                        for item in funcs.iter().filter(|i| dead(i)) {
                            pruned.push_str(&text[at..item.start]);
                            pruned.push_str("decl");
                            pruned.push_str(&text[item.start + 4..item.brace]);
                            pruned.push('\n');
                            at = item.end;
                        }
                        pruned.push_str(&text[at..]);
                        &pruned
                    } else {
                        &text[ir..]
                    };
                    let module = ir::parse::parse_module(ir_text).map_err(|e| format!("a Forge LTO module: {e}"))?;
                    if let Some(stream) = &stream {
                        let block = stream.packer().block_text(&text[..ir], private.len(), asm_syms.len(), level, opt_size, ir_text);
                        stream.push(fi, block);
                    }
                    Ok(Loaded { module, private, asm_syms, level, opt_size })
                }
                ScanPayload::Binary { wire, bytes, body_start, bodies_offset, index } => {
                    let mut module = {
                        let (idx, raw_bodies) = match index {
                            Some(idx) => (*idx, bytes.get(bodies_offset..).ok_or_else(|| "truncated binary LTO module".to_string())?),
                            None if wire => forge_ir::sidecar::decode_wire_index_in(&bytes, body_start).map_err(|e| format!("a Forge LTO module: {e}"))?,
                            None => forge_ir::sidecar::decode_binary_index(&bytes[body_start..]).map_err(|e| format!("a Forge LTO module: {e}"))?,
                        };
                        let keep: Vec<bool> = if live.is_some() && funcs.len() == idx.funcs.len() {
                            funcs.iter().map(|item| !dead(item)).collect()
                        } else {
                            vec![true; idx.funcs.len()]
                        };
                        if !wire
                            && let Some(stream) = &stream
                        {
                            let block = stream.packer().block_binary(&private, &asm_syms, level, opt_size, &idx.decls, &idx.funcs, raw_bodies, &keep);
                            stream.push(fi, block);
                        }
                        if wire {
                            forge_ir::sidecar::decode_wire_indexed_module(idx, raw_bodies, Some(&keep), false)
                        } else {
                            forge_ir::sidecar::decode_indexed_module(idx, raw_bodies, Some(&keep))
                        }
                        .map_err(|e| format!("a Forge LTO module: {e}"))?
                    };
                    drop(bytes);
                    drop(funcs);
                    if let Some(live) = live
                        && func_sym.len() == module.decls.funcs.len()
                    {
                        let node_map = &nodes[fi];
                        let keep_decl: Vec<bool> = func_sym
                            .iter()
                            .enumerate()
                            .map(|(i, &sid)| {
                                live[node_map[sid as usize] as usize]
                                    || (keep_dylib_exports
                                        && matches!(
                                            module.decls.funcs[i].linkage,
                                            ir::Linkage::Hidden | ir::Linkage::Export
                                        ))
                            })
                            .collect();
                        ir::compact_dead_func_decls(&mut module, &keep_decl, false);
                    }
                    drop(func_sym);
                    if wire
                        && let Some(stream) = &stream
                    {
                        let block = stream.packer().block_wire_module(&private, &asm_syms, level, opt_size, &module);
                        stream.push(fi, block);
                    }
                    Ok(Loaded { module, private, asm_syms, level, opt_size })
                }
            })();
            if res.is_err()
                && let Some(stream) = &stream
            {
                stream.abort();
            }
            res
        }).into_iter().map(|r| r.unwrap_or_else(|| Err("reading a Forge LTO module panicked".into())))
            .collect::<Result<Vec<_>, String>>()?;
        if let Some(stream) = stream {
            stream.finish();
        }
        Ok(modules)
    }
}

/// The dependencies' modules, as the prefetch thread leaves them.
enum Deps {
    /// Parsed, every body.
    Parsed(Vec<Loaded>),
    /// Scanned: parsed once the executable's own module says what it
    /// reaches.
    Scanned(Scans),
}

/// Up to this much text, the modules are parsed whole by the prefetch
/// thread: that is hidden behind rustc's work on the executable's own
/// code (on synbench, 105 ms of reading behind 110 ms of mono item
/// collection), where parsing what is reached afterwards is not (half of
/// those 105 ms). Above, there is more to skip than that work hides
/// (carnet's perf bench: 636 MB, two thirds of it not reached).
const EAGER_MAX: u64 = 64 << 20;

/// Reads the modules at `paths` for [`prefetch`].
fn fetch(paths: &[PathBuf], keyed: bool, eager_max: u64) -> Result<(Option<String>, Deps), String> {
    let read = par_map(paths.iter().collect(), |_, path| read_bytes(path, keyed));
    let mut inputs = Vec::with_capacity(paths.len());
    let mut size = 0u64;
    let mut keys = Key::new();
    keys.field(MAGIC.as_bytes());
    for (path, input) in paths.iter().zip(read) {
        let (bytes, key) = input.ok_or("reading a Forge LTO module panicked")??;
        size = size.saturating_add(bytes.len() as u64);
        if let Some(key) = key { keys.field(key.as_bytes()); }
        inputs.push((path, bytes));
    }
    let eager = !crate::env_flag("FORGE_LTO_PRUNE") && size <= eager_max;
    let files = par_map(inputs, |_, (p, bytes)| scan_bytes_inner(p, bytes, eager, true))
        .into_iter().map(|r| r.unwrap_or_else(|| Err("scanning a Forge LTO module panicked".into())))
        .collect::<Result<_, _>>()?;
    let scans = make_scans(files);
    let deps = if eager { Deps::Parsed(scans.parse(None, None, false)?) } else { Deps::Scanned(scans) };
    Ok((keyed.then(|| keys.hex()), deps))
}

/// What the prefetch thread found.
struct Fetched {
    /// The key of the dependencies' modules, when the build has a cache.
    deps_key: Option<String>,
    inputs: Inputs,
}

enum Inputs {
    ObjectHint,
    Pruned(pruned::Snapshot),
    Fresh(Result<Deps, String>),
}

enum Fetch {
    Running(std::thread::JoinHandle<Fetched>),
    Done(Fetched),
    /// This rustc had no thread to spare: whoever needs the modules reads
    /// them.
    Deferred(Request),
}

/// What [`prefetch`] is asked for.
#[derive(Clone)]
struct Request {
    paths: Vec<PathBuf>,
    hint: String,
    program: String,
}

impl Request {
    fn fetch(self) -> Fetched {
        let Request { paths, hint, program } = self;
        let root = cache_root();
        if let Some(root) = &root {
            let object_hint = std::fs::read_to_string(hint_path(root, &hint)).ok();
            let selection = std::fs::read_to_string(pruned::Location::hint(root, &program)).ok();
            if (object_hint.is_some() || selection.is_some()) && let Some(key) = deps_key_of(&paths) {
                if object_hint.as_deref() == Some(&key) {
                    return Fetched { deps_key: Some(key), inputs: Inputs::ObjectHint };
                }
                if selection.as_deref() == Some(&key)
                    && let Some(snapshot) = pruned::Location::for_deps(&key).and_then(|loc| loc.read(paths.len()))
                {
                    return Fetched { deps_key: Some(key), inputs: Inputs::Pruned(snapshot) };
                }
            }
        }
        match fetch(&paths, root.is_some(), EAGER_MAX) {
            Ok((deps_key, deps)) => Fetched { deps_key, inputs: Inputs::Fresh(Ok(deps)) },
            Err(e) => Fetched { deps_key: None, inputs: Inputs::Fresh(Err(e)) },
        }
    }
}

impl Fetch {
    fn wait(self) -> Fetched {
        match self {
            Fetch::Running(h) => h.join().unwrap_or_else(|_| Fetched { deps_key: None, inputs: Inputs::Fresh(Err("reading a Forge LTO module panicked".into())) }),
            Fetch::Done(f) => f,
            Fetch::Deferred(request) => request.fetch(),
        }
    }
}

/// The executable across source edits, and its current source generation.
static PROGRAM: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static HINT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(crate) fn hint() -> &'static str {
    HINT.get().map_or("none", |h| h.as_str())
}

static PREFETCH: std::sync::Mutex<Option<(Vec<PathBuf>, Fetch)>> = std::sync::Mutex::new(None);

/// Starts reading and scanning the modules at `paths` on another thread, while rustc
/// collects and lowers the executable's own code (see [`EAGER_MAX`]), if
/// it has a thread to spare (`ir::threads`). If not, [`take_or_read`] does it.
/// With a cache ([`cache_root`]) the thread also hashes the files: while
/// it scans them, or, when the last build of the same source (`hint`)
/// left its result in the cache, before, and then it only scans them if
/// they are not the ones that build read.
pub(crate) fn prefetch(paths: &[PathBuf], hint: String, program: String) {
    let _ = PROGRAM.set(program.clone());
    let _ = HINT.set(hint.clone());
    let request = Request { paths: paths.to_vec(), hint, program };
    let ahead = request.clone();
    let fetch = match ir::threads::try_spawn(|| ahead.fetch()) {
        Some(thread) => Fetch::Running(thread),
        None => Fetch::Deferred(request),
    };
    *PREFETCH.lock().unwrap() = Some((paths.to_vec(), fetch));
}

/// The modules at `paths` (scanned ahead when they are the same files),
/// with the bodies a program can reach whose own module declares the
/// names `own`.
#[cfg(test)]
pub(crate) fn take_or_read(paths: &[PathBuf], own: &mut dyn Iterator<Item = &str>) -> Result<(Vec<Loaded>, Option<String>), String> {
    take_or_read_with(paths, own, false)
}

pub(crate) fn take_or_read_with(
    paths: &[PathBuf],
    own: &mut dyn Iterator<Item = &str>,
    keep_dylib_exports: bool,
) -> Result<(Vec<Loaded>, Option<String>), String> {
    let pending = PREFETCH.lock().unwrap().take();
    let prepared = pending.filter(|(p, _)| p == paths).map(|(_, f)| f.wait());
    let own: Vec<_> = own.collect();
    let (key, deps) = match prepared {
        Some(Fetched { deps_key, inputs: Inputs::Fresh(result) }) => (deps_key, result?),
        Some(Fetched { deps_key, inputs: Inputs::Pruned(snapshot) }) => {
            if !keep_dylib_exports
                && snapshot.roots == pruned::root_key(&own)
                && let Some(loaded) = snapshot.parse(paths)
            {
                if forge_ir::time::enabled() { forge_ir::time::print(format_args!("reused pruned dependency modules")); }
                return Ok((loaded, deps_key));
            }
            drop(snapshot);
            fetch(paths, cache_root().is_some(), EAGER_MAX)?
        }
        // The object the hint predicted is not there: it was evicted, or
        // this crate has other code from the same source (a function of a
        // dependency that is inlined here changed, and no module did).
        // Parsing only what is reached would be faster here, but the
        // bodies that are read decide how the others are optimized: a
        // build after an edit has to read those a clean build reads.
        _ => fetch(paths, cache_root().is_some(), EAGER_MAX)?,
    };
    let loaded = match deps {
        Deps::Parsed(loaded) => loaded,
        Deps::Scanned(scans) => {
            let large = scans.files.iter().map(|f| f.raw_len() as u64).sum::<u64>() > EAGER_MAX;
            let snapshot = (!keep_dylib_exports).then(|| key.as_deref().filter(|_| large).and_then(pruned::Location::for_deps)).flatten();
            scans.load_with(&own, snapshot, keep_dylib_exports)?
        }
    };
    Ok((loaded, key))
}

// ---- the cache of the whole-program step ----
//
// The step's result (the object of the whole program) only depends on the
// executable's own module, the dependencies' modules, the options and the
// compiler. `forge` gives the plugin a directory of its store
// (`__FORGE_LTO_CACHE`) and the identity of rustc and of the plugin
// (`__FORGE_LTO_CACHE_ID`); the object is kept there as
// `<key of the dependencies' modules>/<key of the rest>.o`. A second
// project with the same program, or a project built again in a new target
// directory, takes the object from there: rustc still runs for the
// executable (its key in the store holds the project's path), but the
// optimizer and the code generator do not.

/// The cache directory, when this build has one. A knob of the plugin this
/// list does not know (a debugging aid, a pass switch) turns the cache off:
/// what it changes or prints is not in the key.
pub(crate) fn cache_root() -> Option<PathBuf> {
    static ROOT: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| {
        let dir = std::env::var_os("__FORGE_LTO_CACHE").filter(|d| !d.is_empty())?;
        std::env::var_os("__FORGE_LTO_CACHE_ID")?;
        if std::env::vars_os().any(|(k, _)| k.to_str().is_none_or(|k| k.starts_with("FORGE_") && !is_known_forge_env(k))) {
            return None;
        }
        Some(PathBuf::from(dir))
    })
    .clone()
}

fn is_known_forge_env(name: &str) -> bool {
    const KNOWN: &[&str] = &[
        "FORGE_LTO", "FORGE_LTO_C", "FORGE_LTO_NATIVE", "FORGE_DYLIB_LTO", "FORGE_DYLIB_EXPORTS", "FORGE_LAZY_LIBS", "FORGE_TIME", "FORGE_STORE", "FORGE_STORE_NO_CLONE", "FORGE_STORE_LINK_MODE", "FORGE_STORE_VERIFY", "FORGE_STORE_INCREMENTAL", "FORGE_HOME", "FORGE_BACKEND",
        "FORGE_ALLOW_UNTRUSTED_BACKEND", "FORGE_CARGO", "FORGE_RUSTC", "FORGE_TOOLCHAIN",
        "FORGE_THREADS", "FORGE_VERBOSE", "FORGE_KEY_TRACE", "FORGE_NO_PROBE_CACHE", "FORGE_BUILD_STD", "FORGE_EXPERIMENTAL_WINDOWS",
        // The wrapper selects generic sharing before lowering. The cache
        // already keys on the resulting executable and dependency modules.
        "FORGE_EXPERIMENTAL_SHARE_GENERICS",
        // These configure Cargo's native compiler cache or the Docker linker
        // and runner. The cached object precedes native assembly and linking.
        "FORGE_NATIVE_CACHE", "FORGE_NATIVE_ALLOW", "FORGE_NATIVE_TIMEOUT",
        "FORGE_CC", "FORGE_CC_CLANG", "FORGE_CC_EMBED_IR", "FORGE_CC_ALLOW", "FORGE_CC_TIMEOUT",
        "FORGE_CXX", "FORGE_CXX_CLANG", "FORGE_FRONTEND_CLANG",
        // `forge go`: Go's build cache, its trust scope and the profile that
        // chooses Go's functions. No Rust unit reads them.
        "FORGE_GO", "FORGE_GO_MODE", "FORGE_GO_SCOPE", "FORGE_GO_PROFILE", "FORGE_GO_NOOP", "FORGE_GO_SDK",
        // `forge zig`: its mode and the zig it runs. No Rust unit reads them.
        "FORGE_ZIG", "FORGE_ZIG_BIN", "FORGE_ZIG_DEBUG_LINES",
        // `forge swiftc`: its mode and the swiftc it runs. No Rust unit reads them.
        "FORGE_SWIFT", "FORGE_SWIFT_MODE", "FORGE_SWIFT_BIN",
        "FORGE_BLOOD", "FORGE_BLOOD_BIN",
        "FORGE_LINUX_ARCH", "FORGE_LINUX_CC", "FORGE_LINUX_RUN",
        "FORGE_LINUX_CONTAINER", "FORGE_LINUX_IMAGE", "FORGE_LINUX_MOUNTS",
        // How many threads run, not what they compile.
        "FORGE_POWER", "FORGE_JOBS", "FORGE_SCHEDULER", "FORGE_SCHEDULER_MEM", "FORGE_MAX_MEMORY", "FORGE_SINGLE_FLIGHT", "FORGE_CODEGEN_THREADS",
        // Where `forge timings` collects events.
        "FORGE_TIMINGS_LOG",
        // Native Forge PGO (hashed explicitly into LTO and library cache keys).
        "FORGE_PGO_GEN", "FORGE_PGO_ATOMIC", "FORGE_PGO_USE",
        // Where a program built with `FORGE_PGO_GEN` writes its profile.
        "FORGE_PGO_GEN_OUT",
        // Opt-in per-CGU function body/codegen cache (`1` or `verify`) and turbo meta-flag.
        "FORGE_CGU_CACHE", "FORGE_TURBO",
        // Forge allocator selection and kill switches (hashed explicitly into keys).
        "FORGE_ALLOCATOR", "FORGE_NO_ALLOC_REDIRECT", "FORGE_NO_ALLOC_FAST_PATH",
    ];
    KNOWN.contains(&name)
}

/// A 128-bit hash (two SipHash passes with different prefixes), in hex.
pub(crate) struct Key(std::hash::DefaultHasher, std::hash::DefaultHasher);

impl Key {
    pub(crate) fn new() -> Key {
        use std::hash::Hasher;
        let (a, mut b) = (std::hash::DefaultHasher::new(), std::hash::DefaultHasher::new());
        b.write(b"forge-lto-cache second half");
        Key(a, b)
    }

    /// Adds one field, with its length: fields do not run into each other.
    pub(crate) fn field(&mut self, data: &[u8]) {
        use std::hash::Hasher;
        for h in [&mut self.0, &mut self.1] {
            h.write_u64(data.len() as u64);
            h.write(data);
        }
    }

    pub(crate) fn hex(&self) -> String {
        use std::hash::Hasher;
        format!("{:016x}{:016x}", self.0.finish(), self.1.finish())
    }
}

/// Mixes the active PGO mode (and merged `.fprof` content hash for `FORGE_PGO_USE`)
/// into a cache [`Key`] so plain, instrumented, and profile-optimized objects never collide.
pub(crate) fn key_pgo_into(pgo: &crate::backend::PgoMode, k: &mut Key) {
    match pgo {
        crate::backend::PgoMode::Off => {}
        crate::backend::PgoMode::Gen { output_path, atomic } => {
            k.field(b"forge-pgo-gen 1");
            k.field(output_path.as_bytes());
            k.field(&[u8::from(*atomic)]);
        }
        crate::backend::PgoMode::Use(profile) => {
            k.field(b"forge-pgo-use 1");
            k.field(&profile.content_hash());
        }
    }
}

/// The key of the modules at `paths`: their contents, in this order (the
/// order they are linked in). `None` if one cannot be read.
fn file_key(bytes: &[u8]) -> String {
    let mut k = Key::new();
    k.field(bytes);
    k.hex()
}

fn deps_key_of(paths: &[PathBuf]) -> Option<String> {
    let hashes: Vec<Option<String>> = par_map(paths.iter().collect(), |_, p| {
        if let Some(key) = record::key(p) {
            return Some(key);
        }
        // A stub's header alone cannot vouch for the body. Older formats
        // need a real scan before a cached link can use their identity.
        if archive_id(p).is_some_and(|id| !id.is_empty()) {
            return None;
        }
        let id = deferred_identity(p);
        let expected = archive_id(p);
        if expected.is_some() && expected != id.as_deref() { return None; }
        if let Some(id) = id.filter(|id| !id.is_empty()) {
            return Some(format!("deferred-{id}"));
        }
        Some(file_key(&std::fs::read(p).ok()?))
    })
    .into_iter()
    .map(|h| h.flatten())
    .collect();
    let mut k = Key::new();
    k.field(MAGIC.as_bytes());
    for h in hashes {
        k.field(h?.as_bytes());
    }
    Some(k.hex())
}

/// The key of the modules at `paths` (from the prefetch thread when it
/// hashed these files), when the build has a cache.
pub(crate) fn deps_key(paths: &[PathBuf]) -> Option<String> {
    cache_root()?;
    let mut slot = PREFETCH.lock().unwrap();
    if let Some((p, f)) = slot.take() {
        // (The key alone does not need the modules read.)
        if p == paths && !matches!(f, Fetch::Deferred(_)) {
            let fetched = f.wait();
            let key = fetched.deps_key.clone();
            *slot = Some((p, Fetch::Done(fetched)));
            return key.or_else(|| deps_key_of(paths));
        }
        *slot = Some((p, f));
    }
    drop(slot);
    deps_key_of(paths)
}

fn hint_path(root: &Path, hint: &str) -> PathBuf {
    root.join("hints").join(hint)
}

/// Where the object for these keys is kept, and the file that tells the
/// next build of the same source (`hint`) which dependencies' modules gave
/// it.
pub(crate) fn cache_paths(deps_key: &str, own_key: &str, hint: &str) -> Option<(PathBuf, PathBuf)> {
    let root = cache_root()?;
    Some((root.join(deps_key).join(format!("{own_key}.o")), hint_path(&root, hint)))
}

/// Leaves the hint for the object at `object`.
pub(crate) fn cache_note(object: &Path, hint: &Path) {
    let deps_key = object.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()).unwrap_or_default();
    if std::fs::read_to_string(hint).is_ok_and(|old| old == deps_key) {
        return;
    }
    let tmp = hint.with_extension(format!("tmp{}", std::process::id()));
    if hint.parent().is_some_and(|d| std::fs::create_dir_all(d).is_ok()) && std::fs::write(&tmp, deps_key).is_ok() {
        let _ = std::fs::rename(&tmp, hint);
    }
}

/// Forge's object writer finishes ELF files with their section headers and
/// Mach-O and COFF files with their symbol string table. The parser bounds
/// checks the ELF headers. Its string tables are lazy: reading the first
/// entry checks the range of the entire table against the mapped slice.
pub(crate) fn complete_object(bytes: &[u8]) -> bool {
    use object::{File, Object as _, ObjectKind};
    #[cfg(feature = "backend")]
    if bytes.starts_with(b"\0asm") {
        return forge_wasm::shrink::complete_object(bytes);
    }
    let Ok(file) = File::parse(bytes) else { return false };
    if file.kind() != ObjectKind::Relocatable {
        return false;
    }
    match file {
        File::Elf64(f) => !f.elf_section_table().is_empty(),
        File::MachO64(f) => f.macho_symbol_table().strings().get(0).is_ok(),
        File::Coff(f) => f.coff_symbol_table().strings().get(0).is_ok(),
        _ => false,
    }
}

/// Restore the object to rustc's private output and check that it is
/// complete before handing it to the linker. A miss goes through codegen,
/// which atomically replaces a damaged entry in the store.
pub(crate) fn cache_get(object: &Path, out: &Path) -> Option<u64> {
    let _ = std::fs::remove_file(out);
    let len = std::fs::copy(object, out).ok()?.checked_sub(32)?;
    let file = std::fs::File::options().read(true).write(true).open(out).ok()?;
    {
        // The private copy cannot change under validation, even if a concurrent
        // writer replaces the entry. Release the mapping before truncating.
        let bytes = unsafe { rustc_data_structures::memmap::Mmap::map(file.try_clone().ok()?) }.ok()?;
        let (payload, digest) = bytes.split_at_checked(usize::try_from(len).ok()?)?;
        if blake3::hash(payload).as_bytes() != digest || !complete_object(payload) {
            return None;
        }
    }
    file.set_len(len).ok()?;
    Some(len)
}

/// The whole object stored at `object`, checked as [`cache_get`] checks
/// it, or `None`.
pub(crate) fn cache_read(object: &Path) -> Option<Vec<u8>> {
    let mut bytes = std::fs::read(object).ok()?;
    let len = bytes.len().checked_sub(32)?;
    let (payload, digest) = bytes.split_at(len);
    if blake3::hash(payload).as_bytes() != digest || !complete_object(payload) {
        return None;
    }
    bytes.truncate(len);
    Some(bytes)
}

/// Publish the payload and its checksum as one generation, so a reader
/// cannot see a digest belonging to a different object.
pub(crate) fn store_object(object: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tmp = object.with_extension(format!("tmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let mut f = std::fs::File::create_new(&tmp)?;
    let result = (|| {
        f.write_all(bytes)?;
        f.write_all(blake3::hash(bytes).as_bytes())?;
        drop(f);
        std::fs::rename(&tmp, object)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

pub(crate) fn cache_put(object: &Path, hint: &Path, bytes: &[u8]) {
    if let Some(dir) = object.parent()
        && std::fs::create_dir_all(dir).is_ok()
        && store_object(object, bytes).is_ok()
    {
        cache_note(object, hint);
    }
}

#[test]
fn store_link_mode_env_does_not_disable_lto_cache() {
    assert!(is_known_forge_env("FORGE_STORE_LINK_MODE"));
    assert!(is_known_forge_env("FORGE_STORE_NO_CLONE"));
    assert!(is_known_forge_env("FORGE_SINGLE_FLIGHT"));
    assert!(is_known_forge_env("FORGE_MAX_MEMORY"));
    assert!(is_known_forge_env("FORGE_SCHEDULER_MEM"));
    assert!(is_known_forge_env("FORGE_STORE_INCREMENTAL"));
    assert!(is_known_forge_env("FORGE_EXPERIMENTAL_SHARE_GENERICS"));
    assert!(is_known_forge_env("FORGE_CGU_CACHE"));
    assert!(is_known_forge_env("FORGE_ALLOCATOR"));
    assert!(is_known_forge_env("FORGE_NO_ALLOC_REDIRECT"));
    assert!(is_known_forge_env("FORGE_NO_ALLOC_FAST_PATH"));
    assert!(is_known_forge_env("FORGE_TURBO"));
    assert!(is_known_forge_env("FORGE_TOOLCHAIN"));
    assert!(is_known_forge_env("FORGE_GO"));
    assert!(is_known_forge_env("FORGE_GO_MODE"));
    assert!(is_known_forge_env("FORGE_GO_SCOPE"));
    assert!(is_known_forge_env("FORGE_GO_PROFILE"));
    assert!(is_known_forge_env("FORGE_GO_NOOP"));
    assert!(is_known_forge_env("FORGE_GO_SDK"));
    assert!(is_known_forge_env("FORGE_ZIG"));
    assert!(is_known_forge_env("FORGE_ZIG_BIN"));
    assert!(is_known_forge_env("FORGE_ZIG_DEBUG_LINES"));
    assert!(is_known_forge_env("FORGE_BLOOD"));
    assert!(is_known_forge_env("FORGE_BLOOD_BIN"));
    assert!(is_known_forge_env("FORGE_SWIFT"));
    assert!(is_known_forge_env("FORGE_SWIFT_MODE"));
    assert!(is_known_forge_env("FORGE_SWIFT_BIN"));
    assert!(!is_known_forge_env("FORGE_OPT"));
    assert!(!is_known_forge_env("FORGE_UNKNOWN_DEBUG_SWITCH"));
}

#[test]
fn cached_object_requires_the_whole_file() {
    use object::{Architecture, BinaryFormat, Endianness, write};
    for format in [BinaryFormat::MachO, BinaryFormat::Elf, BinaryFormat::Coff] {
        let mut obj = write::Object::new(format, Architecture::Aarch64, Endianness::Little);
        let text = obj.section_id(write::StandardSection::Text);
        obj.append_section_data(text, &[0; 16], 4);
        obj.add_symbol(write::Symbol {
            name: b"program_entry".to_vec(),
            value: 0,
            size: 16,
            kind: object::SymbolKind::Text,
            scope: object::SymbolScope::Dynamic,
            weak: false,
            section: write::SymbolSection::Section(text),
            flags: object::SymbolFlags::None,
        });
        let bytes = obj.write().unwrap();
        assert!(complete_object(&bytes), "{format:?}");
        // Same-length damage to the text section still parses as an object.
        use object::{Object as _, ObjectSection as _};
        let dir = std::env::temp_dir().join(format!("forge-object-integrity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (entry, output) = (dir.join("entry.o"), dir.join("out.o"));
        store_object(&entry, &bytes).unwrap();
        assert_eq!(cache_get(&entry, &output), Some(bytes.len() as u64));
        assert_eq!(std::fs::read(&output).unwrap(), bytes);
        let parsed = object::File::parse(bytes.as_slice()).unwrap();
        let (offset, _) = parsed.sections().find(|s| s.kind() == object::SectionKind::Text).unwrap().file_range().unwrap();
        let mut corrupt = std::fs::read(&entry).unwrap();
        corrupt[offset as usize] ^= 1;
        assert!(complete_object(&corrupt[..bytes.len()]));
        std::fs::write(&entry, corrupt).unwrap();
        assert_eq!(cache_get(&entry, &output), None);
        std::fs::remove_dir_all(dir).unwrap();
        for end in 0..bytes.len() {
            assert!(!complete_object(&bytes[..end]), "{format:?} accepted {end}/{} bytes", bytes.len());
        }
    }
}

#[test]
fn a_module_says_whether_its_rlib_has_native_code() {
    let dir = std::env::temp_dir().join(format!("forge-lto-deferred-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let m = ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();
    let (plain, deferred) = (dir.join("liba.forge-lto"), dir.join("libb.forge-lto"));
    write(&plain, &m, &["p".to_string()], &[], 3, ir::OptSize::None).unwrap();
    write_as(&deferred, &m, &["p".to_string()], &["a".to_string()], 2, ir::OptSize::None, Some("aarch64-apple-darwin")).unwrap();
    assert!(deferred_identity(&plain).is_none());
    assert!(deferred_identity(&deferred).is_some_and(|id| id.len() == 32));
    assert!(deferred_identity(&dir.join("libmissing.forge-lto")).is_none());
    // Both read the same way.
    for (path, level, asm) in [(&plain, 3, 0), (&deferred, 2, 1)] {
        let s = scan(path, true).unwrap();
        assert_eq!((s.level, s.private.len(), s.asm_syms.len()), (level, 1, asm));
        assert!(s.into_module().is_ok());
    }
    let mut old = std::fs::read(&deferred).unwrap();
    let last = old.len() - 1;
    old[last] ^= 1;
    std::fs::write(&deferred, &old).unwrap();
    assert!(scan(&deferred, false).is_err(), "check the body against the published identity");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sidecar_roundtrips_opt_size_in_wire_text_deferred_and_pruned() {
    let dir = std::env::temp_dir().join(format!("forge-lto-opt-size-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let m = ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();

    // Wire plain + deferred round-trip for None, Size, MinSize.
    let cases = [
        ("o3", 3u8, ir::OptSize::None),
        ("o2", 2u8, ir::OptSize::None),
        ("os", 2u8, ir::OptSize::Size),
        ("oz", 2u8, ir::OptSize::MinSize),
    ];
    let mut deferred_ids = Vec::new();
    for (tag, level, opt_size) in cases {
        let plain = dir.join(format!("lib{tag}.forge-lto"));
        let deferred = dir.join(format!("lib{tag}_def.forge-lto"));
        write(&plain, &m, &["f".to_string()], &[], level, opt_size).unwrap();
        let id = write_as(&deferred, &m, &["f".to_string()], &[], level, opt_size, Some("aarch64-apple-darwin")).unwrap();
        deferred_ids.push(id);

        for path in [&plain, &deferred] {
            let s = scan(path, false).unwrap();
            assert_eq!((s.level, s.opt_size), (level, opt_size), "{tag}");
            let loaded = make_scans(vec![s]).load(&["f"], None).unwrap();
            assert_eq!((loaded[0].level, loaded[0].opt_size), (level, opt_size), "{tag}");
        }
    }
    // Distinct opt_size headers yield distinct deferred identities.
    assert_ne!(deferred_ids[1], deferred_ids[2], "o2 vs os must have distinct deferred identity");
    assert_ne!(deferred_ids[2], deferred_ids[3], "os vs oz must have distinct deferred identity");

    // Text headers with `s` and `z` (and rejection of malformed tokens).
    for (tok, expected_level, expected_size) in [("s", 2, ir::OptSize::Size), ("z", 2, ir::OptSize::MinSize)] {
        let header = format!("{MAGIC} 0 0 {tok}");
        let h = parse_header(&header).unwrap();
        assert_eq!((h.level, h.opt_size), (expected_level, expected_size));
        let ir_text = "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n";
        let s = scan_text(Path::new("text.forge-lto"), format!("{header}\n{ir_text}"), false).unwrap();
        assert_eq!((s.level, s.opt_size), (expected_level, expected_size));

        // Pruned snapshot preserves opt_size across pack + parse.
        let loc = pruned::Location::new(&dir, &format!("deps-{tok}"), "app", "compiler".as_ref());
        let roots = pruned::root_key(&["f"]);
        let ScanPayload::Text { text, ir: ir_off } = &s.payload else { unreachable!() };
        let block = pruned::Packer::new()
            .block_text(&text[..*ir_off], s.private.len(), s.asm_syms.len(), s.level, s.opt_size, ir_text)
            .unwrap();
        loc.write(roots, vec![block]);
        let snap = loc.read(1).unwrap();
        let loaded = snap.parse(&[PathBuf::from("text.forge-lto")]).unwrap();
        assert_eq!((loaded[0].level, loaded[0].opt_size), (expected_level, expected_size));
    }
    for bad in ["4", "S", "Z", "sz", "2s"] {
        assert!(parse_header(&format!("{MAGIC_WIRE} 0 0 {bad}")).is_none(), "{bad}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scans_load_streams_pruned_snapshot_and_cleans_up_on_error() {
    let dir = std::env::temp_dir().join(format!("forge-lto-stream-load-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let ir_live = "func @keep_wire() -> i64 export {\nblock0:\n  v0 = iconst.i64 42\n  return v0\n}\nfunc @drop_wire() -> i64 export {\nblock0:\n  v0 = iconst.i64 99\n  return v0\n}\n";
    let mod_wire = ir::parse::parse_module(ir_live).unwrap();
    let wire_path = dir.join("wire.forge-lto");
    write(&wire_path, &mod_wire, &["keep_wire".to_string()], &[], 2, ir::OptSize::None).unwrap();
    let scan_wire = scan(&wire_path, false).unwrap();

    let text_path = dir.join("text.forge-lto");
    let ir_text = "func @keep_text() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\nfunc @drop_text() -> i64 export {\nblock0:\n  v0 = iconst.i64 8\n  return v0\n}\n";
    let scan_txt = scan_text(&text_path, format!("{MAGIC} 1 0 3\nkeep_text\n{ir_text}"), false).unwrap();

    let loc = pruned::Location::new(&dir, "deps-ok", "app", "compiler".as_ref());
    let loaded = make_scans(vec![scan_wire, scan_txt])
        .load(&["keep_wire", "keep_text"], Some(pruned::Location::new(&dir, "deps-ok", "app", "compiler".as_ref())))
        .unwrap();
    assert_eq!(loaded.len(), 2);

    let snap = loc.read(2).unwrap();
    assert_eq!(snap.roots, pruned::root_key(&["keep_wire", "keep_text"]));
    let reparsed = snap.parse(&[wire_path.clone(), text_path.clone()]).unwrap();
    assert_eq!(reparsed.len(), 2);
    assert_eq!(reparsed[0].module.to_string(), loaded[0].module.to_string());
    assert_eq!(reparsed[1].module.to_string(), loaded[1].module.to_string());

    // Error during parse must abort and leave no temp file or partial snapshot.
    let bad_path = dir.join("bad.forge-lto");
    let bad_scan = scan_text(&bad_path, format!("{MAGIC} 0 0 2\nfunc @broken() -> i64 export {{\n  not valid ir\n}}\n"), false).unwrap();
    let ok_scan = scan(&wire_path, false).unwrap();
    let err_loc = pruned::Location::new(&dir, "deps-err", "app", "compiler".as_ref());
    assert!(make_scans(vec![ok_scan, bad_scan]).load(&["keep_wire", "broken"], Some(err_loc)).is_err());
    let err_dir = dir.join("deps-err");
    let leftovers: Vec<_> = std::fs::read_dir(&err_dir).unwrap().map(|e| e.unwrap().path()).collect();
    assert!(leftovers.is_empty(), "expected no stray files after failed load, found {leftovers:?}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_text_sidecar_is_not_written_for_a_symbol_name_it_cannot_read_back() {
    // A name from assembly or a C export can hold anything; the text format
    // writes it unquoted after `@` and ends it at the first delimiter.
    for name in [
        "asm(tab)", "x)", "a b", "a-b", "a+b", "a,b", "a\tb", "a\nb", "a\rb", "a ",
    ] {
        assert!(text_name_unrepresentable(name), "{name}");
        let cut = sym_at(name);
        assert!(
            cut.len() < name.len() && cut != name,
            "{name}: the text reader reads {cut:?}"
        );
    }
    for name in ["_RNvC6_123foo3barE", "_RNvNtC3std3mem1x", "x_1", "main"] {
        assert!(!text_name_unrepresentable(name), "{name}");
        assert_eq!(sym_at(name), name);
    }
    let mut m =
        ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n")
            .unwrap();
    assert!(text_sidecar_fits(true, &m, &[], &[]));
    assert!(
        !text_sidecar_fits(false, &m, &[], &[]),
        "text must be asked for"
    );
    assert!(
        !text_sidecar_fits(true, &m, &["a b".to_string()], &[]),
        "a header name"
    );
    assert!(
        !text_sidecar_fits(true, &m, &[], &["a-b".to_string()]),
        "an asm name"
    );
    m.decls.funcs[0].name = "a(b".to_string();
    assert!(
        !text_sidecar_fits(true, &m, &[], &[]),
        "a name in the module body"
    );

    // What the text writer would write for "a b": the header keeps the name,
    // but the reader of the body stops it at the space, so the module comes
    // back with a different symbol.
    let bad = "a b".to_string();
    let text = format!(
        "{MAGIC} 1 0 2\n{bad}\nfunc @{bad}(i64) -> i64 export {{\nblock0(v0: i64):\n  return v0\n}}\n"
    );
    let s = scan_text(Path::new("text.forge-lto"), text, false).unwrap();
    assert_eq!(s.private, std::slice::from_ref(&bad));
    assert_ne!(
        s.syms[s.funcs[0].sym as usize].hash,
        name_hash(&bad),
        "the text body cut the name"
    );

    // `FORGE_LTO_TEXT` is the process environment, which a test cannot set
    // without racing every other test: the same write with the text sidecar
    // taken must still produce a sidecar that reads the name back whole.
    let dir = std::env::temp_dir().join(format!("forge-lto-text-sym-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("liba.forge-lto");
    let m =
        ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n")
            .unwrap();
    let (id, digest) = write_as_with_digest(
        &path,
        &m,
        std::slice::from_ref(&bad),
        &[],
        2,
        ir::OptSize::None,
        Some("aarch64-apple-darwin"),
        true,
    )
    .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let header = std::str::from_utf8(bytes.split(|&b| b == b'\n').next().unwrap()).unwrap();
    assert!(header.starts_with(MAGIC_WIRE), "{header}");
    assert_eq!(id.len(), 32);
    assert!(digest.is_some(), "the binary sidecar publishes its digest");
    let s = scan(&path, true).unwrap();
    assert_eq!(s.private, [bad], "the name reads back whole");
    assert!(s.into_module().is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "backend")]
#[test]
fn the_archive_index_identifies_a_stub_even_without_its_module() {
    let dir = std::env::temp_dir().join(format!("forge-archive-symbol-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // An archive is a stub by its symbol table, the first member.
    let archive = |symbol: &str| {
        let mut a = b"!<arch>\n".to_vec();
        let mut table = vec![0, 0, 0, 1, 0, 0, 0, 0];
        table.extend_from_slice(symbol.as_bytes());
        table.push(0);
        a.extend_from_slice(format!("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "/", 0, 0, 0, 644, table.len()).as_bytes());
        a.extend_from_slice(&table);
        if table.len() % 2 != 0 { a.push(b'\n'); }
        a
    };
    let marker = stub_marker("b_1f");
    let stub = dir.join("libb.rlib");
    for symbol in [marker.clone(), format!("_{marker}")] {
        std::fs::write(&stub, archive(&symbol)).unwrap();
        assert_eq!(deferred_symbol(&stub, Some(&marker)).as_deref(), Some(marker.as_str()));
        assert_eq!(deferred_symbol(&stub, Some(&stub_marker("other"))), None);
    }
    assert_eq!(deferred_symbol(&dir.join("absent.rlib"), None), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "backend")]
#[test]
fn cached_native_code_respects_tls_options_at_link_time() {
    use crate::backend::{CompileOptions, TlsModel, TlsOptions};
    use object::{Object as _, ObjectSection as _, RelocationFlags, elf};

    let dir = std::env::temp_dir().join(format!("forge-native-tls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let module = dir.join("libtls.forge-lto");
    let output = dir.join("tls.o");
    let m = ir::parse::parse_module(
        "data @key export tls align 4 zero 4\nfunc @address() -> i64 export {\nblock0:\n  p = tls_addr @key\n  return p\n}\n",
    ).unwrap();
    write_as(&module, &m, &[], &[], 2, ir::OptSize::None, Some("x86_64-unknown-linux-gnu")).unwrap();
    let build = |tls| {
        let opts = CompileOptions { tls, ..CompileOptions::default() };
        native_object(&module, &opts, &output, true, Some("test".as_ref())).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        file.sections().flat_map(|s| s.relocations()).filter_map(|(_, r)| match r.flags() {
            RelocationFlags::Elf { r_type } if matches!(r_type, elf::R_X86_64_TPOFF32 | elf::R_X86_64_GOTTPOFF | elf::R_X86_64_TLSGD) => Some(r_type),
            _ => None,
        }).collect::<Vec<_>>()
    };
    let exe = TlsOptions::executable();
    let shared = TlsOptions::default();
    // Change one field at a time, keeping the sidecar and driver id fixed.
    assert_eq!(build(exe), [elf::R_X86_64_TPOFF32]);
    assert_eq!(build(TlsOptions { shared: false, ..shared }), [elf::R_X86_64_GOTTPOFF]);
    assert_eq!(build(shared), [elf::R_X86_64_TLSGD]);
    assert_eq!(build(TlsOptions { model: TlsModel::InitialExec, ..shared }), [elf::R_X86_64_GOTTPOFF]);
    assert_eq!(build(exe), [elf::R_X86_64_TPOFF32]);
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(feature = "backend")]
#[test]
fn cached_native_code_follows_contents_even_with_an_identical_timestamp() {
    let dir = std::env::temp_dir().join(format!("forge-native-version-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let module = dir.join("libtest.forge-lto");
    let output = dir.join("test.o");
    let stamp = std::time::SystemTime::now();
    let build = |value| {
        let m = ir::parse::parse_module(&format!("func @answer() -> i64 export {{\nblock0:\n  v0 = iconst.i64 {value}\n  return v0\n}}\n")).unwrap();
        write_as(&module, &m, &[], &[], 2, ir::OptSize::None, Some("aarch64-apple-darwin")).unwrap();
        std::fs::File::options().write(true).open(&module).unwrap().set_modified(stamp).unwrap();
        native_object(&module, &crate::backend::CompileOptions::default(), &output, true, Some("test".as_ref())).unwrap();
        std::fs::read(&output).unwrap()
    };
    assert_ne!(build(1), build(2));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn sidecar_scan_preserves_index_errors() {
    let path = Path::new("libtest.forge-lto");
    let scan_error = |index: &[u8]| {
        let mut framed = format!("{MAGIC_WIRE} 0 0 3\n").into_bytes();
        let mut payload = (index.len() as u32).to_le_bytes().to_vec();
        payload.extend_from_slice(index);
        forge_ir::sidecar::write_binary_body(&mut framed, &payload).unwrap();
        let bytes = forge_ir::sidecar::decode(framed).unwrap();
        scan_bytes(path, bytes, false).err().unwrap()
    };

    // The first varint requests a declaration table just over the base
    // budget. The scanner must report it without allocating the table.
    let limit = 512 << 20;
    let size = std::mem::size_of::<ir::FuncDecl>();
    let count = limit / size + 1;
    let mut index = vec![252];
    index.extend_from_slice(&(count as u32).to_le_bytes());
    let required = count * size;
    assert_eq!(
        scan_error(&index),
        format!(
            "libtest.forge-lto: cannot decode Forge LTO index: \
             Forge IR decode budget exceeded: {required} bytes required, limit {limit} bytes"
        )
    );

    let error = scan_error(&[255]);
    assert!(error.contains("invalid Forge IR binary data"), "{error}");
    assert!(!error.contains("not a Forge LTO module"), "{error}");
}

#[test]
fn sidecar_scan_distinguishes_foreign_bytes_from_a_bad_header() {
    let path = Path::new("libtest.forge-lto");
    let error = |bytes: &[u8]| scan_bytes(path, bytes.to_vec(), false).err().unwrap();
    assert_eq!(
        error(b"other data\n"),
        "libtest.forge-lto: not a Forge LTO module"
    );
    assert_eq!(
        error(b"forge-lto 7 bad\n"),
        "libtest.forge-lto: invalid Forge LTO module"
    );
}

#[test]
fn sidecar_name_counts_fit_the_remaining_file() {
    assert_eq!(name_count(usize::MAX, 1, 100), None);
    assert_eq!(name_count(2, 2, 3), None);
    assert_eq!(name_count(2, 2, 4), Some(4));
}

#[test]
fn prefetch_uses_decoded_size_and_keys_the_parsed_generation() {
    let dir = std::env::temp_dir().join(format!("forge-prefetch-generation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("liba.forge-lto");
    let programs = |value| format!("func @answer() -> i64 export {{\nblock0:\n  v0 = iconst.i64 {value}\n  return v0\n}}\n");
    let publish = |value| {
        let mut bytes = format!("{MAGIC} 0 0 3\n").into_bytes();
        let text = format!("{}{}", "\n".repeat(64 << 10), programs(value));
        forge_ir::sidecar::write_body(&mut bytes, &text).unwrap();
        assert!(bytes.len() < 4096);
        std::fs::write(&path, bytes).unwrap();
    };
    publish(1);
    let paths = std::slice::from_ref(&path);
    let old_key = deps_key_of(paths);
    let (key, old) = fetch(paths, true, 4096).unwrap();
    publish(2);
    let new_key = deps_key_of(paths);
    assert_ne!(old_key, new_key);
    assert_eq!(key, old_key);
    let Deps::Scanned(scans) = old else { panic!("eager budget must count uncompressed bytes") };
    let modules = scans.load(&[], None).unwrap();
    assert!(modules[0].module.to_string().contains("iconst.i64 1"));
    // An object predicted by the old hint was evicted. The fallback read
    // must carry its own key so the publisher can reject the stale one.
    let (key, _) = fetch(paths, true, EAGER_MAX).unwrap();
    assert_eq!(key, new_key);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Not a test of its own: a rustc of the next one, which says how it reads
/// the modules.
#[test]
fn helper_prefetches() {
    let Ok(expected) = std::env::var("__FORGE_TEST_PREFETCH") else { return };
    let dir = std::env::temp_dir().join(format!("forge-prefetch-helper-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("liba.forge-lto");
    let mut bytes = format!("{MAGIC} 0 0 3\n").into_bytes();
    forge_ir::sidecar::write_body(&mut bytes, "func @answer() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n").unwrap();
    std::fs::write(&path, bytes).unwrap();
    let paths = std::slice::from_ref(&path);
    prefetch(paths, "hint".into(), "program".into());
    let how = match PREFETCH.lock().unwrap().as_ref().unwrap().1 {
        Fetch::Running(_) => "running",
        Fetch::Done(_) => "done",
        Fetch::Deferred(_) => "deferred",
    };
    assert_eq!(how, expected);
    if how == "deferred" {
        // The key does not read them.
        assert!(deps_key(paths).is_some());
        assert!(matches!(PREFETCH.lock().unwrap().as_ref().unwrap().1, Fetch::Deferred(_)));
    }
    let (loaded, key) = take_or_read(paths, &mut ["answer"].into_iter()).unwrap();
    assert!(key.is_some() && key == deps_key_of(paths));
    assert!(loaded[0].module.to_string().contains("iconst.i64 7"));
    assert!(PREFETCH.lock().unwrap().is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

/// Not a test of its own: a rustc of the next one, which prints the modules
/// it links.
#[test]
fn helper_links_modules() {
    let Some(dir) = std::env::var_os("__FORGE_TEST_LINKS").map(PathBuf::from) else { return };
    let paths = &[dir.join("liba.forge-lto"), dir.join("libb.forge-lto")];
    prefetch(paths, "source".into(), "program".into());
    let predicted = deps_key(paths);
    assert!(predicted.is_some());
    let hinted = matches!(PREFETCH.lock().unwrap().as_ref().unwrap().1, Fetch::Done(Fetched { inputs: Inputs::ObjectHint, .. }));
    let (loaded, key) = take_or_read(paths, &mut ["used"].into_iter()).unwrap();
    assert_eq!(key, predicted);
    let modules: String = loaded.iter().map(|l| l.module.to_string()).collect();
    std::fs::write(dir.join("linked"), format!("hinted: {hinted}\n{modules}")).unwrap();
}

/// A build whose hint predicts an object that is not in the cache (only code
/// inlined from a dependency changed, or the object was evicted) links the
/// bodies a build without a cache links, the unreached ones too: the inliner
/// sees them as callers, and the program came out different.
#[test]
fn a_hint_without_its_object_links_what_a_clean_build_links() {
    let dir = std::env::temp_dir().join(format!("forge-hint-without-object-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // (Only a function its library names as its own can be unreached.)
    let publish = |name: &str, private: &str, ir: &str| {
        let mut bytes = format!("{MAGIC} 1 0 3\n{private}\n").into_bytes();
        forge_ir::sidecar::write_body(&mut bytes, ir).unwrap();
        std::fs::write(dir.join(name), bytes).unwrap();
    };
    let calls = |name: &str| format!("func @{name}() -> i64 hidden {{\nblock0:\n  v0 = call @shared()\n  return v0\n}}\n");
    let shared = "func @shared() -> i64 hidden {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n";
    publish("liba.forge-lto", "used", &format!("{shared}{}", calls("used")));
    publish("libb.forge-lto", "unused", &format!("decl @shared() -> i64 import\n{}", calls("unused")));
    let root = dir.join("cache");
    let link = |threads: &str| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        for (name, _) in std::env::vars_os() {
            if name.to_str().is_none_or(|n| n.starts_with("FORGE_") || ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].contains(&n)) {
                cmd.env_remove(name);
            }
        }
        cmd.env("__FORGE_LTO_CACHE", &root).env("__FORGE_LTO_CACHE_ID", "id").env("FORGE_CODEGEN_THREADS", threads);
        let out = cmd.args(["--exact", "lto::helper_links_modules"]).env("__FORGE_TEST_LINKS", &dir).output().unwrap();
        assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"));
        let linked = std::fs::read_to_string(dir.join("linked")).unwrap();
        let (hinted, modules) = linked.split_once('\n').unwrap();
        (hinted == "hinted: true", modules.to_string())
    };
    let (hinted, clean) = link("2");
    assert!(!hinted);
    assert!(clean.contains("func @used(") && clean.contains("func @unused("), "{clean}");
    // What the last build of this source left, without its object.
    let key = deps_key_of(&[dir.join("liba.forge-lto"), dir.join("libb.forge-lto")]).unwrap();
    std::fs::create_dir_all(root.join("hints")).unwrap();
    std::fs::write(hint_path(&root, "source"), key).unwrap();
    let (hinted, edited) = link("2");
    assert!(hinted);
    assert_eq!(edited, clean);
    // Without a thread for the prefetch, the hint is read here.
    let (_, edited) = link("1");
    assert_eq!(edited, clean);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn prefetch_stays_within_the_threads_of_this_rustc() {
    let run = |expected: &str, vars: &[(&str, &str)]| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        for (name, _) in std::env::vars_os() {
            if name.to_str().is_none_or(|n| n.starts_with("FORGE_") || ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"].contains(&n)) {
                cmd.env_remove(name);
            }
        }
        // (Never written to.)
        cmd.env("__FORGE_LTO_CACHE", std::env::temp_dir().join("forge-prefetch-no-cache")).env("__FORGE_LTO_CACHE_ID", "id");
        let out = cmd.args(["--exact", "lto::helper_prefetches"]).env("__FORGE_TEST_PREFETCH", expected).envs(vars.iter().copied()).output().unwrap();
        assert!(out.status.success(), "{vars:?}: {}", String::from_utf8_lossy(&out.stdout));
        assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"));
    };
    run("deferred", &[("FORGE_CODEGEN_THREADS", "1")]);
    run("running", &[("FORGE_CODEGEN_THREADS", "2")]);
    run("deferred", &[("CARGO_MAKEFLAGS", "-j --jobserver-fds=3,4 --jobserver-auth=3,4")]);
    // `-j1`: a jobserver without a token.
    #[cfg(any(target_vendor = "apple", target_os = "linux"))]
    {
        let fifo = std::env::temp_dir().join(format!("forge-prefetch-fifo-{}", std::process::id()));
        assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        run("deferred", &[("CARGO_MAKEFLAGS", &format!("-j --jobserver-auth=fifo:{}", fifo.display()))]);
        std::fs::remove_file(fifo).unwrap();
    }
}

#[test]
fn header_keys_and_ir_scans_accept_the_same_deferred_identity() {
    let id = "123456789abcdef0123456789abcdef0";
    for fields in [
        format!("0 0 3 1 target=x86_64-apple-darwin id={id}"),
        format!("0 0 3 1 id={id} id={id} target=x86_64-apple-darwin"),
        "0 0 259".into(),
        "0 0 3 1 id= target=broken".into(),
    ] {
        let header = format!("{MAGIC} {fields}");
        assert!(parse_header(&header).is_none(), "{header}");
        assert!(scan_text(Path::new("module"), format!("{header}\n"), true).is_err());
    }
    for suffix in ["1", "1 target=aarch64-apple-darwin"] {
        let h = format!("{MAGIC} 0 0 2 {suffix}");
        assert_eq!(parse_header(&h).unwrap().deferred, Some(""));
        assert!(scan_text(Path::new("module"), format!("{h}\n"), true).is_ok());
    }
}

#[test]
fn a_replaced_sidecar_cannot_supply_code_for_an_earlier_archive() {
    let dir = std::env::temp_dir().join(format!("forge-sidecar-archive-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("module");
    let publish = |name| {
        let m = ir::parse::parse_module(&format!("func @{name}() export {{\nblock0:\n  return\n}}\n")).unwrap();
        write_as(&path, &m, &[], &[], 2, ir::OptSize::None, Some("aarch64-apple-darwin")).unwrap()
    };
    let original = publish("a");
    let replacement = publish("b");
    for keyed in [false, true] {
        assert!(read_bytes_for(&path, keyed, Some(&original)).is_err());
        assert!(read_bytes_for(&path, keyed, Some(&replacement)).is_ok());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_dylib_keeps_its_export_contract_global() {
    let e = Exports::new(["b".to_string(), "a".to_string(), "b".to_string(), String::new()]);
    assert_eq!(e.names(), ["a", "b"]);
    assert!(e.contains("a") && e.contains("b") && !e.contains("c"));
    let set = |names: &[&str]| -> rustc_hash::FxHashSet<String> { names.iter().map(|s| s.to_string()).collect() };
    let (private, asm) = (set(&["a", "c", "both"]), set(&["both"]));
    // An executable: every name only Rust code references, but what assembly names.
    assert!(internalizable("a", &private, &asm, None));
    assert!(internalizable("c", &private, &asm, None));
    assert!(!internalizable("both", &private, &asm, None));
    assert!(!internalizable("b", &private, &asm, None));
    // A dylib: not what other images link against either.
    assert!(!internalizable("a", &private, &asm, Some(&e)));
    assert!(internalizable("c", &private, &asm, Some(&e)));
    assert!(!internalizable("both", &private, &asm, Some(&e)));
    assert!(!internalizable("b", &private, &asm, Some(&e)));
    assert!(internalizable("c", &private, &asm, Some(&Exports::default())));
}

#[test]
fn a_dylib_export_contract_seeds_the_bodies_it_reads() {
    let dir = std::env::temp_dir().join(format!("forge-dylib-seeds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("libhelper.forge-lto");
    // Three functions only Rust code references; `api` calls `inner`.
    let m = ir::parse::parse_module(concat!(
        "func @inner() -> i64 export {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n",
        "func @api() -> i64 export {\nblock0:\n  v0 = call @inner()\n  return v0\n}\n",
        "func @unused() -> i64 export {\nblock0:\n  v0 = iconst.i64 9\n  return v0\n}\n",
    )).unwrap();
    let private = ["api", "inner", "unused"].map(String::from);
    write(&path, &m, &private, &[], 3, ir::OptSize::None).unwrap();
    let bodies = |own: &[&str]| -> Vec<String> {
        let scans = make_scans(vec![scan(&path, false).unwrap()]);
        let loaded = scans.load(own, None).unwrap();
        let m = &loaded[0].module;
        let mut names: Vec<String> = m.defined_funcs().map(|(id, _)| m.decls.func(id).name.clone()).collect();
        names.sort();
        names
    };
    // An executable that names none of them reads no body.
    assert!(bodies(&["main"]).is_empty());
    // A dylib that exports `api` reads it and what it reaches, not the rest.
    let exports = Exports::new(["api".to_string()]);
    let own: Vec<&str> = std::iter::once("main").chain(exports.names().iter().map(String::as_str)).collect();
    assert_eq!(bodies(&own), ["api", "inner"]);
    // So the pruned selection of one is not the other's.
    assert_ne!(pruned::root_key(&["main"]), pruned::root_key(&own));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn used_statics_are_roots_in_lazy_module_scans() {
    let dir = std::env::temp_dir().join(format!("forge-used-static-scan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = "data @marker local rodata align 1 = \"x\" used\n";
    let text = dir.join("text");
    let mut bytes = format!("{MAGIC} 0 0 3\n").into_bytes();
    forge_ir::sidecar::write_body(&mut bytes, source).unwrap();
    std::fs::write(&text, bytes).unwrap();
    let wire = dir.join("wire");
    write(&wire, &ir::parse::parse_module(source).unwrap(), &[], &[], 3, ir::OptSize::None).unwrap();
    for path in [&text, &wire] {
        let scans = make_scans(vec![scan(path, false).unwrap()]);
        let symbol = scans.files[0].syms.iter().position(|s| s.hash == name_hash("marker")).unwrap();
        let node = scans.nodes[0][symbol];
        let live = scans.live(&mut std::iter::empty());
        assert!(live[node as usize], "{}", path.display());
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn statics_nothing_live_writes_become_read_only() {
    let mut m = ir::parse::parse_module(concat!(
        "data @used local bss align 1 zero 1\n",
        "data @read hidden bss align 4 zero 4\n",
        "data @written local bss align 4 zero 4\n",
        "data @escapes local bss align 4 zero 4\n",
        "data @held local bss align 4 zero 4\n",
        "data @table local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @held\n",
        "data @public hidden bss align 4 zero 4\n",
        "data @big local bss align 1 zero 4096\n",
        "data @volatile local bss align 4 zero 4\n",
        "func @set_used() local {\nblock0:\n  v0 = symbol_addr @used\n  v1 = iconst.i8 1\n  atomic_store relaxed v1, v0\n  return\n}\n",
        "func @sink(i64) export {\nblock0(v0: i64):\n  return\n}\n",
        "func @main() -> i64 export {\nblock0:\n",
        "  v0 = symbol_addr @used\n  v1 = atomic_load.i8 relaxed v0\n",
        "  v2 = symbol_addr @read\n  v3 = load.i32 notrap aligned v2\n",
        "  v4 = symbol_addr @written\n  store aligned v3, v4\n",
        "  v5 = symbol_addr @escapes\n  call @sink(v5)\n",
        "  v6 = symbol_addr @table\n  v7 = load.i64 notrap aligned v6\n",
        "  v8 = symbol_addr @public\n  v9 = load.i32 notrap aligned v8\n",
        "  v10 = symbol_addr @big\n  v11 = load.i32 notrap aligned v10\n",
        "  v13 = symbol_addr @volatile\n  v14 = load.i32 volatile v13\n",
        "  v12 = iconst.i64 0\n  return v12\n}\n",
    )).unwrap();
    let private: std::collections::HashSet<String> = ["read"].map(String::from).into();
    assert_eq!(freeze_unwritten_statics(&mut m, &private, &Default::default(), None), 2);
    let kind = |n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).kind;
    // `set_used` is never called: its store does not count.
    assert_eq!(kind("used"), ir::DataKind::ReadOnly);
    assert_eq!(kind("read"), ir::DataKind::ReadOnly);
    for n in ["written", "escapes", "held", "public", "big", "volatile"] {
        assert_eq!(kind(n), ir::DataKind::Zeroed, "{n}");
    }
    // The atomic load of a constant is a plain load.
    let text = ir::print::module_to_string(&m);
    assert!(text.contains("v1 = load.i8 notrap aligned v0"), "{text}");
}

/// With the wasm32 `atomics` feature the statics are frozen all the same,
/// but an atomic load stays one: `memory.atomic.wait32` and the other
/// threads' instances are not in the module.
#[test]
fn statics_frozen_with_wasm_atomics_keep_their_atomic_loads() {
    let text = concat!(
        "data @used local bss align 4 zero 4\n",
        "func @main() -> i32 export {\nblock0:\n",
        "  v0 = symbol_addr @used\n  v1 = atomic_load.i32 seqcst v0\n  return v1\n}\n",
    );
    for (atomics, load) in [(false, "v1 = load.i32 notrap aligned v0"), (true, "v1 = atomic_load.i32 seqcst v0")] {
        let prefix = if atomics { "ptr32\nwasm_atomics\n" } else { "ptr32\n" };
        let mut m = ir::parse::parse_module(&format!("{prefix}{text}")).unwrap();
        assert_eq!(m.decls.wasm_features.contains(ir::WasmFeatures::ATOMICS), atomics);
        let none = std::collections::HashSet::<String>::new();
        assert_eq!(freeze_unwritten_statics(&mut m, &none, &none, None), 1);
        assert_eq!(m.decls.data(m.decls.data_by_name("used").unwrap()).kind, ir::DataKind::ReadOnly);
        let text = ir::print::module_to_string(&m);
        assert!(text.contains(load), "atomics {atomics}: {text}");
    }
}

/// `tests/run_forge_dylib_lto.sh` with the plugin `FORGE_BACKEND` names
/// (skipped without one): helper rlibs, the Rust dylib built from their
/// modules, and an executable linked against it.
#[cfg(unix)]
#[test]
fn a_rust_dylib_links_its_rlibs_end_to_end() {
    let Some(plugin) = std::env::var_os("FORGE_BACKEND") else {
        eprintln!("skipped: FORGE_BACKEND names no plugin");
        return;
    };
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/run_forge_dylib_lto.sh");
    let out = std::process::Command::new("sh").arg(script).arg(plugin).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("all passed"), "{stdout}");
}

#[test]
fn dylib_export_filter_parses_and_filters_contract() {
    // Empty / whitespace-only disables filtering.
    assert_eq!(DylibExportFilter::parse("").unwrap(), None);
    assert_eq!(DylibExportFilter::parse("   \t ").unwrap(), None);

    // Exact + trailing `*` prefix + whitespace trimming + empty segments ignored.
    let filter = DylibExportFilter::parse("  __rustc_codegen_backend , rust_metadata_* , ,  ")
        .unwrap()
        .expect("non-empty filter");
    assert!(filter.matches("__rustc_codegen_backend"));
    assert!(filter.matches("rust_metadata_rustc_codegen_forge_deadbeef"));
    assert!(filter.matches("rust_metadata_"));
    assert!(!filter.matches("__rustc_codegen_backend_extra"));
    assert!(!filter.matches("_rustc_codegen_backend"));
    assert!(!filter.matches("other_rust_metadata_foo"));

    // Order, whitespace, and duplicates normalize identically.
    let normalized = DylibExportFilter::parse("rust_metadata_*,__rustc_codegen_backend,__rustc_codegen_backend,")
        .unwrap()
        .expect("normalized filter");
    assert_eq!(filter, normalized);

    // Bare `*` is accepted as `Prefix("")` and matches every symbol.
    let star = DylibExportFilter::parse("*").unwrap().expect("bare `*` filter");
    assert!(star.matches("anything"));
    assert!(star.matches(""));
    assert_eq!(star.patterns[0].to_string(), "*");
    assert_eq!(ExportPattern::Exact("plugin_entry".to_string()).to_string(), "plugin_entry");
    assert_eq!(ExportPattern::Prefix("rust_metadata_".to_string()).to_string(), "rust_metadata_*");

    // `matches_exported_symbol` checks both canonical `name` and canonical `link_name`.
    use rustc_middle::middle::exported_symbols::SymbolExportKind;
    let sym_by_name = rustc_codegen_ssa::SymbolExport::new("\x01___rustc_codegen_backend".to_string(), SymbolExportKind::Text);
    assert!(filter.matches_exported_symbol(&sym_by_name, true));
    assert!(!filter.matches_exported_symbol(&sym_by_name, false));
    let sym_by_link = rustc_codegen_ssa::SymbolExport::with_link_name(
        "unmatched_name".to_string(),
        SymbolExportKind::Text,
        "rust_metadata_demo_abcd".to_string(),
    );
    assert!(filter.matches_exported_symbol(&sym_by_link, false));
    assert!(filter.matches_exported_symbol(&sym_by_link, true));

    // Malformed patterns are rejected loudly instead of silently ignored.
    for bad in [
        ",",
        " , , ",
        "*leading",
        "mid*dle",
        "double**",
        "glob?",
        "class[0]",
        "has space",
        "has\nnewline",
        "has\0nul",
    ] {
        assert!(DylibExportFilter::parse(bad).is_err(), "expected error for `{bad}`");
    }

    // Filtering narrows the export contract so non-matching dependency exports
    // become internalizable (`Local`), matching exports stay global (`Export`),
    // and opaque `boundary_refs` unioned afterward remain protected.
    let full = Exports::new([
        "__rustc_codegen_backend".to_string(),
        "rust_metadata_demo_1234".to_string(),
        "_RNvC3dep7pub_api".to_string(),
        "_RNvC3dep10dep_writer".to_string(),
        "opaque_dep_fn".to_string(),
    ]);
    let filtered = full.clone().filter_with(filter.clone());
    assert_eq!(filtered.names(), ["__rustc_codegen_backend", "rust_metadata_demo_1234"]);
    assert_eq!(filtered.dylib_export_count(), Some(2));
    assert_eq!(filtered.opaque_pin_count(), 0);

    let with_opaque = filtered.clone().with_opaque_boundary(["opaque_dep_fn".to_string(), "opaque_static".to_string()]);
    assert_eq!(with_opaque.dylib_export_count(), Some(2));
    assert_eq!(with_opaque.opaque_pin_count(), 2);
    assert_eq!(
        with_opaque.names(),
        ["__rustc_codegen_backend", "opaque_dep_fn", "opaque_static", "rust_metadata_demo_1234"]
    );

    let private: rustc_hash::FxHashSet<String> = [
        "__rustc_codegen_backend",
        "_RNvC3dep7pub_api",
        "_RNvC3dep10dep_writer",
        "opaque_dep_fn",
        "guarded_static",
        "opaque_static",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let asm: rustc_hash::FxHashSet<String> = Default::default();

    // Unfiltered dylib keeps every listed dependency export global.
    assert!(!internalizable("_RNvC3dep7pub_api", &private, &asm, Some(&full)));
    assert!(!internalizable("_RNvC3dep10dep_writer", &private, &asm, Some(&full)));
    assert!(!internalizable("__rustc_codegen_backend", &private, &asm, Some(&full)));

    // Filtered dylib internalizes non-matching exports while keeping matched
    // exports and opaque boundary refs global.
    assert!(internalizable("_RNvC3dep7pub_api", &private, &asm, Some(&with_opaque)));
    assert!(internalizable("_RNvC3dep10dep_writer", &private, &asm, Some(&with_opaque)));
    assert!(!internalizable("__rustc_codegen_backend", &private, &asm, Some(&with_opaque)));
    assert!(!internalizable("opaque_dep_fn", &private, &asm, Some(&with_opaque)));
    assert!(!internalizable("opaque_static", &private, &asm, Some(&with_opaque)));

    // Internalizing a dead dependency writer unlocks static freezing while
    // keeping opaque-pinned statics writable.
    let module_ir = concat!(
        "data @guarded_static hidden bss align 4 zero 4\n",
        "data @opaque_static hidden bss align 4 zero 4\n",
        "func @_RNvC3dep10dep_writer() export {\nblock0:\n",
        "  v0 = symbol_addr @guarded_static\n  v1 = iconst.i32 1\n  store aligned v1, v0\n  return\n}\n",
        "func @__rustc_codegen_backend() -> i64 export {\nblock0:\n",
        "  v0 = symbol_addr @guarded_static\n  v1 = load.i32 notrap aligned v0\n",
        "  v2 = symbol_addr @opaque_static\n  v3 = load.i32 notrap aligned v2\n",
        "  v4 = iadd v1, v3\n  v5 = sext.i64 v4\n  return v5\n}\n",
    );
    let full_with_opaque = full
        .clone()
        .with_opaque_boundary(["opaque_dep_fn".to_string(), "opaque_static".to_string()]);
    let mut m_unfiltered = ir::parse::parse_module(module_ir).unwrap();
    assert_eq!(freeze_unwritten_statics(&mut m_unfiltered, &private, &asm, Some(&full_with_opaque)), 0);

    let mut m_filtered = ir::parse::parse_module(module_ir).unwrap();
    // Simulate LTO internalizing non-matching functions before freezing statics.
    for d in &mut m_filtered.decls.funcs {
        if internalizable(&d.name, &private, &asm, Some(&with_opaque)) {
            d.linkage = ir::Linkage::Local;
        }
    }
    assert_eq!(freeze_unwritten_statics(&mut m_filtered, &private, &asm, Some(&with_opaque)), 1);
    let kind = |m: &ir::Module, n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).kind;
    assert_eq!(kind(&m_filtered, "guarded_static"), ir::DataKind::ReadOnly);
    assert_eq!(kind(&m_filtered, "opaque_static"), ir::DataKind::Zeroed);

    // Cache key changes between unfiltered, filtered, and differently-filtered contracts,
    // even when the matched symbol names happen to be identical.
    let key_of = |e: &Exports| {
        let mut k = Key::new();
        e.key_into(&mut k);
        k.hex()
    };
    let exact_same_names_unfiltered = Exports::new(["__rustc_codegen_backend".to_string(), "rust_metadata_demo_1234".to_string()]);
    let alt_filter = DylibExportFilter::parse("__rustc_codegen_backend,rust_metadata_demo_*").unwrap().unwrap();
    let filtered_alt = full.clone().filter_with(alt_filter);
    let filtered_norm = full.clone().filter_with(normalized);

    assert_ne!(key_of(&full), key_of(&filtered));
    assert_ne!(key_of(&exact_same_names_unfiltered), key_of(&filtered));
    assert_ne!(key_of(&filtered), key_of(&filtered_alt));
    assert_eq!(key_of(&filtered), key_of(&filtered_norm));
}

/// End-to-end test of `FORGE_DYLIB_LTO=1` + `FORGE_DYLIB_EXPORTS=...` across a
/// Forge dependency rlib, an opaque stock-LLVM rlib (verifying `boundary_refs`
/// remain protected), and a Rust dylib (`-C prefer-dynamic`): verifies via
/// `object` and `nm` that ONLY matching symbols remain exported, the dylib
/// links & runs cleanly, and malformed `FORGE_DYLIB_EXPORTS` fails cleanly.
#[cfg(unix)]
#[test]
fn a_rust_dylib_with_filtered_exports_links_and_runs_end_to_end() {
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-dylib-exports-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let dep_rs = dir.join("forge_dep.rs");
    let mid_rs = dir.join("opaque_mid.rs");
    let dylib_rs = dir.join("my_plugin.rs");
    let host_rs = dir.join("host.rs");

    std::fs::write(
        &dep_rs,
        r#"
use std::sync::atomic::{AtomicU64, Ordering};

static OPAQUE_COUNTER: AtomicU64 = AtomicU64::new(10);

#[inline]
pub fn bump_counter(delta: u64) -> u64 {
    OPAQUE_COUNTER.fetch_add(delta, Ordering::SeqCst)
}

#[inline]
pub fn read_counter() -> u64 {
    OPAQUE_COUNTER.load(Ordering::SeqCst)
}

#[inline(never)]
pub fn dep_public_helper(x: u64) -> u64 {
    x.wrapping_mul(5).wrapping_add(3)
}

#[inline(never)]
pub fn dep_for_opaque(x: u64) -> u64 {
    x.wrapping_mul(7).wrapping_add(1)
}

#[inline(never)]
pub fn dep_unused_sentinel(x: u64) -> u64 {
    x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xdead_beef
}

#[unsafe(no_mangle)]
pub extern "C" fn dep_unwanted_c_export(x: u64) -> u64 {
    x.wrapping_add(999)
}
"#,
    )
    .unwrap();

    std::fs::write(
        &mid_rs,
        r#"
#[inline(never)]
pub fn opaque_entry(x: u64) -> u64 {
    let prev = forge_dep::bump_counter(32);
    forge_dep::dep_for_opaque(x) + prev
}
"#,
    )
    .unwrap();

    std::fs::write(
        &dylib_rs,
        r#"
pub use forge_dep::dep_public_helper;

#[inline(never)]
pub fn plugin_internal_pub(x: u64) -> u64 {
    forge_dep::dep_public_helper(x) + opaque_mid::opaque_entry(x) + forge_dep::read_counter()
}

#[unsafe(no_mangle)]
pub extern "C" fn plugin_entry(x: u64) -> u64 {
    plugin_internal_pub(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn plugin_unwanted_c_export(x: u64) -> u64 {
    x ^ 0x55
}
"#,
    )
    .unwrap();

    std::fs::write(
        &host_rs,
        r#"
#[link(name = "my_plugin", kind = "dylib")]
unsafe extern "C" {
    fn plugin_entry(x: u64) -> u64;
}

fn main() {
    let v = unsafe { plugin_entry(7) };
    // dep_public_helper(7) = 38; opaque_entry(7) = 50 + 10 = 60; read_counter() = 42 => 140.
    println!("plugin_entry={v}");
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    let dep_rlib = dir.join("libforge_dep.rlib");
    let mid_rlib = dir.join("libopaque_mid.rlib");
    let dylib_path = dir.join(format!("libmy_plugin.{ext}"));
    let host_bin = dir.join("host");

    // 1. Compile `forge_dep` with Forge (`FORGE_LTO=1`).
    let dep_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=forge_dep"])
        .arg(&dep_rs)
        .arg("-o")
        .arg(&dep_rlib)
        .env("FORGE_LTO", "1")
        .output()
        .unwrap();
    assert!(dep_out.status.success(), "forge_dep failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));
    assert!(sidecar(&dep_rlib).is_file(), "forge_dep missing .forge-lto");

    // 2. Compile `opaque_mid` with stock LLVM (opaque boundary crate).
    let mid_out = clean_cmd()
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=opaque_mid"])
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg(&mid_rs)
        .arg("-o")
        .arg(&mid_rlib)
        .output()
        .unwrap();
    assert!(mid_out.status.success(), "opaque_mid failed:\n{}", String::from_utf8_lossy(&mid_out.stderr));

    // 3. Malformed `FORGE_DYLIB_EXPORTS` must fail cleanly, never silently ignored.
    let bad_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("opaque_mid={}", mid_rlib.display()))
        .arg(&dylib_rs)
        .arg("-o")
        .arg(&dylib_path)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_*_bad")
        .output()
        .unwrap();
    assert!(!bad_out.status.success(), "malformed FORGE_DYLIB_EXPORTS should fail");
    let bad_err = String::from_utf8_lossy(&bad_out.stderr);
    assert!(bad_err.contains("FORGE_DYLIB_EXPORTS"), "expected diagnostic mentioning FORGE_DYLIB_EXPORTS, got:\n{bad_err}");

    // 4. Build `my_plugin` dylib with `FORGE_DYLIB_LTO=1` + `FORGE_DYLIB_EXPORTS=plugin_entry,rust_metadata_*`.
    let dylib_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("opaque_mid={}", mid_rlib.display()))
        .arg(&dylib_rs)
        .arg("-o")
        .arg(&dylib_path)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry, rust_metadata_*")
        .env("FORGE_TIME", "1")
        .env_remove(forge_ir::time::LOG_ENV)
        .output()
        .unwrap();
    let dylib_err = String::from_utf8_lossy(&dylib_out.stderr);
    assert!(dylib_out.status.success(), "my_plugin failed:\n{dylib_err}");
    assert!(dylib_err.contains("whole program of 2 crates"), "expected whole-program merge:\n{dylib_err}");
    assert!(dylib_err.contains("dylib exporting 2"), "expected filtered dylib export count of 2:\n{dylib_err}");
    assert!(dylib_err.contains("1 opaque crate pinning"), "expected opaque boundary diagnostic:\n{dylib_err}");
    assert!(
        !dylib_err.contains("FORGE_DYLIB_EXPORTS: pattern"),
        "matched patterns should not emit an unmatched-pattern warning:\n{dylib_err}"
    );

    // 5. Inspect the linked dylib with `object` to verify ONLY matching symbols are exported.
    let darwin = cfg!(target_os = "macos");
    let read_exported_symbols = |path: &Path| -> Vec<String> {
        let bytes = std::fs::read(path).unwrap();
        let mut out: Vec<String> = if darwin {
            use object::macho::{MachHeader64, N_EXT, N_PEXT, N_SECT, N_STAB, N_TYPE};
            use object::read::macho::{MachHeader as _, Nlist as _};
            let header = MachHeader64::<object::Endianness>::parse(bytes.as_slice(), 0).unwrap();
            let endian = header.endian().unwrap();
            let mut cmds = header.load_commands(endian, bytes.as_slice(), 0).unwrap();
            let mut out = Vec::new();
            while let Some(cmd) = cmds.next().unwrap() {
                if let Some(symtab) = cmd.symtab().unwrap() {
                    let table = symtab
                        .symbols::<MachHeader64<object::Endianness>, _>(endian, bytes.as_slice())
                        .unwrap();
                    for nlist in table.iter() {
                        let n_type = nlist.n_type();
                        if n_type & N_STAB == 0
                            && n_type & N_EXT != 0
                            && n_type & N_PEXT == 0
                            && (n_type & N_TYPE) == N_SECT
                        {
                            let raw = std::str::from_utf8(nlist.name(endian, table.strings()).unwrap()).unwrap();
                            out.push(object_symbol_to_canonical(raw, true));
                        }
                    }
                }
            }
            out
        } else {
            use object::{Object as _, ObjectSymbol as _};
            let parsed = object::File::parse(bytes.as_slice()).unwrap();
            parsed
                .dynamic_symbols()
                .filter(|s| s.is_definition() && s.is_global())
                .filter_map(|s| s.name().ok().map(str::to_string))
                .collect()
        };
        out.sort();
        out
    };
    let exported = read_exported_symbols(&dylib_path);
    assert_eq!(exported.len(), 2, "expected exactly 2 exported symbols, got: {exported:?}");
    assert_eq!(exported[0], "plugin_entry", "got: {exported:?}");
    assert!(
        exported[1].starts_with("rust_metadata_my_plugin_"),
        "expected rust_metadata_my_plugin_*, got: {exported:?}"
    );

    // Also verify via `nm` that unwanted symbols are absent from global exports.
    let nm_args: &[&str] = if darwin { &["-gU"] } else { &["-D", "--defined-only"] };
    let nm = Command::new("nm").args(nm_args).arg(&dylib_path).output().unwrap();
    assert!(nm.status.success(), "nm failed: {}", String::from_utf8_lossy(&nm.stderr));
    let nm_out = String::from_utf8_lossy(&nm.stdout);
    assert!(nm_out.contains("plugin_entry"), "nm missing plugin_entry:\n{nm_out}");
    assert!(nm_out.contains("rust_metadata_my_plugin_"), "nm missing metadata:\n{nm_out}");
    for hidden in [
        "dep_public_helper",
        "dep_for_opaque",
        "dep_unused_sentinel",
        "dep_unwanted_c_export",
        "plugin_internal_pub",
        "plugin_unwanted_c_export",
        "opaque_entry",
    ] {
        assert!(!nm_out.contains(hidden), "symbol `{hidden}` should not be exported:\n{nm_out}");
    }

    // 6. Link and execute a host binary against the filtered dylib.
    let host_out = clean_cmd()
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "-L"])
        .arg(&dir)
        .arg(&host_rs)
        .arg("-o")
        .arg(&host_bin)
        .output()
        .unwrap();
    assert!(host_out.status.success(), "host build failed:\n{}", String::from_utf8_lossy(&host_out.stderr));

    let libdir_out = clean_cmd().args(["--print", "target-libdir"]).output().unwrap();
    assert!(libdir_out.status.success());
    let target_libdir = String::from_utf8_lossy(&libdir_out.stdout).trim().to_string();
    let lib_path_var = if darwin { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
    let run = Command::new(&host_bin)
        .env(lib_path_var, format!("{}:{target_libdir}", dir.display()))
        .output()
        .unwrap();
    assert!(run.status.success(), "host run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "plugin_entry=140");

    // 7. Unmatched pattern in `FORGE_DYLIB_EXPORTS` emits a single warning naming
    // the unmatched pattern and explaining canonical names without a Mach-O `_`.
    let warn_dylib = dir.join(format!("libmy_plugin_warn.{ext}"));
    let warn_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("opaque_mid={}", mid_rlib.display()))
        .arg(&dylib_rs)
        .arg("-o")
        .arg(&warn_dylib)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*,_typo_pattern")
        .output()
        .unwrap();
    let warn_err = String::from_utf8_lossy(&warn_out.stderr);
    assert!(warn_out.status.success(), "my_plugin unmatched-pattern build failed:\n{warn_err}");
    assert_eq!(
        warn_err.matches("FORGE_DYLIB_EXPORTS: pattern").count(),
        1,
        "expected exactly one unmatched-pattern warning:\n{warn_err}"
    );
    assert!(
        warn_err.contains("FORGE_DYLIB_EXPORTS: pattern `_typo_pattern` matched no exported symbols"),
        "expected warning naming `_typo_pattern`:\n{warn_err}"
    );
    assert!(
        warn_err.contains("canonical symbol names without a Mach-O leading `_`"),
        "expected warning explaining canonical names without Mach-O leading `_`:\n{warn_err}"
    );

    // 8. Split `-Zno-link` + `-Zlink-only` build (where `driver::merged()` is
    // empty in the link-only process) must still apply `FORGE_DYLIB_EXPORTS`,
    // link without undefined symbols, and run cleanly.
    let split_dir = dir.join("split");
    std::fs::create_dir_all(&split_dir).unwrap();
    let nolink_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=my_plugin", "-Zno-link"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("opaque_mid={}", mid_rlib.display()))
        .arg(&dylib_rs)
        .arg("--out-dir")
        .arg(&split_dir)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*")
        .output()
        .unwrap();
    assert!(nolink_out.status.success(), "-Zno-link failed:\n{}", String::from_utf8_lossy(&nolink_out.stderr));
    let rlink_path = std::fs::read_dir(&split_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("rlink"))
        .expect("missing .rlink output from -Zno-link");
    let split_dylib = split_dir.join(format!("libmy_plugin.{ext}"));
    let linkonly_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg("-Zlink-only")
        .arg(&rlink_path)
        .arg("-o")
        .arg(&split_dylib)
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*")
        .output()
        .unwrap();
    assert!(
        linkonly_out.status.success(),
        "-Zlink-only failed:\n{}",
        String::from_utf8_lossy(&linkonly_out.stderr)
    );
    let split_exported = read_exported_symbols(&split_dylib);
    assert_eq!(split_exported.len(), 2, "split build exported: {split_exported:?}");
    assert_eq!(split_exported[0], "plugin_entry");
    assert!(split_exported[1].starts_with("rust_metadata_my_plugin_"));

    let split_host_bin = split_dir.join("host");
    let split_host_out = clean_cmd()
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "-L"])
        .arg(&split_dir)
        .arg(&host_rs)
        .arg("-o")
        .arg(&split_host_bin)
        .output()
        .unwrap();
    assert!(
        split_host_out.status.success(),
        "split host build failed:\n{}",
        String::from_utf8_lossy(&split_host_out.stderr)
    );
    let split_run = Command::new(&split_host_bin)
        .env(lib_path_var, format!("{}:{target_libdir}", split_dir.display()))
        .output()
        .unwrap();
    assert!(
        split_run.status.success(),
        "split host run failed:\n{}",
        String::from_utf8_lossy(&split_run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&split_run.stdout).trim(), "plugin_entry=140");

    // 9. Non-merged fallback build (a standalone dylib with no Forge deps, so
    // `lto::role` returns `Role::None` and `driver::merged()` is empty) still
    // applies `FORGE_DYLIB_EXPORTS` to linker exports and runs cleanly.
    let solo_dir = dir.join("solo");
    std::fs::create_dir_all(&solo_dir).unwrap();
    let solo_rs = solo_dir.join("solo_plugin.rs");
    let solo_host_rs = solo_dir.join("solo_host.rs");
    std::fs::write(
        &solo_rs,
        r#"
#[inline(never)]
pub fn solo_internal_pub(x: u64) -> u64 {
    x.wrapping_mul(6).wrapping_add(4)
}

#[unsafe(no_mangle)]
pub extern "C" fn solo_entry(x: u64) -> u64 {
    solo_internal_pub(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn solo_unwanted_c_export(x: u64) -> u64 {
    x ^ 0xaa
}
"#,
    )
    .unwrap();
    std::fs::write(
        &solo_host_rs,
        r#"
#[link(name = "solo_plugin", kind = "dylib")]
unsafe extern "C" {
    fn solo_entry(x: u64) -> u64;
}

fn main() {
    println!("solo_entry={}", unsafe { solo_entry(7) });
}
"#,
    )
    .unwrap();
    let solo_dylib = solo_dir.join(format!("libsolo_plugin.{ext}"));
    let solo_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=solo_plugin"])
        .arg(&solo_rs)
        .arg("-o")
        .arg(&solo_dylib)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "solo_entry,rust_metadata_*")
        .output()
        .unwrap();
    assert!(solo_out.status.success(), "solo_plugin failed:\n{}", String::from_utf8_lossy(&solo_out.stderr));
    let solo_exported = read_exported_symbols(&solo_dylib);
    assert_eq!(solo_exported.len(), 2, "solo fallback build exported: {solo_exported:?}");
    assert!(
        solo_exported[0].starts_with("rust_metadata_solo_plugin_"),
        "expected rust_metadata_solo_plugin_*, got: {solo_exported:?}"
    );
    assert_eq!(solo_exported[1], "solo_entry", "got: {solo_exported:?}");

    let solo_host_bin = solo_dir.join("solo_host");
    let solo_host_out = clean_cmd()
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "-L"])
        .arg(&solo_dir)
        .arg(&solo_host_rs)
        .arg("-o")
        .arg(&solo_host_bin)
        .output()
        .unwrap();
    assert!(
        solo_host_out.status.success(),
        "solo host build failed:\n{}",
        String::from_utf8_lossy(&solo_host_out.stderr)
    );
    let solo_run = Command::new(&solo_host_bin)
        .env(lib_path_var, format!("{}:{target_libdir}", solo_dir.display()))
        .output()
        .unwrap();
    assert!(
        solo_run.status.success(),
        "solo host run failed:\n{}",
        String::from_utf8_lossy(&solo_run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&solo_run.stdout).trim(), "solo_entry=46");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn linked_drop_sidecar_roundtrips_and_detects_corruption() {
    let dir = std::env::temp_dir().join(format!("forge-linked-drop-unit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let names = vec!["_RNvC3dep1a".to_string(), "_RNvC3dep1b".to_string()];
    let encoded = encode_linked_drop(&names);
    assert_eq!(parse_linked_drop(&encoded), Some(names.clone()));
    assert_eq!(parse_linked_drop(b"wrong header\n"), None);

    let obj_path = dir.join("cgu.rcgu.o");
    let drop_path = linked_drop_path(&obj_path);
    write_linked_drop_bytes(&drop_path, &encoded).unwrap();
    assert!(drop_path.is_file());
    assert_eq!(parse_linked_drop(&std::fs::read(&drop_path).unwrap()), Some(names.clone()));

    // Writing an empty drop-list removes any stale sidecar.
    let empty = encode_linked_drop(&[]);
    write_linked_drop_bytes(&drop_path, &empty).unwrap();
    assert!(!drop_path.exists());

    // Cache round-trip and checksum corruption detection.
    let cache_obj = dir.join("cache").join("entry.o");
    let cache_drop = cache_linked_drop_path(&cache_obj);
    assert!(cache_put_linked_drop(&cache_drop, &encoded));
    assert_eq!(cache_get_linked_drop(&cache_drop), Some(encoded.clone()));
    let mut corrupt = std::fs::read(&cache_drop).unwrap();
    corrupt[0] ^= 0xff;
    std::fs::write(&cache_drop, &corrupt).unwrap();
    assert_eq!(cache_get_linked_drop(&cache_drop), None);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression test verifying that `filter_dylib_link_exports`:
/// 1. Preserves `#[used]` constructors in unmerged/opaque stock-LLVM
///    dependencies across fallback, merged + opaque (cache miss, cache hit, and
///    `FORGE_LTO_PRUNE=1`), and `-Zno-link` / `-Zlink-only` split builds while
///    still exporting ONLY symbols matching `FORGE_DYLIB_EXPORTS`.
/// 2. Emits the unmatched-pattern warning once in `filter_dylib_link_exports`
///    even on the fallback path (and on `-Zlink-only`, not `-Zno-link`).
#[cfg(unix)]
#[test]
fn a_rust_dylib_with_filtered_exports_preserves_used_constructors_and_warns_on_fallback() {
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-dylib-used-ctor-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let reg_state_rs = dir.join("reg_state.rs");
    let reg_rs = dir.join("reg.rs");
    let dep_rs = dir.join("forge_dep.rs");
    let fallback_dylib_rs = dir.join("fallback_plugin.rs");
    let merged_dylib_rs = dir.join("merged_plugin.rs");
    let host_rs = dir.join("host.rs");

    // `reg_state` holds the atomic flag; `reg` has ONLY a `#[used]` constructor
    // that sets it, with NO symbols called directly by the dylib - so `reg`'s
    // archive member is ONLY pulled in if `CrateInfo::linked_symbols` keeps its
    // `#[used]` static!
    std::fs::write(
        &reg_state_rs,
        r#"
use std::sync::atomic::{AtomicUsize, Ordering};

pub static REGISTERED: AtomicUsize = AtomicUsize::new(0);

#[inline(never)]
pub fn registered() -> usize {
    REGISTERED.load(Ordering::SeqCst)
}
"#,
    )
    .unwrap();

    let init_section = if cfg!(target_os = "macos") {
        "__DATA,__mod_init_func"
    } else {
        ".init_array"
    };
    std::fs::write(
        &reg_rs,
        format!(
            r#"
use std::sync::atomic::Ordering;

extern "C" fn register_ctor() {{
    reg_state::REGISTERED.store(1, Ordering::SeqCst);
}}

#[used]
#[unsafe(link_section = "{init_section}")]
static REGISTER_INIT: extern "C" fn() = register_ctor;

#[used]
static REGISTER_MARKER: u8 = 0x42;
"#
        ),
    )
    .unwrap();

    std::fs::write(
        &dep_rs,
        r#"
#[inline(never)]
pub fn dep_public_helper(x: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(11)
}

#[inline(never)]
pub fn dep_unused_sentinel(x: u64) -> u64 {
    x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xfeed_face
}
"#,
    )
    .unwrap();

    std::fs::write(
        &fallback_dylib_rs,
        r#"
extern crate reg;

#[inline(never)]
pub fn fallback_unwanted_pub(x: u64) -> u64 {
    x.wrapping_add(1)
}

#[unsafe(no_mangle)]
pub extern "C" fn plugin_entry(x: u64) -> u64 {
    (reg_state::registered() as u64) * 1000 + fallback_unwanted_pub(x)
}
"#,
    )
    .unwrap();

    std::fs::write(
        &merged_dylib_rs,
        r#"
extern crate reg;

pub use forge_dep::dep_public_helper;

#[inline(never)]
pub fn merged_unwanted_pub(x: u64) -> u64 {
    forge_dep::dep_public_helper(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn plugin_entry(x: u64) -> u64 {
    (reg_state::registered() as u64) * 1000 + merged_unwanted_pub(x)
}
"#,
    )
    .unwrap();

    std::fs::write(
        &host_rs,
        r#"
#[link(name = "ctor_plugin", kind = "dylib")]
unsafe extern "C" {
    fn plugin_entry(x: u64) -> u64;
}

fn main() {
    let v = unsafe { plugin_entry(7) };
    println!("registered={} value={}", v / 1000, v % 1000);
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    let darwin = cfg!(target_os = "macos");
    let lib_path_var = if darwin { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
    let libdir_out = clean_cmd().args(["--print", "target-libdir"]).output().unwrap();
    assert!(libdir_out.status.success());
    let target_libdir = String::from_utf8_lossy(&libdir_out.stdout).trim().to_string();

    let read_exported_symbols = |path: &Path| -> Vec<String> {
        let bytes = std::fs::read(path).unwrap();
        let mut out: Vec<String> = if darwin {
            use object::macho::{MachHeader64, N_EXT, N_PEXT, N_SECT, N_STAB, N_TYPE};
            use object::read::macho::{MachHeader as _, Nlist as _};
            let header = MachHeader64::<object::Endianness>::parse(bytes.as_slice(), 0).unwrap();
            let endian = header.endian().unwrap();
            let mut cmds = header.load_commands(endian, bytes.as_slice(), 0).unwrap();
            let mut out = Vec::new();
            while let Some(cmd) = cmds.next().unwrap() {
                if let Some(symtab) = cmd.symtab().unwrap() {
                    let table = symtab
                        .symbols::<MachHeader64<object::Endianness>, _>(endian, bytes.as_slice())
                        .unwrap();
                    for nlist in table.iter() {
                        let n_type = nlist.n_type();
                        if n_type & N_STAB == 0
                            && n_type & N_EXT != 0
                            && n_type & N_PEXT == 0
                            && (n_type & N_TYPE) == N_SECT
                        {
                            let raw = std::str::from_utf8(nlist.name(endian, table.strings()).unwrap()).unwrap();
                            out.push(object_symbol_to_canonical(raw, true));
                        }
                    }
                }
            }
            out
        } else {
            use object::{Object as _, ObjectSymbol as _};
            let parsed = object::File::parse(bytes.as_slice()).unwrap();
            parsed
                .dynamic_symbols()
                .filter(|s| s.is_definition() && s.is_global())
                .filter_map(|s| s.name().ok().map(str::to_string))
                .collect()
        };
        out.sort();
        out
    };

    let run_host = |sub_dir: &Path, expected: &str| {
        let host_bin = sub_dir.join("host");
        let host_out = clean_cmd()
            .args(["--edition=2024", "-O", "-Cprefer-dynamic", "-L"])
            .arg(sub_dir)
            .arg(&host_rs)
            .arg("-o")
            .arg(&host_bin)
            .output()
            .unwrap();
        assert!(host_out.status.success(), "host build failed:\n{}", String::from_utf8_lossy(&host_out.stderr));
        let run = Command::new(&host_bin)
            .env(lib_path_var, format!("{}:{target_libdir}", sub_dir.display()))
            .output()
            .unwrap();
        assert!(run.status.success(), "host run failed:\n{}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), expected);
    };

    // Build stock-LLVM `reg_state` and `reg` rlibs, plus Forge `forge_dep` rlib.
    let reg_state_rlib = dir.join("libreg_state.rlib");
    let reg_rlib = dir.join("libreg.rlib");
    let dep_rlib = dir.join("libforge_dep.rlib");

    let rs_out = clean_cmd()
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=reg_state"])
        .arg(&reg_state_rs)
        .arg("-o")
        .arg(&reg_state_rlib)
        .output()
        .unwrap();
    assert!(rs_out.status.success(), "reg_state failed:\n{}", String::from_utf8_lossy(&rs_out.stderr));

    let reg_out = clean_cmd()
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=reg"])
        .arg("--extern")
        .arg(format!("reg_state={}", reg_state_rlib.display()))
        .arg(&reg_rs)
        .arg("-o")
        .arg(&reg_rlib)
        .output()
        .unwrap();
    assert!(reg_out.status.success(), "reg failed:\n{}", String::from_utf8_lossy(&reg_out.stderr));
    assert!(!sidecar(&reg_rlib).is_file());

    let dep_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=rlib", "--crate-name=forge_dep"])
        .arg(&dep_rs)
        .arg("-o")
        .arg(&dep_rlib)
        .env("FORGE_LTO", "1")
        .output()
        .unwrap();
    assert!(dep_out.status.success(), "forge_dep failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));
    assert!(sidecar(&dep_rlib).is_file());

    // (a) Fallback path (no Forge deps): `#[used]` constructor in `reg` MUST run.
    let fb_dir = dir.join("fallback");
    std::fs::create_dir_all(&fb_dir).unwrap();
    let fb_dylib = fb_dir.join(format!("libctor_plugin.{ext}"));
    let fb_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=ctor_plugin"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("reg_state={}", reg_state_rlib.display()))
        .arg("--extern")
        .arg(format!("reg={}", reg_rlib.display()))
        .arg(&fallback_dylib_rs)
        .arg("-o")
        .arg(&fb_dylib)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*")
        .output()
        .unwrap();
    let fb_err = String::from_utf8_lossy(&fb_out.stderr);
    assert!(fb_out.status.success(), "fallback dylib failed:\n{fb_err}");
    assert!(!fb_err.contains("FORGE_DYLIB_EXPORTS: pattern"), "unexpected warning:\n{fb_err}");
    let fb_exported = read_exported_symbols(&fb_dylib);
    assert_eq!(fb_exported.len(), 2, "fallback exported: {fb_exported:?}");
    assert_eq!(fb_exported[0], "plugin_entry");
    assert!(fb_exported[1].starts_with("rust_metadata_ctor_plugin_"));
    run_host(&fb_dir, "registered=1 value=8");

    // (a2) Fallback path unmatched-pattern warning: `_plugin_entry` must warn once.
    let fb_warn_dylib = fb_dir.join(format!("libctor_plugin_warn.{ext}"));
    let fb_warn_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=ctor_plugin"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("reg_state={}", reg_state_rlib.display()))
        .arg("--extern")
        .arg(format!("reg={}", reg_rlib.display()))
        .arg(&fallback_dylib_rs)
        .arg("-o")
        .arg(&fb_warn_dylib)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "_plugin_entry,rust_metadata_*")
        .output()
        .unwrap();
    let fb_warn_err = String::from_utf8_lossy(&fb_warn_out.stderr);
    assert!(fb_warn_out.status.success(), "fallback warn build failed:\n{fb_warn_err}");
    assert_eq!(
        fb_warn_err.matches("FORGE_DYLIB_EXPORTS: pattern").count(),
        1,
        "expected exactly one unmatched-pattern warning on fallback path:\n{fb_warn_err}"
    );
    assert!(
        fb_warn_err.contains("FORGE_DYLIB_EXPORTS: pattern `_plugin_entry` matched no exported symbols"),
        "expected warning mentioning `_plugin_entry`:\n{fb_warn_err}"
    );
    assert!(
        fb_warn_err.contains("canonical symbol names without a Mach-O leading `_`"),
        "expected warning explaining no leading `_`:\n{fb_warn_err}"
    );

    // (b) Merged + opaque path (cache miss AND LTO cache hit, plus `FORGE_LTO_PRUNE=1`):
    // `forge_dep` is merged, `reg_state` + `reg` are opaque; `#[used]` constructor
    // MUST run and ONLY `plugin_entry` + `rust_metadata_*` are exported.
    let cache_dir = dir.join("lto-cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    for &(label, expect_hit, prune) in &[
        ("merged-miss", false, false),
        ("merged-hit", true, false),
        ("merged-prune", false, true),
    ] {
        let sub = dir.join(label);
        std::fs::create_dir_all(&sub).unwrap();
        let dylib_path = sub.join(format!("libctor_plugin.{ext}"));
        let mut cmd = clean_cmd();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=ctor_plugin"])
            .arg("-L")
            .arg(&dir)
            .arg("--extern")
            .arg(format!("forge_dep={}", dep_rlib.display()))
            .arg("--extern")
            .arg(format!("reg_state={}", reg_state_rlib.display()))
            .arg("--extern")
            .arg(format!("reg={}", reg_rlib.display()))
            .arg(&merged_dylib_rs)
            .arg("-o")
            .arg(&dylib_path)
            .env("FORGE_LTO", "1")
            .env("FORGE_DYLIB_LTO", "1")
            .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*")
            .env("FORGE_TIME", "1")
            .env_remove(forge_ir::time::LOG_ENV);
        if prune {
            cmd.env("FORGE_LTO_PRUNE", "1");
        } else {
            cmd.env("__FORGE_LTO_CACHE", &cache_dir)
                .env("__FORGE_LTO_CACHE_ID", "ctor-e2e-cache-v1");
        }
        let out = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{label} failed:\n{err}");
        if expect_hit {
            assert!(err.contains("whole program from the store"), "{label}: expected LTO cache hit:\n{err}");
        } else {
            assert!(err.contains("whole program of 2 crates"), "{label}: expected whole-program merge:\n{err}");
        }
        assert!(!err.contains("FORGE_DYLIB_EXPORTS: pattern"), "{label}: unexpected warning:\n{err}");
        let exported = read_exported_symbols(&dylib_path);
        assert_eq!(exported.len(), 2, "{label} exported: {exported:?}");
        assert_eq!(exported[0], "plugin_entry");
        assert!(exported[1].starts_with("rust_metadata_ctor_plugin_"));
        // dep_public_helper(7) = 7 * 3 + 11 = 32; registered = 1.
        run_host(&sub, "registered=1 value=32");
    }

    // (c) Split `-Zno-link` + `-Zlink-only` build with merged `forge_dep` + opaque `reg`:
    // verifies `.forge-linked-drop` survives `-Zno-link`, is applied and cleaned up
    // by `-Zlink-only`, `registered=1`, and unmatched-pattern warning fires once on
    // `-Zlink-only` (not `-Zno-link`).
    let split_dir = dir.join("split");
    std::fs::create_dir_all(&split_dir).unwrap();
    let nolink_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-O", "-Cprefer-dynamic", "--crate-type=dylib", "--crate-name=ctor_plugin", "-Zno-link"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("reg_state={}", reg_state_rlib.display()))
        .arg("--extern")
        .arg(format!("reg={}", reg_rlib.display()))
        .arg(&merged_dylib_rs)
        .arg("--out-dir")
        .arg(&split_dir)
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*,_split_typo")
        .output()
        .unwrap();
    let nolink_err = String::from_utf8_lossy(&nolink_out.stderr);
    assert!(nolink_out.status.success(), "split -Zno-link failed:\n{nolink_err}");
    assert!(
        !nolink_err.contains("FORGE_DYLIB_EXPORTS: pattern"),
        "-Zno-link should not emit unmatched-pattern warning before link:\n{nolink_err}"
    );
    let drop_sidecars_before: Vec<_> = std::fs::read_dir(&split_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".forge-linked-drop")))
        .collect();
    assert!(!drop_sidecars_before.is_empty(), "expected .forge-linked-drop sidecar after -Zno-link");
    let rlink_path = std::fs::read_dir(&split_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("rlink"))
        .expect("missing .rlink from -Zno-link");

    let split_dylib = split_dir.join(format!("libctor_plugin.{ext}"));
    let linkonly_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .arg("-Zlink-only")
        .arg(&rlink_path)
        .arg("-o")
        .arg(&split_dylib)
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "plugin_entry,rust_metadata_*,_split_typo")
        .output()
        .unwrap();
    let linkonly_err = String::from_utf8_lossy(&linkonly_out.stderr);
    assert!(linkonly_out.status.success(), "split -Zlink-only failed:\n{linkonly_err}");
    assert_eq!(
        linkonly_err.matches("FORGE_DYLIB_EXPORTS: pattern").count(),
        1,
        "expected exactly one unmatched-pattern warning on -Zlink-only:\n{linkonly_err}"
    );
    assert!(
        linkonly_err.contains("FORGE_DYLIB_EXPORTS: pattern `_split_typo` matched no exported symbols"),
        "expected warning naming `_split_typo`:\n{linkonly_err}"
    );
    let drop_sidecars_after: Vec<_> = std::fs::read_dir(&split_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".forge-linked-drop")))
        .collect();
    assert!(
        drop_sidecars_after.is_empty(),
        "expected .forge-linked-drop sidecar to be cleaned up after -Zlink-only: {drop_sidecars_after:?}"
    );
    let split_exported = read_exported_symbols(&split_dylib);
    assert_eq!(split_exported.len(), 2, "split exported: {split_exported:?}");
    assert_eq!(split_exported[0], "plugin_entry");
    assert!(split_exported[1].starts_with("rust_metadata_ctor_plugin_"));
    run_host(&split_dir, "registered=1 value=32");

    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end native Forge PGO test for an executable (`panic=unwind`):
/// 1. Compiles with `FORGE_PGO_GEN=<dir>`, runs training workload (and tests
///    `FORGE_PGO_GEN_OUT` runtime directory override), verifies `.fprof` counters.
/// 2. Recompiles with `FORGE_PGO_USE=<dir>`, verifies hot functions are placed in
///    `__text`/`.text` while cold functions are placed in `__text_cold`/`.text.unlikely`,
///    verifies cross-section calls (hot -> cold -> hot) AND `panic=unwind` + `catch_unwind`
///    across both hot and cold text sections.
#[cfg(unix)]
#[test]
fn native_pgo_executable_gen_use_cold_section_and_unwind_end_to_end() {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-pgo-exe-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let prof_dir = dir.join("prof");
    let override_dir = dir.join("prof_override");
    std::fs::create_dir_all(&dir).unwrap();

    let src_rs = dir.join("pgo_app.rs");
    std::fs::write(
        &src_rs,
        r#"
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn hot_callee(x: u64) -> u64 {
    let mut acc = x.wrapping_mul(3).wrapping_add(7);
    for i in 0..4u64 {
        acc = acc.wrapping_add(i * 5);
    }
    acc
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn hot_caller(n: u64) -> u64 {
    let mut sum = 0u64;
    for i in 0..n {
        sum = sum.wrapping_add(hot_callee(black_box(i)));
    }
    sum
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn cold_never_called(x: u64) -> u64 {
    // Calls back into a hot function to test cross-section cold -> hot calls too.
    hot_callee(x).wrapping_add(1000)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn cold_panic_helper(trigger: bool) -> u64 {
    let _guard = DropTracker(black_box(1));
    if trigger {
        panic!("cold_section_boom");
    }
    cold_never_called(5)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn hot_panic_helper(trigger: bool) -> u64 {
    let _guard = DropTracker(black_box(2));
    if trigger {
        panic!("hot_section_boom");
    }
    hot_callee(5)
}

struct DropTracker(u64);
impl Drop for DropTracker {
    #[inline(never)]
    fn drop(&mut self) {
        black_box(self.0);
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "train".to_string());
    match mode.as_str() {
        "train" => {
            let sum = hot_caller(black_box(200));
            let caught = catch_unwind(AssertUnwindSafe(|| hot_panic_helper(true))).is_err();
            println!("train sum={sum} hot_caught={caught}");
        }
        "cold" => {
            let v = cold_never_called(black_box(10));
            println!("cold val={v}");
        }
        "unwind_cold" => {
            let caught = catch_unwind(AssertUnwindSafe(|| cold_panic_helper(true))).is_err();
            println!("unwind_cold caught={caught}");
        }
        other => panic!("unknown mode {other}"),
    }
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    // 1. Build instrumented executable with `FORGE_PGO_GEN`.
    let gen_bin = dir.join("pgo_app_gen");
    let gen_out = clean_cmd()
        .arg(&src_rs)
        .args(["--edition=2024", "-O", "-C", "panic=unwind", "-o"])
        .arg(&gen_bin)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_GEN", &prof_dir)
        .env("FORGE_TIME", "1")
        .env_remove(forge_ir::time::LOG_ENV)
        .output()
        .unwrap();
    assert!(
        gen_out.status.success(),
        "FORGE_PGO_GEN build failed:\n{}",
        String::from_utf8_lossy(&gen_out.stderr)
    );

    // 2. Run training workload; verify output and `.fprof` generation.
    let train_run = Command::new(&gen_bin).arg("train").output().unwrap();
    assert!(
        train_run.status.success(),
        "instrumented train run failed:\n{}",
        String::from_utf8_lossy(&train_run.stderr)
    );
    let train_stdout = String::from_utf8_lossy(&train_run.stdout).trim().to_string();
    assert!(train_stdout.contains("hot_caught=true"), "unexpected train stdout: {train_stdout}");

    let profile = ir::pgo::PgoProfile::load(&prof_dir).expect("load generated .fprof directory");
    assert!(profile.files_loaded() >= 1, "expected at least one .fprof file in {}", prof_dir.display());
    assert_eq!(profile.files_ignored(), 0);
    let find_entry = |name: &str| {
        profile
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("missing `{name}` in profile"))
    };
    assert!(find_entry("hot_caller").counters.iter().any(|&c| c > 0), "hot_caller must have non-zero counts");
    assert!(find_entry("hot_callee").counters.iter().any(|&c| c >= 200), "hot_callee must have >= 200 counts");
    assert!(find_entry("cold_never_called").counters.iter().all(|&c| c == 0), "cold_never_called must be 0");
    assert!(find_entry("cold_panic_helper").counters.iter().all(|&c| c == 0), "cold_panic_helper must be 0");

    // 2b. Verify `FORGE_PGO_GEN_OUT` runtime directory override writes into override_dir.
    let ov_run = Command::new(&gen_bin)
        .arg("train")
        .env("FORGE_PGO_GEN_OUT", &override_dir)
        .output()
        .unwrap();
    assert!(ov_run.status.success());
    let ov_profile = ir::pgo::PgoProfile::load(&override_dir).expect("load override .fprof directory");
    assert!(ov_profile.files_loaded() >= 1);

    // 3. Recompile with `FORGE_PGO_USE` (keeping object via `-C save-temps` to inspect sections on both Mach-O & ELF).
    let use_dir = dir.join("use_build");
    std::fs::create_dir_all(&use_dir).unwrap();
    let use_bin = use_dir.join("pgo_app_use");
    let use_out = clean_cmd()
        .arg(&src_rs)
        .args(["--edition=2024", "-O", "-C", "panic=unwind", "-C", "save-temps", "-o"])
        .arg(&use_bin)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_USE", &prof_dir)
        .env("FORGE_TIME", "1")
        .env_remove(forge_ir::time::LOG_ENV)
        .output()
        .unwrap();
    let use_err = String::from_utf8_lossy(&use_out.stderr);
    assert!(use_out.status.success(), "FORGE_PGO_USE build failed:\n{use_err}");
    assert!(use_err.contains("[forge] pgo: matched"), "expected FORGE_TIME PGO summary, got:\n{use_err}");

    // 4. Verify runtime output across hot path, cross-section cold path, AND panic=unwind through cold section!
    let run_mode = |mode: &str| {
        let out = Command::new(&use_bin).arg(mode).output().unwrap();
        assert!(out.status.success(), "PGO binary failed in mode `{mode}`:\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    assert_eq!(run_mode("train"), train_stdout);
    let cold_out = run_mode("cold");
    assert!(cold_out.starts_with("cold val="), "unexpected cold output: {cold_out}");
    assert_eq!(run_mode("unwind_cold"), "unwind_cold caught=true");

    // 5. Inspect emitted object/binary via `object` crate to confirm hot/cold section separation.
    let inspect_paths: Vec<PathBuf> = if cfg!(target_os = "macos") {
        vec![use_bin.clone()]
    } else {
        let mut objs: Vec<PathBuf> = std::fs::read_dir(&use_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "o"))
            .collect();
        objs.sort();
        assert!(!objs.is_empty(), "expected at least one saved .o file in {}", use_dir.display());
        objs
    };
    let inspect_blobs: Vec<(PathBuf, Vec<u8>)> =
        inspect_paths.into_iter().map(|p| { let b = std::fs::read(&p).unwrap(); (p, b) }).collect();
    let sym_sec = |name: &str| -> String {
        if cfg!(target_os = "macos") {
            use object::macho::{MachHeader64, N_SECT, N_STAB, N_TYPE};
            use object::read::macho::{MachHeader as _, Nlist as _, Section as _, Segment as _};
            let (inspect_path, bin_bytes) = &inspect_blobs[0];
            let header = MachHeader64::<object::Endianness>::parse(bin_bytes.as_slice(), 0).unwrap();
            let endian = header.endian().unwrap();
            let mut cmds = header.load_commands(endian, bin_bytes.as_slice(), 0).unwrap();
            let mut sections: Vec<String> = Vec::new();
            let mut found_sect: Option<usize> = None;
            let target = format!("_{name}");
            while let Some(cmd) = cmds.next().unwrap() {
                if let Some((seg, data)) = cmd.segment_64().unwrap() {
                    if seg.nsects(endian) > 0 {
                        for sec in seg.sections(endian, data).unwrap() {
                            sections.push(String::from_utf8_lossy(sec.name()).to_string());
                        }
                    }
                } else if let Some(symtab) = cmd.symtab().unwrap() {
                    let table = symtab
                        .symbols::<MachHeader64<object::Endianness>, _>(endian, bin_bytes.as_slice())
                        .unwrap();
                    for nlist in table.iter() {
                        if nlist.n_type() & N_STAB == 0
                            && (nlist.n_type() & N_TYPE) == N_SECT
                            && nlist.name(endian, table.strings()).ok() == Some(target.as_bytes())
                        {
                            found_sect = Some(nlist.n_sect() as usize);
                        }
                    }
                }
            }
            let idx = found_sect.unwrap_or_else(|| panic!("missing symbol `{target}` in {}", inspect_path.display()));
            sections[idx - 1].clone()
        } else {
            for (_, bin_bytes) in &inspect_blobs {
                let obj = object::File::parse(bin_bytes.as_slice()).unwrap();
                if let Some(sym) = obj.symbols().find(|s| s.name() == Ok(name) && s.section_index().is_some()) {
                    return obj.section_by_index(sym.section_index().unwrap()).unwrap().name().unwrap().to_string();
                }
            }
            panic!(
                "missing symbol `{name}` across {:?}",
                inspect_blobs.iter().map(|(p, _)| p.display().to_string()).collect::<Vec<_>>()
            );
        }
    };
    let hot_caller_sec = sym_sec("hot_caller");
    let hot_callee_sec = sym_sec("hot_callee");
    let cold_fn_sec = sym_sec("cold_never_called");
    let cold_panic_sec = sym_sec("cold_panic_helper");
    if cfg!(target_os = "macos") {
        assert_eq!(hot_caller_sec, "__text", "hot_caller in unexpected section `{hot_caller_sec}`");
        assert_eq!(hot_callee_sec, "__text", "hot_callee in unexpected section `{hot_callee_sec}`");
        assert_eq!(cold_fn_sec, "__text_cold", "cold_never_called should be in `__text_cold`");
        assert_eq!(cold_panic_sec, "__text_cold", "cold_panic_helper should be in `__text_cold`");
    } else {
        assert!(
            hot_caller_sec.starts_with(".text") && !hot_caller_sec.starts_with(".text.unlikely"),
            "hot_caller in unexpected section `{hot_caller_sec}`"
        );
        assert!(
            hot_callee_sec.starts_with(".text") && !hot_callee_sec.starts_with(".text.unlikely"),
            "hot_callee in unexpected section `{hot_callee_sec}`"
        );
        assert_eq!(
            cold_fn_sec, ".text.unlikely.cold_never_called",
            "cold_never_called should be in its own `.text.unlikely.<name>` section"
        );
        assert_eq!(
            cold_panic_sec, ".text.unlikely.cold_panic_helper",
            "cold_panic_helper should be in its own `.text.unlikely.<name>` section"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end native Forge PGO test for a Rust `dylib` built with
/// `FORGE_LTO=1` + `FORGE_DYLIB_LTO=1` + `FORGE_DYLIB_EXPORTS=...`:
/// verifies `.fprof` is flushed cleanly when the host exits, and that rebuilding
/// with `FORGE_PGO_USE` separates hot vs cold functions cleanly across sections.
#[cfg(unix)]
#[test]
fn native_pgo_rust_dylib_lto_gen_and_use_end_to_end() {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-pgo-dylib-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let prof_dir = dir.join("prof");
    let gen_dir = dir.join("gen");
    let use_dir = dir.join("use");
    std::fs::create_dir_all(&gen_dir).unwrap();
    std::fs::create_dir_all(&use_dir).unwrap();

    let dep_rs = dir.join("pgo_dep.rs");
    let dylib_rs = dir.join("pgo_plugin.rs");
    let host_rs = dir.join("host.rs");

    std::fs::write(
        &dep_rs,
        r#"
#[inline(never)]
pub fn dep_hot_work(x: u64) -> u64 {
    let mut v = x;
    for i in 0..8u64 {
        v = v.wrapping_mul(3).wrapping_add(i + 1);
    }
    v
}

#[inline(never)]
pub fn dep_cold_work(x: u64) -> u64 {
    x.wrapping_mul(0x1234_5678).wrapping_add(99)
}
"#,
    )
    .unwrap();

    std::fs::write(
        &dylib_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn pgo_plugin_entry(mode: u64, x: u64) -> u64 {
    if mode == 0 {
        let mut acc = 0u64;
        for i in 0..64u64 {
            acc = acc.wrapping_add(pgo_dep::dep_hot_work(x.wrapping_add(i)));
        }
        acc
    } else {
        pgo_dep::dep_cold_work(x)
    }
}
"#,
    )
    .unwrap();

    std::fs::write(
        &host_rs,
        r#"
#[link(name = "pgo_plugin", kind = "dylib")]
unsafe extern "C" {
    fn pgo_plugin_entry(mode: u64, x: u64) -> u64;
}

fn main() {
    let mode: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let v = unsafe { pgo_plugin_entry(mode, 11) };
    println!("dylib_res={v}");
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    // 1. Build dependency rlib (with `.forge-lto` sidecar).
    let dep_rlib = dir.join("libpgo_dep.rlib");
    let dep_out = clean_cmd()
        .arg(&dep_rs)
        .args(["--edition=2024", "--crate-name", "pgo_dep", "--crate-type", "rlib", "-O", "-C", "prefer-dynamic", "-o"])
        .arg(&dep_rlib)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_LTO", "1")
        .output()
        .unwrap();
    assert!(dep_out.status.success(), "dep rlib failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));

    // 2. Build instrumented dylib with `FORGE_LTO=1` + `FORGE_DYLIB_LTO=1` + `FORGE_DYLIB_EXPORTS` + `FORGE_PGO_GEN`.
    let gen_dylib = gen_dir.join(format!("libpgo_plugin.{ext}"));
    let gen_dylib_out = clean_cmd()
        .arg(&dylib_rs)
        .args(["--edition=2024", "--crate-name", "pgo_plugin", "--crate-type", "dylib", "-O", "-C", "prefer-dynamic", "--extern"])
        .arg(format!("pgo_dep={}", dep_rlib.display()))
        .arg("-o")
        .arg(&gen_dylib)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "pgo_plugin_entry,rust_metadata_*")
        .env("FORGE_PGO_GEN", &prof_dir)
        .output()
        .unwrap();
    assert!(gen_dylib_out.status.success(), "gen dylib failed:\n{}", String::from_utf8_lossy(&gen_dylib_out.stderr));

    // 3. Build host binary against gen_dylib and run training workload (mode 0).
    let lib_path_var = if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" };
    let libdir_out = clean_cmd().args(["--print", "target-libdir"]).output().unwrap();
    assert!(libdir_out.status.success());
    let target_libdir = String::from_utf8_lossy(&libdir_out.stdout).trim().to_string();
    let run_host_in = |lib_dir: &Path, mode: &str| -> String {
        let host_bin = lib_dir.join("host");
        let build = clean_cmd()
            .arg(&host_rs)
            .args(["--edition=2024", "-C", "prefer-dynamic", "-L"])
            .arg(lib_dir)
            .arg("-o")
            .arg(&host_bin)
            .output()
            .unwrap();
        assert!(build.status.success(), "host build failed:\n{}", String::from_utf8_lossy(&build.stderr));
        let mut run = Command::new(&host_bin);
        run.arg(mode);
        run.env(lib_path_var, format!("{}:{target_libdir}", lib_dir.display()));
        let out = run.output().unwrap();
        assert!(out.status.success(), "host run failed:\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    let train_out = run_host_in(&gen_dir, "0");
    assert!(train_out.starts_with("dylib_res="), "unexpected host output: {train_out}");

    // Verify `.fprof` was flushed on host exit!
    let profile = ir::pgo::PgoProfile::load(&prof_dir).expect("load dylib .fprof directory");
    assert!(profile.files_loaded() >= 1, "dylib must flush .fprof on host exit");
    assert!(
        profile.iter().any(|f| f.name == "pgo_plugin_entry" && f.counters.iter().any(|&c| c > 0)),
        "pgo_plugin_entry must have non-zero profile counts"
    );
    assert!(
        profile.iter().any(|f| f.name.contains("dep_hot_work") && f.counters.iter().any(|&c| c > 0)),
        "dep_hot_work must have non-zero profile counts"
    );
    assert!(
        profile.iter().any(|f| f.name.contains("dep_cold_work") && f.counters.iter().all(|&c| c == 0)),
        "dep_cold_work must have zero profile counts"
    );

    // 4. Rebuild dylib with `FORGE_PGO_USE`.
    let use_dylib = use_dir.join(format!("libpgo_plugin.{ext}"));
    let use_dylib_out = clean_cmd()
        .arg(&dylib_rs)
        .args(["--edition=2024", "--crate-name", "pgo_plugin", "--crate-type", "dylib", "-O", "-C", "prefer-dynamic", "-C", "save-temps", "--extern"])
        .arg(format!("pgo_dep={}", dep_rlib.display()))
        .arg("-o")
        .arg(&use_dylib)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_LTO", "1")
        .env("FORGE_DYLIB_LTO", "1")
        .env("FORGE_DYLIB_EXPORTS", "pgo_plugin_entry,rust_metadata_*")
        .env("FORGE_PGO_USE", &prof_dir)
        .env("FORGE_TIME", "1")
        .env_remove(forge_ir::time::LOG_ENV)
        .output()
        .unwrap();
    let use_err = String::from_utf8_lossy(&use_dylib_out.stderr);
    assert!(use_dylib_out.status.success(), "PGO-use dylib build failed:\n{use_err}");
    assert!(use_err.contains("[forge] pgo: matched"), "expected FORGE_TIME PGO summary, got:\n{use_err}");

    // Verify identical output on hot path AND working cold path on PGO-optimized dylib!
    assert_eq!(run_host_in(&use_dir, "0"), train_out);
    let cold_out = run_host_in(&use_dir, "1");
    assert_eq!(cold_out, format!("dylib_res={}", 11u64.wrapping_mul(0x1234_5678).wrapping_add(99)));

    // Verify hot/cold section separation in the PGO-optimized dylib/object.
    let inspect_path = if cfg!(target_os = "macos") {
        use_dylib.clone()
    } else {
        std::fs::read_dir(&use_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.extension().is_some_and(|e| e == "o")
                    && std::fs::read(p)
                        .ok()
                        .and_then(|b| {
                            let obj = object::File::parse(&*b).ok()?;
                            Some(obj.symbols().any(|s| s.name() == Ok("pgo_plugin_entry") && s.section_index().is_some()))
                        })
                        .unwrap_or(false)
            })
            .expect("expected saved .o file containing `pgo_plugin_entry`")
    };
    let dylib_bytes = std::fs::read(&inspect_path).unwrap();
    let cold_sec_name = if cfg!(target_os = "macos") { "__text_cold" } else { ".text.unlikely" };
    if cfg!(target_os = "macos") {
        use object::macho::{MachHeader64, N_SECT, N_STAB, N_TYPE};
        use object::read::macho::{MachHeader as _, Nlist as _, Section as _, Segment as _};
        let header = MachHeader64::<object::Endianness>::parse(dylib_bytes.as_slice(), 0).unwrap();
        let endian = header.endian().unwrap();
        let mut cmds = header.load_commands(endian, dylib_bytes.as_slice(), 0).unwrap();
        let mut sections: Vec<(String, u64)> = Vec::new();
        let mut entry_sect: Option<usize> = None;
        while let Some(cmd) = cmds.next().unwrap() {
            if let Some((seg, data)) = cmd.segment_64().unwrap() {
                if seg.nsects(endian) > 0 {
                    for sec in seg.sections(endian, data).unwrap() {
                        sections.push((String::from_utf8_lossy(sec.name()).to_string(), sec.size(endian)));
                    }
                }
            } else if let Some(symtab) = cmd.symtab().unwrap() {
                let table = symtab
                    .symbols::<MachHeader64<object::Endianness>, _>(endian, dylib_bytes.as_slice())
                    .unwrap();
                for nlist in table.iter() {
                    if nlist.n_type() & N_STAB == 0
                        && (nlist.n_type() & N_TYPE) == N_SECT
                        && nlist.name(endian, table.strings()).ok() == Some(b"_pgo_plugin_entry")
                    {
                        entry_sect = Some(nlist.n_sect() as usize);
                    }
                }
            }
        }
        let cold_size = sections
            .iter()
            .find(|(name, _)| name == cold_sec_name)
            .map(|(_, sz)| *sz)
            .unwrap_or_else(|| panic!("expected `{cold_sec_name}` section in {}, found {sections:?}", inspect_path.display()));
        assert!(cold_size > 0, "`{cold_sec_name}` must be non-empty");
        let entry_sec = &sections[entry_sect.expect("missing `_pgo_plugin_entry`") - 1].0;
        assert_eq!(entry_sec, "__text", "hot export `pgo_plugin_entry` should be in `__text`, got `{entry_sec}`");
    } else {
        let obj = object::File::parse(&*dylib_bytes).unwrap();
        let cold_secs: Vec<_> = obj
            .sections()
            .filter(|s| s.name().is_ok_and(|n| n.starts_with(".text.unlikely.")))
            .collect();
        assert!(!cold_secs.is_empty(), "expected `.text.unlikely.*` section(s) in {}", inspect_path.display());
        assert!(
            cold_secs.iter().all(|s| !s.data().unwrap().is_empty()),
            "every `.text.unlikely.*` section must be non-empty"
        );
        let entry_sym = obj.symbols().find(|s| s.name() == Ok("pgo_plugin_entry") && s.section_index().is_some()).unwrap();
        let entry_sec = obj.section_by_index(entry_sym.section_index().unwrap()).unwrap().name().unwrap();
        assert!(
            entry_sec.starts_with(".text") && !entry_sec.starts_with(".text.unlikely."),
            "hot export `pgo_plugin_entry` should remain in hot text section, got `{entry_sec}`"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies multi-crate (`rlib` + `bin`, without LTO) PGO instrumentation under
/// `FORGE_PGO_GEN=<dir>` writes distinct `.fprof` files for BOTH crates without
/// clobbering, rejects explicit `.fprof` file paths and existing regular files
/// for `FORGE_PGO_GEN`, and allows `FORGE_PGO_USE` to consume either a directory
/// or a single `.fprof` file.
#[cfg(unix)]
#[test]
fn native_pgo_multicrate_rlib_and_bin_directory_mode_end_to_end() {
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-pgo-multicrate-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prof_dir = dir.join("prof");

    let lib_rs = dir.join("pgo_lib.rs");
    let bin_rs = dir.join("pgo_bin.rs");
    std::fs::write(
        &lib_rs,
        r#"
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn lib_hot_fn(x: u64) -> u64 {
    x.wrapping_mul(5).wrapping_add(11)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn lib_cold_fn(x: u64) -> u64 {
    x.wrapping_mul(97).wrapping_add(3)
}
"#,
    )
    .unwrap();
    std::fs::write(
        &bin_rs,
        r#"
use std::hint::black_box;

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn bin_hot_fn(n: u64) -> u64 {
    let mut sum = 0u64;
    for i in 0..n {
        sum = sum.wrapping_add(pgo_lib::lib_hot_fn(black_box(i)));
    }
    sum
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn bin_cold_fn(x: u64) -> u64 {
    pgo_lib::lib_cold_fn(x).wrapping_add(1)
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("cold") {
        println!("cold={}", bin_cold_fn(black_box(7)));
    } else {
        println!("hot={}", bin_hot_fn(black_box(50)));
    }
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    // 1. Compile-time rejection of `.fprof` file path and existing regular file for `FORGE_PGO_GEN`.
    let bad_fprof = dir.join("single.fprof");
    let bad_fprof_out = clean_cmd()
        .arg(&lib_rs)
        .args(["--edition=2024", "--crate-name", "pgo_lib", "--crate-type", "rlib", "-O", "-o"])
        .arg(dir.join("libbad1.rlib"))
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_GEN", &bad_fprof)
        .output()
        .unwrap();
    assert!(!bad_fprof_out.status.success(), "FORGE_PGO_GEN=<file>.fprof must fail at compile time");
    let bad_fprof_err = String::from_utf8_lossy(&bad_fprof_out.stderr);
    assert!(bad_fprof_err.contains("output directory"), "expected clear error, got:\n{bad_fprof_err}");

    let existing_regular = dir.join("not_a_dir");
    std::fs::write(&existing_regular, b"x").unwrap();
    let bad_file_out = clean_cmd()
        .arg(&lib_rs)
        .args(["--edition=2024", "--crate-name", "pgo_lib", "--crate-type", "rlib", "-O", "-o"])
        .arg(dir.join("libbad2.rlib"))
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_GEN", &existing_regular)
        .output()
        .unwrap();
    assert!(!bad_file_out.status.success(), "FORGE_PGO_GEN=<existing regular file> must fail at compile time");
    let bad_file_err = String::from_utf8_lossy(&bad_file_out.stderr);
    assert!(bad_file_err.contains("output directory"), "expected clear error, got:\n{bad_file_err}");

    // 2. Build BOTH `pgo_lib` (rlib) and `pgo_bin` (bin) separately under `FORGE_PGO_GEN=<dir>`.
    let gen_rlib = dir.join("libpgo_lib_gen.rlib");
    let lib_out = clean_cmd()
        .arg(&lib_rs)
        .args(["--edition=2024", "--crate-name", "pgo_lib", "--crate-type", "rlib", "-O", "-o"])
        .arg(&gen_rlib)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_GEN", &prof_dir)
        .output()
        .unwrap();
    assert!(lib_out.status.success(), "lib gen failed:\n{}", String::from_utf8_lossy(&lib_out.stderr));

    let gen_bin = dir.join("pgo_bin_gen");
    let bin_out = clean_cmd()
        .arg(&bin_rs)
        .args(["--edition=2024", "--crate-name", "pgo_bin", "-O", "--extern"])
        .arg(format!("pgo_lib={}", gen_rlib.display()))
        .arg("-o")
        .arg(&gen_bin)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_GEN", &prof_dir)
        .output()
        .unwrap();
    assert!(bin_out.status.success(), "bin gen failed:\n{}", String::from_utf8_lossy(&bin_out.stderr));

    // 3. Run the instrumented binary and verify BOTH crates flushed distinct `.fprof` files.
    let run = Command::new(&gen_bin).output().unwrap();
    assert!(run.status.success(), "instrumented bin failed:\n{}", String::from_utf8_lossy(&run.stderr));
    let expected_stdout = String::from_utf8_lossy(&run.stdout).trim().to_string();
    assert!(expected_stdout.starts_with("hot="), "unexpected stdout: {expected_stdout}");

    let profile = ir::pgo::PgoProfile::load(&prof_dir).expect("load multi-crate .fprof directory");
    assert!(
        profile.files_loaded() >= 2,
        "expected >= 2 .fprof files (one per crate), got {}",
        profile.files_loaded()
    );
    assert_eq!(profile.files_ignored(), 0);
    let find_fn = |name: &str| {
        profile
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("missing `{name}` in merged multi-crate profile"))
    };
    assert!(find_fn("lib_hot_fn").counters.iter().any(|&c| c >= 50), "lib_hot_fn missing hot counts");
    assert!(find_fn("lib_cold_fn").counters.iter().all(|&c| c == 0), "lib_cold_fn should have 0 counts");
    assert!(find_fn("bin_hot_fn").counters.iter().any(|&c| c > 0), "bin_hot_fn missing hot counts");
    assert!(find_fn("bin_cold_fn").counters.iter().all(|&c| c == 0), "bin_cold_fn should have 0 counts");

    // 4. Verify `FORGE_PGO_USE` still accepts a single `.fprof` file as well as a directory.
    let single_fprof = dir.join("merged_single.fprof");
    std::fs::write(&single_fprof, profile.write_bytes()).unwrap();
    let use_rlib = dir.join("libpgo_lib_use.rlib");
    let use_lib = clean_cmd()
        .arg(&lib_rs)
        .args(["--edition=2024", "--crate-name", "pgo_lib", "--crate-type", "rlib", "-O", "-o"])
        .arg(&use_rlib)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_USE", &single_fprof)
        .output()
        .unwrap();
    assert!(use_lib.status.success(), "FORGE_PGO_USE=<single.fprof> failed:\n{}", String::from_utf8_lossy(&use_lib.stderr));

    let use_bin = dir.join("pgo_bin_use");
    let use_bin_out = clean_cmd()
        .arg(&bin_rs)
        .args(["--edition=2024", "--crate-name", "pgo_bin", "-O", "--extern"])
        .arg(format!("pgo_lib={}", use_rlib.display()))
        .arg("-o")
        .arg(&use_bin)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_USE", &prof_dir)
        .output()
        .unwrap();
    assert!(use_bin_out.status.success(), "FORGE_PGO_USE=<dir> failed:\n{}", String::from_utf8_lossy(&use_bin_out.stderr));

    let run_use = Command::new(&use_bin).output().unwrap();
    assert!(run_use.status.success());
    assert_eq!(String::from_utf8_lossy(&run_use.stdout).trim(), expected_stdout);

    let _ = std::fs::remove_dir_all(&dir);
}

/// End-to-end B3+B4 native Forge PGO test:
/// Verifies intra-function cold-region outlining (`*.cold.*` placed in `__text_cold` /
/// `.text.unlikely.*`), hot-case switch peeling, and `panic=unwind` + `catch_unwind`
/// through an outlined `*.cold.*` region with Drop guards in the hot caller frame.
#[cfg(unix)]
#[test]
fn native_pgo_b3_b4_intra_fn_split_switch_peel_and_unwind_end_to_end() {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-pgo-b3b4-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let prof_dir = dir.join("prof");
    let use_dir = dir.join("use");
    std::fs::create_dir_all(&use_dir).unwrap();

    let src_rs = dir.join("pgo_b3b4.rs");
    std::fs::write(
        &src_rs,
        r#"
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};

static DROPS: AtomicU64 = AtomicU64::new(0);

struct DropGuard(u64);
impl Drop for DropGuard {
    #[inline(never)]
    fn drop(&mut self) {
        DROPS.fetch_add(self.0, Ordering::Relaxed);
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn hot_with_cold_split(x: u64, mode: u32) -> u64 {
    let _g = DropGuard(1);
    if mode == 99 {
        // Large cold region that never runs during training, including an unwinding panic.
        let mut v = x.wrapping_mul(0x9e37_79b9);
        v = v.wrapping_add(17) ^ (v >> 7);
        v = v.wrapping_mul(0xbf58_476d) ^ (v >> 13);
        v = v.wrapping_add(x.rotate_left(9));
        v = v.wrapping_mul(0x94d0_49bb) ^ (v >> 11);
        v = v.wrapping_add(black_box(v));
        if x & 1 == 1 {
            panic!("outlined_cold_boom_{v}");
        }
        return v.wrapping_add(12345);
    }
    // 6-arm switch where case 3 dominates (>80%).
    match mode {
        0 => x.wrapping_add(11),
        1 => x.wrapping_mul(3).wrapping_add(7),
        2 => x.wrapping_sub(5),
        3 => x.wrapping_mul(5).wrapping_add(1),
        4 => x ^ 0x55aa,
        5 => x.rotate_left(3),
        _ => x.wrapping_add(99),
    }
}

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "train".to_string());
    match cmd.as_str() {
        "train" => {
            let mut sum = 0u64;
            for i in 0..400u64 {
                let mode = if i % 10 < 8 { 3 } else { (i % 6) as u32 };
                sum = sum.wrapping_add(hot_with_cold_split(black_box(i), black_box(mode)));
            }
            println!("train={sum}");
        }
        "cold_ret" => {
            let mut found = 0u64;
            for x in 0..32u64 {
                if let Ok(v) = catch_unwind(AssertUnwindSafe(|| hot_with_cold_split(black_box(x), black_box(99)))) {
                    found = v;
                    break;
                }
            }
            println!("cold_ret={found} drops={}", DROPS.load(Ordering::Relaxed));
        }
        "cold_panic" => {
            let mut caught = false;
            for x in 0..32u64 {
                if catch_unwind(AssertUnwindSafe(|| hot_with_cold_split(black_box(x), black_box(99)))).is_err() {
                    caught = true;
                    break;
                }
            }
            println!("cold_panic={caught} drops={}", DROPS.load(Ordering::Relaxed));
        }
        other => panic!("unknown cmd {other}"),
    }
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    let gen_bin = dir.join("b3b4_gen");
    let gen_out = clean_cmd()
        .arg(&src_rs)
        .args(["--edition=2024", "-O", "-C", "panic=unwind", "-o"])
        .arg(&gen_bin)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_GEN", &prof_dir)
        .output()
        .unwrap();
    assert!(gen_out.status.success(), "gen failed:\n{}", String::from_utf8_lossy(&gen_out.stderr));

    let run = |bin: &Path, arg: &str| -> String {
        let out = Command::new(bin).arg(arg).output().unwrap();
        assert!(out.status.success(), "{arg} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let expected_train = run(&gen_bin, "train");
    let expected_cold_ret = run(&gen_bin, "cold_ret");
    let expected_cold_panic = run(&gen_bin, "cold_panic");
    assert!(expected_cold_panic.starts_with("cold_panic=true drops="), "{expected_cold_panic}");
    // Remove profiles generated by cold runs; re-train cleanly with ONLY hot path!
    let _ = std::fs::remove_dir_all(&prof_dir);
    assert_eq!(run(&gen_bin, "train"), expected_train);

    let use_bin = use_dir.join("b3b4_use");
    let use_out = clean_cmd()
        .arg(&src_rs)
        .args(["--edition=2024", "-O", "-C", "panic=unwind", "-C", "save-temps", "-o"])
        .arg(&use_bin)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .env("FORGE_PGO_USE", &prof_dir)
        .env("FORGE_TIME", "1")
        .env_remove(forge_ir::time::LOG_ENV)
        .output()
        .unwrap();
    let use_err = String::from_utf8_lossy(&use_out.stderr);
    assert!(use_out.status.success(), "use failed:\n{use_err}");
    assert!(use_err.contains("[forge] pgo: matched"), "expected pgo summary:\n{use_err}");

    // Verify exact runtime results on hot, cold return, AND cold panic unwind with DropGuard!
    assert_eq!(run(&use_bin, "train"), expected_train);
    assert_eq!(run(&use_bin, "cold_ret"), expected_cold_ret);
    assert_eq!(run(&use_bin, "cold_panic"), expected_cold_panic);

    // Inspect saved object(s) to confirm `hot_with_cold_split.cold.*` was emitted into the cold text section!
    let objs: Vec<PathBuf> = std::fs::read_dir(&use_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "o"))
        .collect();
    assert!(!objs.is_empty(), "expected saved .o files");
    let mut found_cold_split = false;
    for p in &objs {
        let bytes = std::fs::read(p).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        for sym in obj.symbols() {
            let Ok(name) = sym.name() else { continue };
            let Some(sec_idx) = sym.section_index() else { continue };
            if name.contains("hot_with_cold_split.cold.") {
                let sec = obj.section_by_index(sec_idx).unwrap().name().unwrap();
                if cfg!(target_os = "macos") {
                    assert_eq!(sec, "__text_cold", "{name} should be in __text_cold, got {sec}");
                } else {
                    assert!(sec.starts_with(".text.unlikely."), "{name} should be in .text.unlikely.*, got {sec}");
                }
                found_cold_split = true;
            }
        }
    }
    assert!(found_cold_split, "expected outlined `hot_with_cold_split.cold.*` symbol in cold section");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
fn make_test_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        assert!(name.len() <= 16, "test archive helper expects short member name: {name}");
        out.extend_from_slice(format!("{name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", 0, 0, 0, 644, data.len()).as_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 != 0 {
            out.push(b'\n');
        }
    }
    out
}

#[test]
fn generated_helper_allows_only_local_debug_relocations() {
    use object::{Architecture, BinaryFormat, ComdatKind, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf, write};
    let mut obj = write::Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let name = "__forge_asm_x86_test";
    let text = obj.add_section(Vec::new(), format!(".text.{name}").into_bytes(), SectionKind::Text);
    obj.section_mut(text).flags = object::SectionFlags::Elf {
        sh_flags: u64::from(elf::SHF_GROUP | elf::SHF_ALLOC | elf::SHF_EXECINSTR),
    };
    obj.append_section_data(text, &[0; 8], 1);
    let symbol = obj.add_symbol(write::Symbol {
        name: name.as_bytes().to_vec(),
        value: 0,
        size: 8,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: true,
        section: write::SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    obj.add_comdat(write::Comdat { kind: ComdatKind::Any, symbol, sections: vec![text] });
    let info = obj.add_section(Vec::new(), b".debug_info".to_vec(), SectionKind::Debug);
    let line = obj.add_section(Vec::new(), b".debug_line".to_vec(), SectionKind::Debug);
    obj.append_section_data(info, &[0; 16], 1);
    obj.append_section_data(line, &[0; 8], 1);
    let reloc = |offset, symbol| write::Relocation {
        offset, symbol, addend: 0, flags: RelocationFlags::Elf { r_type: elf::R_X86_64_64 },
    };
    let line_sym = obj.section_symbol(line);
    let text_sym = obj.section_symbol(text);
    obj.add_relocation(info, reloc(0, line_sym)).unwrap();
    obj.add_relocation(info, reloc(8, text_sym)).unwrap();
    assert!(self_contained_helpers(&obj.write().unwrap()));
    // The reverse direction would make code depend on a discarded section.
    obj.add_relocation(text, reloc(0, line_sym)).unwrap();
    assert!(!self_contained_helpers(&obj.write().unwrap()));
}

#[test]
fn scan_opaque_rlib_refs_extracts_external_refs_across_formats() {
    use object::{Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope, write};

    // Round-trip check for canonicalization vs assembler spelling.
    for darwin in [false, true] {
        for raw in ["_ZN4dep1fE", "__ZN4dep1fE", "_plain", "raw_no_underscore"] {
            let canon = object_symbol_to_canonical(raw, darwin);
            assert_eq!(crate::asm_symbol_name(&canon, darwin), raw, "darwin={darwin} raw={raw}");
        }
    }
    assert_eq!(object_symbol_to_canonical("__ZN4dep1fE", true), "_ZN4dep1fE");
    assert_eq!(object_symbol_to_canonical("_plain", true), "plain");
    assert_eq!(object_symbol_to_canonical("raw_no_underscore", true), "\x01raw_no_underscore");
    assert_eq!(object_symbol_to_canonical("_ZN4dep1fE", false), "_ZN4dep1fE");

    let dir = std::env::temp_dir().join(format!("forge-opaque-scan-formats-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for (format, arch, darwin) in [
        (BinaryFormat::Elf, Architecture::X86_64, false),
        (BinaryFormat::MachO, Architecture::Aarch64, true),
        (BinaryFormat::Coff, Architecture::X86_64, false),
    ] {
        let sym = |name: &str| crate::asm_symbol_name(name, darwin).into_bytes();

        let mut obj1 = write::Object::new(format, arch, Endianness::Little);
        obj1.set_mangling(write::Mangling::None);
        let text1 = obj1.section_id(write::StandardSection::Text);
        obj1.append_section_data(text1, &[0; 32], 4);
        // Strong definition inside member 1.
        obj1.add_symbol(write::Symbol {
            name: sym("intra_strong"),
            value: 0,
            size: 8,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: write::SymbolSection::Section(text1),
            flags: SymbolFlags::None,
        });
        // Weak definition inside member 1 (should NOT suppress external pin).
        obj1.add_symbol(write::Symbol {
            name: sym("intra_weak"),
            value: 8,
            size: 8,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: true,
            section: write::SymbolSection::Section(text1),
            flags: SymbolFlags::None,
        });
        // Local definition inside member 1.
        obj1.add_symbol(write::Symbol {
            name: sym("intra_local"),
            value: 16,
            size: 8,
            kind: SymbolKind::Text,
            scope: SymbolScope::Compilation,
            weak: false,
            section: write::SymbolSection::Section(text1),
            flags: SymbolFlags::None,
        });
        // External undefined references from member 1 (including a verbatim
        // non-underscored symbol on Mach-O).
        let ext1: &[&str] = if darwin {
            &["_ZN9forge_dep10keep_aliveE", "forge_dep_static", "intra_weak", "\x01raw_verbatim"]
        } else {
            &["_ZN9forge_dep10keep_aliveE", "forge_dep_static", "intra_weak"]
        };
        for &ext in ext1 {
            obj1.add_symbol(write::Symbol {
                name: sym(ext),
                value: 0,
                size: 0,
                kind: SymbolKind::Unknown,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: write::SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
        }
        let bytes1 = obj1.write().unwrap();

        let mut obj2 = write::Object::new(format, arch, Endianness::Little);
        obj2.set_mangling(write::Mangling::None);
        let text2 = obj2.section_id(write::StandardSection::Text);
        obj2.append_section_data(text2, &[0; 16], 4);
        obj2.add_symbol(write::Symbol {
            name: sym("other_strong"),
            value: 0,
            size: 8,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: write::SymbolSection::Section(text2),
            flags: SymbolFlags::None,
        });
        for ext in ["intra_strong", "_RNvC9forge_dep6helper"] {
            obj2.add_symbol(write::Symbol {
                name: sym(ext),
                value: 0,
                size: 0,
                kind: SymbolKind::Unknown,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: write::SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
        }
        let bytes2 = obj2.write().unwrap();

        let rlib = dir.join(format!("libopaque-{format:?}.rlib"));
        let archive = make_test_archive(&[
            ("/", &[0, 0, 0, 0]),
            ("lib.rmeta", b"not an object file at all"),
            ("m1.rcgu.o", &bytes1),
            ("m2.rcgu.o", &bytes2),
        ]);
        std::fs::write(&rlib, archive).unwrap();

        let refs = scan_opaque_rlib_refs_for(&rlib, format, darwin)
            .unwrap_or_else(|()| panic!("failed to scan {format:?}"));
        let expected: Vec<&str> = if darwin {
            vec![
                "\x01raw_verbatim",
                "_RNvC9forge_dep6helper",
                "_ZN9forge_dep10keep_aliveE",
                "forge_dep_static",
                "intra_weak",
            ]
        } else {
            vec![
                "_RNvC9forge_dep6helper",
                "_ZN9forge_dep10keep_aliveE",
                "forge_dep_static",
                "intra_weak",
            ]
        };
        assert_eq!(refs, expected, "{format:?}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scan_opaque_rlib_refs_rejects_bitcode_and_deferred_archives() {
    use object::{Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope, write};

    let dir = std::env::temp_dir().join(format!("forge-opaque-scan-reject-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Raw LLVM bitcode (`BC\xc0\xde`) in a `.rcgu.o` member must return Err(()).
    let raw_bc = dir.join("librawbc.rlib");
    std::fs::write(&raw_bc, make_test_archive(&[("lib.rmeta", b"meta"), ("cgu0.rcgu.o", b"BC\xc0\xde\x35\x14\x00\x00")])).unwrap();
    assert_eq!(scan_opaque_rlib_refs_for(&raw_bc, BinaryFormat::Elf, false), Err(()));
    assert_eq!(scan_opaque_rlib_refs_for(&raw_bc, BinaryFormat::MachO, true), Err(()));
    assert_eq!(scan_opaque_rlib_refs_for(&raw_bc, BinaryFormat::Coff, false), Err(()));

    // Bitcode wrapper (`\xde\xc0\x17\x0b`) in a `.rcgu.o` member must return Err(()).
    let wrapped_bc = dir.join("libwrapbc.rlib");
    std::fs::write(&wrapped_bc, make_test_archive(&[("lib.rmeta", b"meta"), ("cgu0.rcgu.o", b"\xde\xc0\x17\x0b\x00\x00\x00\x00")])).unwrap();
    assert_eq!(scan_opaque_rlib_refs_for(&wrapped_bc, BinaryFormat::MachO, true), Err(()));

    // Corrupt `.rcgu.o` member must return Err(()).
    let corrupt = dir.join("libcorrupt.rlib");
    std::fs::write(&corrupt, make_test_archive(&[("cgu0.rcgu.o", b"not valid object bytes")])).unwrap();
    assert_eq!(scan_opaque_rlib_refs_for(&corrupt, BinaryFormat::Elf, false), Err(()));

    // Deferred Forge stub `.rlib` must return Err(()).
    let mut stub_obj = write::Object::new(BinaryFormat::MachO, Architecture::Aarch64, Endianness::Little);
    let text = stub_obj.section_id(write::StandardSection::Text);
    stub_obj.append_section_data(text, &[0; 4], 4);
    stub_obj.add_symbol(write::Symbol {
        name: stub_marker("dep_deadbeef").into_bytes(),
        value: 0,
        size: 4,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: write::SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    let stub_rlib = dir.join("libstub.rlib");
    std::fs::write(&stub_rlib, make_test_archive(&[("lib.rmeta", b"meta"), ("stub.rcgu.o", &stub_obj.write().unwrap())])).unwrap();
    assert_eq!(scan_opaque_rlib_refs_for(&stub_rlib, BinaryFormat::MachO, true), Err(()));

    // Metadata-only `.rlib` (no `.o` members) succeeds with zero refs.
    let meta_only = dir.join("libmeta.rlib");
    std::fs::write(&meta_only, make_test_archive(&[("lib.rmeta", b"meta")])).unwrap();
    assert_eq!(scan_opaque_rlib_refs_for(&meta_only, BinaryFormat::Elf, false), Ok(Vec::new()));

    // Missing archive returns Err(()).
    assert_eq!(scan_opaque_rlib_refs_for(&dir.join("missing.rlib"), BinaryFormat::Elf, false), Err(()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn opaque_boundary_exports_protect_statics_and_distinguish_dylib() {
    let mut m = ir::parse::parse_module(concat!(
        "data @pinned hidden bss align 4 zero 4\n",
        "data @free hidden bss align 4 zero 4\n",
        "func @main() -> i64 export {\nblock0:\n",
        "  v0 = symbol_addr @pinned\n  v1 = load.i32 notrap aligned v0\n",
        "  v2 = symbol_addr @free\n  v3 = load.i32 notrap aligned v2\n",
        "  v4 = iadd v1, v3\n  v5 = sext.i64 v4\n  return v5\n}\n",
    )).unwrap();
    let private: std::collections::HashSet<String> = ["pinned", "free"].map(String::from).into();
    let boundary = Exports::opaque_boundary(["pinned".to_string(), "pinned".to_string()]);
    assert_eq!(boundary.dylib_export_count(), None);
    assert_eq!(boundary.opaque_pin_count(), 1);
    assert!(!internalizable("pinned", &private, &Default::default(), Some(&boundary)));
    assert!(internalizable("free", &private, &Default::default(), Some(&boundary)));
    // Only `@free` becomes read-only; `@pinned` remains writable for the opaque crate.
    assert_eq!(freeze_unwritten_statics(&mut m, &private, &Default::default(), Some(&boundary)), 1);
    let kind = |n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).kind;
    assert_eq!(kind("pinned"), ir::DataKind::Zeroed);
    assert_eq!(kind("free"), ir::DataKind::ReadOnly);

    // Unioning into a dylib export contract preserves both counts distinctly.
    let combined = Exports::new(["api_a".to_string(), "api_b".to_string()])
        .with_opaque_boundary(["api_b".to_string(), "opaque_pin".to_string()]);
    assert_eq!(combined.dylib_export_count(), Some(2));
    assert_eq!(combined.opaque_pin_count(), 2);
    assert_eq!(combined.names(), ["api_a", "api_b", "opaque_pin"]);
}

/// Real end-to-end 3-crate partial whole-program LTO test:
///   `forge_dep` (Forge) -> `llvm_mid` (stock LLVM) -> `forge_exe` (Forge)
/// under `FORGE_LTO=1`, `FORGE_LTO=1 FORGE_LTO_PRUNE=1`, `-C lto=thin`, and
/// `-C lto=fat`, plus a real stock-LLVM `-C linker-plugin-lto` bitcode-only
/// `.rlib` verifying `scan_opaque_rlib_refs` returns `Err(())` and falls back.
#[cfg(unix)]
#[test]
fn partial_lto_across_opaque_llvm_crate_end_to_end() {
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-partial-lto-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let dep_rs = dir.join("forge_dep.rs");
    let mid_rs = dir.join("llvm_mid.rs");
    let exe_rs = dir.join("forge_exe.rs");

    std::fs::write(
        &dep_rs,
        r#"
use std::sync::atomic::{AtomicU64, Ordering};

// Private static mutated ONLY via `#[inline]` function inlined into `llvm_mid`,
// and only read in `forge_exe`: must NOT be frozen to read-only by Forge LTO.
static PRIVATE_COUNTER: AtomicU64 = AtomicU64::new(10);

// Public static mutated by `llvm_mid` and read by `forge_exe`.
pub static SHARED_VAL: AtomicU64 = AtomicU64::new(100);

// Private static only read by `forge_exe` (never referenced by `llvm_mid`).
static UNTOUCHED_PRIVATE: AtomicU64 = AtomicU64::new(77);

#[inline]
pub fn bump_counter(delta: u64) -> u64 {
    PRIVATE_COUNTER.fetch_add(delta, Ordering::SeqCst)
}

#[inline]
pub fn read_counter() -> u64 {
    PRIVATE_COUNTER.load(Ordering::SeqCst)
}

#[inline]
pub fn read_untouched() -> u64 {
    UNTOUCHED_PRIVATE.load(Ordering::SeqCst)
}

#[inline(never)]
pub fn used_by_llvm_only(x: u64) -> u64 {
    x.wrapping_mul(7).wrapping_add(3)
}

#[inline(never)]
pub fn used_by_exe_only(x: u64) -> u64 {
    x.wrapping_mul(11).wrapping_add(5)
}

#[inline(never)]
pub fn generic_op<T: Copy + Into<u64>>(v: T) -> u64 {
    v.into().wrapping_mul(3).wrapping_add(1)
}

#[inline(never)]
pub fn unused_dead_sentinel(x: u64) -> u64 {
    x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xdead_beef
}
"#,
    )
    .unwrap();

    std::fs::write(
        &mid_rs,
        r#"
use std::sync::atomic::Ordering;

pub use forge_dep::used_by_exe_only as reexported_dep_fn;

#[inline(never)]
pub fn mid_entry(x: u64) -> u64 {
    let from_dep = forge_dep::used_by_llvm_only(x);
    let g = forge_dep::generic_op(x as u32);
    let prev = forge_dep::bump_counter(32);
    forge_dep::SHARED_VAL.fetch_add(23, Ordering::SeqCst);
    from_dep + g + prev
}
"#,
    )
    .unwrap();

    std::fs::write(
        &exe_rs,
        r#"
use std::sync::atomic::Ordering;

fn main() {
    let mid = llvm_mid::mid_entry(7);
    let direct = llvm_mid::reexported_dep_fn(9) + forge_dep::generic_op(7u32);
    let counter = forge_dep::read_counter();
    let shared = forge_dep::SHARED_VAL.load(Ordering::SeqCst);
    let untouched = forge_dep::read_untouched();
    println!("mid={mid} direct={direct} counter={counter} shared={shared} untouched={untouched}");
}
"#,
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    // 1. Test `FORGE_LTO=1` (both eager and `FORGE_LTO_PRUNE=1`) and `-C lto=thin`/`fat`.
    let modes: &[(&str, bool, Option<&str>, bool)] = &[
        ("env-eager", false, None, false),
        ("env-prune", false, None, true),
        ("cli-thin", true, Some("thin"), false),
        ("cli-fat", true, Some("fat"), false),
    ];

    for &(label, cli_lto, lto_arg, prune) in modes {
        let sub = dir.join(label);
        std::fs::create_dir_all(&sub).unwrap();
        let dep_rlib = sub.join("libforge_dep.rlib");
        let mid_rlib = sub.join("libllvm_mid.rlib");
        let bin = sub.join("forge_exe");

        // Compile `forge_dep` with Forge backend.
        let mut dep_cmd = clean_cmd();
        dep_cmd
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=forge_dep"])
            .arg(&dep_rs)
            .arg("-o")
            .arg(&dep_rlib);
        if cli_lto {
            dep_cmd.arg("-Clinker-plugin-lto");
        } else {
            dep_cmd.env("FORGE_LTO", "1");
        }
        let dep_out = dep_cmd.output().unwrap();
        assert!(dep_out.status.success(), "{label} forge_dep failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));
        assert!(sidecar(&dep_rlib).is_file(), "{label}: forge_dep missing .forge-lto sidecar");

        // Compile `llvm_mid` with stock LLVM (no `-Zcodegen-backend`, no `.forge-lto`).
        let mid_out = clean_cmd()
            .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=llvm_mid"])
            .arg("--extern")
            .arg(format!("forge_dep={}", dep_rlib.display()))
            .arg(&mid_rs)
            .arg("-o")
            .arg(&mid_rlib)
            .output()
            .unwrap();
        assert!(mid_out.status.success(), "{label} llvm_mid failed:\n{}", String::from_utf8_lossy(&mid_out.stderr));
        assert!(!sidecar(&mid_rlib).is_file(), "{label}: llvm_mid should not have .forge-lto");

        // Compile & link `forge_exe` with Forge backend.
        let mut exe_cmd = clean_cmd();
        exe_cmd
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-name=forge_exe"])
            .arg("-L")
            .arg(&sub)
            .arg("--extern")
            .arg(format!("forge_dep={}", dep_rlib.display()))
            .arg("--extern")
            .arg(format!("llvm_mid={}", mid_rlib.display()))
            .arg(&exe_rs)
            .arg("-o")
            .arg(&bin)
            .env("FORGE_TIME", "1")
            .env_remove(forge_ir::time::LOG_ENV);
        if let Some(arg) = lto_arg {
            exe_cmd.arg(format!("-Clto={arg}"));
        } else {
            exe_cmd.env("FORGE_LTO", "1");
        }
        if prune {
            exe_cmd.env("FORGE_LTO_PRUNE", "1");
        }
        let exe_out = exe_cmd.output().unwrap();
        let exe_err = String::from_utf8_lossy(&exe_out.stderr);
        assert!(exe_out.status.success(), "{label} forge_exe failed:\n{exe_err}");
        assert!(!exe_err.contains("has no Forge IR"), "{label}: unexpectedly fell back:\n{exe_err}");
        assert!(exe_err.contains("whole program of 2 crates"), "{label}: whole-program LTO did not merge forge_dep + forge_exe:\n{exe_err}");
        assert!(exe_err.contains("1 opaque crate pinning"), "{label}: missing opaque-boundary diagnostic:\n{exe_err}");
        assert!(!exe_err.contains("dylib exporting"), "{label}: executable logged as dylib:\n{exe_err}");

        // Execute and check exact runtime output.
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "{label} binary failed:\n{}", String::from_utf8_lossy(&run.stderr));
        let stdout = String::from_utf8_lossy(&run.stdout);
        // mid = (7*7 + 3) + (7*3 + 1) + 10 = 84; direct = (9*11 + 5) + (7*3 + 1) = 126; counter = 10 + 32 = 42; shared = 100 + 23 = 123; untouched = 77.
        assert_eq!(stdout.trim(), "mid=84 direct=126 counter=42 shared=123 untouched=77", "{label}: wrong output");

        // Verify symbol survival vs dead-stripping in the linked binary.
        let nm = Command::new("nm").arg(&bin).output().unwrap();
        assert!(nm.status.success(), "{label}: nm failed");
        let syms = String::from_utf8_lossy(&nm.stdout);
        assert!(syms.contains("used_by_llvm_only"), "{label}: used_by_llvm_only missing from binary symbols");
        assert!(!syms.contains("unused_dead_sentinel"), "{label}: unused_dead_sentinel was NOT dead-stripped!");
    }

    // 2. Real bitcode-only `.rlib` (`-C linker-plugin-lto` on stock LLVM):
    // `scan_opaque_rlib_refs` must return `Err(())` and `FORGE_LTO=1` must fall
    // back cleanly with the expected diagnostic rather than crashing.
    let bc_dir = dir.join("bitcode");
    std::fs::create_dir_all(&bc_dir).unwrap();
    let dep_rlib = dir.join("env-eager/libforge_dep.rlib");
    let bc_rlib = bc_dir.join("libllvm_mid.rlib");
    let bc_out = clean_cmd()
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clinker-plugin-lto", "--crate-type=rlib", "--crate-name=llvm_mid"])
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg(&mid_rs)
        .arg("-o")
        .arg(&bc_rlib)
        .output()
        .unwrap();
    assert!(bc_out.status.success(), "bitcode llvm_mid failed:\n{}", String::from_utf8_lossy(&bc_out.stderr));
    let host_format = if cfg!(target_os = "macos") { object::BinaryFormat::MachO } else { object::BinaryFormat::Elf };
    assert_eq!(
        scan_opaque_rlib_refs_for(&bc_rlib, host_format, cfg!(target_os = "macos")),
        Err(()),
        "bitcode-only -Clinker-plugin-lto rlib must fail scan_opaque_rlib_refs"
    );

    // Trigger `lto::role` on the bitcode-only `.rlib` using a no-op linker so
    // `rustc` computes `dependency_formats` and runs the full Forge LTO check,
    // verifying the clean warning fallback without failing on raw bitcode.
    let bc_fallback = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clinker=true", "--crate-name=forge_exe"])
        .arg("-L")
        .arg(dir.join("env-eager"))
        .arg("--extern")
        .arg(format!("forge_dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("llvm_mid={}", bc_rlib.display()))
        .arg(&exe_rs)
        .arg("-o")
        .arg(bc_dir.join("forge_exe"))
        .env("FORGE_LTO", "1")
        .output()
        .unwrap();
    let bc_err = String::from_utf8_lossy(&bc_fallback.stderr);
    assert!(bc_fallback.status.success(), "bitcode fallback failed:\n{bc_err}");
    assert!(
        bc_err.contains("FORGE_LTO: crate `llvm_mid` has no Forge IR: building without the whole-program step"),
        "expected clean fallback warning for bitcode-only rlib, got:\n{bc_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deferred_library_mode_and_targets_match_frontend() {
    assert!(deferred_mode_allows(Some("auto"), None));
    assert!(deferred_mode_allows(Some("auto"), Some("1")));
    assert!(!deferred_mode_allows(Some("auto"), Some("0")));
    assert!(deferred_mode_allows(Some("1"), Some("1")));
    assert!(!deferred_mode_allows(Some("1"), None));
    assert!(!deferred_mode_allows(Some("1"), Some("0")));
    assert!(!deferred_mode_allows(Some("0"), Some("1")));
    assert!(!deferred_mode_allows(Some(""), Some("1")));
    assert!(!deferred_mode_allows(None, Some("1")));
    assert!(!deferred_mode_allows(None, None));

    use rustc_target::spec::{Target, TargetTuple};
    for yes in [
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "aarch64-apple-ios",
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-gnu",
        "aarch64-unknown-linux-musl",
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
        "x86_64-pc-windows-gnullvm",
        "x86_64-uwp-windows-msvc",
    ] {
        let target = Target::expect_builtin(&TargetTuple::from_tuple(yes));
        assert!(deferred_target(&target), "{yes}");
    }
    for no in [
        "x86_64-unknown-linux-gnux32",
        "aarch64_be-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu_ilp32",
        "wasm32-unknown-unknown",
        "wasm32-wasip1",
        "i686-unknown-linux-gnu",
        "aarch64-pc-windows-msvc",
    ] {
        let target = Target::expect_builtin(&TargetTuple::from_tuple(no));
        assert!(!deferred_target(&target), "{no}");
    }
}

/// Real cross-crate whole-program LTO test verifying that per-function
/// `#[target_feature]` attributes survive `.forge-lto` serialization and block
/// inlining into baseline callers even under `#[inline(always)]`, while still
/// allowing inlining into callers with a compatible feature superset and
/// allowing baseline callees into `#[target_feature]` callers.
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn lto_blocks_cross_target_feature_inlining_end_to_end() {
    use std::process::Command;

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let feat = if cfg!(target_arch = "aarch64") { "dotprod" } else { "aes" };
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("forge-lto-target-feature-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = Cleanup(dir.clone());

    let dep_rs = dir.join("tf_dep.rs");
    let exe_rs = dir.join("tf_exe.rs");
    let dep_rlib = dir.join("libtf_dep.rlib");
    let bin = dir.join("tf_exe");

    std::fs::write(
        &dep_rs,
        format!(
            r#"
#[target_feature(enable = "{feat}")]
#[inline]
#[unsafe(no_mangle)]
pub unsafe fn dep_feat_helper(x: u64) -> u64 {{
    x.wrapping_mul(3).wrapping_add(11)
}}

#[inline(always)]
pub fn dep_base_helper(x: u64) -> u64 {{
    x.wrapping_add(7)
}}
"#
        ),
    )
    .unwrap();

    std::fs::write(
        &exe_rs,
        format!(
            r#"
#[inline(never)]
#[unsafe(no_mangle)]
fn tf_base_caller(x: u64) -> u64 {{
    let a = unsafe {{ tf_dep::dep_feat_helper(x) }};
    tf_dep::dep_base_helper(a)
}}

#[target_feature(enable = "{feat}")]
#[inline(never)]
#[unsafe(no_mangle)]
unsafe fn tf_feat_caller(x: u64) -> u64 {{
    let a = unsafe {{ tf_dep::dep_feat_helper(x) }};
    tf_dep::dep_base_helper(a)
}}

fn main() {{
    let x = std::hint::black_box(5u64);
    let _ = tf_base_caller(x);
    let _ = unsafe {{ tf_feat_caller(x) }};
}}
"#
        ),
    )
    .unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let clean_cmd = || {
        let mut cmd = Command::new(&rustc);
        for (k, _) in std::env::vars_os() {
            if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
                cmd.env_remove(k);
            }
        }
        cmd
    };

    let dep_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=tf_dep"])
        .arg(&dep_rs)
        .arg("-o")
        .arg(&dep_rlib)
        .env("FORGE_LTO", "1")
        .output()
        .unwrap();
    assert!(dep_out.status.success(), "tf_dep failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));
    let dep_sidecar = sidecar(&dep_rlib);
    assert!(dep_sidecar.is_file(), "tf_dep missing .forge-lto sidecar");

    // Verify `.forge-lto` wire sidecar preserved `target_features` on `dep_feat_helper`.
    let raw = std::fs::read(&dep_sidecar).unwrap();
    let (decoded, body_start) = ir::sidecar::decode_split(raw).unwrap();
    let dep_mod = ir::sidecar::decode_wire_module(&decoded[body_start..]).unwrap();
    let feat_id = dep_mod
        .decls
        .funcs
        .iter()
        .position(|f| f.name.ends_with("dep_feat_helper"))
        .expect("dep_feat_helper decl missing in sidecar");
    assert!(
        dep_mod.decls.funcs[feat_id].target_features().iter().any(|f| f == feat),
        "sidecar lost `{feat}` target_feature on dep_feat_helper: {:?}",
        dep_mod.decls.funcs[feat_id].target_features()
    );

    // Link via whole-program LTO and inspect post-compact IR of both callers.
    let exe_out = clean_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--crate-name=tf_exe"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("tf_dep={}", dep_rlib.display()))
        .arg(&exe_rs)
        .arg("-o")
        .arg(&bin)
        .env("FORGE_LTO", "1")
        .env("FORGE_PRINT_AFTER", "compact")
        .env("FORGE_PRINT_FUNC", "tf_")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&exe_out.stderr);
    assert!(exe_out.status.success(), "tf_exe failed:\n{stderr}");

    let last_body = |needle: &str| -> String {
        let mut last = None;
        for chunk in stderr.split("; after compact\n") {
            if chunk.starts_with("func @") && chunk.lines().next().is_some_and(|l| l.contains(needle)) {
                last = Some(chunk.to_string());
            }
        }
        last.unwrap_or_else(|| panic!("missing post-compact IR for `{needle}` in:\n{stderr}"))
    };
    let base_ir = last_body("tf_base_caller");
    let feat_ir = last_body("tf_feat_caller");
    assert!(
        base_ir.contains("call @") && base_ir.contains("dep_feat_helper"),
        "baseline caller must NOT inline cross-crate `#[target_feature(enable = \"{feat}\")]` callee:\n{base_ir}"
    );
    assert!(
        !base_ir.contains("dep_base_helper"),
        "baseline caller should still inline baseline dep_base_helper:\n{base_ir}"
    );
    assert!(
        !feat_ir.contains("call @"),
        "matching `#[target_feature(enable = \"{feat}\")]` caller should inline both callees:\n{feat_ir}"
    );
}

fn drops_upstream_objects(sess: &rustc_session::Session) -> bool {
    use rustc_session::config::Lto;
    match sess.lto() {
        Lto::Fat => true,
        Lto::Thin => !sess.opts.cg.linker_plugin_lto.enabled(),
        _ => false,
    }
}

/// Under `-C lto` (fat, or thin without `-C linker-plugin-lto`) rustc links
/// none of the Rust objects of the rlibs: it expects the crate's own
/// object to hold the whole program. Forge's holds what the whole-program
/// step merged (the crates whose modules it read); the others (the
/// prebuilt std, a crate without Forge IR, or all of them when the step
/// did not run) are linked from their rlibs as usual, after the crate's
/// objects. A GNU-style ELF linker reads them as a group: rustc's object
/// that breaks the cycles inside std is not made under LTO either.
pub(crate) fn relink_upstream_objects(sess: &rustc_session::Session, info: &mut rustc_codegen_ssa::CrateInfo) -> Result<(), String> {
    use rustc_middle::middle::dependency_format::Linkage;
    use crate::NativeLibKind;
    if !drops_upstream_objects(sess) {
        return Ok(());
    }
    let merged = crate::driver::merged();
    let native_cdylib = info.crate_types == [CrateType::Cdylib]
        && sess.target.arch != rustc_target::spec::Arch::Wasm32;
    let sysroot_libs = sess.opts.sysroot.path().join("lib").join("rustlib");
    let mut rlibs: Vec<PathBuf> = Vec::new();
    for ty in info.crate_types.iter().filter(|t| !matches!(**t, CrateType::Rlib | CrateType::StaticLib)) {
        let Some(list) = info.dependency_formats.get(ty) else { continue };
        for &cnum in &info.used_crates {
            if list.get(cnum) != Some(&Linkage::Static) || info.compiler_builtins == Some(cnum) {
                continue;
            }
            let Some(rlib) = info.used_crate_source.get(&cnum).and_then(|s| s.rlib.clone()) else { continue };
            if merged.contains(&sidecar(&rlib)) {
                continue;
            }
            if native_cdylib && !rlib.starts_with(&sysroot_libs) {
                let name = rlib.file_name().unwrap_or(rlib.as_os_str()).to_string_lossy();
                return Err(native_cdylib_unmerged_error(&format!("`{name}`")));
            }
            if info.is_no_builtins.contains(&cnum) || rlibs.contains(&rlib) {
                // (rustc links no_builtins itself, LTO or not.)
                continue;
            }
            rlibs.push(rlib);
        }
    }
    if rlibs.is_empty() {
        return Ok(());
    }
    let target = &sess.target;
    // (GNU ld for ELF and for MinGW's COFF; not wasm-ld, ld64 or link.exe.)
    let group = target.arch != rustc_target::spec::Arch::Wasm32
        && (target.binary_format == rustc_target::spec::BinaryFormat::Elf
            || (target.binary_format == rustc_target::spec::BinaryFormat::Coff && !target.is_like_msvc));
    let arg = |a: &str| rustc_codegen_ssa::NativeLib {
        kind: NativeLibKind::LinkArg,
        name: rustc_span::Symbol::intern(a),
        cfg: None,
        verbatim: false,
        dll_imports: Vec::new(),
    };
    if group {
        info.used_libraries.push(arg("--start-group"));
    }
    for rlib in &rlibs {
        info.used_libraries.push(arg(&rlib.to_string_lossy()));
    }
    if group {
        info.used_libraries.push(arg("--end-group"));
    }
    Ok(())
}

fn read_rmeta_link(
    data: &[u8],
    rlib: &Path,
    is_like_aix: bool,
) -> Option<rustc_codegen_ssa::back::rmeta_link::RmetaLink> {
    #[cfg(forge_rustc_1_101)]
    {
        rustc_codegen_ssa::back::rmeta_link::read_from_data(data, rlib, is_like_aix)
    }
    #[cfg(not(forge_rustc_1_101))]
    {
        let _ = is_like_aix;
        rustc_codegen_ssa::back::rmeta_link::read_from_data(data, rlib)
    }
}

/// Reads the Rust object members listed in an unmerged `.rlib`'s
/// `lib.rmeta-link` (`RmetaLink::rust_object_files`), matching the exact
/// `ArchiveEntryKind::RustObj` entries that `rustc_codegen_ssa`'s
/// `link_staticlib` skips under `-C lto` (including `*.rcgu.o` and
/// `*.rcgu.asm.o`, while leaving bundled native C objects untouched so they
/// are never duplicated).
///
/// Rejects thin archives, archives missing valid `lib.rmeta-link` metadata,
/// and bitcode-only `-C linker-plugin-lto` members rather than silently
/// omitting code or emitting raw bitcode into a native `staticlib`.
fn extract_rlib_cgu_objects(rlib: &Path, is_like_aix: bool) -> Result<Vec<Vec<u8>>, String> {
    let data = std::fs::read(rlib).map_err(|e| format!("rustc_codegen_forge: reading {}: {e}", rlib.display()))?;
    let archive = object::read::archive::ArchiveFile::parse(&*data)
        .map_err(|e| format!("rustc_codegen_forge: {} is not an archive: {e}", rlib.display()))?;
    if archive.is_thin() {
        return Err(format!(
            "rustc_codegen_forge: {} is a thin archive and cannot be bundled into a `staticlib` under `-C lto`",
            rlib.display(),
        ));
    }
    let Some(rmeta_link) = read_rmeta_link(&data, rlib, is_like_aix) else {
        return Err(format!(
            "rustc_codegen_forge: {} is missing valid `lib.rmeta-link` metadata and cannot be bundled into a `staticlib` under `-C lto`",
            rlib.display(),
        ));
    };
    let rust_objects: rustc_hash::FxHashSet<&[u8]> =
        rmeta_link.rust_object_files.iter().map(String::as_bytes).collect();
    let mut objects = Vec::new();
    for member in archive.members() {
        let member = member.map_err(|e| format!("rustc_codegen_forge: reading {}: {e}", rlib.display()))?;
        if !rust_objects.contains(member.name()) {
            continue;
        }
        let bytes = member
            .data(&*data)
            .map_err(|e| format!("rustc_codegen_forge: reading member of {}: {e}", rlib.display()))?;
        if is_llvm_bitcode(bytes) {
            return Err(format!(
                "rustc_codegen_forge: {} contains LLVM bitcode in `{}` instead of a native object; \
                 build without `-C lto` (cargo: `lto = false`) or with `FORGE_LTO=1`",
                rlib.display(),
                String::from_utf8_lossy(member.name()),
            ));
        }
        objects.push(bytes.to_vec());
    }
    Ok(objects)
}

/// Under `-C lto` rustc archives no Rust object listed in `lib.rmeta-link` of
/// upstream rlibs: the ones the whole-program step did not merge are handed to
/// the linker from their rlibs ([`relink_upstream_objects`]). A `staticlib`
/// has no linker invocation, so its archive takes those Rust objects as
/// modules of its own.
///
/// Only the plain `staticlib` output (`crate-type = ["staticlib"]`): a
/// multi-type compilation is rejected by [`check_cli_crate_types`].
pub(crate) fn upstream_archive_objects(
    sess: &rustc_session::Session,
    outputs: &rustc_session::config::OutputFilenames,
    info: &rustc_codegen_ssa::CrateInfo,
) -> Result<Vec<rustc_codegen_ssa::CompiledModule>, String> {
    use rustc_codegen_ssa::{CompiledModule, ModuleKind};
    use rustc_middle::middle::dependency_format::Linkage;
    use rustc_session::config::OutputType;
    if !drops_upstream_objects(sess) || info.crate_types != [CrateType::StaticLib] {
        return Ok(Vec::new());
    }
    let Some(list) = info.dependency_formats.get(&CrateType::StaticLib) else {
        return Ok(Vec::new());
    };
    let merged = crate::driver::merged();
    let mut rlibs: Vec<PathBuf> = Vec::new();
    for &cnum in &info.used_crates {
        // Match `rustc_codegen_ssa::back::link::ignored_for_lto`: when the
        // target lowers builtins, rustc keeps `compiler_builtins` and
        // `no_builtins` crates in the staticlib archive itself.
        if list.get(cnum) != Some(&Linkage::Static)
            || (!sess.target.no_builtins
                && (info.compiler_builtins == Some(cnum) || info.is_no_builtins.contains(&cnum)))
        {
            continue;
        }
        let Some(rlib) = info.used_crate_source.get(&cnum).and_then(|s| s.rlib.clone()) else {
            continue;
        };
        if merged.contains(&sidecar(&rlib)) || rlibs.contains(&rlib) {
            continue;
        }
        rlibs.push(rlib);
    }
    let mut modules = Vec::new();
    for rlib in &rlibs {
        for bytes in extract_rlib_cgu_objects(rlib, sess.target.is_like_aix)? {
            let i = modules.len();
            let path = outputs.temp_path_for_cgu(OutputType::Object, &format!("forge-upstream.{i}"));
            std::fs::write(&path, &bytes).map_err(|e| format!("rustc_codegen_forge: writing {}: {e}", path.display()))?;
            modules.push(CompiledModule {
                name: format!("forge-upstream.{i}"),
                kind: ModuleKind::Regular,
                object: Some(path),
                global_asm_object: None,
                dwarf_object: None,
                bytecode: None,
                assembly: None,
                llvm_ir: None,
                #[cfg(not(forge_rustc_1_100))]
                links_from_incr_cache: Vec::new(),
            });
        }
    }
    Ok(modules)
}

#[test]
fn check_cli_crate_types_rejects_multi_type_and_unsupported() {
    assert!(check_cli_crate_types_list(&[CrateType::Executable]).is_ok());
    assert!(check_cli_crate_types_list(&[CrateType::Rlib]).is_ok());
    assert!(check_cli_crate_types_list(&[CrateType::Executable, CrateType::Rlib]).is_ok());
    assert!(check_cli_crate_types_list(&[CrateType::StaticLib]).is_ok());
    assert!(check_cli_crate_types_list(&[CrateType::Cdylib]).is_ok());

    for rejected in [
        &[CrateType::Dylib][..],
        &[CrateType::ProcMacro][..],
        &[CrateType::StaticLib, CrateType::Cdylib][..],
        &[CrateType::StaticLib, CrateType::Rlib][..],
        &[CrateType::Cdylib, CrateType::Rlib][..],
        &[CrateType::StaticLib, CrateType::Executable][..],
        &[CrateType::Cdylib, CrateType::Executable][..],
    ] {
        let err = check_cli_crate_types_list(rejected)
            .expect_err(&format!("expected {rejected:?} to be rejected under -C lto"));
        assert!(
            err.contains("`-C lto` is supported for executables"),
            "unexpected error for {rejected:?}: {err}"
        );
    }
}

#[cfg(test)]
fn make_test_rmeta_link(rust_objects: &[&str], native_libs: &[Option<&str>]) -> Vec<u8> {
    use rustc_serialize::Encodable as _;
    use rustc_serialize::opaque::MAGIC_END_BYTES;
    use rustc_serialize::opaque::mem_encoder::MemEncoder;
    let rust_object_files: Vec<String> = rust_objects.iter().map(|s| (*s).to_string()).collect();
    let native_lib_filenames: Vec<Option<String>> =
        native_libs.iter().map(|s| s.map(str::to_string)).collect();
    let mut encoder = MemEncoder::new();
    rust_object_files.encode(&mut encoder);
    native_lib_filenames.encode(&mut encoder);
    let mut data = encoder.finish();
    data.extend_from_slice(MAGIC_END_BYTES);
    data
}

#[test]
fn extract_rlib_cgu_objects_selects_only_rcgu_members() {
    let dir = std::env::temp_dir().join(format!("forge-rlib-cgu-extract-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Includes Wasm (`\0asm`), COFF bigobj, COFF ARMNT, COFF ARM64EC, ELF,
    // Mach-O, and global_asm `*.rcgu.asm.o` members listed in `lib.rmeta-link`,
    // plus bundled C / unlisted `.o` objects and metadata that must be skipped.
    let wasm_obj = b"\0asm\x01\x00\x00\x00";
    let coff_bigobj = b"\x00\x00\xff\xff\x02\x00\x64\x86";
    let coff_armnt = b"\xc4\x01\x00\x00";
    let coff_arm64ec = b"\x41\xa6\x00\x00";
    let elf_obj = b"\x7fELF\x02\x01\x01\x00";
    let macho_obj = b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01";
    let asm_obj = b"\x7fELFglobal-asm-object";
    let bundled_c_obj = b"\x7fELFbundled-c-object";

    let rmeta_link = make_test_rmeta_link(
        &[
            "g.rcgu.asm.o",
            "w.rcgu.o",
            "b.rcgu.o",
            "a.rcgu.o",
            "e.rcgu.o",
            "l.rcgu.o",
            "m.rcgu.o",
        ],
        &[Some("c_helper.o")],
    );

    let rlib = dir.join("libmixed.rlib");
    std::fs::write(
        &rlib,
        make_test_archive(&[
            ("lib.rmeta", b"meta"),
            ("lib.rmeta-link", &rmeta_link),
            ("meta.bin", b"old-meta"),
            ("c_helper.o", bundled_c_obj),
            ("c_helper.obj", coff_bigobj),
            ("unlisted.rcgu.o", bundled_c_obj),
            ("g.rcgu.asm.o", asm_obj),
            ("w.rcgu.o", wasm_obj),
            ("b.rcgu.o", coff_bigobj),
            ("a.rcgu.o", coff_armnt),
            ("e.rcgu.o", coff_arm64ec),
            ("l.rcgu.o", elf_obj),
            ("m.rcgu.o", macho_obj),
        ]),
    )
    .unwrap();
    let extracted = extract_rlib_cgu_objects(&rlib, false).unwrap();
    assert_eq!(
        extracted,
        vec![
            asm_obj.to_vec(),
            wasm_obj.to_vec(),
            coff_bigobj.to_vec(),
            coff_armnt.to_vec(),
            coff_arm64ec.to_vec(),
            elf_obj.to_vec(),
            macho_obj.to_vec(),
        ]
    );

    // Missing or corrupt `lib.rmeta-link` must fail cleanly.
    let missing_rmeta_link = dir.join("libno_rmeta_link.rlib");
    std::fs::write(
        &missing_rmeta_link,
        make_test_archive(&[("lib.rmeta", b"meta"), ("cgu0.rcgu.o", elf_obj)]),
    )
    .unwrap();
    let err = extract_rlib_cgu_objects(&missing_rmeta_link, false).unwrap_err();
    assert!(err.contains("lib.rmeta-link"), "unexpected error for missing lib.rmeta-link: {err}");

    let corrupt_rmeta_link = dir.join("libcorrupt_rmeta_link.rlib");
    std::fs::write(
        &corrupt_rmeta_link,
        make_test_archive(&[
            ("lib.rmeta", b"meta"),
            ("lib.rmeta-link", b"not-valid-rmeta-link"),
            ("cgu0.rcgu.o", elf_obj),
        ]),
    )
    .unwrap();
    let err = extract_rlib_cgu_objects(&corrupt_rmeta_link, false).unwrap_err();
    assert!(err.contains("lib.rmeta-link"), "unexpected error for corrupt lib.rmeta-link: {err}");

    // Raw and wrapped LLVM bitcode inside a listed Rust object must fail cleanly.
    let bc_rmeta_link = make_test_rmeta_link(&["cgu0.rcgu.o"], &[]);
    let raw_bc = dir.join("libraw_bc.rlib");
    std::fs::write(
        &raw_bc,
        make_test_archive(&[
            ("lib.rmeta-link", &bc_rmeta_link),
            ("cgu0.rcgu.o", b"BC\xc0\xde\x35\x14\x00\x00"),
        ]),
    )
    .unwrap();
    let err = extract_rlib_cgu_objects(&raw_bc, false).unwrap_err();
    assert!(err.contains("LLVM bitcode"), "unexpected error for raw bitcode: {err}");

    let wrapped_bc = dir.join("libwrapped_bc.rlib");
    std::fs::write(
        &wrapped_bc,
        make_test_archive(&[
            ("lib.rmeta-link", &bc_rmeta_link),
            ("cgu0.rcgu.o", b"\xde\xc0\x17\x0b\x00\x00\x00\x00"),
        ]),
    )
    .unwrap();
    let err = extract_rlib_cgu_objects(&wrapped_bc, false).unwrap_err();
    assert!(err.contains("LLVM bitcode"), "unexpected error for wrapped bitcode: {err}");

    // Thin archives must fail cleanly.
    let thin = dir.join("libthin.rlib");
    std::fs::write(&thin, b"!<thin>\n").unwrap();
    let err = extract_rlib_cgu_objects(&thin, false).unwrap_err();
    assert!(err.contains("thin archive"), "unexpected error for thin archive: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(test, unix))]
fn find_forge_backend_plugin() -> Option<PathBuf> {
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("librustc_codegen_forge.{ext}");
    std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
        })
        .filter(|p| p.is_file())
}

#[cfg(all(test, unix))]
fn clean_rustc_cmd() -> std::process::Command {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let mut cmd = std::process::Command::new(&rustc);
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_none_or(|s| s.starts_with("FORGE_") || s.starts_with("__FORGE_")) {
            cmd.env_remove(k);
        }
    }
    cmd
}

/// `-C lto` on a `staticlib`: rustc archives no Rust `.rcgu.o` object of an
/// rlib, so whole-program LTO merges Forge dependencies into the crate's own
/// object and `upstream_archive_objects` adds unmerged `.rcgu.o` objects (such
/// as `std`) without duplicating bundled C objects. Covers real `std` (`alloc`
/// and `fmt`) calls, bundled C objects, and both unwind and `panic = "abort"`.
#[cfg(unix)]
#[test]
fn cli_lto_staticlib_archive_is_complete_end_to_end() {
    use std::process::Command;

    let Some(plugin) = find_forge_backend_plugin() else {
        eprintln!("skipped: forge backend plugin not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-cli-lto-staticlib-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Compile a bundled C static library to verify `upstream_archive_objects`
    // does not duplicate non-`.rcgu.o` C objects that rustc already copies.
    let c_helper_c = dir.join("forge_c_helper.c");
    let c_helper_o = dir.join("forge_c_helper.o");
    let c_helper_a = dir.join("libforge_c_helper.a");
    std::fs::write(&c_helper_c, "unsigned forge_c_helper_add(unsigned x) { return x + 7; }\n").unwrap();
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let c_out = Command::new(&cc)
        .args(["-c", "-O2"])
        .arg(&c_helper_c)
        .arg("-o")
        .arg(&c_helper_o)
        .output()
        .unwrap();
    assert!(c_out.status.success(), "cc -c failed:\n{}", String::from_utf8_lossy(&c_out.stderr));
    let ar_out = Command::new("ar")
        .args(["rcs"])
        .arg(&c_helper_a)
        .arg(&c_helper_o)
        .output()
        .unwrap();
    assert!(ar_out.status.success(), "ar failed:\n{}", String::from_utf8_lossy(&ar_out.stderr));

    let dep_rs = dir.join("forge_dep.rs");
    let sl_rs = dir.join("forge_sl.rs");
    let main_c = dir.join("main.c");
    std::fs::write(
        &dep_rs,
        r#"
#[link(name = "forge_c_helper", kind = "static", modifiers = "+bundle")]
unsafe extern "C" {
    fn forge_c_helper_add(x: u32) -> u32;
}

#[unsafe(no_mangle)]
pub extern "C" fn forge_dep_export(n: u32) -> u32 {
    let s = format!("dep:{n}");
    let bytes: Vec<u8> = s.into_bytes();
    unsafe { forge_c_helper_add(bytes.len() as u32 + n) }
}

pub fn forge_dep_value(n: u32) -> u32 {
    let mut parts: Vec<String> = Vec::new();
    for i in 0..3 {
        parts.push(format!("{}-{}", n + i, i));
    }
    parts.join(",").len() as u32 + unsafe { forge_c_helper_add(n) }
}
"#,
    )
    .unwrap();
    std::fs::write(
        &sl_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn forge_sl_entry(n: u32) -> u32 {
    let s = format!("sl:{}", dep::forge_dep_value(n));
    s.len() as u32 + dep::forge_dep_value(n)
}
"#,
    )
    .unwrap();
    std::fs::write(
        &main_c,
        r#"
#include <stdio.h>
#include <stdlib.h>
extern unsigned forge_sl_entry(unsigned n);
extern unsigned forge_dep_export(unsigned n);
int main(int argc, char **argv) {
    unsigned n = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 10u;
    unsigned a = forge_sl_entry(n);
    unsigned b = forge_dep_export(n);
    printf("%u %u\n", a, b);
    return 0;
}
"#,
    )
    .unwrap();

    for (label, extra_flags) in [
        ("unwind-thin", &["-Clto=thin"][..]),
        ("abort-thin", &["-Cpanic=abort", "-Clto=thin"][..]),
        ("abort-fat", &["-Cpanic=abort", "-Clto=fat"][..]),
        ("thin-linker-plugin-lto", &["-Clto=thin", "-Clinker-plugin-lto"][..]),
    ] {
        let sub = dir.join(label);
        std::fs::create_dir_all(&sub).unwrap();

        let dep_rlib = sub.join("libforge_dep.rlib");
        let mut dep_cmd = clean_rustc_cmd();
        dep_cmd
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "--crate-type=rlib", "--crate-name=forge_dep"])
            .arg(format!("-Lnative={}", dir.display()))
            .arg(&dep_rs)
            .arg("-o")
            .arg(&dep_rlib);
        if extra_flags.contains(&"-Cpanic=abort") {
            dep_cmd.arg("-Cpanic=abort");
        }
        let dep_out = dep_cmd.output().unwrap();
        assert!(dep_out.status.success(), "{label}: forge_dep failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));

        let archive = sub.join("libforge_sl.a");
        let sl_out = clean_rustc_cmd()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "--crate-type=staticlib", "--crate-name=forge_sl"])
            .args(extra_flags)
            .arg("--extern")
            .arg(format!("dep={}", dep_rlib.display()))
            .arg(&sl_rs)
            .arg("-o")
            .arg(&archive)
            .output()
            .unwrap();
        assert!(
            sl_out.status.success(),
            "{label}: staticlib under `-C lto` must build:\n{}",
            String::from_utf8_lossy(&sl_out.stderr)
        );

        // Verify symbols and ensure neither the bundled C object nor Rust
        // dependency symbols are duplicated.
        use object::read::{ReadCache, archive::ArchiveFile};
        use object::{Object as _, ObjectSymbol as _};
        let file = ReadCache::new(std::fs::File::open(&archive).unwrap());
        let members = ArchiveFile::parse(&file).unwrap();
        let mut syms: Vec<String> = Vec::new();
        let mut c_helper_defs = 0usize;
        let mut dep_export_defs = 0usize;
        for member in members.members() {
            let Ok(member) = member else { continue };
            let Ok(data) = member.data(&file) else { continue };
            let Ok(obj) = object::File::parse(data) else { continue };
            for s in obj.symbols().filter(|s| s.is_definition()) {
                if let Ok(name) = s.name() {
                    if name == "forge_c_helper_add" || name == "_forge_c_helper_add" {
                        c_helper_defs += 1;
                    }
                    if name == "forge_dep_export" || name == "_forge_dep_export" {
                        dep_export_defs += 1;
                    }
                    syms.push(name.to_owned());
                }
            }
        }
        for sym in ["forge_sl_entry", "forge_dep_export", "forge_c_helper_add"] {
            assert!(syms.iter().any(|s| s.contains(sym)), "{label}: {sym} missing from archive");
        }
        assert_eq!(c_helper_defs, 1, "{label}: bundled C object was duplicated ({c_helper_defs} definitions)");
        assert_eq!(dep_export_defs, 1, "{label}: Rust dependency export was duplicated ({dep_export_defs} definitions)");

        // Link and execute with a runtime argument so `std::format!` / `Vec` are not constant-folded.
        let exe = sub.join("forge_sl_prog");
        let mut cc_cmd = Command::new(&cc);
        cc_cmd.arg(&main_c).arg(&archive).arg("-o").arg(&exe);
        if !cfg!(target_os = "macos") {
            cc_cmd.args(["-lpthread", "-ldl", "-lm"]);
        }
        let cc_out = cc_cmd.output().unwrap();
        assert!(
            cc_out.status.success(),
            "{label}: linking the staticlib from C failed:\n{}",
            String::from_utf8_lossy(&cc_out.stderr)
        );
        let run = Command::new(&exe).arg("10").output().unwrap();
        assert!(run.status.success(), "{label}: the C program failed");
        // n=10:
        // parts = ["10-0", "11-1", "12-2"] -> joined = "10-0,11-1,12-2" (len 14)
        // forge_dep_value(10) = 14 + (10 + 7) = 31
        // "sl:31" (len 5) -> forge_sl_entry(10) = 5 + 31 = 36
        // "dep:10" (len 6) -> forge_dep_export(10) = (6 + 10) + 7 = 23
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "36 23", "{label}: wrong output");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// `-C lto` on a `staticlib` with `panic = "abort"` and an opaque (LLVM-built)
/// dependency alongside a Forge dependency: `upstream_archive_objects` includes
/// the opaque rlib's `.rcgu.o` members (preserving its `#[no_mangle]` exports
/// and `#[used]` items) while Forge merges its own dependency.
#[cfg(unix)]
#[test]
fn cli_lto_staticlib_with_opaque_dep_and_panic_abort_end_to_end() {
    use std::process::Command;

    let Some(plugin) = find_forge_backend_plugin() else {
        eprintln!("skipped: forge backend plugin not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-cli-lto-staticlib-opaque-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let opaque_rs = dir.join("opaque_dep.rs");
    let forge_rs = dir.join("forge_dep.rs");
    let sl_rs = dir.join("forge_sl.rs");
    let main_c = dir.join("main.c");

    std::fs::write(
        &opaque_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn opaque_dep_export(n: u32) -> u32 {
    format!("opaque:{n}").len() as u32 + n
}

#[used]
#[unsafe(no_mangle)]
pub static OPAQUE_USED_MAGIC: u32 = 0x55aa_1234;

pub fn opaque_helper(n: u32) -> u32 {
    n.wrapping_mul(3) + 1
}
"#,
    )
    .unwrap();
    std::fs::write(
        &forge_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn forge_dep_export(n: u32) -> u32 {
    format!("forge:{n}").len() as u32 + n
}

pub fn forge_helper(n: u32) -> u32 {
    n.wrapping_mul(2) + 5
}
"#,
    )
    .unwrap();
    std::fs::write(
        &sl_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn forge_sl_entry(n: u32) -> u32 {
    forge_dep::forge_helper(n) + opaque_dep::opaque_helper(n)
}
"#,
    )
    .unwrap();
    std::fs::write(
        &main_c,
        r#"
#include <stdio.h>
#include <stdlib.h>
extern unsigned forge_sl_entry(unsigned n);
extern unsigned forge_dep_export(unsigned n);
extern unsigned opaque_dep_export(unsigned n);
extern const unsigned OPAQUE_USED_MAGIC;
int main(int argc, char **argv) {
    unsigned n = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 4u;
    printf("%u %u %u %x\n", forge_sl_entry(n), forge_dep_export(n), opaque_dep_export(n), OPAQUE_USED_MAGIC);
    return 0;
}
"#,
    )
    .unwrap();

    // Build `opaque_dep` with LLVM (no Forge backend, no `.forge-lto` sidecar).
    let opaque_rlib = dir.join("libopaque_dep.rlib");
    let opaque_out = clean_rustc_cmd()
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=opaque_dep"])
        .arg(&opaque_rs)
        .arg("-o")
        .arg(&opaque_rlib)
        .output()
        .unwrap();
    assert!(opaque_out.status.success(), "opaque_dep failed:\n{}", String::from_utf8_lossy(&opaque_out.stderr));

    // Build `forge_dep` with Forge (produces `.forge-lto` sidecar).
    let forge_rlib = dir.join("libforge_dep.rlib");
    let forge_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=forge_dep"])
        .arg(&forge_rs)
        .arg("-o")
        .arg(&forge_rlib)
        .output()
        .unwrap();
    assert!(forge_out.status.success(), "forge_dep failed:\n{}", String::from_utf8_lossy(&forge_out.stderr));

    let archive = dir.join("libforge_sl.a");
    let sl_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clto=thin", "--crate-type=staticlib", "--crate-name=forge_sl"])
        .arg("--extern")
        .arg(format!("forge_dep={}", forge_rlib.display()))
        .arg("--extern")
        .arg(format!("opaque_dep={}", opaque_rlib.display()))
        .arg(&sl_rs)
        .arg("-o")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(sl_out.status.success(), "staticlib with opaque dep failed:\n{}", String::from_utf8_lossy(&sl_out.stderr));

    let exe = dir.join("forge_sl_opaque_prog");
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let mut cc_cmd = Command::new(&cc);
    cc_cmd.arg(&main_c).arg(&archive).arg("-o").arg(&exe);
    if !cfg!(target_os = "macos") {
        cc_cmd.args(["-lpthread", "-ldl", "-lm"]);
    }
    let cc_out = cc_cmd.output().unwrap();
    assert!(cc_out.status.success(), "linking staticlib with opaque dep failed:\n{}", String::from_utf8_lossy(&cc_out.stderr));
    let run = Command::new(&exe).arg("4").output().unwrap();
    assert!(run.status.success(), "staticlib opaque C program failed");
    // n=4: sl_entry = (2*4+5) + (3*4+1) = 13 + 13 = 26
    // forge_dep_export = len("forge:4") + 4 = 7 + 4 = 11
    // opaque_dep_export = len("opaque:4") + 4 = 8 + 4 = 12
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "26 11 12 55aa1234");

    let _ = std::fs::remove_dir_all(&dir);
}

/// `-C lto` on a native `cdylib`:
/// 1. Keeps `#[no_mangle]`, `#[export_name]`, `#[used]` statics, and
///    `.init_array` / `__mod_init_func` constructors from merged dependencies
///    (including under `panic = "abort"` and with real `std` `format!`/`Vec`).
/// 2. Does NOT opt native `cdylib` into whole-program LTO when `-C lto` is not
///    passed (under `FORGE_LTO=auto` or `FORGE_LTO=1`).
/// 3. Rejects an opaque or unmerged non-sysroot dependency cleanly rather than
///    silently dropping its unreferenced exports or constructors.
#[cfg(unix)]
#[test]
fn cli_lto_cdylib_keeps_dependency_exports_end_to_end() {
    use std::process::Command;

    let Some(plugin) = find_forge_backend_plugin() else {
        eprintln!("skipped: forge backend plugin not built yet");
        return;
    };
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };

    let dir = std::env::temp_dir().join(format!("forge-cli-lto-cdylib-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let state_rs = dir.join("reg_state.rs");
    let dep_rs = dir.join("forge_dep.rs");
    let opaque_rs = dir.join("opaque_dep.rs");
    let cd_rs = dir.join("forge_cd.rs");
    let cd_opaque_rs = dir.join("forge_cd_opaque.rs");
    let main_c = dir.join("main.c");

    std::fs::write(
        &state_rs,
        r#"
use std::sync::atomic::{AtomicU32, Ordering};
pub static CTOR_STATE: AtomicU32 = AtomicU32::new(0);
pub fn ctor_state() -> u32 { CTOR_STATE.load(Ordering::SeqCst) }
"#,
    )
    .unwrap();

    let init_section = if cfg!(target_os = "macos") {
        "__DATA,__mod_init_func"
    } else {
        ".init_array"
    };
    std::fs::write(
        &dep_rs,
        format!(
            r#"
use std::sync::atomic::Ordering;

extern "C" fn dep_init_ctor() {{
    reg_state::CTOR_STATE.store(7, Ordering::SeqCst);
}}

#[used]
#[unsafe(link_section = "{init_section}")]
static DEP_INIT: extern "C" fn() = dep_init_ctor;

#[used]
#[unsafe(no_mangle)]
pub static FORGE_DEP_USED_MARKER: u32 = 0x1234_5678;

#[unsafe(no_mangle)]
pub extern "C" fn forge_dep_export(n: u32) -> u32 {{
    format!("nm:{{n}}").len() as u32 + n
}}

#[unsafe(export_name = "forge_dep_custom_export")]
pub extern "C" fn internal_custom_fn(n: u32) -> u32 {{
    format!("exp:{{n}}").len() as u32 + n * 2
}}

pub fn forge_dep_value(n: u32) -> u32 {{
    let v: Vec<u32> = (0..n).map(|i| i + 1).collect();
    v.into_iter().sum::<u32>()
}}
"#
        ),
    )
    .unwrap();

    std::fs::write(
        &opaque_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn opaque_cdylib_export() -> u32 { 99 }

pub fn opaque_val(n: u32) -> u32 { n + 1 }
"#,
    )
    .unwrap();

    std::fs::write(
        &cd_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn forge_cd_entry(n: u32) -> u32 {
    dep::forge_dep_value(n) + reg_state::ctor_state()
}

#[unsafe(export_name = "forge_cd_custom_entry")]
pub extern "C" fn local_hidden_entry(n: u32) -> u32 {
    format!("cd:{n}").len() as u32 + n
}
"#,
    )
    .unwrap();

    std::fs::write(
        &cd_opaque_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn forge_cd_opaque_entry(n: u32) -> u32 {
    opaque_dep::opaque_val(n)
}
"#,
    )
    .unwrap();

    std::fs::write(
        &main_c,
        r#"
#include <stdio.h>
#include <stdlib.h>
extern unsigned forge_cd_entry(unsigned n);
extern unsigned forge_cd_custom_entry(unsigned n);
extern unsigned forge_dep_export(unsigned n);
extern unsigned forge_dep_custom_export(unsigned n);
extern const unsigned FORGE_DEP_USED_MARKER;
int main(int argc, char **argv) {
    unsigned n = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 5u;
    printf("%u %u %u %u %x\n",
        forge_cd_entry(n),
        forge_cd_custom_entry(n),
        forge_dep_export(n),
        forge_dep_custom_export(n),
        FORGE_DEP_USED_MARKER);
    return 0;
}
"#,
    )
    .unwrap();

    let state_rlib = dir.join("libreg_state.rlib");
    let state_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=reg_state"])
        .arg(&state_rs)
        .arg("-o")
        .arg(&state_rlib)
        .output()
        .unwrap();
    assert!(state_out.status.success(), "reg_state failed:\n{}", String::from_utf8_lossy(&state_out.stderr));

    let dep_rlib = dir.join("libforge_dep.rlib");
    let dep_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=forge_dep"])
        .arg("--extern")
        .arg(format!("reg_state={}", state_rlib.display()))
        .arg(&dep_rs)
        .arg("-o")
        .arg(&dep_rlib)
        .output()
        .unwrap();
    assert!(dep_out.status.success(), "forge_dep failed:\n{}", String::from_utf8_lossy(&dep_out.stderr));

    // 1. Native `cdylib` under `-C lto=thin` + `-C panic=abort` builds, merges
    //    dependencies, runs the constructor, and preserves all exports.
    let cdylib = dir.join(format!("libforge_cd.{ext}"));
    let cd_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clto=thin", "--crate-type=cdylib", "--crate-name=forge_cd"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("reg_state={}", state_rlib.display()))
        .arg(&cd_rs)
        .arg("-o")
        .arg(&cdylib)
        .output()
        .unwrap();
    assert!(
        cd_out.status.success(),
        "a cdylib under `-C lto` must build:\n{}",
        String::from_utf8_lossy(&cd_out.stderr)
    );

    let exe = dir.join("forge_cd_prog");
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let mut cc_cmd = Command::new(&cc);
    cc_cmd
        .arg(&main_c)
        .arg(format!("-L{}", dir.display()))
        .arg("-lforge_cd")
        .arg(format!("-Wl,-rpath,{}", dir.display()))
        .arg("-o")
        .arg(&exe);
    if !cfg!(target_os = "macos") {
        cc_cmd.args(["-lpthread", "-ldl", "-lm"]);
    }
    let cc_out = cc_cmd.output().unwrap();
    assert!(
        cc_out.status.success(),
        "linking the cdylib from C failed:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run = Command::new(&exe).arg("5").output().unwrap();
    assert!(run.status.success(), "the C program failed");
    // n=5:
    // forge_cd_entry(5) = (1+2+3+4+5) + 7 (from constructor) = 22
    // forge_cd_custom_entry(5) = len("cd:5") + 5 = 4 + 5 = 9
    // forge_dep_export(5) = len("nm:5") + 5 = 4 + 5 = 9
    // forge_dep_custom_export(5) = len("exp:5") + 10 = 5 + 10 = 15
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "22 9 9 15 12345678");

    // 2. Native `cdylib` WITHOUT `-C lto` must NOT opt into whole-program LTO
    //    even under `FORGE_LTO=auto` or `FORGE_LTO=1`.
    for mode in ["auto", "1"] {
        let non_cli = dir.join(format!("libforge_cd_noncli_{mode}.{ext}"));
        let out = clean_rustc_cmd()
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=cdylib", "--crate-name=forge_cd"])
            .arg("-L")
            .arg(&dir)
            .arg("--extern")
            .arg(format!("dep={}", dep_rlib.display()))
            .arg("--extern")
            .arg(format!("reg_state={}", state_rlib.display()))
            .arg(&cd_rs)
            .arg("-o")
            .arg(&non_cli)
            .env("FORGE_LTO", mode)
            .env("FORGE_TIME", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "FORGE_LTO={mode} native cdylib failed:\n{stderr}");
        assert!(
            !stderr.contains("whole program of"),
            "FORGE_LTO={mode} without `-C lto` must not force native cdylib into whole-program LTO:\n{stderr}"
        );
    }

    // 3a. Native `cdylib` under `-C lto` with an opaque (LLVM-built) non-sysroot
    //     dependency must fail cleanly instead of silently dropping exports.
    let opaque_rlib = dir.join("libopaque_dep.rlib");
    let opaque_out = clean_rustc_cmd()
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "--crate-type=rlib", "--crate-name=opaque_dep"])
        .arg(&opaque_rs)
        .arg("-o")
        .arg(&opaque_rlib)
        .output()
        .unwrap();
    assert!(opaque_out.status.success(), "opaque_dep failed:\n{}", String::from_utf8_lossy(&opaque_out.stderr));

    let opaque_cdylib = dir.join(format!("libforge_cd_opaque.{ext}"));
    let opaque_cd_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=2", "-Cpanic=abort", "-Clto=thin", "--crate-type=cdylib", "--crate-name=forge_cd_opaque"])
        .arg("--extern")
        .arg(format!("opaque_dep={}", opaque_rlib.display()))
        .arg(&cd_opaque_rs)
        .arg("-o")
        .arg(&opaque_cdylib)
        .output()
        .unwrap();
    let opaque_stderr = String::from_utf8_lossy(&opaque_cd_out.stderr);
    assert!(
        !opaque_cd_out.status.success(),
        "native cdylib with opaque dep under `-C lto` must be rejected"
    );
    assert!(
        opaque_stderr.contains("requires every non-sysroot static dependency to merge into LTO"),
        "expected clear unmerged-dep error, got:\n{opaque_stderr}"
    );

    // 3b. Native `cdylib` under `-C lto` at `-C opt-level=0` (where `role()`
    //     returns `Role::None`) must also be rejected cleanly at link time when
    //     non-sysroot dependencies are unmerged.
    let opt0_cdylib = dir.join(format!("libforge_cd_opt0.{ext}"));
    let opt0_out = clean_rustc_cmd()
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "-Copt-level=0", "-Cpanic=abort", "-Clto=thin", "--crate-type=cdylib", "--crate-name=forge_cd"])
        .arg("-L")
        .arg(&dir)
        .arg("--extern")
        .arg(format!("dep={}", dep_rlib.display()))
        .arg("--extern")
        .arg(format!("reg_state={}", state_rlib.display()))
        .arg(&cd_rs)
        .arg("-o")
        .arg(&opt0_cdylib)
        .output()
        .unwrap();
    let opt0_stderr = String::from_utf8_lossy(&opt0_out.stderr);
    assert!(
        !opt0_out.status.success(),
        "native cdylib at opt-level=0 with unmerged dep under `-C lto` must be rejected"
    );
    assert!(
        opt0_stderr.contains("requires every non-sysroot static dependency to merge into LTO"),
        "expected clear unmerged-dep error at link time, got:\n{opt0_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Multi-crate-type invocations combining `staticlib` or `cdylib` with other
/// crate types (as well as `dylib`) must be cleanly rejected under `-C lto`.
#[cfg(unix)]
#[test]
fn cli_lto_rejects_multi_crate_types_end_to_end() {
    let Some(plugin) = find_forge_backend_plugin() else {
        eprintln!("skipped: forge backend plugin not built yet");
        return;
    };

    let dir = std::env::temp_dir().join(format!("forge-cli-lto-multitype-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let lib_rs = dir.join("lib.rs");
    std::fs::write(
        &lib_rs,
        r#"
#[unsafe(no_mangle)]
pub extern "C" fn forge_multi_entry() -> u32 { 1 }
"#,
    )
    .unwrap();

    for (label, types) in [
        ("staticlib-cdylib", &["staticlib", "cdylib"][..]),
        ("staticlib-rlib", &["staticlib", "rlib"][..]),
        ("cdylib-rlib", &["cdylib", "rlib"][..]),
        ("dylib", &["dylib"][..]),
    ] {
        let mut cmd = clean_rustc_cmd();
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2024", "-Copt-level=2", "-Clto=thin", "--crate-name=forge_multi"])
            .arg("--out-dir")
            .arg(&dir);
        for ty in types {
            cmd.arg(format!("--crate-type={ty}"));
        }
        let out = cmd.arg(&lib_rs).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{label}: expected `-C lto` to reject crate-types {types:?}"
        );
        assert!(
            stderr.contains("`-C lto` is supported for executables"),
            "{label}: unexpected stderr:\n{stderr}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
