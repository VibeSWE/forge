//! Identical code folding, shared by the Mach-O, ELF, AMD64 COFF and
//! WebAssembly writers.

use forge_codegen::{CompiledFunction, RelocTarget, UnwindInfo};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;
use std::hash::{Hash, Hasher};

type FunctionKey<'a> = (&'a [u8], Vec<forge_codegen::Reloc>, &'a UnwindInfo, &'a [u8], u32, &'a [forge_codegen::JumpTable]);

/// A hash-map key over a borrowed relocation list. Normalizing its targets
/// on traversal avoids allocating and retaining a copy of every list.
struct RelocList<I>(I);

impl<I: ExactSizeIterator + Clone> Hash for RelocList<I>
where
    I::Item: Hash,
{
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for reloc in self.0.clone() {
            reloc.hash(state);
        }
    }
}

impl<I: ExactSizeIterator + Clone> PartialEq for RelocList<I>
where
    I::Item: Eq,
{
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.clone().eq(other.0.clone())
    }
}

impl<I: ExactSizeIterator + Clone> Eq for RelocList<I> where I::Item: Eq {}

/// Name prefix of the anonymous constant allocations made by the rustc
/// frontend (string literals, vtables, promoted constants). Their address
/// is not significant, so identical ones are merged, and their symbols are
/// not in the linked symbol table: linker-private (`l` prefix) on Mach-O,
/// where the linker still sees one atom per allocation (dead stripping);
/// the section symbol on ELF or a short local COMDAT key on AMD64 COFF.
pub(crate) const ANON_DATA_PREFIX: &str = "__forge_alloc.";

/// Identical code folding. Returns, per entry of `funcs` and per data
/// declaration, the index of the entry it is emitted as (itself when it is
/// not folded; a representative always comes first).
///
/// Functions are folded when their machine code, relocations, unwind
/// encoding and LSDA are identical (rustc's functions are `unnamed_addr`:
/// LLVM's MergeFunctions does the same); anonymous read-only allocations
/// when their bytes and relocations are. Callers compute each equivalence
/// class's representative alignment (`max`) and cold placement (`&&`) via
/// [`func_rep_props`] / [`data_rep_align`]. Relocation targets are
/// compared as what they fold to: two vtables of identical functions
/// fold, and the functions that only differ by the vtable; so do two
/// copies of a function that calls itself (the drop glue of a recursive
/// type, a recursive visitor, instantiated by several crates), each of
/// which names another target.
#[cfg(test)]
pub(crate) fn fold_identical(decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)], enabled: bool) -> (Vec<u32>, Vec<u32>) {
    fold_identical_tagged(decls, funcs, enabled, &[], &[])
}

/// [`fold_identical`] where functions also fold only when their `tags`
/// are equal (e.g. the WebAssembly function type, which the code does not
/// encode) and data objects only when their `data_tags` are equal. An empty
/// slice tags every entry 0.
pub(crate) fn fold_identical_tagged(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    enabled: bool,
    tags: &[u32],
    data_tags: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    if !enabled || std::env::var_os("FORGE_NO_ICF").is_some() {
        return ((0..funcs.len() as u32).collect(), (0..decls.datas.len() as u32).collect());
    }
    let mut slot = vec![u32::MAX; decls.funcs.len()];
    for (k, (id, _)) in funcs.iter().enumerate() {
        slot[id.index()] = k as u32;
    }
    // A weak definition may be replaced by another object's at link time.
    let f_ok: Vec<bool> =
        funcs.iter().map(|(id, cf)| decls.func(*id).linkage != Linkage::Weak && !cf.code.is_empty()).collect();
    let d_ok: Vec<bool> = decls.datas.iter().map(is_anon_const).collect();
    let tag = |k: usize| tags.get(k).copied().unwrap_or(0);
    let dtag = |i: usize| data_tags.get(i).copied().unwrap_or(0);
    refine(decls, funcs, &slot, &f_ok, &d_ok, &tag, &dtag)
        .unwrap_or_else(|| fixed_point(decls, funcs, &slot, &f_ok, &d_ok, &tag, &dtag))
}

/// Computes per-equivalence-class representative alignment (`max` over all
/// class members) and cold placement (`&&` over all members, so hot absorbs
/// cold) for folded functions.
pub(crate) fn func_rep_props(funcs: &[(FuncId, CompiledFunction)], fcanon: &[u32]) -> (Vec<u32>, Vec<bool>) {
    let mut rep_align: Vec<u32> = funcs.iter().map(|(_, cf)| cf.align).collect();
    let mut rep_cold: Vec<bool> = funcs.iter().map(|(_, cf)| cf.cold).collect();
    for (k, (_, cf)) in funcs.iter().enumerate() {
        let rep = fcanon[k] as usize;
        rep_align[rep] = rep_align[rep].max(cf.align);
        rep_cold[rep] &= cf.cold;
    }
    (rep_align, rep_cold)
}

/// Computes per-equivalence-class representative alignment (`max` over all
/// class members) for folded data declarations.
pub(crate) fn data_rep_align(decls: &ModuleDecls, dcanon: &[u32]) -> Vec<u32> {
    let mut rep_align: Vec<u32> = decls.datas.iter().map(|d| d.align).collect();
    for (i, d) in decls.datas.iter().enumerate() {
        let rep = dcanon[i] as usize;
        rep_align[rep] = rep_align[rep].max(d.align);
    }
    rep_align
}

/// Folding by partition refinement: the functions (and constants) that
/// are the same but for what their relocations name start in one class,
/// and a class is split while two of its members name, at the same
/// place, targets of different classes. What is left in a class when
/// nothing splits is the same code once every class is one symbol,
/// whatever cycles the references make. `None` when that takes more
/// rounds than a chain of references in real code is long.
fn refine(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    slot: &[u32],
    f_ok: &[bool],
    d_ok: &[bool],
    tag: &dyn Fn(usize) -> u32,
    dtag: &dyn Fn(usize) -> u32,
) -> Option<(Vec<u32>, Vec<u32>)> {
    const MAX_ROUNDS: usize = 64;
    let (nf, nd) = (funcs.len(), decls.datas.len());
    // Classes are named by their first member: functions then constants.
    let mut class: Vec<u32> = (0..(nf + nd) as u32).collect();
    // The relocations with the targets that may fold left out (they are
    // compared by class below). A defined function becomes `INVALID`, which
    // no import has: the signatures skip imports, so an import that looked
    // like a definition could trade places with one.
    {
        let mut seen = FxHashMap::with_capacity_and_hasher(nf, Default::default());
        for (k, (_, cf)) in funcs.iter().enumerate() {
            if !f_ok[k] {
                continue;
            }
            let relocs = RelocList(cf.relocs.iter().copied().map(|mut r| {
                r.target = match r.target {
                    RelocTarget::Func(f) if slot[f.index()] != u32::MAX => RelocTarget::Func(FuncId::INVALID),
                    RelocTarget::Data(_) => RelocTarget::Data(DataId(0)),
                    t => t,
                };
                r
            }));
            class[k] = *seen.entry((&cf.code[..], relocs, &cf.unwind, &cf.lsda[..], tag(k), &cf.jump_tables[..])).or_insert(k as u32);
        }
    }
    {
        let mut seen = FxHashMap::with_capacity_and_hasher(nd, Default::default());
        for (i, d) in decls.datas.iter().enumerate() {
            if !d_ok[i] {
                continue;
            }
            let relocs = RelocList(d.relocs.iter().copied().map(|mut r| {
                r.target = match r.target {
                    IrSymbol::Func(f) if slot[f.index()] != u32::MAX => IrSymbol::Func(FuncId::INVALID),
                    IrSymbol::Data(_) => IrSymbol::Data(DataId(0)),
                    t => t,
                };
                r
            }));
            class[nf + i] = *seen.entry((&d.bytes[..], relocs, dtag(i))).or_insert((nf + i) as u32);
        }
    }
    // Only a class with multiple members and relocations can split. Include
    // its representative so that numbering stays in first-member order.
    let candidates: Vec<_> = {
        let mut can_split = vec![false; class.len()];
        for (n, &c) in class.iter().enumerate() {
            if n != c as usize {
                let has_relocs = if n < nf { !funcs[n].1.relocs.is_empty() } else { !decls.datas[n - nf].relocs.is_empty() };
                can_split[c as usize] = has_relocs;
            }
        }
        (0..class.len()).filter(|&n| can_split[class[n] as usize]).collect()
    };
    let mut next = Vec::with_capacity(candidates.len());
    // Flat signature pool + intrusive hash chains avoid per-class Vec allocations.
    let mut sig_pool: Vec<u32> = Vec::with_capacity(candidates.len() * 4);
    let mut entries: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(candidates.len());
    let mut heads: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(candidates.len(), Default::default());
    for _ in 0..MAX_ROUNDS {
        sig_pool.clear();
        entries.clear();
        heads.clear();
        let mut changed = false;
        next.clear();
        for &n in &candidates {
            let start = sig_pool.len();
            sig_pool.push(class[n]);
            if n < nf {
                for r in &funcs[n].1.relocs {
                    match r.target {
                        RelocTarget::Func(f) if slot[f.index()] != u32::MAX => sig_pool.push(class[slot[f.index()] as usize]),
                        RelocTarget::Data(d) => sig_pool.push(class[nf + d.index()]),
                        _ => {}
                    }
                }
            } else {
                for r in &decls.datas[n - nf].relocs {
                    match r.target {
                        IrSymbol::Func(f) if slot[f.index()] != u32::MAX => sig_pool.push(class[slot[f.index()] as usize]),
                        IrSymbol::Data(d) => sig_pool.push(class[nf + d.index()]),
                        _ => {}
                    }
                }
            }
            let slice = &sig_pool[start..];
            let mut h = rustc_hash::FxHasher::default();
            slice.hash(&mut h);
            let hash = h.finish();
            let mut found = None;
            if let Some(&head) = heads.get(&hash) {
                let mut cur = head;
                while cur != u32::MAX {
                    let (es, el, rep, nxt) = entries[cur as usize];
                    if &sig_pool[es as usize..es as usize + el as usize] == slice {
                        found = Some(rep);
                        break;
                    }
                    cur = nxt;
                }
            }
            let c = match found {
                Some(c) => {
                    sig_pool.truncate(start);
                    c
                }
                None => {
                    let prev_head = heads.get(&hash).copied().unwrap_or(u32::MAX);
                    let idx = entries.len() as u32;
                    entries.push((start as u32, (sig_pool.len() - start) as u32, n as u32, prev_head));
                    heads.insert(hash, idx);
                    n as u32
                }
            };
            next.push(c);
            changed |= c != class[n];
        }
        if !changed {
            let dcanon = class[nf..].iter().map(|&c| c - nf as u32).collect();
            class.truncate(nf);
            return Some((class, dcanon));
        }
        for (&n, &c) in candidates.iter().zip(&next) {
            class[n] = c;
        }
    }
    None
}

/// Folding to a fixed point from below: what is identical folds, then
/// what became identical. It misses the cycles.
fn fixed_point(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    slot: &[u32],
    f_ok: &[bool],
    d_ok: &[bool],
    tag: &dyn Fn(usize) -> u32,
    dtag: &dyn Fn(usize) -> u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut fcanon: Vec<u32> = (0..funcs.len() as u32).collect();
    let mut dcanon: Vec<u32> = (0..decls.datas.len() as u32).collect();
    for _ in 0..8 {
        let mut changed = false;
        {
            // Sized for every function: a table that grows hashes the code
            // of all its keys again, each time.
            let mut seen: FxHashMap<FunctionKey<'_>, u32> = FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
            for (k, (_, cf)) in funcs.iter().enumerate() {
                if !f_ok[k] || fcanon[k] != k as u32 {
                    continue;
                }
                let relocs = cf
                    .relocs
                    .iter()
                    .map(|r| {
                        let mut r = *r;
                        r.target = match r.target {
                            RelocTarget::Func(f) if slot[f.index()] != u32::MAX => {
                                RelocTarget::Func(funcs[fcanon[slot[f.index()] as usize] as usize].0)
                            }
                            RelocTarget::Data(d) => RelocTarget::Data(DataId::new(dcanon[d.index()] as usize)),
                            t => t,
                        };
                        r
                    })
                    .collect();
                match seen.entry((&cf.code[..], relocs, &cf.unwind, &cf.lsda[..], tag(k), &cf.jump_tables[..])) {
                    Entry::Occupied(e) => {
                        fcanon[k] = *e.get();
                        changed = true;
                    }
                    Entry::Vacant(e) => {
                        e.insert(k as u32);
                    }
                }
            }
        }
        {
            let mut seen: FxHashMap<(&[u8], Vec<forge_ir::DataReloc>, u32), u32> =
                FxHashMap::with_capacity_and_hasher(decls.datas.len(), Default::default());
            for (i, d) in decls.datas.iter().enumerate() {
                if !d_ok[i] || dcanon[i] != i as u32 {
                    continue;
                }
                let relocs = d
                    .relocs
                    .iter()
                    .map(|r| {
                        let mut r = *r;
                        r.target = match r.target {
                            IrSymbol::Func(f) if slot[f.index()] != u32::MAX => {
                                IrSymbol::Func(funcs[fcanon[slot[f.index()] as usize] as usize].0)
                            }
                            IrSymbol::Data(t) => IrSymbol::Data(DataId::new(dcanon[t.index()] as usize)),
                            t => t,
                        };
                        r
                    })
                    .collect();
                match seen.entry((&d.bytes[..], relocs, dtag(i))) {
                    Entry::Occupied(e) => {
                        dcanon[i] = *e.get();
                        changed = true;
                    }
                    Entry::Vacant(e) => {
                        e.insert(i as u32);
                    }
                }
            }
        }
        if !changed {
            break;
        }
        // A representative precedes what folds into it.
        for k in 0..fcanon.len() {
            fcanon[k] = fcanon[fcanon[k] as usize];
        }
        for i in 0..dcanon.len() {
            dcanon[i] = dcanon[dcanon[i] as usize];
        }
    }
    (fcanon, dcanon)
}

/// Whether `d` is an anonymous constant allocation (see [`ANON_DATA_PREFIX`]).
pub(crate) fn is_anon_const(d: &forge_ir::DataDecl) -> bool {
    d.linkage == Linkage::Local
        && d.kind == DataKind::ReadOnly
        && !d.bytes.is_empty()
        && d.section.is_none()
        && d.name.starts_with(ANON_DATA_PREFIX)
}

/// Content keys of the anonymous constant allocations: two allocations
/// with the same key have the same contents in every object file of a
/// link, so the linker may keep one of them (a crate's copies of the
/// source paths, panic messages and `Location`s of the generic code it
/// instantiates are the same as the other crates').
///
/// The key hashes the alignment, the bytes and the relocations; a
/// relocation target is named by its key when it is an anonymous constant
/// and by its symbol name otherwise. An allocation that refers to a local
/// symbol has no key (the name means something else in another object),
/// nor does one on a reference cycle.
pub(crate) fn content_keys(decls: &ModuleDecls, dcanon: &[u32], rep_align: &[u32]) -> Vec<Option<u128>> {
    use std::hash::Hasher;
    #[derive(Clone, Copy)]
    enum State {
        New,
        Busy,
        Done(Option<u128>),
    }
    fn key(
        decls: &ModuleDecls,
        dcanon: &[u32],
        rep_align: &[u32],
        state: &mut [State],
        meta: &mut Vec<u8>,
        i: usize,
        depth: u32,
    ) -> Option<u128> {
        match state[i] {
            State::Done(k) => return k,
            State::Busy => return None,
            State::New => {}
        }
        state[i] = State::Busy;
        let base = meta.len();
        let k = (|| {
            let d = &decls.datas[i];
            if !is_anon_const(d) || depth > 100 {
                return None;
            }
            // Everything but the bytes, as fixed-size fields and
            // length-prefixed names: hashed in one call (a hasher call
            // costs more than hashing a few bytes). Keep `rep_align[i]` in the
            // key so cross-object weak coalescing never picks a lower-aligned atom.
            meta.extend_from_slice(&rep_align[i].to_le_bytes());
            meta.extend_from_slice(&(d.bytes.len() as u64).to_le_bytes());
            meta.extend_from_slice(&(d.relocs.len() as u64).to_le_bytes());
            let name = |meta: &mut Vec<u8>, tag: u8, name: &str| {
                meta.push(tag);
                meta.extend_from_slice(&(name.len() as u64).to_le_bytes());
                meta.extend_from_slice(name.as_bytes());
            };
            for r in &d.relocs {
                meta.extend_from_slice(&r.offset.to_le_bytes());
                meta.extend_from_slice(&r.addend.to_le_bytes());
                match r.target {
                    IrSymbol::Func(f) => {
                        let f = decls.func(f);
                        if f.linkage == Linkage::Local {
                            return None;
                        }
                        name(meta, b'f', &f.name);
                    }
                    IrSymbol::Data(t) => {
                        let t = dcanon[t.index()] as usize;
                        let td = &decls.datas[t];
                        if is_anon_const(td) {
                            let k = key(decls, dcanon, rep_align, state, meta, t, depth + 1)?;
                            meta.push(b'c');
                            meta.extend_from_slice(&k.to_le_bytes());
                        } else if td.linkage == Linkage::Local {
                            return None;
                        } else {
                            name(meta, b'd', &td.name);
                        }
                    }
                }
            }
            // Two SipHash values of the same input under different
            // prefixes: a 128-bit key.
            let mut h = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
            h[1].write_u8(0x5a);
            let slice = &meta[base..];
            for h in &mut h {
                h.write(slice);
                h.write(&d.bytes);
            }
            Some(((h[0].finish() as u128) << 64) | h[1].finish() as u128)
        })();
        meta.truncate(base);
        state[i] = State::Done(k);
        k
    }
    let mut state = vec![State::New; decls.datas.len()];
    let mut meta = Vec::with_capacity(256);
    (0..decls.datas.len())
        .map(|i| if dcanon[i] == i as u32 { key(decls, dcanon, rep_align, &mut state, &mut meta, i, 0) } else { None })
        .collect()
}

/// A 128-bit key of `bytes`: like [`content_keys`], without relocations.
pub(crate) fn bytes_key(bytes: &[u8]) -> u128 {
    use std::hash::Hasher;
    let mut h = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
    h[1].write_u8(0x5a);
    for h in &mut h {
        h.write(bytes);
    }
    ((h[0].finish() as u128) << 64) | h[1].finish() as u128
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{Reloc, RelocKind};

    /// `bl target; ret` after `nops` nops.
    fn calls(d: &ModuleDecls, name: &str, target: &str, nops: usize) -> (FuncId, CompiledFunction) {
        let words = std::iter::repeat_n(0xD503_201Fu32, nops).chain([0x9400_0000, 0xD65F_03C0]);
        let cf = CompiledFunction {
            lines: Vec::new(),
            code: words.flat_map(|w| w.to_le_bytes()).collect(),
            relocs: vec![Reloc { offset: 4 * nops as u32, kind: RelocKind::Arm64Call26, target: RelocTarget::Func(d.func_by_name(target).unwrap()), addend: 0 }],
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            num_insts: nops as u32 + 2,
            lsda: Vec::new(),
            cold: false,
            ..Default::default()
        };
        (d.func_by_name(name).unwrap(), cf)
    }

    #[test]
    fn copies_of_recursive_functions_fold() {
        let names = ["a", "b", "p1", "q1", "p2", "q2", "c", "e", "x", "y", "z"];
        let ir: String =
            names.iter().map(|n| format!("func @{n}() local {{\nblock0:\n  return\n}}\n")).chain(["decl @ext() import\n".to_string()]).collect();
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let d = &m.decls;
        let funcs = vec![
            // Two copies of a function that calls itself.
            calls(d, "a", "a", 0),
            calls(d, "b", "b", 0),
            // Two copies of a pair that call each other.
            calls(d, "p1", "q1", 1),
            calls(d, "q1", "p1", 2),
            calls(d, "p2", "q2", 1),
            calls(d, "q2", "p2", 2),
            // The code of `a`, calling something else.
            calls(d, "c", "ext", 0),
            calls(d, "e", "p1", 0),
            // A chain: `x` and `y` have the same code, and `y` calls what
            // `x` calls only once `z` is told apart from `a`.
            calls(d, "x", "a", 3),
            calls(d, "y", "z", 3),
            calls(d, "z", "ext", 0),
        ];
        let (fcanon, _) = fold_identical(d, &funcs, true);
        //                 a  b  p1 q1 p2 q2 c  e  x  y  z
        assert_eq!(fcanon, [0, 0, 2, 3, 2, 3, 6, 7, 8, 9, 6]);
        // The fixed point from below folds none of the cycles.
        let slot: Vec<u32> = (0..d.funcs.len()).map(|i| funcs.iter().position(|f| f.0.index() == i).map_or(u32::MAX, |k| k as u32)).collect();
        let (fcanon, _) = fixed_point(d, &funcs, &slot, &vec![true; funcs.len()], &[], &|_| 0, &|_| 0);
        assert_eq!(fcanon, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6]);
    }

    /// An import that is the module's first function must not look like a
    /// defined one: these two name `ext` and `g` in opposite order.
    #[test]
    fn swapped_import_and_definition_do_not_fold() {
        assert_eq!(fold_swapped().0, [0, 1, 2]);
    }

    #[test]
    fn tables_with_swapped_import_and_definition_do_not_fold() {
        assert_eq!(fold_swapped().1, [0, 1]);
    }

    fn fold_swapped() -> (Vec<u32>, Vec<u32>) {
        let ir = r#"
decl @ext() import
func @g() local {
block0:
  return
}
func @ab() local {
block0:
  return
}
func @ba() local {
block0:
  return
}
data @__forge_alloc.0 local rodata align 8 zero 16 reloc 0 @ext reloc 8 @g
data @__forge_alloc.1 local rodata align 8 zero 16 reloc 0 @g reloc 8 @ext
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        assert_eq!(d.func_by_name("ext"), Some(FuncId(0)));
        // `bl first; bl second; ret`.
        let two = |name: &str, targets: [&str; 2]| {
            let (id, mut cf) = calls(d, name, targets[0], 0);
            cf.code = [0x9400_0000u32, 0x9400_0000, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut second = cf.relocs[0];
            (second.offset, second.target) = (4, RelocTarget::Func(d.func_by_name(targets[1]).unwrap()));
            cf.relocs.push(second);
            (id, cf)
        };
        let funcs = vec![calls(d, "g", "g", 1), two("ab", ["ext", "g"]), two("ba", ["g", "ext"])];
        fold_identical(d, &funcs, true)
    }

    #[test]
    fn alignment_agnostic_and_hot_cold_unified_folding() {
        let ir = r#"
data @__forge_alloc.0 local rodata align 1 = "\01\02\03\04\05\06\07\08"
data @__forge_alloc.1 local rodata align 16 = "\01\02\03\04\05\06\07\08"
data @__forge_alloc.2 local rodata align 16 = "\01\02\03\04\05\06\07\08"
func @cold_lo() export {
block0:
  return
}
func @hot_hi() export {
block0:
  return
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let d = &m.decls;
        let body = vec![0x90, 0xC3];
        let funcs = vec![
            (
                d.func_by_name("cold_lo").unwrap(),
                CompiledFunction { code: body.clone(), align: 4, cold: true, ..Default::default() },
            ),
            (
                d.func_by_name("hot_hi").unwrap(),
                CompiledFunction { code: body, align: 16, cold: false, ..Default::default() },
            ),
        ];
        let (fcanon, dcanon) = fold_identical(d, &funcs, true);
        assert_eq!(fcanon, [0, 0]);
        assert_eq!(dcanon, [0, 0, 0]);
        let (rep_falign, rep_cold) = func_rep_props(&funcs, &fcanon);
        assert_eq!(rep_falign[0], 16);
        assert!(!rep_cold[0]);
        let rep_dalign = data_rep_align(d, &dcanon);
        assert_eq!(rep_dalign[0], 16);
        // `content_keys` hashes `rep_align[i]` (16), not the representative's
        // original lower alignment (1), so cross-object coalescing matches an
        // align-16 standalone constant and never coalesces with an align-1 one.
        let keys = content_keys(d, &dcanon, &rep_dalign);
        let standalone16 = forge_ir::parse::parse_module(
            r#"data @__forge_alloc.0 local rodata align 16 = "\01\02\03\04\05\06\07\08""#,
        )
        .unwrap();
        let k16 = content_keys(&standalone16.decls, &[0], &[16]);
        let standalone1 = forge_ir::parse::parse_module(
            r#"data @__forge_alloc.0 local rodata align 1 = "\01\02\03\04\05\06\07\08""#,
        )
        .unwrap();
        let k1 = content_keys(&standalone1.decls, &[0], &[1]);
        assert_eq!(keys[0], k16[0]);
        assert_ne!(keys[0], k1[0]);
    }
}
