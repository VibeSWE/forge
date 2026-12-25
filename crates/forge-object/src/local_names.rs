//! Names of the object-local functions in the symbol table.
//!
//! * Rust v0 symbols keep their item path. The optional instantiating crate
//!   disambiguates copies that can meet at link time.
//! * Hot/cold splitting names what it moves out of `f` as `f.cold.N`, which
//!   tells tools (BOLT, profilers) that the code is a part of `f` and that
//!   only `f` enters it. The passes that run later can merge `f` or the
//!   fragment with another function, put a thunk between them or rename `f`,
//!   so the names are settled here, where nothing changes anymore.

use forge_codegen::{CompiledFunction, RelocKind, RelocTarget};
use forge_ir::{FuncDecl, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol, cold_fragment_name};
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;

/// The functions whose symbol is not named after their declaration.
#[derive(Default)]
pub(crate) struct LocalNames<'a> {
    names: FxHashMap<FuncId, Cow<'a, str>>,
    /// Functions a `.cold.N` symbol of this object is named after.
    split: FxHashSet<FuncId>,
}

impl LocalNames<'_> {
    /// The symbol name of `id`, declared as `d` (see
    /// [`parse_symbol_name`](crate::parse_symbol_name)).
    pub(crate) fn name<'d>(&'d self, id: FuncId, d: &'d FuncDecl) -> &'d str {
        self.names.get(&id).map_or(&d.name, |n| n)
    }

    /// The symbol name of `id` when it differs from its declaration's.
    pub(crate) fn renamed(&self, id: FuncId) -> Option<&str> {
        self.names.get(&id).map(|n| &**n)
    }

    /// Whether this object has `.cold.N` symbols.
    pub(crate) fn has_split(&self) -> bool {
        !self.split.is_empty()
    }

    /// Whether a `.cold.N` symbol of this object is named after `id`.
    pub(crate) fn is_split(&self, id: FuncId) -> bool {
        self.split.contains(&id)
    }
}

/// Whether `d` is a forwarding function made by the compiler: it is nothing
/// a profile or a debugger should name (linker-private on Mach-O).
pub(crate) fn is_forwarder(d: &FuncDecl) -> bool {
    d.linkage == Linkage::Local
        && (d.name.starts_with("forge_cold_args_") || d.name.starts_with("forge.shared."))
}

fn item_path(name: &str) -> Option<&str> {
    if !name.starts_with("_R") || name.contains(['.', '$']) {
        return None;
    }
    // rustc emits the instantiating crate either literally (a disambiguated
    // crate-root) or as a backreference. Validate both complete paths with
    // the v0 parser: these letters can also occur inside an identifier.
    let candidates = [name.rfind("Cs"), name.rfind('B')];
    let mut name_valid = None;
    for at in candidates.into_iter().flatten() {
        let prefix = &name[..at];
        if rustc_demangle::try_demangle(prefix).is_ok() {
            if *name_valid.get_or_insert_with(|| rustc_demangle::try_demangle(name).is_ok()) {
                return Some(prefix);
            }
            return None;
        }
    }
    None
}

pub(crate) fn local_names<'a>(
    decls: &'a ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
) -> LocalNames<'a> {
    let mut names = LocalNames::default();
    if decls.whole_program && decls.debug.is_none() {
        shorten_item_paths(decls, funcs, fcanon, &mut names);
    }
    name_fragments(decls, funcs, fcanon, &mut names);
    names
}

fn shorten_item_paths<'a>(
    decls: &'a ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
    names: &mut LocalNames<'a>,
) {
    let mut owners = FxHashMap::default();
    for (k, (id, _)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        let d = decls.func(*id);
        if d.linkage == Linkage::Local
            && let Some(path) = item_path(&d.name)
            && decls.func_by_name(path).is_none()
            && decls.data_by_name(path).is_none()
        {
            // Reserve the shortened name for one definition. Keeping the
            // longest removable suffix saves the most string-table bytes.
            owners
                .entry(path)
                .and_modify(|owner| {
                    if decls.func(*owner).name.len() < d.name.len() {
                        *owner = *id;
                    }
                })
                .or_insert(*id);
        }
    }
    for (name, owner) in owners {
        names.names.insert(owner, Cow::Borrowed(name));
    }
}

/// What enters a function of the object.
#[derive(Clone, Copy, PartialEq)]
enum Entered {
    Never,
    /// Direct calls and jumps of one function (its index in `funcs`).
    By(u32),
    /// Several functions, an address, or code of other objects.
    Anywhere,
}

/// Names each `<f>.cold.<N>` after the function that enters it. A fragment
/// that several functions share (or that anything but a plain function
/// enters) is a function of its own: `<f>.forge_cold.<N>`, where tools see
/// no fragment.
fn name_fragments(
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
    names: &mut LocalNames<'_>,
) {
    let fragment = |k: usize| {
        let d = decls.func(funcs[k].0);
        if d.linkage == Linkage::Local {
            cold_fragment_name(&d.name)
        } else {
            None
        }
    };
    let mut entered: FxHashMap<u32, Entered> = (0..funcs.len())
        .filter(|&k| fragment(k).is_some())
        .map(|k| (fcanon[k], Entered::Never))
        .collect();
    if entered.is_empty() {
        return;
    }
    let mut slot = vec![u32::MAX; decls.funcs.len()];
    for (k, (id, _)) in funcs.iter().enumerate() {
        slot[id.index()] = fcanon[k];
        // Another symbol other objects can name has this address.
        if decls.func(*id).linkage != Linkage::Local
            && let Some(e) = entered.get_mut(&fcanon[k])
        {
            *e = Entered::Anywhere;
        }
    }
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let k = k as u32;
        if fcanon[k as usize] != k {
            continue;
        }
        // The linker may replace the code of a weak function and keep its
        // name. A fragment has no fragments.
        let d = decls.func(*id);
        let parent =
            d.linkage != Linkage::Weak && !is_forwarder(d) && fragment(k as usize).is_none();
        for r in &cf.relocs {
            if let RelocTarget::Func(f) = r.target
                && slot[f.index()] != k
                && let Some(e) = entered.get_mut(&slot[f.index()])
            {
                let call = matches!(r.kind, RelocKind::X86CallPc32 | RelocKind::Arm64Call26);
                let alone = *e == Entered::Never || *e == Entered::By(k);
                *e = if call && parent && alone {
                    Entered::By(k)
                } else {
                    Entered::Anywhere
                };
            }
        }
    }
    for r in decls
        .datas
        .iter()
        .filter(|d| d.linkage.is_definition())
        .flat_map(|d| &d.relocs)
    {
        if let IrSymbol::Func(f) = r.target
            && let Some(e) = entered.get_mut(&slot[f.index()])
        {
            *e = Entered::Anywhere;
        }
    }
    let mut taken: FxHashSet<String> = FxHashSet::default();
    for (k, (id, _)) in funcs.iter().enumerate() {
        let Some((made_from, n)) = fragment(k) else {
            continue;
        };
        let name = match entered[&fcanon[k]] {
            // Folded into another local function: no symbol.
            Entered::By(_) if fcanon[k] != k as u32 => continue,
            Entered::By(parent) => {
                let parent = funcs[parent as usize].0;
                names.split.insert(parent);
                let parent = names.name(parent, decls.func(parent));
                // Fragments made from other functions can have the number.
                let numbers = std::iter::once(n.to_owned()).chain((0u32..).map(|n| n.to_string()));
                numbers
                    .map(|n| format!("{parent}.cold.{n}"))
                    .find(|name| taken.insert(name.clone()))
                    .unwrap()
            }
            Entered::Never | Entered::Anywhere => format!("{made_from}.forge_cold.{n}"),
        };
        if name != decls.func(*id).name {
            names.names.insert(*id, Cow::Owned(name));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::Module;

    #[test]
    fn private_unique_item_paths_preserve_demangling() {
        let mut m = Module::new();
        m.decls.whole_program = true;
        let names = [
            ("_RNvC3foo3oneCs_3bar", Linkage::Local),
            ("_RNvC3foo3twoB2_", Linkage::Local),
            ("_RNvC3foo3dupCs_3bar", Linkage::Local),
            ("_RNvC3foo3dupCs_3baz", Linkage::Local),
            ("_RNvC3foo3pubCs_3bar", Linkage::Export),
            ("_RNvC3foo8abCs_3zz", Linkage::Local),
            ("_RNvC3foo3oldCs_3bar", Linkage::Local),
            ("_RNvC3foo3old", Linkage::Import),
        ];
        let funcs: Vec<_> = names
            .iter()
            .map(|(name, linkage)| {
                let id = m.declare_func(name, Default::default(), *linkage);
                (id, CompiledFunction::default())
            })
            .collect();
        let fcanon: Vec<u32> = (0..funcs.len() as u32).collect();
        let short = local_names(&m.decls, &funcs, &fcanon).names;
        assert_eq!(short.len(), 3);
        // One of the instantiations can use the path. Its sibling retains
        // its full spelling, so addresses remain distinguishable by name.
        assert_eq!(short[&funcs[2].0], "_RNvC3foo3dup");
        assert!(!short.contains_key(&funcs[3].0));
        for (i, expected) in ["_RNvC3foo3one", "_RNvC3foo3two"].iter().enumerate() {
            let value = &*short[&funcs[i].0];
            assert_eq!(value, *expected);
            assert_eq!(
                rustc_demangle::demangle(value).to_string(),
                rustc_demangle::demangle(names[i].0).to_string()
            );
        }
        m.decls.debug = Some(Default::default());
        assert!(local_names(&m.decls, &funcs, &fcanon).names.is_empty());
    }

    use crate::{ObjectOptions, Triple, write_object};
    use forge_codegen::{Arch, BinaryFormat, Reloc};
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    use std::collections::BTreeSet;

    /// A function of a test object: `size` units of code of its own, then a
    /// call of each of `calls`.
    struct Code {
        name: &'static str,
        size: usize,
        calls: &'static [&'static str],
    }

    fn f(name: &'static str, size: usize, calls: &'static [&'static str]) -> Code {
        Code { name, size, calls }
    }

    /// The object of `code`, in that order. `address` is a function whose
    /// address the last function takes.
    fn object(m: &Module, triple: &Triple, code: &[Code], address: Option<&str>) -> Vec<u8> {
        let x86 = triple.arch == Arch::X86_64;
        let id = |name: &str| {
            m.decls
                .func_by_name(name)
                .unwrap_or_else(|| panic!("{name}"))
        };
        let mut funcs = Vec::new();
        for c in code {
            let mut cf = CompiledFunction {
                align: 4,
                cold: c.name.contains("cold"),
                ..Default::default()
            };
            for _ in 0..c.size {
                cf.code.extend_from_slice(if x86 {
                    &[0x90; 4]
                } else {
                    &[0x1f, 0x20, 0x03, 0xd5]
                });
            }
            let mut refer = |name: &str, kinds: &[RelocKind]| {
                for &kind in kinds {
                    let offset = cf.code.len() as u32 + u32::from(x86);
                    cf.code.extend_from_slice(match kind {
                        RelocKind::X86CallPc32 => &[0xe8, 0, 0, 0, 0],
                        RelocKind::X86PcRel32 => &[0x05, 0, 0, 0, 0],
                        RelocKind::Arm64Call26 => &[0, 0, 0, 0x94],
                        RelocKind::Arm64Page21 => &[0, 0, 0, 0x90],
                        _ => &[0, 0, 0, 0x91],
                    });
                    cf.relocs.push(Reloc {
                        offset,
                        kind,
                        target: RelocTarget::Func(id(name)),
                        addend: 0,
                    });
                }
            };
            for name in c.calls {
                refer(
                    name,
                    if x86 {
                        &[RelocKind::X86CallPc32]
                    } else {
                        &[RelocKind::Arm64Call26]
                    },
                );
            }
            if let Some(name) = address
                && std::ptr::eq(c, code.last().unwrap())
            {
                refer(
                    name,
                    if x86 {
                        &[RelocKind::X86PcRel32]
                    } else {
                        &[RelocKind::Arm64Page21, RelocKind::Arm64PageOff12]
                    },
                );
            }
            cf.code.extend_from_slice(if x86 {
                &[0xc3]
            } else {
                &[0xc0, 0x03, 0x5f, 0xd6]
            });
            funcs.push((id(c.name), cf));
        }
        let opts = ObjectOptions {
            fold_identical: true,
            ..Default::default()
        };
        let bytes = write_object(triple, &m.decls, &funcs, &opts)
            .unwrap_or_else(|e| panic!("{triple:?}: {e}"));
        let mut streamed = Vec::new();
        crate::write_object_to(triple, &m.decls, &funcs, &opts, &mut streamed).unwrap();
        assert_eq!(streamed, bytes, "{triple:?}");
        bytes
    }

    /// The symbols of the fragments and of the functions of their own made
    /// from fragments, after checking that each fragment has its parent in
    /// the object, and that nothing else enters it.
    fn fragments(bytes: &[u8], what: &str) -> BTreeSet<String> {
        let obj = object::File::parse(bytes).unwrap();
        let macho = obj.format() == object::BinaryFormat::MachO;
        let functions: Vec<_> = obj
            .symbols()
            .filter(|s| {
                !matches!(
                    s.kind(),
                    object::SymbolKind::Section | object::SymbolKind::File
                )
            })
            .filter_map(|s| {
                let sec = s.section_index()?;
                let name = s.name().unwrap();
                let name = if macho {
                    name.strip_prefix('_').unwrap_or(name)
                } else {
                    name
                };
                obj.section_by_index(sec)
                    .unwrap()
                    .name()
                    .unwrap()
                    .contains("text")
                    .then(|| (name.to_string(), sec, s.address()))
            })
            .collect();
        let named = |at: (object::SectionIndex, u64)| -> Vec<&str> {
            functions
                .iter()
                .filter(|f| (f.1, f.2) == at)
                .map(|f| f.0.as_str())
                .collect()
        };
        for (name, sec, addr) in &functions {
            let Some((parent, _)) = cold_fragment_name(name) else {
                continue;
            };
            assert_eq!(
                functions.iter().filter(|f| f.0 == *name).count(),
                1,
                "{what}: {name} is ambiguous"
            );
            assert!(
                functions.iter().any(|f| f.0 == parent),
                "{what}: {name} has no {parent} in {functions:?}"
            );
            assert_eq!(
                named((*sec, *addr)),
                [name],
                "{what}: {name} is also another function"
            );
            for from in obj.sections().filter(|s| {
                !["eh_frame", "pdata", "unwind", "debug"]
                    .iter()
                    .any(|n| s.name().unwrap().contains(n))
            }) {
                for (at, r) in from.relocations() {
                    let object::RelocationTarget::Symbol(target) = r.target() else {
                        continue;
                    };
                    let target = obj.symbol_by_index(target).unwrap();
                    if (target.section_index(), target.address()) != (Some(*sec), *addr) {
                        continue;
                    }
                    let start = functions
                        .iter()
                        .filter(|f| f.1 == from.index() && f.2 <= at + from.address())
                        .map(|f| f.2)
                        .max();
                    let entering = start.map_or(Vec::new(), |start| named((from.index(), start)));
                    assert!(
                        entering.contains(&parent),
                        "{what}: {name} is entered from {entering:?} ({:?})",
                        from.name()
                    );
                }
            }
        }
        functions
            .into_iter()
            .map(|f| f.0)
            .filter(|n| n.contains(".cold.") || n.contains(".forge_cold."))
            .collect()
    }

    fn module(decls: &str) -> Module {
        let ir: String = decls
            .split_whitespace()
            .map(|d| {
                let (name, linkage) = d.split_once(':').unwrap_or((d, "local"));
                format!("func @{name}() {linkage} {{\nblock0:\n  return\n}}\n")
            })
            .collect();
        forge_ir::parse::parse_module(&ir).unwrap()
    }

    const TARGETS: [&str; 6] = [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "aarch64-pc-windows-msvc",
    ];

    #[track_caller]
    fn check(m: &Module, code: &[Code], address: Option<&str>, expected: &[&str]) {
        for target in TARGETS {
            let triple = Triple::parse(target).unwrap();
            // No folding there.
            if triple.format == BinaryFormat::Coff && triple.arch == Arch::Aarch64 {
                fragments(&object(m, &triple, code, address), target);
                continue;
            }
            let found = fragments(&object(m, &triple, code, address), target);
            assert_eq!(found.iter().collect::<Vec<_>>(), expected, "{target}");
        }
    }

    #[test]
    fn a_fragment_follows_the_shortened_name_of_its_parent() {
        let mut m =
            module("_RNvC3foo3oneCs_3bar _RNvC3foo3oneCs_3bar.cold.0 _RNvC3foo3oneCs_3bar.cold.1");
        let code = [
            f(
                "_RNvC3foo3oneCs_3bar",
                1,
                &["_RNvC3foo3oneCs_3bar.cold.1", "_RNvC3foo3oneCs_3bar.cold.0"],
            ),
            f("_RNvC3foo3oneCs_3bar.cold.0", 2, &[]),
            f("_RNvC3foo3oneCs_3bar.cold.1", 3, &[]),
        ];
        check(
            &m,
            &code,
            None,
            &["_RNvC3foo3oneCs_3bar.cold.0", "_RNvC3foo3oneCs_3bar.cold.1"],
        );
        m.decls.whole_program = true;
        check(
            &m,
            &code,
            None,
            &["_RNvC3foo3one.cold.0", "_RNvC3foo3one.cold.1"],
        );
    }

    #[test]
    fn a_fragment_that_functions_share_is_a_function() {
        let m = module("a a.cold.0 a.cold.1 b b.cold.0");
        // The same cold code in two functions, and code only `a` has.
        let code = [
            f("a", 1, &["a.cold.0", "a.cold.1"]),
            f("b", 2, &["b.cold.0"]),
            f("a.cold.0", 3, &[]),
            f("a.cold.1", 4, &[]),
            f("b.cold.0", 3, &[]),
        ];
        check(&m, &code, None, &["a.cold.1", "a.forge_cold.0"]);
    }

    #[test]
    fn fragments_of_folded_functions_follow_the_function_that_stays() {
        let m = module("a a.cold.0 b b.cold.0 b.cold.1 c c.cold.0");
        // `a` folds into `b`, and the fragment of `b` into the one of `a`.
        let code = [
            f("b", 1, &["b.cold.0"]),
            f("a", 1, &["a.cold.0"]),
            f("a.cold.0", 2, &[]),
            f("b.cold.0", 2, &[]),
        ];
        check(&m, &code, None, &["b.cold.0"]);
        // A pass made `b` call what was the fragment of `c`.
        let code = [
            f("b", 1, &["c.cold.0", "b.cold.0", "b.cold.1"]),
            f("c", 2, &[]),
            f("c.cold.0", 3, &[]),
            f("b.cold.0", 4, &[]),
            f("b.cold.1", 5, &[]),
        ];
        check(&m, &code, None, &["b.cold.0", "b.cold.1", "b.cold.2"]);
    }

    #[test]
    fn a_fragment_that_something_else_enters_is_a_function() {
        // A forwarding function calls it.
        let m = module("a a.cold.0 forge_cold_args_7 cold_export:export w:weak");
        let thunk = [
            f("a", 1, &["forge_cold_args_7"]),
            f("a.cold.0", 2, &[]),
            f("forge_cold_args_7", 3, &["a.cold.0"]),
        ];
        check(&m, &thunk, None, &["a.forge_cold.0"]);
        // Its address escapes: from code, then from data.
        let calls = [f("a.cold.0", 2, &[]), f("a", 1, &["a.cold.0"])];
        check(&m, &calls, None, &["a.cold.0"]);
        check(&m, &calls, Some("a.cold.0"), &["a.forge_cold.0"]);
        let mut with_table = module("a a.cold.0");
        let table =
            with_table
                .decls
                .declare_data("table", Linkage::Export, forge_ir::DataKind::ReadOnly);
        let target = IrSymbol::Func(with_table.decls.func_by_name("a.cold.0").unwrap());
        with_table.decls.define_data(
            table,
            8,
            vec![0; 8],
            vec![forge_ir::DataReloc {
                offset: 0,
                target,
                addend: 0,
            }],
        );
        check(&with_table, &calls, None, &["a.forge_cold.0"]);
        // An exported function has the same code, before or after it.
        for code in [
            [
                f("a", 1, &["a.cold.0"]),
                f("a.cold.0", 2, &[]),
                f("cold_export", 2, &[]),
            ],
            [
                f("a", 1, &["a.cold.0"]),
                f("cold_export", 2, &[]),
                f("a.cold.0", 2, &[]),
            ],
        ] {
            for target in TARGETS {
                let found = fragments(
                    &object(&m, &Triple::parse(target).unwrap(), &code, None),
                    target,
                );
                let folds = !target.starts_with("aarch64-pc");
                assert!(!folds || !found.contains("a.cold.0"), "{target}: {found:?}");
            }
        }
        // The linker can keep another definition of its parent.
        check(
            &m,
            &[f("w", 1, &["a.cold.0"]), f("a.cold.0", 2, &[])],
            None,
            &["a.forge_cold.0"],
        );
        // Nothing enters it.
        check(
            &m,
            &[f("a", 1, &[]), f("a.cold.0", 2, &[])],
            None,
            &["a.forge_cold.0"],
        );
    }

    #[test]
    fn a_slow_path_with_fragments_keeps_its_name_on_macho() {
        let mut m = module("a a.slow a.slow.cold.0 b b.slow");
        m.decls.whole_program = true;
        for name in ["a.slow", "b.slow"] {
            let id = m.decls.func_by_name(name).unwrap();
            m.decls.funcs[id.index()].inline = forge_ir::InlineHint::Never;
        }
        let code = [
            f("a", 1, &["a.slow"]),
            f("a.slow", 2, &["a.slow.cold.0"]),
            f("a.slow.cold.0", 3, &[]),
            f("b", 4, &["b.slow"]),
            f("b.slow", 5, &[]),
        ];
        check(&m, &code, None, &["a.slow.cold.0"]);
        let bytes = object(
            &m,
            &Triple::parse("aarch64-apple-darwin").unwrap(),
            &code,
            None,
        );
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(
            obj.symbol_by_name("_slow._b").is_some() && obj.symbol_by_name("_a.slow").is_some()
        );
    }

    #[test]
    fn elf_objects_with_fragments_have_a_file_symbol() {
        let m = module("a a.cold.0 b");
        let triple = Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let files = |code: &[Code]| {
            let bytes = object(&m, &triple, code, None);
            let obj = object::File::parse(&*bytes).unwrap();
            let kinds: Vec<_> = obj.symbols().map(|s| s.kind()).collect();
            let count = kinds
                .iter()
                .filter(|&&k| k == object::SymbolKind::File)
                .count();
            assert!(
                count == 0 || kinds[0] == object::SymbolKind::File,
                "{kinds:?}"
            );
            count
        };
        assert_eq!(files(&[f("a", 1, &["a.cold.0"]), f("a.cold.0", 2, &[])]), 1);
        assert_eq!(files(&[f("a", 1, &["b"]), f("b", 2, &[])]), 0);
    }

    #[test]
    fn debug_info_names_fragments_as_their_symbols() {
        let mut m = module("a a.cold.0 b b.cold.0 c c.cold.0");
        let funcs = m
            .decls
            .funcs
            .iter()
            .enumerate()
            .map(|(i, d)| forge_ir::DebugFunc {
                func: FuncId::new(i),
                name: "item".into(),
                linkage_name: d.name.clone(),
                file: 0,
                line: 1,
            });
        m.decls.debug = Some(Box::new(forge_ir::DebugInfo {
            producer: "forge".into(),
            name: "unit.rs".into(),
            comp_dir: "/src".into(),
            files: vec!["unit.rs".into()],
            funcs: funcs.collect(),
            vars: Vec::new(),
            level: forge_ir::DebugLevel::Full,
        }));
        let code = [
            f("a", 1, &["a.cold.0"]),
            f("b", 2, &["b.cold.0"]),
            f("c", 3, &["c.cold.0"]),
            f("a.cold.0", 4, &[]),
            f("b.cold.0", 4, &[]),
            f("c.cold.0", 5, &[]),
        ];
        for target in ["x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            let bytes = object(&m, &Triple::parse(target).unwrap(), &code, None);
            assert_eq!(
                fragments(&bytes, target).into_iter().collect::<Vec<_>>(),
                ["a.forge_cold.0", "c.cold.0"]
            );
            let obj = object::File::parse(&*bytes).unwrap();
            let strings = obj
                .section_by_name(".debug_str")
                .unwrap()
                .data()
                .unwrap()
                .to_vec();
            let has = |name: &str| strings.split(|&b| b == 0).any(|s| s == name.as_bytes());
            assert!(
                has("a.forge_cold.0") && has("c.cold.0") && !has("a.cold.0"),
                "{target}"
            );
        }
    }
}
