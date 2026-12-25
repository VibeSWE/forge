//! Remove unused ABI arguments late, while every call of a local,
//! non-address-taken function can still be rewritten together.

use forge_ir::{ArgPurpose, CallConv, FuncId, Inst, InstData, Linkage, Module, Symbol, ValueDef};
use smallvec::SmallVec;

/// Only optimize calls whose original SysV signature exceeds the
/// integer register budget, with no special ABI parameter passing.
pub(crate) fn run(m: &mut Module) -> usize {
    if m.decls.debug.is_some() {
        return 0;
    }
    let nf = m.decls.funcs.len();
    let mut keep = vec![None; nf];
    for (id, f) in m.defined_funcs() {
        let d = m.decls.func(id);
        let sig = &d.sig;
        if f.opt_cap == 1
            || d.linkage != Linkage::Local
            || d.drop_glue
            || d.wasm_import.is_some()
            || f.sig != *sig
            || sig.call_conv != CallConv::Default
            || sig.variadic_from.is_some()
            || sig.params.iter().chain(&sig.returns).any(|p| p.purpose != ArgPurpose::Normal || p.ty.bits() > 64)
            || sig.params.iter().filter(|p| p.ty.is_int()).count() <= 6
        {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        if f.block_params(entry).len() != sig.params.len() {
            continue;
        }
        let mut live = vec![false; sig.params.len()];
        // An already aliased entry definition is unusual. Avoid editing it
        // without also proving why its ABI value was replaced.
        if f.block_params(entry).iter().any(|&p| f.resolve(p) != p) {
            continue;
        }
        for (_, i) in f.layout_insts() {
            f.for_each_arg(i, |v| {
                if let ValueDef::Param(b, n) = f.value_def(v) && b == entry {
                    live[n as usize] = true;
                }
            });
        }
        if live.iter().zip(&sig.params).any(|(&used, p)| !used && p.ty.is_int()) {
            keep[id.index()] = Some(live);
        }
    }
    if keep.iter().all(Option::is_none) {
        return 0;
    }
    // The personality routine is named in unwind metadata, and a relocation
    // or symbol_addr can feed a call whose real callee is not in its IR.
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        keep[p.index()] = None;
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                keep[g.index()] = None;
            }
        }
    }
    let mut sites: Vec<SmallVec<[(FuncId, Inst); 2]>> = vec![SmallVec::new(); nf];
    for (caller, f) in m.defined_funcs() {
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => keep[g.index()] = None,
                InstData::Call { callee, args } => {
                    if let Some(live) = &keep[callee.index()] {
                        if f.opt_cap != 1 && f.list(args).len() == live.len() {
                            sites[callee.index()].push((caller, i));
                        } else {
                            keep[callee.index()] = None;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut touched = vec![false; nf];
    let mut removed = 0;
    for (g, live) in keep.iter().enumerate() {
        let Some(live) = live else { continue };
        if sites[g].is_empty() {
            continue;
        }
        let f = m.bodies[g].as_mut().unwrap();
        let entry = f.entry_block().unwrap();
        f.retain_block_params(entry, live);
        let mut next = 0;
        let remap: Vec<Option<u32>> = live.iter().map(|&used| {
            if !used {
                return None;
            }
            let i = next;
            next += 1;
            Some(i)
        }).collect();
        f.ro_args.retain_mut(|(p, _)| remap_index(p, &remap));
        f.deref_args.retain_mut(|(p, _)| remap_index(p, &remap));
        f.noalias_args.retain_mut(|p| remap_index(p, &remap));
        let mut rm = live.iter();
        f.sig.params.retain(|_| *rm.next().unwrap());
        let d = &mut m.decls.funcs[g];
        d.sig = f.sig.clone();
        d.nocapture = remap.iter().enumerate().take(u32::BITS as usize).fold(0, |mask, (old, new)| {
            mask | new.filter(|_| d.nocapture & (1 << old) != 0).map_or(0, |new| 1 << new)
        });
        removed += live.len() - f.sig.params.len();
        touched[g] = true;
        for &(caller, i) in &sites[g] {
            let f = m.bodies[caller.index()].as_mut().unwrap();
            let InstData::Call { callee, args } = *f.inst(i) else { unreachable!() };
            let narrowed: SmallVec<[_; 8]> = f.list(args).iter().zip(live).filter_map(|(&v, &used)| used.then_some(v)).collect();
            let args = f.make_list(&narrowed);
            // Invoke is a separate terminator immediately after the call: its
            // arguments and edges remain unchanged, as do the call results.
            *f.inst_mut(i) = InstData::Call { callee, args };
            touched[caller.index()] = true;
        }
    }
    for (f, changed) in m.bodies.iter_mut().zip(touched) {
        if changed {
            let f = f.as_mut().unwrap();
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    }
    removed
}

fn remap_index(p: &mut u32, remap: &[Option<u32>]) -> bool {
    if let Some(n) = remap[*p as usize] {
        *p = n;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::run;
    use forge_ir::{InstData, parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
func @inner(i64, i64, i64, i64, i64, i64, i64, f64) -> i64 local noinline {
  ro_args 0 8 5 16
  noalias_args 0 5
  deref_args 2 8 5 16
block0(a: i64, b: i64, c: i64, d: i64, e: i64, k: i64, g: i64, x: f64):
  r = iadd k, g
  return r
}
func @caller(i64, i64, f64) -> i64 export {
block0(p: i64, q: i64, x: f64):
  r = call @inner(p, p, p, p, p, p, q, x)
  return r
}
"#;

    #[test]
    fn removes_dead_args_and_preserves_parameter_metadata() {
        let mut m = parse_module(SOURCE).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("inner").unwrap();
        m.decls.funcs[id.index()].nocapture = (1 << 0) | (1 << 5);
        assert_eq!(run(&mut m), 6);
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(f.sig.params.len(), 2);
        assert_eq!(f.ro_args, [(0, 16)]);
        assert_eq!(f.deref_args, [(0, 16)]);
        assert_eq!(f.noalias_args, [0]);
        assert_eq!(m.decls.func(id).nocapture, 1);
        let g = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
        let original = g.block_params(g.entry_block().unwrap());
        assert!(g.layout_insts().any(|(_, i)| {
            matches!(*g.inst(i), InstData::Call { callee, args }
                if callee == id && g.list(args) == &original[..2])
        }));
    }

    #[test]
    fn keeps_the_signature_when_caller_or_callee_is_capped_at_o1() {
        for name in ["inner", "caller"] {
            let mut m = parse_module(SOURCE).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            m.bodies[id.index()].as_mut().unwrap().opt_cap = 1;
            assert_eq!(run(&mut m), 0);
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn keeps_invoke_edges_and_side_effecting_argument_evaluation() {
        let source = SOURCE.replace("  r = call @inner(p", "  q0 = call @make()\n  r = call @inner(q0")
            .replace("  r = call @inner(q0, p, p, p, p, p, q, x)\n  return r",
                "  r = call @inner(q0, p, p, p, p, p, q, x)\n  invoke block1, unwind block2\nblock1:\n  return r\nblock2: cold\n  exception = landingpad\n  trap 1");
        let source = format!("unwind\ndecl @make() -> i64 import\n{source}");
        let mut m = parse_module(&source).unwrap_or_else(|e| panic!("{e}\n{source}"));
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{source}"));
        assert_eq!(run(&mut m), 6);
        verify_module(&m).unwrap();
        let g = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
        let make = m.decls.func_by_name("make").unwrap();
        assert!(g.layout_insts().any(|(_, i)| matches!(g.inst(i), InstData::Call { callee, .. } if *callee == make)));
        assert!(g.layout_insts().any(|(_, i)| matches!(g.inst(i), InstData::Invoke { .. })));
    }

    #[test]
    fn excludes_address_escapes_and_nonlocal_abis() {
        let via_code = SOURCE.replace("r = call @inner", "ptr = symbol_addr @inner\n  store ptr, p\n  r = call @inner");
        let via_data = format!(r#"{SOURCE}
 data @fp local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @inner
"#);
        let via_export = SOURCE.replace("local noinline", "export noinline");
        for source in [via_code, via_data, via_export] {
            let mut m = parse_module(&source).unwrap_or_else(|e| panic!("{e}\n{source}"));
            verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{source}"));
            assert_eq!(run(&mut m), 0, "{source}");
        }
    }

    #[test]
    fn pipeline_runs_without_a_flag_on_linux_x86_64_only_at_o2_and_above() {
        use crate::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};
        for (target, level, expected) in [
            ("x86_64-unknown-linux-gnu", OptLevel::O2, 2),
            ("x86_64-unknown-linux-gnu", OptLevel::O3, 2),
            ("x86_64-unknown-linux-gnu", OptLevel::O0, 8),
            ("x86_64-unknown-linux-gnu", OptLevel::O1, 8),
            ("x86_64-pc-windows-msvc", OptLevel::O3, 8),
            ("x86_64-apple-darwin", OptLevel::O3, 8),
            ("aarch64-unknown-linux-gnu", OptLevel::O3, 8),
        ] {
            let mut m = parse_module(SOURCE).unwrap();
            optimize_module_hooked_for_target(&mut m, level, None, target, InlinePolicy::Default);
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("inner").unwrap();
            assert_eq!(m.decls.func(id).sig.params.len(), expected, "{target} {level:?}");
        }
    }
}
