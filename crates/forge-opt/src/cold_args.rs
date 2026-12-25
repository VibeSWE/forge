//! Share the setup of repeated cold calls. A cold or no-return diagnostic
//! often receives the same constant arguments at many sites (a message, its
//! length, an element layout, an error code), even when a trailing source
//! location varies per site. One forwarding tail-call thunk materializes the
//! shared constants and forwards the remaining dynamic arguments.
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

type FixedArgs = SmallVec<[(u8, InstData); 4]>;

fn const_cost(d: InstData) -> usize {
    match d {
        InstData::SymbolAddr { .. } => 2,
        InstData::Iconst { imm, .. } if imm > 0xffff => 2,
        _ => 1,
    }
}

fn thunk(m: &mut Module, callee: FuncId, fixed: &[(u8, InstData)], cold: bool, opt_cap: u8, opt_size: OptSize) -> FuncId {
    let target = m.decls.func(callee);
    let orig_sig = target.sig.clone();
    let mut fixed_mask = 0u16;
    for &(pos, _) in fixed {
        fixed_mask |= 1u16 << pos;
    }
    let mut sig = orig_sig.clone();
    sig.params = orig_sig
        .params
        .iter()
        .enumerate()
        .filter(|&(idx, _)| fixed_mask & (1u16 << idx) == 0)
        .map(|(_, p)| *p)
        .collect();
    let prefix = if cold { "forge_cold_args_" } else { "forge.dealloc." };
    let mut name = format!("{prefix}{}", m.decls.funcs.len());
    while m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
        name.push('_');
    }
    let mut f = Function::new_with_ptr(&name, sig.clone(), m.decls.ptr_32);
    f.opt_cap = opt_cap;
    f.opt_size = opt_size;
    let entry = f.append_block();
    let dyn_params: SmallVec<[Value; 8]> = sig.params.iter().map(|p| f.append_block_param(entry, p.ty)).collect();
    let mut dyn_iter = dyn_params.into_iter();
    let mut args: SmallVec<[Value; 8]> = SmallVec::with_capacity(orig_sig.params.len());
    for (idx, p) in orig_sig.params.iter().enumerate() {
        if let Some(&(_, d)) = fixed.iter().find(|&&(pos, _)| pos as usize == idx) {
            let i = f.make_inst(d, &[p.ty]);
            f.append_inst(entry, i);
            args.push(f.first_result(i));
        } else {
            args.push(dyn_iter.next().unwrap());
        }
    }
    let args = f.make_list(&args);
    let returns: Vec<_> = sig.returns.iter().map(|p| p.ty).collect();
    let call = f.make_inst(InstData::Call { callee, args }, &returns);
    f.append_inst(entry, call);
    let results: Vec<_> = f.inst_results(call).collect();
    let args = f.make_list(&results);
    let ret = f.make_inst(InstData::Return { args }, &[]);
    f.append_inst(entry, ret);
    let (noreturn, nounwind) = (target.noreturn, target.nounwind);
    let id = m.declare_func(&name, sig, Linkage::Local);
    let decl = &mut m.decls.funcs[id.index()];
    decl.cold = cold;
    decl.noreturn = noreturn;
    decl.nounwind = nounwind;
    m.define_func(id, f);
    id
}

fn net_savings(nparams: usize, fixed: &[(u8, InstData)], nsites: usize) -> isize {
    if nsites < 2 || fixed.is_empty() {
        return 0;
    }
    let fixed_cost: isize = fixed.iter().map(|&(_, d)| const_cost(d) as isize).sum();
    let first_fixed = fixed.iter().map(|&(p, _)| p as usize).min().unwrap_or(nparams);
    let mut mask = 0u16;
    for &(p, _) in fixed {
        mask |= 1u16 << p;
    }
    // Dynamic arguments after the first fixed slot shift registers in the thunk.
    let shifted = (first_fixed..nparams).filter(|&i| mask & (1u16 << i) == 0).count() as isize;
    (nsites as isize - 1) * fixed_cost - shifted - 2
}

pub fn run(m: &mut Module) {
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    if funcs.is_empty() {
        return;
    }
    let decls = &m.decls;
    let scan_one = |id: FuncId, f: &Function| -> Vec<(FuncId, FixedArgs, FuncId, Inst)> {
        let mut found = Vec::new();
        let cold_caller = decls.func(id).cold;
        for &b in &f.layout {
            let cold_block = cold_caller || f.blocks[b.index()].cold;
            for &i in f.block_insts(b) {
                let InstData::Call { callee, args } = *f.inst(i) else { continue };
                let d = decls.func(callee);
                if !(d.cold || d.noreturn || cold_block)
                    || d.sig.variadic_from.is_some()
                    || d.sig.call_conv != CallConv::default()
                    || d.sig.params.len() > 8
                    || d.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal || p.ty.bits() > 64)
                    || d.name.starts_with("__forge_")
                    || d.name.starts_with("forge_cold_args_")
                {
                    continue;
                }
                let list = f.list(args);
                if list.len() != d.sig.params.len() {
                    continue;
                }
                let mut consts = FixedArgs::new();
                for (pos, &v) in list.iter().enumerate() {
                    if let Some(&data @ (InstData::Iconst { .. } | InstData::SymbolAddr { .. })) = f.value_inst_data(f.resolve(v)) {
                        consts.push((pos as u8, data));
                    }
                }
                if !consts.is_empty() {
                    found.push((callee, consts, id, i));
                }
            }
        }
        found
    };
    let n = funcs.len();
    let threads = forge_ir::threads::limit().min(n / 32 + 1);
    type ColdSite = (FuncId, FixedArgs, FuncId, Inst);
    let per_func: Vec<Vec<ColdSite>> = if threads <= 1 {
        funcs.iter().map(|&(id, f)| scan_one(id, f)).collect()
    } else {
        let slots: Vec<std::sync::Mutex<Vec<ColdSite>>> =
            (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let (id, f) = funcs[k];
                let res = scan_one(id, f);
                if !res.is_empty() {
                    *slots[k].lock().unwrap() = res;
                }
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    // Group sites by callee first so unique per-site constants (such as
    // `#[track_caller]` locations) do not split groups of otherwise matching constants.
    let mut by_callee: FxHashMap<FuncId, Vec<(FixedArgs, FuncId, Inst)>> = FxHashMap::default();
    let mut callee_order: Vec<FuncId> = Vec::new();
    for hits in per_func {
        for (callee, consts, id, i) in hits {
            let e = by_callee.entry(callee).or_insert_with(|| {
                callee_order.push(callee);
                Vec::new()
            });
            e.push((consts, id, i));
        }
    }
    let mut planned: Vec<PlannedGroup> = Vec::new();
    for callee in callee_order {
        let sites = by_callee.remove(&callee).unwrap();
        if sites.len() < 2 {
            continue;
        }
        let nparams = m.decls.func(callee).sig.params.len();
        let mut remaining: Vec<Option<(FixedArgs, FuncId, Inst)>> = sites.into_iter().map(Some).collect();
        // Up to two passes: first group by all shared constants at each site,
        // then retry leftover singletons dropping the rarest constant position.
        for round in 0..2 {
            let mut freq: FxHashMap<(u8, InstData), usize> = FxHashMap::default();
            for entry in remaining.iter().flatten() {
                for &kv in &entry.0 {
                    *freq.entry(kv).or_default() += 1;
                }
            }
            let mut groups_idx: FxHashMap<FixedArgs, usize> = FxHashMap::default();
            let mut groups: Vec<(FixedArgs, Vec<usize>)> = Vec::new();
            for (idx, entry) in remaining.iter().enumerate() {
                let Some((consts, _, _)) = entry else { continue };
                let mut shared: FixedArgs = consts.iter().copied().filter(|kv| freq.get(kv).copied().unwrap_or(0) >= 2).collect();
                if shared.is_empty() {
                    continue;
                }
                if round == 1 && shared.len() > 1 {
                    // Drop the lowest-frequency constant to merge sites that
                    // only disagree on one constant (e.g. element size).
                    let min_i = (0..shared.len()).min_by_key(|&k| freq[&shared[k]]).unwrap();
                    shared.remove(min_i);
                }
                let g = *groups_idx.entry(shared.clone()).or_insert_with(|| {
                    groups.push((shared, Vec::new()));
                    groups.len() - 1
                });
                groups[g].1.push(idx);
            }
            let mut any = false;
            for (fixed, idxs) in groups {
                if net_savings(nparams, &fixed, idxs.len()) < 2 {
                    continue;
                }
                let mut chosen = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (_, fid, inst) = remaining[idx].take().unwrap();
                    chosen.push((fid, inst));
                }
                planned.push((callee, fixed, chosen));
                any = true;
            }
            if !any && round == 0 {
                // Still allow round 1 to merge partial overlaps.
                continue;
            }
        }
    }
    apply(m, planned, true);
}

type PlannedGroup = (FuncId, FixedArgs, Vec<(FuncId, Inst)>);

/// A Vec or String drop passes the pointer and capacity in the first two
/// registers and often the same alignment in the third. Share the immediate
/// setup via a tail call, without shifting either dynamic argument. Run after
/// allocator redirection: a call already lowered to `free` needs no thunk.
pub fn share_dealloc_alignments(m: &mut Module) {
    if !m.decls.x86_64 || m.decls.unwind {
        return;
    }
    // Independently compiled libraries don't know the final allocator.
    // Keep calling the original shim with all three arguments.
    let Some(callee) = (0..m.decls.funcs.len()).map(FuncId::new).find(|&id| {
        let d = m.decls.func(id);
        d.linkage == Linkage::Import && crate::heapfwd::callee_is(&m.decls, id, "__rust_dealloc")
            && d.sig == Signature::new(&[Type::I64; 3], &[])
    }) else { return };
    let mut groups = FxHashMap::<InstData, Vec<(FuncId, Inst)>>::default();
    for (id, f) in m.defined_funcs() {
        if crate::pgo::has_hot_pgo(f) || m.decls.func(id).name.starts_with("forge_cold_args_") {
            continue;
        }
        for (_, i) in f.layout_insts() {
            if let InstData::Call { callee: target, args } = *f.inst(i)
                && target == callee
                && let [_, _, align] = f.list(args)
                && let Some(&data @ InstData::Iconst { .. }) = f.value_inst_data(f.resolve(*align))
            {
                groups.entry(data).or_default().push((id, i));
            }
        }
    }
    // Only pay for an extra branch for layouts repeated across many drops.
    let mut planned: Vec<_> = groups.into_iter().filter(|(_, sites)| sites.len() >= 32)
        .map(|(data, sites)| (callee, FixedArgs::from_slice(&[(2, data)]), sites)).collect();
    planned.sort_unstable_by_key(|(_, _, sites)| sites[0]);
    apply(m, planned, false);
}

fn apply(m: &mut Module, planned: Vec<PlannedGroup>, cold: bool) {
    if planned.is_empty() {
        return;
    }
    let mut changed = vec![false; m.bodies.len()];
    for (callee, fixed, sites) in planned {
        let (opt_cap, opt_size) = crate::util::combine_opt_meta(sites.iter().filter_map(|&(id, _)| m.body(id)));
        let helper = thunk(m, callee, &fixed, cold, opt_cap, opt_size);
        let mut mask = 0u16;
        for &(pos, _) in &fixed {
            mask |= 1u16 << pos;
        }
        for (id, i) in sites {
            let f = m.bodies[id.index()].as_mut().unwrap();
            let InstData::Call { args: old_list, .. } = *f.inst(i) else { unreachable!() };
            let kept: SmallVec<[Value; 8]> = f
                .list(old_list)
                .iter()
                .enumerate()
                .filter(|&(pos, _)| mask & (1u16 << pos) == 0)
                .map(|(_, &v)| v)
                .collect();
            let new_list = f.make_list(&kept);
            *f.inst_mut(i) = InstData::Call { callee: helper, args: new_list };
            changed[id.index()] = true;
        }
    }
    let dirty: Vec<&mut Function> = m
        .bodies
        .iter_mut()
        .zip(changed)
        .filter_map(|(b, yes)| yes.then(|| b.as_mut().unwrap()))
        .collect();
    let nd = dirty.len();
    let cthreads = forge_ir::threads::limit().min(nd / 8 + 1);
    if cthreads <= 1 {
        for f in dirty {
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    } else {
        let slots: Vec<std::sync::Mutex<Option<&mut Function>>> =
            dirty.into_iter().map(|f| std::sync::Mutex::new(Some(f))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(cthreads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(k) else { break };
                let f = slot.lock().unwrap().take().unwrap();
                crate::dce::dce(f);
                crate::compact::compact(f);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    #[test]
    fn dealloc_thunk_preserves_dynamic_layout_and_argument_order() {
        let shim = "_RNvCsc4aNUjb6LIV_7___rustc14___rust_dealloc";
        let drops = format!("  call @{shim}(ptr, size, eight)\n").repeat(40);
        let mut m = forge_ir::parse::parse_module(&format!(r#"
decl @{shim}(i64, i64, i64) import nounwind
func @drops(i64, i64, i64) export {{
block0(ptr: i64, size: i64, align: i64):
  eight = iconst.i64 8
{drops}
  call @{shim}(ptr, size, align)
  return
}}"#)).unwrap();
        m.decls.x86_64 = true;
        share_dealloc_alignments(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.decls.funcs.len(), 3);
        assert_eq!(m.decls.funcs[2].sig.params.len(), 2);
        assert!(!m.decls.funcs[2].cold);
        let mut seen = Vec::new();
        {
            let mut interp = Interpreter::new(&m);
            interp.register_host(shim, |_, args| {
                seen.push([args[0].bits, args[1].bits, args[2].bits]);
                Ok(vec![])
            });
            interp.call("drops", &[Val::i64(256), Val::i64(64), Val::i64(4)]).unwrap();
        }
        assert_eq!(seen.pop(), Some([256, 64, 4]));
        assert_eq!(seen, vec![[256, 64, 8]; 40]);
    }

    #[test]
    fn repeated_calls_keep_the_dynamic_prefix_and_constant_order() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @cold(i64, i64, i64) -> i64 local cold {
block0(v0: i64, v1: i64, v2: i64):
  v3 = isub v0, v1
  v4 = imul v3, v2
  return v4
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = iconst.i64 3
  v3 = call @cold(v0, v1, v2)
  v4 = call @cold(v3, v1, v2)
  v5 = call @cold(v4, v1, v2)
  v6 = iadd v5, v2
  return v6
}"#,
        )
        .unwrap();
        m.decls.whole_program = true;
        let call = |m: &Module| Interpreter::new(m).call("caller", &[Val::i64(5)]).unwrap();
        let expected = call(&m);
        run(&mut m);
        assert_eq!(m.decls.funcs.len(), 3);
        assert_eq!(m.decls.funcs[2].sig.params.len(), 1);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(call(&m), expected);
    }

    #[test]
    fn non_trailing_shared_constants_factor_past_varying_trailing_arg() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @cold(i64, i64, i64) -> i64 local cold {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iadd v0, v1
  v4 = imul v3, v2
  return v4
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  k0 = iconst.i64 10
  k1 = iconst.i64 20
  loc1 = iconst.i64 101
  loc2 = iconst.i64 102
  loc3 = iconst.i64 103
  loc4 = iconst.i64 104
  a = call @cold(k0, k1, loc1)
  b = call @cold(k0, k1, loc2)
  c = call @cold(k0, k1, loc3)
  d = call @cold(k0, k1, loc4)
  s1 = iadd a, b
  s2 = iadd c, d
  s3 = iadd s1, s2
  out = iadd s3, v0
  return out
}"#,
        )
        .unwrap();
        m.decls.whole_program = true;
        let call = |m: &Module| Interpreter::new(m).call("caller", &[Val::i64(7)]).unwrap();
        let expected = call(&m);
        run(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        // Leading constants (k0, k1) factor out while the unique trailing
        // location argument stays a 1-arg parameter on the helper.
        let helper = m
            .defined_funcs()
            .find(|(id, _)| m.decls.func(*id).name.starts_with("forge_cold_args_"))
            .map(|(id, _)| id)
            .expect("helper created");
        assert!(!m.decls.func(helper).name.contains(".cold"));
        assert_eq!(m.decls.func(helper).sig.params.len(), 1);
        assert_eq!(call(&m), expected);
    }

    #[test]
    fn factors_cold_args_without_whole_program_and_with_line_tables() {
        let mut m = forge_ir::parse::parse_module(
            r#"
func @cold(i64, i64, i64) -> i64 local cold {
block0(v0: i64, v1: i64, v2: i64):
  v3 = isub v0, v1
  v4 = imul v3, v2
  return v4
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = iconst.i64 3
  v3 = call @cold(v0, v1, v2)
  v4 = call @cold(v3, v1, v2)
  v5 = call @cold(v4, v1, v2)
  v6 = iadd v5, v2
  return v6
}"#,
        )
        .unwrap();
        m.decls.whole_program = false;
        m.decls.debug = Some(Box::new(DebugInfo {
            files: vec!["c.rs".into()],
            ..DebugInfo::default()
        }));
        for f in m.bodies.iter_mut().flatten() {
            f.locs = vec![forge_ir::pack_loc(0, 5, 1); f.insts.len()];
        }
        let call = |m: &Module| Interpreter::new(m).call("caller", &[Val::i64(5)]).unwrap();
        let expected = call(&m);
        run(&mut m);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.decls.funcs.len(), 3, "expected cold_args helper even when !whole_program + debug");
        assert_eq!(call(&m), expected);
    }

    #[test]
    fn cold_args_thunk_propagates_opt_size_and_opt_cap() {
        let make = |second_attr: &str| {
            let mut m = forge_ir::parse::parse_module(&format!(
                r#"
func @cold(i64, i64, i64) -> i64 local cold {{
block0(v0: i64, v1: i64, v2: i64):
  v3 = isub v0, v1
  v4 = imul v3, v2
  return v4
}}
func @caller_a(i64) -> i64 export {{
  opt_cap 2
  opt_size z
block0(v0: i64):
  v1 = iconst.i64 2
  v2 = iconst.i64 3
  v3 = call @cold(v0, v1, v2)
  v4 = call @cold(v3, v1, v2)
  return v4
}}
func @caller_b(i64) -> i64 export {{
{second_attr}block0(v0: i64):
  v1 = iconst.i64 2
  v2 = iconst.i64 3
  v3 = call @cold(v0, v1, v2)
  v4 = call @cold(v3, v1, v2)
  return v4
}}
"#
            ))
            .unwrap();
            run(&mut m);
            forge_ir::verify::verify_module(&m).unwrap();
            m.defined_funcs()
                .find(|(id, _)| m.decls.func(*id).name.starts_with("forge_cold_args_"))
                .map(|(_, f)| (f.opt_cap, f.opt_size))
                .expect("expected cold_args thunk")
        };

        assert_eq!(make("  opt_cap 2\n  opt_size z\n"), (2, OptSize::MinSize));
        assert_eq!(make(""), (0, OptSize::None));
    }
}
