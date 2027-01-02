//! Share repeated setup and a terminal cold call after all inlining decisions.
//!
//! The helper receives addresses for slots that must stay in the caller and
//! forwards the final call's results. The caller keeps the original call instruction and its
//! terminator, including both edges when the call can unwind.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

#[derive(PartialEq, Eq, Hash)]
struct Key {
    fp16: Option<bool>,
    stack_protector: StackProtector,
    target_features: Option<Box<TargetFeatures>>,
    slots: Vec<StackSlotData>,
    insts: Vec<InstData>,
    values: Vec<ValueData>,
    pool: Vec<Value>,
}

impl Key {
    fn new(f: &Function, target_features: &Option<Box<TargetFeatures>>, ignore_literals: bool) -> Self {
        let insts = if ignore_literals {
            f.insts.iter().map(|&d| match d {
                InstData::Iconst { ty, .. } => InstData::Iconst { ty, imm: 0 },
                InstData::SymbolAddr { .. } => InstData::SymbolAddr { sym: Symbol::Data(DataId::INVALID), offset: 0 },
                _ => d,
            }).collect()
        } else {
            f.insts.clone()
        };
        Self { fp16: f.aarch64_fp16, stack_protector: f.stack_protector, target_features: target_features.clone(), slots: f.slots.clone(), insts, values: f.values.clone(), pool: f.pool.clone() }
    }
}

struct Site {
    func: FuncId,
    block: Block,
    start: usize,
    call: Inst,
    args: SmallVec<[Value; 6]>,
    literals: SmallVec<[Inst; MAX_ARGS]>,
    private_slots: SmallVec<[StackSlot; 2]>,
}

struct Group {
    callee: FuncId,
    target_features: Option<Box<TargetFeatures>>,
    body: Function,
    cost: usize,
    sites: Vec<Site>,
}

const MIN_INSTS: usize = 4;
const MAX_INSTS: usize = 48;
const MAX_POST_CALL_INSTS: usize = 16;
const MAX_ARGS: usize = 6;
const _: () = assert!(MAX_INSTS <= u64::BITS as usize);

fn cold_callee(fid: FuncId, f: &Function, b: Block, decls: &ModuleDecls, error_funcs: &BitSet, cleanup: &mut Option<Vec<bool>>) -> Option<(usize, FuncId)> {
    let insts = f.block_insts(b);
    let is_cold = f.blocks[b.index()].cold
        || decls.func(fid).cold
        || matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Trap { .. }));
    if !is_cold || Some(b) == f.entry_block() || insts.len() < MIN_INSTS {
        return None;
    }
    let body = &insts[..insts.len() - 1];
    let last = body.len() - 1;
    let floor = last.saturating_sub(MAX_POST_CALL_INSTS);
    for pos in (floor..=last).rev() {
        let inst = body[pos];
        match *f.inst(inst) {
            InstData::Call { callee, .. } => {
                let d = decls.func(callee);
                if Some(callee) == decls.frame_address()
                    || forge_ir::unwind::is_resume_name(&d.name)
                    || d.name.starts_with("__forge_cold_")
                    || d.name.starts_with("forge_cold_return_")
                    || crate::util::is_inline_asm_call(decls, callee)
                    || crate::util::is_swift_async_call(decls, callee)
                {
                    return None;
                }
                let cold = d.cold
                    || d.noreturn
                    || error_funcs.contains(callee.index())
                    || (decls.unwind && d.nounwind
                        && cleanup.get_or_insert_with(|| forge_ir::unwind::cleanup_blocks(f)).get(b.index()) == Some(&true));
                if !cold {
                    return None;
                }
                if pos == last
                    || ((!decls.unwind || d.nounwind)
                        && f.inst_results(inst).next().is_none())
                {
                    return Some((pos, callee));
                }
                return None;
            }
            // (A selector's type number is the function's own: see
            // `Function::eh`.)
            InstData::CallIndirect { .. }
            | InstData::LandingPad
            | InstData::EhTypeId { .. }
            | InstData::VariadicStart
            | InstData::ReturnAddress
            | InstData::Trap { .. } => return None,
            _ => {}
        }
    }
    None
}

fn inst_cost(d: InstData) -> usize {
    match d {
        InstData::Call { .. } => 3,
        InstData::SymbolAddr { .. } | InstData::TlsAddr { .. } => 2,
        _ => 1,
    }
}

fn is_caller_stack_addr(d: &InstData, private_slots: &[StackSlot]) -> bool {
    matches!(d, InstData::StackAddr { slot, .. } if !private_slots.contains(slot))
}

#[allow(clippy::too_many_arguments)]
fn candidate(fid: FuncId, f: &Function, b: Block, call_pos: usize, callee: FuncId, decls: &ModuleDecls, outside: &[bool], slot_uses: &[u32], summaries: &crate::fnattr::Summaries) -> Option<Group> {
    let insts = f.block_insts(b);
    let (_, body) = insts.split_last()?;
    let call = body[call_pos];
    let (prefix, suffix) = body.split_at(call_pos);
    // A lifetime marker stays in the caller, where its slot is, in its
    // place among the accesses: the region starts after any, and none may
    // follow the call.
    if suffix[1..].iter().any(|&i| f.inst_results(i).any(|v| outside[v.index()]) || matches!(f.inst(i), InstData::Lifetime { .. })) {
        return None;
    }
    // Earlier unwinding calls keep their unwind behavior and landing pads stay
    // in their original frame. Values needed by a cleanup also stay here.
    let first = insts.len().saturating_sub(MAX_INSTS);
    if first > prefix.len() {
        return None;
    }
    let start = prefix[first..].iter().rposition(|&i| {
        let bad_call = match *f.inst(i) {
            InstData::Call { callee: c, .. } => {
                let d = decls.func(c);
                Some(c) == decls.frame_address()
                    || (decls.unwind && !d.nounwind)
                    || d.sig.variadic_from.is_some()
                    || d.sig.has_swift_error()
                    || crate::util::is_inline_asm_call(decls, c)
                    || crate::util::is_swift_async_call(decls, c)
            }
            InstData::CallIndirect { .. } => true,
            _ => false,
        };
        bad_call
            || matches!(f.inst(i), InstData::LandingPad | InstData::EhTypeId { .. } | InstData::VariadicStart | InstData::ReturnAddress | InstData::Lifetime { .. })
            || (!matches!(f.inst(i), InstData::StackAddr { .. }) && f.inst_results(i).any(|v| outside[v.index()]))
    }).map_or(first, |i| first + i + 1);
    if insts.len() - start < MIN_INSTS {
        return None;
    }
    // Find stack slots referenced solely within `body[start..]` whose
    // addresses do not escape outside this block: move them into the helper.
    let mut private_slots: SmallVec<[StackSlot; 2]> = SmallVec::new();
    if !f.slots.is_empty() {
        let mut local_counts: SmallVec<[(StackSlot, u32); 4]> = SmallVec::new();
        for &i in &body[start..] {
            if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                if let Some(e) = local_counts.iter_mut().find(|e| e.0 == slot) {
                    e.1 += 1;
                } else {
                    local_counts.push((slot, 1));
                }
            }
        }
        for (slot, count) in local_counts {
            if count == slot_uses[slot.index()] && crate::util::stack_addr_stays_local(
                f, b, &body[start..], slot, outside, decls,
                |callee| summaries.get(callee),
            ) {
                private_slots.push(slot);
            }
        }
        if !private_slots.is_empty() && block_can_repeat(f, b) {
            // A new helper invocation would lose bytes written on an earlier visit.
            private_slots.clear();
        }
    }
    let mut helper = Function::new_with_ptr("", Signature::default(), f.ptr_32);
    helper.aarch64_fp16 = f.aarch64_fp16;
    helper.stack_protector = f.stack_protector;
    helper.opt_cap = f.opt_cap;
    helper.opt_size = f.opt_size;
    helper.opt_speed = f.opt_speed;
    let mut slot_map: SmallVec<[(StackSlot, StackSlot); 2]> = SmallVec::new();
    for &slot in &private_slots {
        let sd = f.slots[slot.index()];
        let ns = helper.create_stack_slot(sd.size, sd.align);
        slot_map.push((slot, ns));
    }
    let entry = helper.append_block();
    helper.blocks[entry.index()].cold = true;
    let mut map: FxHashMap<Value, Value> = FxHashMap::default();
    let mut args = SmallVec::<[Value; 6]>::new();
    let mut cost = 0;
    for &i in &body[start..] {
        if is_caller_stack_addr(f.inst(i), &private_slots) {
            continue;
        }
        for a in f.inst_args(i) {
            let a = f.resolve(a);
            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(a) {
                if args.len() == MAX_ARGS {
                    return None;
                }
                let p = helper.append_block_param(entry, f.value_type(a));
                e.insert(p);
                args.push(a);
            }
        }
        let data = match *f.inst(i) {
            InstData::Call { callee, args } => InstData::Call { callee, args: helper.make_list(f.list(args)) },
            InstData::StackAddr { slot, offset } => {
                let ns = slot_map.iter().find(|&&(s, _)| s == slot).unwrap().1;
                InstData::StackAddr { slot: ns, offset }
            }
            // An operand list or a table of `f` means nothing in `helper`
            // (and `map_args` below would rewrite `f`'s slots in place).
            // Region selection keeps indirect calls and terminators out
            // (`bad_call`): never outline one if that changes.
            InstData::CallIndirect { .. }
            | InstData::Return { .. }
            | InstData::Jump { .. }
            | InstData::Brif { .. }
            | InstData::Switch { .. }
            | InstData::Invoke { .. } => return None,
            d => d,
        };
        cost += inst_cost(data);
        let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
        let ni = helper.make_inst(data, &tys);
        helper.map_args(ni, |v| map[&f.resolve(v)]);
        helper.append_inst(entry, ni);
        for (v, nv) in f.inst_results(i).zip(helper.inst_results(ni)) {
            map.insert(v, nv);
        }
    }
    helper.sig.params = args.iter().map(|&a| AbiParam::new(f.value_type(a))).collect();
    let sig = &decls.func(callee).sig;
    helper.sig.call_conv = sig.call_conv;
    let results: SmallVec<[_; 2]> = if call_pos == body.len() - 1 {
        helper.sig.returns = sig.returns.clone();
        f.inst_results(call).map(|v| map[&v]).collect()
    } else {
        SmallVec::new()
    };
    let returns = helper.make_list(&results);
    let ret = helper.make_inst(InstData::Return { args: returns }, &[]);
    helper.append_inst(entry, ret);
    Some(Group { callee, target_features: decls.func(fid).target_features.clone(), body: helper, cost, sites: vec![Site { func: fid, block: b, start, call, args, literals: SmallVec::new(), private_slots }] })
}

fn block_can_repeat(f: &Function, b: Block) -> bool {
    let mut seen = BitSet::new(f.blocks.len());
    let mut work = f.successors(b).to_vec();
    while let Some(next) = work.pop() {
        if next == b {
            return true;
        }
        if !seen.contains(next.index()) {
            seen.insert(next.index());
            work.extend(f.successors(next));
        }
    }
    false
}

impl Group {
    fn savings(&self, nsites: usize, mut literals: u64) -> usize {
        if nsites < 2 {
            return 0;
        }
        let call_cost = 1 + self.body.sig.params.len() + literals.count_ones() as usize + self.body.sig.returns.len();
        let mut cost = self.cost;
        while literals != 0 {
            cost -= inst_cost(self.body.insts[literals.trailing_zeros() as usize]);
            literals &= literals - 1;
        }
        (cost.saturating_sub(call_cost) * nsites).saturating_sub(cost + 8)
    }

    // Differing literals stay in their caller and become helper parameters.
    // Instruction positions are in the cloned suffix, which omits caller-owned
    // stack addresses. Shared literals still have one copy in the helper.
    fn bind_literals(&mut self, m: &Module, mask: u64) {
        let bound = |k| mask & (1u64 << k) != 0;
        for s in &mut self.sites {
            let caller = m.body(s.func).unwrap();
            let insts = caller.block_insts(s.block);
            for (k, &i) in insts[s.start..insts.len() - 1].iter()
                .filter(|&&i| !is_caller_stack_addr(caller.inst(i), &s.private_slots))
                .enumerate()
            {
                if bound(k) {
                    s.literals.push(i);
                    s.args.push(caller.first_result(i));
                }
            }
        }
        let f = &mut self.body;
        let entry = f.entry_block().unwrap();
        for k in 0..f.insts.len() {
            if bound(k) {
                let v = f.first_result(Inst::new(k));
                let ty = f.value_type(v);
                f.sig.params.push(AbiParam::new(ty));
                let arg = f.append_block_param(entry, ty);
                f.replace_uses(v, arg);
            }
        }
        f.blocks[entry.index()].insts.retain(|i| !bound(i.index()));
        crate::compact::compact(f);
    }
}

fn share_literals(m: &Module, bucket: Vec<Group>, out: &mut Vec<Group>) {
    // A shape can contain independent clusters of literals. Try later
    // leaders if the first cluster would need too many parameters.
    let mut pending: Vec<_> = bucket.into_iter().map(Some).collect();
    for i in 0..pending.len() {
        let Some(mut leader) = pending[i].take() else { continue };
        let room = MAX_ARGS - leader.body.sig.params.len();
        let mut mask = 0u64;
        let mut selected = SmallVec::<[usize; 8]>::new();
        let mut nsites = leader.sites.len();
        let mut skipped = 0;
        let mut best = (0, 0, 0);
        for (j, group) in pending.iter().enumerate().skip(i + 1).filter_map(|(j, g)| Some((j, g.as_ref()?))) {
            let differing = leader.body.insts.iter().zip(&group.body.insts).enumerate()
                .fold(0u64, |bits, (k, (a, b))| bits | (u64::from(a != b) << k));
            if (mask | differing).count_ones() as usize > room {
                skipped += 1;
                if skipped == 32 {
                    break;
                }
                continue;
            }
            mask |= differing;
            selected.push(j);
            nsites += group.sites.len();
            let savings = leader.savings(nsites, mask);
            if savings > best.0 {
                best = (savings, mask, selected.len());
            }
        }
        let (_, mask, count) = best;
        if count != 0 {
            for j in selected.into_iter().take(count) {
                leader.sites.extend(pending[j].take().unwrap().sites);
            }
            leader.bind_literals(m, mask);
            out.push(leader);
        }
    }
}

pub fn run(m: &mut Module) -> bool {
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    let decls = &m.decls;
    let mut error_funcs = BitSet::new(decls.funcs.len());
    let errors = forge_ir::threads::par_map(funcs.len(), 64, |k| {
        let (fid, f) = funcs[k];
        let d = decls.func(fid);
        !d.cold && !d.noreturn && crate::inline::returns_through_cold(f, decls)
    });
    for (&(fid, _), error) in funcs.iter().zip(errors) {
        if error {
            error_funcs.insert(fid.index());
        }
    }
    let summaries = crate::fnattr::Summaries::new(decls);
    let scan_one = |fid: FuncId, f: &Function| -> Vec<Group> {
        let mut cleanup = None;
        let blocks: SmallVec<[_; 4]> = f.layout.iter().filter_map(|&b| {
            let (call_pos, callee) = cold_callee(fid, f, b, decls, &error_funcs, &mut cleanup)?;
            (!crate::util::reads_return_address(m, callee)).then_some((b, call_pos, callee))
        }).collect();
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut slot_uses = vec![0u32; f.slots.len()];
        let mut home = vec![Block::INVALID; f.values.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                    slot_uses[slot.index()] += 1;
                }
                for v in f.inst_results(i) {
                    home[v.index()] = b;
                }
            }
        }
        let mut outside = vec![false; f.values.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                let kept = f.inst(i).is_terminator();
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    outside[v.index()] |= kept || home[v.index()] != b;
                });
            }
        }
        let mut out = Vec::new();
        for (b, call_pos, callee) in blocks {
            if let Some(group) = candidate(fid, f, b, call_pos, callee, decls, &outside, &slot_uses, &summaries) {
                out.push(group);
            }
        }
        out
    };
    let n = funcs.len();
    let threads = forge_ir::threads::limit().min(n / 32 + 1);
    let per_func: Vec<Vec<Group>> = if threads <= 1 {
        funcs.iter().map(|&(fid, f)| scan_one(fid, f)).collect()
    } else {
        let slots: Vec<std::sync::Mutex<Vec<Group>>> =
            (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let (fid, f) = funcs[k];
                let res = scan_one(fid, f);
                if !res.is_empty() {
                    *slots[k].lock().unwrap() = res;
                }
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    let mut groups = Vec::<Group>::new();
    let mut seen = FxHashMap::<Key, usize>::default();
    for found in per_func {
        for group in found {
            let key = Key::new(&group.body, &group.target_features, false);
            match seen.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => groups[*e.get()].sites.extend(group.sites),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(groups.len());
                    groups.push(group);
                }
            }
        }
    }
    seen.clear();
    let mut shapes = Vec::<Vec<Group>>::new();
    let mut selected = Vec::new();
    for g in groups {
        if g.savings(g.sites.len(), 0) != 0 {
            selected.push(g);
        } else if g.body.sig.params.len() < MAX_ARGS {
            let key = Key::new(&g.body, &g.target_features, true);
            let index = *seen.entry(key).or_insert_with(|| {
                shapes.push(Vec::new());
                shapes.len() - 1
            });
            shapes[index].push(g);
        }
    }
    for bucket in shapes.into_iter().filter(|bucket| bucket.len() > 1) {
        share_literals(m, bucket, &mut selected);
    }
    let mut changed = false;
    for mut g in selected {
        // The AArch64 backend reserves __forge_ names for calls that it
        // cannot tail-call. Keep ordinary call/return sites tail-callable.
        let has_return = g.sites.iter().any(|s| {
            let f = m.bodies[s.func.index()].as_ref().unwrap();
            matches!(f.inst(f.terminator(s.block).unwrap()), InstData::Return { .. })
        });
        let prefix = if has_return { "forge_cold_return_" } else { "__forge_cold_" };
        let mut n = m.decls.funcs.len();
        let name = loop {
            let name = format!("{prefix}{n}");
            if m.decls.func_by_name(&name).is_none() && m.decls.data_by_name(&name).is_none() {
                break name;
            }
            n += 1;
        };
        let target = m.decls.func(g.callee);
        let (nounwind, noreturn) = (target.nounwind, target.noreturn);
        let id = m.declare_func(&name, g.body.sig.clone(), Linkage::Local);
        let decl = &mut m.decls.funcs[id.index()];
        decl.cold = true;
        decl.inline = InlineHint::Never;
        decl.nounwind = nounwind;
        decl.noreturn = noreturn;
        decl.target_features = g.target_features;
        (g.body.opt_cap, g.body.opt_size, g.body.opt_speed) = crate::util::combine_opt_meta(g.sites.iter().filter_map(|s| m.body(s.func)));
        g.body.name = name;
        m.define_func(id, g.body);
        for site in g.sites {
            let f = m.bodies[site.func.index()].as_mut().unwrap();
            let term = f.terminator(site.block).unwrap();
            let args = f.make_list(&site.args);
            *f.inst_mut(site.call) = InstData::Call { callee: id, args };
            let (prefix, suffix) = f.block_insts(site.block).split_at(site.start);
            let mut kept = prefix.to_vec();
            kept.extend(suffix.iter().copied().filter(|&i| site.literals.contains(&i) || is_caller_stack_addr(f.inst(i), &site.private_slots)));
            kept.extend([site.call, term]);
            f.blocks[site.block.index()].insts = kept;
        }
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Trap, Val};

    #[test]
    fn different_panic_locations_share_a_suffix_and_keep_each_catch() {
        let mut src = String::from(r#"
unwind
decl @panic_at(i64, ptr) import cold
func @prepare(i64) -> i64 local nounwind {
block0(v0: i64):
  v1 = iadd v0, v0
  return v1
}
"#);
        for n in 0..4 {
            src += &format!(r#"
data @loc{n} local rodata align 1 = "{n}"
func @site{n}(i64, i8) -> i64 export {{
block0(v0: i64, v1: i8):
  brif v1, block1, block2
block1:
  return v0
block2: cold
  v2 = call @prepare(v0)
  v3 = iconst.i64 7
  v4 = iadd v2, v3
  v5 = imul v4, v3
  v6 = bxor v5, v3
  v7 = iadd v6, v3
  v8 = symbol_addr @loc{n}
  call @panic_at(v7, v8)
  invoke block3, catch block4
block3:
  trap 1
block4:
  v9 = landingpad
  return v9
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            interp.register_host("panic_at", |_, args| Err(Trap::Unwind(args[0].bits as u64 + args[1].bits as u64)));
            (0..4).flat_map(|n| [0, 1].map(|path| {
                interp.call(format!("site{n}").as_str(), &[Val::i64(11), Val::i8(path)]).unwrap()
            })).collect::<Vec<_>>()
        };
        let size = |m: &Module| m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>();
        let before = outcomes(&m);
        assert_ne!(before[0], before[2]);
        let old_size = size(&m);
        let old_funcs = m.defined_funcs().count();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(outcomes(&m), before);
        assert_eq!(m.defined_funcs().count(), old_funcs + 1);
        assert_eq!(size(&m), old_size - 16);
        assert!(!run(&mut m));
    }

    #[test]
    fn varying_integer_and_symbol_literals_stay_in_their_switch_arms() {
        let mut src = String::from("decl @report(i64, i64, ptr) -> i64 import cold nounwind\n");
        for n in 0..6 {
            src += &format!(r#"
data @loc{n} local rodata align 1 = "{n}"
func @site{n}(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(x: i64, tag: i64):
  switch tag, block1 [0: block2, 1: block3]
block1:
  return x
block2: cold
  ptr = stack_addr ss0
  store x, ptr
  a = load.i64 ptr
  k = iconst.i64 7
  b = iadd a, k
  c = imul b, k
  d = bxor c, k
  e = imul d, b
  line = iconst.i64 {n}
  loc = symbol_addr @loc{n}
  r = call @report(e, line, loc)
  return r
block3:
  jump block2
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            interp.register_host("report", |_, args| Ok(vec![Val::i64((args[0].bits + args[1].bits + args[2].bits) as i64)]));
            (0..6).flat_map(|n| [0, 1, 2].map(|tag| {
                interp.call(format!("site{n}").as_str(), &[Val::i64(11), Val::i64(tag)]).unwrap()
            })).collect::<Vec<_>>()
        };
        let before = outcomes(&m);
        assert_ne!(before[0], before[3]);
        let old_size: usize = m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.defined_funcs().count(), 7);
        let helper = m.defined_funcs().last().unwrap().1;
        assert_eq!(helper.sig.params.len(), 3);
        assert_eq!(helper.slots.len(), 1);
        assert_eq!(helper.insts.iter().filter(|d| matches!(d, InstData::Iconst { imm: 7, .. })).count(), 1);
        assert!(!helper.insts.iter().any(|d| matches!(d, InstData::SymbolAddr { .. })));
        assert!(m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>() < old_size);
        assert_eq!(outcomes(&m), before);
    }

    #[test]
    fn an_extra_literal_pattern_does_not_discard_a_profitable_group() {
        let mut src = String::from("decl @stop(i64, i64, i64) import noreturn\n");
        for n in 0..7 {
            let b = if n < 6 { 20 } else { 21 };
            let c = if n < 6 { 30 } else { 31 };
            src += &format!(r#"
func @site{n}(i64, i64) -> i64 export {{
block0(x: i64, hot: i64):
  brif hot, block1, block2
block1:
  return x
block2: cold
  a = iconst.i64 {n}
  b = iconst.i64 {b}
  c = iconst.i64 {c}
  r = iadd x, a
  call @stop(r, b, c)
  trap 1
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        let stop = m.decls.func_by_name("stop").unwrap();
        for n in 0..7 {
            let f = m.body(m.decls.func_by_name(&format!("site{n}")).unwrap()).unwrap();
            assert_eq!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == stop)), n == 6);
        }
        assert_eq!(m.defined_funcs().count(), 8);
    }

    #[test]
    fn slots_captured_as_derived_pointers_stay_in_the_caller_frame() {
        for (setup, capture) in [
            ("", "call @capture(q)"),
            ("cell = symbol_addr @saved", "store q, cell"),
        ] {
            let mut src = String::from(r#"
data @saved local data align 8 zero 8
decl @report(i64) import cold nounwind
func @capture(ptr) local nounwind {
block0(p: ptr):
  cell = symbol_addr @saved
  store p, cell
  return
}
"#);
            for n in 0..4 {
                src += &format!(r#"
func @site{n}(i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(x: i64):
  brif x, block1, block2
block1:
  return x
block2: cold
  p = stack_addr ss0
  k = iconst.i64 8
  q = iadd p, k
  value = iconst.i64 41
  store value, q
  {setup}
  {capture}
  y = iadd x, k
  z = imul y, y
  call @report(z)
  jump block3
block3:
  loc = symbol_addr @saved
  saved = load.ptr loc
  result = load.i64 saved
  return result
}}
"#);
            }
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let check = |m: &Module| {
                let mut interp = Interpreter::new(m);
                interp.register_host("report", |_, _| Ok(vec![]));
                for n in 0..4 {
                    assert_eq!(interp.call(format!("site{n}").as_str(), &[Val::i64(0)]).unwrap(), [Val::i64(41)]);
                }
            };
            forge_ir::verify::verify_module(&m).unwrap();
            check(&m);
            assert!(run(&mut m));
            forge_ir::verify::verify_module(&m).unwrap();
            let (id, helper) = m.defined_funcs().find(|(id, _)| m.decls.func(*id).name.starts_with("__forge_cold_")).unwrap();
            assert!(helper.slots.is_empty(), "{m}");
            for n in 0..4 {
                let site = m.body(m.decls.func_by_name(&format!("site{n}")).unwrap()).unwrap();
                assert!(site.layout_insts().any(|(_, i)| matches!(site.inst(i), InstData::StackAddr { .. })), "{m}");
                assert!(site.layout_insts().any(|(_, i)| matches!(*site.inst(i), InstData::Call { callee, .. } if callee == id)), "{m}");
            }
            check(&m);
        }
    }

    #[test]
    fn nounwind_drop_suffixes_are_outlined_only_from_cleanup_paths() {
        for cleanup in [false, true] {
            let mut src = String::from("unwind\ndecl @throw(i64) import\ndecl @drop(i64) import nounwind\n");
            let entry = if cleanup {
                "call @throw(x)\n  invoke block1, catch block2"
            } else {
                "brif x, block1, block2"
            };
            let pad = if cleanup { "exc = landingpad\n  " } else { "" };
            for n in 0..4 {
                src += &format!(r#"
func @site{n}(i64) -> i64 export {{
block0(x: i64):
  {entry}
block1:
  return x
block2: cold
  {pad}k = iconst.i64 7
  a = iadd x, k
  b = imul a, k
  c = isub b, x
  d = imul c, a
  call @drop(d)
  return x
}}
"#);
            }
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            assert_eq!(run(&mut m), cleanup);
            forge_ir::verify::verify_module(&m).unwrap();
            assert_eq!(m.defined_funcs().count(), if cleanup { 5 } else { 4 });
            if cleanup {
                let mut interp = Interpreter::new(&m);
                interp.register_host("throw", |_, args| {
                    if args[0].bits == 0 { Ok(vec![]) } else { Err(Trap::Unwind(17)) }
                });
                interp.register_host("drop", |_, args| {
                    assert_eq!(args, [Val::i64(670)]);
                    Ok(vec![])
                });
                for x in [0, 3] {
                    assert_eq!(interp.call("site0", &[Val::i64(x)]).unwrap(), [Val::i64(x)]);
                }
            }
        }
    }

    #[test]
    fn returning_cold_calls_keep_their_results_and_normal_edge_arguments() {
        let invoke = "invoke block3(v3, v10), catch block4\nblock3(v11: i64, v12: i64):\n  v13 = iadd v11, v12\n  return v13\nblock4:\n  v14 = landingpad\n  return v14";
        for end in [invoke, "return v10"] {
            let mut src = String::from("unwind\ndecl @check(i64, i8) -> i64 import cold\n");
            for n in 0..4 {
                src += &format!(r#"
func @test{n}(i64, i8, i8) -> i64 export {{
block0(v0: i64, v1: i8, v2: i8):
  brif v1, block1, block2
block1:
  return v0
block2: cold
  v3 = iadd v0, v0
  v4 = iconst.i64 7
  v5 = imul v3, v4
  v6 = iadd v5, v4
  v7 = bxor v6, v4
  v8 = imul v7, v4
  v9 = isub v8, v4
  v10 = call @check(v9, v2)
  {end}
}}
"#);
            }
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            let run_paths = |m: &Module| {
                let mut interp = Interpreter::new(m);
                interp.register_host("check", |_, args| {
                    if args[1].bits == 0 { Ok(vec![args[0]]) } else { Err(Trap::Unwind(91)) }
                });
                [(0, 0), (0, 1), (1, 0)].map(|(fast, throw)| {
                    interp.call("test0", &[Val::i64(5), Val::i8(fast), Val::i8(throw)])
                })
            };
            let before = run_paths(&m);
            assert!(before[0].is_ok());
            assert_eq!(before[1], if end == invoke { Ok(vec![Val::i64(91)]) } else { Err(Trap::Unwind(91)) });
            let old_size: usize = m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
            assert!(run(&mut m));
            forge_ir::verify::verify_module(&m).unwrap();
            let expected_prefix = if end == "return v10" { "forge_cold_return_" } else { "__forge_cold_" };
            let helper = m
                .defined_funcs()
                .find(|(id, _)| m.decls.func(*id).name.starts_with(expected_prefix))
                .expect("outlined helper created");
            assert!(!m.decls.func(helper.0).name.contains(".cold"));
            assert!(m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>() < old_size);
            assert_eq!(run_paths(&m), before);
            assert!(!run(&mut m));
        }
    }

    #[test]
    fn short_noreturn_paths_must_pay_for_a_helper_with_matching_features() {
        let mut src = String::from("decl @stop(i64) import noreturn\n");
        for n in 0..4 {
            src += &format!(r#"
func @site{n}(i64, i8) -> i64 export {{
block0(v0: i64, v1: i8):
  brif v1, block1, block2
block1:
  return v0
block2: cold
  v2 = iconst.i64 3
  v3 = iadd v0, v2
  v4 = imul v3, v2
  v5 = bxor v4, v2
  call @stop(v5)
  trap 1
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        for (n, f) in m.bodies.iter_mut().flatten().enumerate() {
            f.aarch64_fp16 = Some(n < 2);
        }
        assert!(!run(&mut m));
        for f in m.bodies.iter_mut().flatten() {
            f.aarch64_fp16 = Some(false);
        }
        assert!(run(&mut m));
        let helper = m.defined_funcs().last().unwrap().1;
        assert_eq!(helper.aarch64_fp16, Some(false));
        assert_eq!(helper.num_live_insts(), 6);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn distinct_target_features_do_not_share_outlined_cold_helpers() {
        let mut src = String::from("decl @stop(i64) import noreturn\n");
        for n in 0..4 {
            src += &format!(r#"
func @f{n}(i64, i8) -> i64 export {{
block0(v0: i64, v1: i8):
  brif v1, block1, block2
block1:
  return v0
block2: cold
  v2 = iconst.i64 3
  v3 = iadd v0, v2
  v4 = imul v3, v2
  v5 = bxor v4, v2
  call @stop(v5)
  trap 1
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        for n in 0..2 {
            let id = m.decls.func_by_name(&format!("f{n}")).unwrap();
            m.decls.funcs[id.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        }
        assert!(!run(&mut m), "2 sites per feature set is below the outlining threshold");
        for n in 2..4 {
            let id = m.decls.func_by_name(&format!("f{n}")).unwrap();
            m.decls.funcs[id.index()].target_features = TargetFeatures::new(vec!["aes".into()]);
        }
        assert!(run(&mut m), "4 sites with matching target_features should outline");
        let (helper_id, _) = m.defined_funcs().last().unwrap();
        assert_eq!(m.decls.func(helper_id).target_features(), &["aes"]);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn inline_asm_calls_are_never_outlined() {
        let mut src = String::from(r#"
decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind
decl @__forge_x86_asm_488d0500000000_oq0() -> i64 import nounwind
decl @stop(i64) import noreturn
"#);
        for n in 0..6 {
            src += &format!(r#"
data @loc{n} local rodata align 8 = "\0{n}\00\00\00\00\00\00\00"
func @site_sym{n}(i64, i8) -> i64 export {{
block0(v0: i64, v1: i8):
  brif v1, block1, block2
block1:
  return v0
block2: cold
  k = iconst.i64 7
  a = iadd v0, k
  sym = symbol_addr @loc{n}
  r = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(sym)
  b = iadd a, r
  call @stop(b)
  trap 1
}}
func @site_rip{n}(i64, i8) -> i64 export {{
block0(v0: i64, v1: i8):
  brif v1, block1, block2
block1:
  return v0
block2: cold
  k = iconst.i64 7
  a = iadd v0, k
  r = call @__forge_x86_asm_488d0500000000_oq0()
  b = iadd a, r
  call @stop(b)
  trap 1
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let before_funcs = m.defined_funcs().count();
        assert!(!run(&mut m), "{m}");
        assert_eq!(m.defined_funcs().count(), before_funcs);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn sret_cold_calls_followed_by_result_copies_are_outlined() {
        let mut src = String::from(r#"
func @make_err(ptr, i64) local cold nounwind {
block0(out: ptr, code: i64):
  k1 = iconst.i64 1
  k8 = iconst.i64 8
  store k1, out
  p1 = iadd out, k8
  store code, p1
  return
}
"#);
        for n in 0..4 {
            src += &format!(r#"
func @site{n}(i64, i8) -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(x: i64, err: i8):
  brif err, block2, block1
block1:
  dst0 = stack_addr ss1
  z = iconst.i64 0
  store z, dst0
  k8 = iconst.i64 8
  dst1 = iadd dst0, k8
  store x, dst1
  jump block3
block2: cold
  k7 = iconst.i64 7
  a = iadd x, k7
  b = imul a, k7
  c = bxor b, k7
  sret = stack_addr ss0
  call @make_err(sret, c)
  w0 = load.i64 sret
  off8 = iconst.i64 8
  sret1 = iadd sret, off8
  w1 = load.i64 sret1
  dst = stack_addr ss1
  store w0, dst
  dst_hi = iadd dst, off8
  store w1, dst_hi
  jump block3
block3:
  p = stack_addr ss1
  r0 = load.i64 p
  s8 = iconst.i64 8
  p1 = iadd p, s8
  r1 = load.i64 p1
  sum = iadd r0, r1
  return sum
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let outcomes = |m: &Module| {
            let mut interp = Interpreter::new(m);
            (0..4).flat_map(|n| [0, 1].map(|err| {
                interp.call(format!("site{n}").as_str(), &[Val::i64(11), Val::i8(err)]).unwrap()
            })).collect::<Vec<_>>()
        };
        let before = outcomes(&m);
        let old_size: usize = m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
        let old_funcs = m.defined_funcs().count();
        assert!(run(&mut m));
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.defined_funcs().count(), old_funcs + 1);
        assert!(m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>() < old_size);
        assert_eq!(outcomes(&m), before);
        assert!(!run(&mut m));
    }

    #[test]
    fn cold_calls_with_escaping_suffix_or_unwinding_suffix_are_not_outlined() {
        let mut escaping_src = String::from("decl @fill(ptr, i64) import cold nounwind\n");
        for n in 0..4 {
            escaping_src += &format!(r#"
func @escape{n}(i64, i8) -> i64 export {{
  ss0 = slot 8 align 8
block0(x: i64, err: i8):
  brif err, block2, block1
block1:
  return x
block2: cold
  k7 = iconst.i64 7
  a = iadd x, k7
  b = imul a, k7
  c = bxor b, k7
  p = stack_addr ss0
  call @fill(p, c)
  v = load.i64 p
  r = iadd v, k7
  return r
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&escaping_src).unwrap();
        let before_funcs = m.defined_funcs().count();
        assert!(!run(&mut m));
        assert_eq!(m.defined_funcs().count(), before_funcs);
        forge_ir::verify::verify_module(&m).unwrap();

        let mut unwind_src = String::from("unwind\ndecl @fill_or_throw(ptr, i64) import cold\n");
        for n in 0..4 {
            unwind_src += &format!(r#"
func @unwind{n}(i64, i8) -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(x: i64, err: i8):
  brif err, block2, block1
block1:
  dst0 = stack_addr ss1
  store x, dst0
  jump block3
block2: cold
  k7 = iconst.i64 7
  a = iadd x, k7
  b = imul a, k7
  c = bxor b, k7
  p = stack_addr ss0
  call @fill_or_throw(p, c)
  v = load.i64 p
  dst = stack_addr ss1
  store v, dst
  jump block3
block3:
  q = stack_addr ss1
  res = load.i64 q
  return res
}}
"#);
        }
        let mut m = forge_ir::parse::parse_module(&unwind_src).unwrap();
        let before_funcs = m.defined_funcs().count();
        assert!(!run(&mut m));
        assert_eq!(m.defined_funcs().count(), before_funcs);
        forge_ir::verify::verify_module(&m).unwrap();
    }

    #[test]
    fn outlined_helper_propagates_opt_size_and_opt_cap() {
        let make = |second_attr: &str| {
            let mut src = String::from("decl @panic_code(i64) import cold noreturn\n");
            for (n, attr) in [
                (0, "  opt_cap 2\n  opt_size z\n"),
                (1, second_attr),
                (2, "  opt_cap 2\n  opt_size z\n"),
                (3, "  opt_cap 2\n  opt_size z\n"),
            ] {
                src += &format!(
                    r#"
func @f{n}(i64, i8) -> i64 export {{
{attr}block0(x: i64, err: i8):
  brif err, block2, block1
block1:
  return x
block2: cold
  k7 = iconst.i64 7
  a = iadd x, k7
  b = imul a, k7
  c = bxor b, k7
  d = iadd c, k7
  e = imul d, k7
  f = bxor e, k7
  call @panic_code(f)
  trap 1
}}
"#
                );
            }
            let mut m = forge_ir::parse::parse_module(&src).unwrap();
            assert!(run(&mut m));
            forge_ir::verify::verify_module(&m).unwrap();
            m.defined_funcs()
                .find(|(id, _)| m.decls.func(*id).name.starts_with("__forge_cold_"))
                .map(|(_, f)| (f.opt_cap, f.opt_size))
                .expect("expected outlined cold helper")
        };

        // All -Oz sites keep MinSize + opt_cap 2 on the outlined helper.
        assert_eq!(make("  opt_cap 2\n  opt_size z\n"), (2, OptSize::MinSize));
        // Mixed -Oz + uncapped -O3 sites avoid degrading the shared helper.
        assert_eq!(make(""), (0, OptSize::None));
    }
}
