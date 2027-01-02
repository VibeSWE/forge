//! Pointer facts for the parameters of local functions, from their callers.
//!
//! A local function whose address is never taken is called only from this
//! module. When every call passes, for one pointer parameter, the address of
//! a stack slot of the caller that nothing else ever learns (the caller only
//! loads and stores through it and hands it to this parameter), and the
//! callee itself never lets the pointer go (it only loads and stores through
//! values computed from it, or compares them), then while the callee runs:
//! * the slot is reached through that parameter alone, so the parameter is
//!   `noalias` ([`Function::noalias_args`]);
//! * the slot is live, so its bytes past the offset passed are
//!   dereferenceable ([`Function::deref_args`]).
//!
//! `callback` handing its closure to `each(n, &mut |i| acc ^= i)` is the
//! shape: `each` receives the address of the closure's environment (a slot
//! holding `&mut acc`). Without the facts, the store to `acc` in the loop
//! may overwrite the environment, so neither the load of `&mut acc` nor
//! `acc` itself can leave the loop.
//!
//! Run between inlining and the late pipeline, when the calls are final.

use forge_ir::*;
use smallvec::SmallVec;

use crate::alias::{Base, decompose};
use forge_ir::threads::par_map;

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Unseen,
    /// Every call so far passes a private slot with this many bytes left.
    Slot(u32),
    Varies,
}

impl State {
    fn merge(&mut self, next: State) {
        *self = match (*self, next) {
            (State::Varies, _) | (_, State::Varies) => State::Varies,
            (State::Unseen, n) => n,
            (State::Slot(a), State::Slot(b)) => State::Slot(a.min(b)),
            (s, State::Unseen) => s,
        }
    }
}

/// Adds the facts; returns the number of parameters that gained one.
pub fn run(m: &mut Module) -> usize {
    let nf = m.decls.funcs.len();
    let ptr_ty = m.decls.ptr_ty();
    m.bodies.resize_with(nf, || None);
    // Local functions whose address is never taken: every call is in sight.
    let mut eligible: Vec<bool> = (0..nf)
        .map(|i| {
            let d = &m.decls.funcs[i];
            let Some(b) = m.bodies[i].as_ref() else {
                return false;
            };
            let Some(entry) = b.entry_block() else {
                return false;
            };
            d.linkage == Linkage::Local
                && !d.used
                && b.sig == d.sig
                && d.sig.variadic_from.is_none()
                && b.block_params(entry).len() == d.sig.params.len()
        })
        .collect();
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                eligible[g.index()] = false;
            }
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        eligible[p.index()] = false;
    }
    // In the same walk, the params some call hands the address of a stack
    // slot: no other param can gain a fact, so no other needs the walk of
    // its body.
    let seen = par_map(m.bodies.len(), 64, |h| {
        let mut named: SmallVec<[FuncId; 4]> = SmallVec::new();
        let mut slots: SmallVec<[(FuncId, usize); 4]> = SmallVec::new();
        let Some(b) = &m.bodies[h] else { return (named, slots) };
        for (_, i) in b.layout_insts() {
            match *b.inst(i) {
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => named.push(g),
                InstData::Call { callee, args } if eligible[callee.index()] => {
                    for (k, &v) in b.list(args).iter().enumerate() {
                        if b.value_type(v) == ptr_ty && matches!(decompose(b, v, 0).0, Base::Slot(_)) {
                            slots.push((callee, k));
                        }
                    }
                }
                _ => {}
            }
        }
        (named, slots)
    });
    let mut gets_slot: Vec<Vec<bool>> = vec![Vec::new(); nf];
    for (named, slots) in seen {
        for g in named {
            eligible[g.index()] = false;
        }
        for (callee, k) in slots {
            let g = &mut gets_slot[callee.index()];
            g.resize(g.len().max(k + 1), false);
            g[k] = true;
        }
    }
    // Candidate parameters: pointers of those functions that receive a
    // slot and that the body never lets go.
    let mut cand: Vec<Vec<State>> = par_map(nf, 64, |i| {
        if !eligible[i] {
            return Vec::new();
        }
        let (d, b) = (&m.decls.funcs[i], m.bodies[i].as_ref().unwrap());
        let params = b.block_params(b.entry_block().unwrap());
        let mut st = vec![State::Varies; params.len()];
        let ks: Vec<usize> = (d.sig.params.iter().enumerate())
            .filter(|&(k, p)| {
                p.ty == ptr_ty && matches!(p.purpose, ArgPurpose::Normal | ArgPurpose::StructReturn) && gets_slot[i].get(k) == Some(&true)
            })
            .map(|(k, _)| k)
            .collect();
        for chunk in ks.chunks(64) {
            let ps: Vec<Value> = chunk.iter().map(|&k| params[k]).collect();
            let captured = captured_params(b, &ps);
            for (j, &k) in chunk.iter().enumerate() {
                if captured & (1 << j) == 0 {
                    st[k] = State::Unseen;
                }
            }
        }
        st
    });
    if cand.iter().all(|c| !c.contains(&State::Unseen)) {
        return 0;
    }
    // Whether each param keeps its pointer to itself (fixed from here on,
    // whatever the calls pass).
    let nocapture: Vec<Vec<bool>> = cand.iter().map(|st| st.iter().map(|&s| s == State::Unseen).collect()).collect();
    // (The order of the calls does not matter: a param keeps the fewest
    // bytes any of them leaves, and nothing once one passes something else.)
    let passed = par_map(m.bodies.len(), 64, |h| m.bodies[h].as_ref().map_or_else(Vec::new, |b| scan_caller(b, &nocapture)));
    for (g, k, next) in passed.into_iter().flatten() {
        cand[g.index()][k].merge(next);
    }
    let mut added = 0;
    for (i, st) in cand.iter().enumerate() {
        let Some(body) = m.bodies[i].as_mut() else { continue };
        for (k, s) in st.iter().enumerate() {
            let State::Slot(bytes) = *s else { continue };
            let k = k as u32;
            let mut gained = false;
            if !body.noalias_args.contains(&k) {
                body.noalias_args.push(k);
                gained = true;
            }
            if bytes > 0 {
                match body.deref_args.iter_mut().find(|x| x.0 == k) {
                    Some(x) if x.1 < bytes => {
                        x.1 = bytes;
                        gained = true;
                    }
                    Some(_) => {}
                    None => {
                        body.deref_args.push((k, bytes));
                        gained = true;
                    }
                }
            }
            added += usize::from(gained);
        }
    }
    added
}

/// The params among `ps` (entry params of `f`, at most 64) that `f` may let
/// go, as a mask (bit `k` for `ps[k]`): store a value computed from one,
/// pass one to a call, return one, or do anything else with one but load
/// and store through it and compare it.
///
/// One walk for every param: bit `k` of a value's mask says it is computed
/// from `ps[k]`. The bits never meet, so each follows exactly the path a
/// walk for its param alone would.
fn captured_params(f: &Function, ps: &[Value]) -> u64 {
    debug_assert!(ps.len() <= 64);
    let mut mask = vec![0u64; f.values.len()];
    for (k, &p) in ps.iter().enumerate() {
        mask[p.index()] |= 1 << k;
    }
    let get = |mask: &[u64], v: Value| mask[f.resolve(v).index()];
    let mut escaped = 0u64;
    // Values flow forward and through block params: iterate to a fixpoint.
    let mut grew = 0u64;
    for _ in 0..16 {
        grew = 0;
        for (_, i) in f.layout_insts() {
            let mut uses = 0u64;
            f.for_each_arg(i, |v| uses |= get(&mask, v));
            if uses == 0 {
                continue;
            }
            match *f.inst(i) {
                InstData::Load { .. } | InstData::Icmp { .. } => {}
                InstData::Store { value, .. } => escaped |= get(&mask, value),
                InstData::MemOp { kind, args: [_, src, len] } => {
                    escaped |= get(&mask, len);
                    if kind == MemOpKind::Set {
                        escaped |= get(&mask, src);
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {
                    let mut flows: Vec<(Value, u64)> = Vec::new();
                    f.for_each_dest(i, |bc| {
                        let ps = f.block_params(bc.block);
                        for (k, &a) in f.list(bc.args).iter().enumerate() {
                            let m = get(&mask, a);
                            if m != 0
                                && let Some(&pv) = ps.get(k)
                            {
                                flows.push((pv, m));
                            }
                        }
                    });
                    for (pv, m) in flows {
                        grew |= m & !mask[pv.index()];
                        mask[pv.index()] |= m;
                    }
                }
                ref d if d.is_pure() && !d.is_terminator() => {
                    for r in 0..f.num_results(i) {
                        let r = f.result(i, r).index();
                        grew |= uses & !mask[r];
                        mask[r] |= uses;
                    }
                }
                _ => escaped |= uses,
            }
        }
        // A param that escaped is decided; one that stopped growing has
        // been checked against every use it will ever have.
        if grew & !escaped == 0 {
            return escaped;
        }
    }
    // Still growing after the last walk: assume the worst.
    escaped | grew
}

/// What each call of a candidate in `f` passes: the callee, the param and
/// the state it leaves the param in.
fn scan_caller(f: &Function, nocapture: &[Vec<bool>]) -> Vec<(FuncId, usize, State)> {
    // The slot each value points into, by constant offsets.
    let slot_of = |v: Value| match decompose(f, v, 0) {
        (Base::Slot(s), off) => Some((s, off)),
        _ => None,
    };
    let mut escaped = BitSet::new(f.slots.len());
    // (callee, param, slot, offset) of each call that passes a slot.
    let mut sites: Vec<(FuncId, usize, StackSlot, i64)> = Vec::new();
    // Calls that pass something else for a candidate parameter.
    let mut varies: Vec<(FuncId, usize)> = Vec::new();
    for (_, i) in f.layout_insts() {
        let d = *f.inst(i);
        match d {
            InstData::StackAddr { .. } => {}
            InstData::Load { .. } | InstData::Icmp { .. } => {}
            InstData::Store { value, .. } => {
                if let Some((s, _)) = slot_of(value) {
                    escaped.insert(s.index());
                }
            }
            InstData::MemOp { kind, args: [_, src, len] } => {
                for v in [Some(len), (kind == MemOpKind::Set).then_some(src)].into_iter().flatten() {
                    if let Some((s, _)) = slot_of(v) {
                        escaped.insert(s.index());
                    }
                }
            }
            InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {
                // Constant offsets keep the slot (the result is followed on
                // its own); anything else makes an address we do not follow.
                let r = f.first_result(i);
                let into = slot_of(r).map(|x| x.0);
                f.for_each_arg(i, |v| {
                    if let Some((s, _)) = slot_of(v)
                        && into != Some(s)
                    {
                        escaped.insert(s.index());
                    }
                });
            }
            InstData::Call { callee, args } => {
                let a = f.list(args);
                let nc = &nocapture[callee.index()];
                for (k, &v) in a.iter().enumerate() {
                    let slot = slot_of(v);
                    let tracked = nc.len() == a.len() && nc[k];
                    match (slot, tracked) {
                        (Some((s, off)), true) => {
                            // A slot passed twice to one call reaches the
                            // callee through two params.
                            let twice = a.iter().enumerate().any(|(j, &w)| j != k && slot_of(w).is_some_and(|x| x.0 == s));
                            if twice {
                                escaped.insert(s.index());
                            }
                            sites.push((callee, k, s, off));
                        }
                        (Some((s, _)), false) => {
                            escaped.insert(s.index());
                        }
                        (None, true) => varies.push((callee, k)),
                        (None, false) => {}
                    }
                }
            }
            _ => {
                f.for_each_arg(i, |v| {
                    if let Some((s, _)) = slot_of(v) {
                        escaped.insert(s.index());
                    }
                });
            }
        }
    }
    let mut passed: Vec<(FuncId, usize, State)> = varies.into_iter().map(|(g, k)| (g, k, State::Varies)).collect();
    for (g, k, s, off) in sites {
        let size = i64::from(f.slots[s.index()].size);
        let next = if escaped.contains(s.index()) || off < 0 || off > size { State::Varies } else { State::Slot((size - off) as u32) };
        passed.push((g, k, next));
    }
    passed
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk [`captured_params`] makes for many params, for `p` alone:
    /// whether `f` may let it go.
    fn captures_param(f: &Function, p: Value) -> bool {
        let mut derived = BitSet::new(f.values.len());
        derived.insert(p.index());
        let is = |d: &BitSet, v: Value| d.contains(f.resolve(v).index());
        // Values flow forward and through block params: iterate to a fixpoint.
        for _ in 0..16 {
            let mut grew = false;
            for (_, i) in f.layout_insts() {
                let d = f.inst(i);
                let mut uses = false;
                f.for_each_arg(i, |v| uses |= is(&derived, v));
                if !uses {
                    continue;
                }
                match *d {
                    InstData::Load { .. } | InstData::Icmp { .. } => {}
                    InstData::Store { value, .. } => {
                        if is(&derived, value) {
                            return true;
                        }
                    }
                    InstData::MemOp { kind, args: [_, src, len] } => {
                        if is(&derived, len) || (kind == MemOpKind::Set && is(&derived, src)) {
                            return true;
                        }
                    }
                    InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {
                        let mut flows: Vec<Value> = Vec::new();
                        f.for_each_dest(i, |bc| {
                            let ps = f.block_params(bc.block);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if is(&derived, a)
                                    && let Some(&pv) = ps.get(k)
                                {
                                    flows.push(pv);
                                }
                            }
                        });
                        for pv in flows {
                            grew |= derived.insert(pv.index());
                        }
                    }
                    ref d if d.is_pure() && !d.is_terminator() => {
                        for r in 0..f.num_results(i) {
                            grew |= derived.insert(f.result(i, r).index());
                        }
                    }
                    _ => return true,
                }
            }
            if !grew {
                return false;
            }
        }
        true
    }

    fn facts(src: &str, name: &str) -> (Vec<u32>, Vec<(u32, u32)>) {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        run(&mut m);
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        (f.noalias_args.clone(), f.deref_args.clone())
    }

    const CALLEE: &str = r#"
func @each(i64, i64) local noinline {
block0(v0: i64, v1: i64):
  v2 = load.i64 v1
  v3 = load.i64 v2
  v4 = iadd v3, v0
  store v4, v2
  return
}
"#;

    /// The environment of a closure, private to the caller, gives `each`
    /// a `noalias` param with its slot's bytes.
    #[test]
    fn a_private_slot_makes_the_param_noalias_and_dereferenceable() {
        let src = format!("{CALLEE}{}", r#"
func @caller(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = stack_addr ss0
  store v1, v2
  v3 = stack_addr ss1
  store v2, v3+8
  v4 = iconst.i64 8
  v5 = iadd v3, v4
  call @each(v0, v5)
  v6 = load.i64 v2
  return v6
}
"#);
        assert_eq!(facts(&src, "each"), (vec![1], vec![(1, 8)]));
    }

    /// No fact when the caller lets the slot go, when another call passes
    /// something else, when the callee keeps or returns the pointer, or
    /// when its address is taken.
    #[test]
    fn no_fact_when_the_slot_or_param_escapes() {
        let caller = |extra: &str, arg: &str| format!(r#"
decl @sink(i64) import
func @caller(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64, v9: i64):
  v1 = iconst.i64 0
  v2 = stack_addr ss0
  store v1, v2
  v3 = stack_addr ss1
  store v2, v3
  {extra}
  call @each(v0, {arg})
  v6 = load.i64 v2
  return v6
}}
"#);
        let ok = format!("{CALLEE}{}", caller("", "v3"));
        assert_eq!(facts(&ok, "each").0, vec![1]);
        for (extra, arg) in [
            ("call @sink(v3)", "v3"),
            ("store v3, v2", "v3"),
            ("", "v9"),
            ("call @each(v0, v9)", "v3"),
            ("call @each(v3, v3)", "v3"),
        ] {
            let src = format!("{CALLEE}{}", caller(extra, arg));
            assert_eq!(facts(&src, "each"), (vec![], vec![]), "{extra} / {arg}");
        }
        // The callee keeps its pointer.
        let keeps = CALLEE.replace("  return\n", "  store v1, v2\n  return\n");
        assert_eq!(facts(&format!("{keeps}{}", caller("", "v3")), "each").0, Vec::<u32>::new());
        let passes = format!("decl @keep(i64) import\n{}", CALLEE.replace("  return\n", "  call @keep(v1)\n  return\n"));
        assert_eq!(facts(&format!("{passes}{}", caller("", "v3")), "each").0, Vec::<u32>::new());
        // Its address is taken.
        let taken = format!("{CALLEE}{}", caller("v7 = symbol_addr @each", "v3"));
        assert_eq!(facts(&taken, "each").0, Vec::<u32>::new());
    }

    /// One walk for every param decides each as a walk for it alone does:
    /// on generated programs, as they are and after the pipelines (block
    /// params, selects, loops), for every pointer-sized entry param.
    #[test]
    fn the_joint_walk_matches_a_walk_per_param() {
        use forge_interp::progen::{self, GenConfig};
        let mut params = 0;
        let mut captured = 0;
        for seed in 0..400u64 {
            let cfg = GenConfig { scopes: seed % 2 == 1, ..GenConfig::default() };
            let orig = progen::generate(seed, &cfg).module;
            let mut modules = vec![orig.clone()];
            for level in [crate::OptLevel::O1, crate::OptLevel::O3] {
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                modules.push(m);
            }
            for m in &modules {
                let ptr_ty = m.decls.ptr_ty();
                for f in m.bodies.iter().flatten() {
                    let Some(entry) = f.entry_block() else { continue };
                    let ps: Vec<Value> = f.block_params(entry).iter().copied().filter(|&p| f.value_type(p) == ptr_ty).collect();
                    for chunk in ps.chunks(64) {
                        let mask = captured_params(f, chunk);
                        for (k, &p) in chunk.iter().enumerate() {
                            let one = captures_param(f, p);
                            assert_eq!(mask & (1 << k) != 0, one, "seed {seed}: {p} of\n{f}");
                            params += 1;
                            captured += usize::from(one);
                        }
                    }
                }
            }
        }
        assert!(params > 2000 && captured > 200 && captured < params, "{captured} of {params} params captured");
    }
}
