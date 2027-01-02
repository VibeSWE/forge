//! Redundant masks of values that are already 0 or 1.
//!
//! The frontend masks every ABI `bool` lane it receives (a parameter, a
//! call result) to its one defined bit, `band v, 1`: an ABI `bool` is an
//! `i1`, and code that Forge did not compile may leave anything in the
//! other bits of the register. Where the other side of the boundary is
//! code of this module, the lane is an ordinary `i8` and the mask only
//! costs: an `and` per call, and a value that `jump_thread` and the folds
//! of `instcombine` no longer see as the compare, constant or join of
//! those that it is.
//!
//! `band x, k` with bit 0 set in `k` is `x` when `x` is 0 or 1. What proves
//! it ([`Prover`]):
//! * locally ([`strip`], run with `instcombine`): `x` is a compare, 0, 1, a
//!   `bool` load, a mask by 1, an `and`/`or`/`xor`/`select`/extension of
//!   such values, or a block parameter that only receives such values (the
//!   result of an inlined callee: the join of what its returns passed);
//! * across calls ([`run`], once the calls are final): `x` is the result of
//!   a function defined in this module whose every `return` passes a value
//!   proven so, or a parameter of a local function whose address is never
//!   taken (so every caller is a `call` of this module) that receives a
//!   value proven so at every call.
//!
//! The mask stays wherever the value crosses a boundary this module does
//! not see both sides of: an imported or weak callee (the definition that
//! runs may be another object's), an indirect call, the parameters of a
//! function that is exported or whose address is taken.

use forge_ir::threads::{par_map, par_map_mut};
use forge_ir::*;
use smallvec::SmallVec;

use crate::util::{IncomingEdges, edge, iconst_of};

/// Result lanes tracked per function (bit `k` of a [`RetBool`] mask).
const MAX_LANES: usize = 8;
/// Parameters tracked per function.
const MAX_PARAMS: usize = 64;
/// Operands and incoming edges followed per proof.
const BUDGET: u32 = 48;

/// Bit per result lane that is 0 or 1 on every return.
type RetBool = u8;

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_BOOLMASK").is_none())
}

/// Proves values of one function to be 0 or 1.
struct Prover<'a> {
    f: &'a Function,
    entry: Option<Block>,
    /// Built on the first block parameter looked at.
    edges: Option<IncomingEdges>,
    /// Result lanes of a callee that are 0 or 1.
    ret_bool: &'a dyn Fn(FuncId) -> RetBool,
    /// Entry parameters (by index) that are 0 or 1.
    params: u64,
    /// Block parameters under proof: a value that reaches itself around a
    /// loop is 0 or 1 if everything else that reaches it is.
    path: SmallVec<[Value; 8]>,
    budget: u32,
}

impl<'a> Prover<'a> {
    fn new(f: &'a Function, ret_bool: &'a dyn Fn(FuncId) -> RetBool, params: u64) -> Self {
        Prover { f, entry: f.entry_block(), edges: None, ret_bool, params, path: SmallVec::new(), budget: 0 }
    }

    fn is_bool(&mut self, v: Value) -> bool {
        self.budget = BUDGET;
        self.path.clear();
        self.walk(v)
    }

    fn walk(&mut self, v: Value) -> bool {
        let f = self.f;
        let v = f.resolve(v);
        if !f.value_type(v).is_int() {
            return false;
        }
        if self.budget == 0 {
            return false;
        }
        self.budget -= 1;
        match f.values[v.index()].def {
            ValueDef::Result(i, lane) => match *f.inst(i) {
                InstData::Call { callee, .. } => (lane as usize) < MAX_LANES && (self.ret_bool)(callee) >> lane & 1 != 0,
                InstData::Binary { op: BinaryOp::Band, args: [a, b] } => self.walk(a) || self.walk(b),
                InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [a, b] } | InstData::Select { args: [a, b], .. } => self.walk(a) && self.walk(b),
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => self.walk(arg),
                _ => crate::instcombine::umax_of(f, v, 0) <= 1,
            },
            ValueDef::Param(b, k) if Some(b) == self.entry => (k as usize) < MAX_PARAMS && self.params >> k & 1 != 0,
            ValueDef::Param(b, k) => {
                if self.path.contains(&v) {
                    return true;
                }
                let n = self.edges_of(b).len();
                if n == 0 {
                    return false;
                }
                self.path.push(v);
                let mut all = true;
                for e in 0..n {
                    let (term, idx) = self.edges_of(b)[e];
                    let args = f.list(edge(f, term, idx as usize).args);
                    if !args.get(k as usize).is_some_and(|&a| self.walk(a)) {
                        all = false;
                        break;
                    }
                }
                self.path.pop();
                all
            }
            ValueDef::Alias(_) => false,
        }
    }

    fn edges_of(&mut self, b: Block) -> &[(Inst, u32)] {
        let f = self.f;
        &self.edges.get_or_insert_with(|| crate::util::incoming_edges(f))[b.index()]
    }
}

/// The operand `x` of `band x, k` (either order) where `k` is a constant
/// with bit 0 set: the mask that leaves a 0 or 1 as it is.
fn masked_operand(f: &Function, i: Inst) -> Option<Value> {
    let InstData::Binary { op: BinaryOp::Band, args: [a, b] } = *f.inst(i) else { return None };
    let odd = |v| iconst_of(f, v).is_some_and(|(_, k)| k & 1 != 0);
    if odd(b) {
        Some(a)
    } else if odd(a) {
        Some(b)
    } else {
        None
    }
}

/// Replaces every `band x, k` (bit 0 set in `k`) of `f` whose `x` the
/// prover shows to be 0 or 1 by `x`.
fn strip_with(f: &mut Function, ret_bool: &dyn Fn(FuncId) -> RetBool, params: u64) -> bool {
    let mut found: SmallVec<[(Value, Value); 4]> = SmallVec::new();
    {
        let mut prover = Prover::new(f, ret_bool, params);
        for (_, i) in f.layout_insts() {
            if let Some(x) = masked_operand(f, i)
                && prover.is_bool(x)
            {
                found.push((f.first_result(i), f.resolve(x)));
            }
        }
    }
    for &(masked, x) in &found {
        f.replace_uses(masked, x);
    }
    if !found.is_empty() {
        crate::util::resolve_aliases(f);
    }
    !found.is_empty()
}

/// The masks of `f` that its own code proves redundant.
pub fn strip(f: &mut Function) -> bool {
    enabled() && strip_with(f, &|_| 0, 0)
}

/// The result lanes of `f` that are 0 or 1 on every return, given the
/// entry parameters `params` known to be.
fn ret_bool_of(f: &Function, ret_bool: &dyn Fn(FuncId) -> RetBool, params: u64) -> RetBool {
    let mut prover = Prover::new(f, ret_bool, params);
    let mut lanes: RetBool = !0;
    let mut returns = false;
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Return { args } = *f.inst(t) else { continue };
        returns = true;
        let args = f.list(args);
        for k in 0..MAX_LANES {
            if lanes >> k & 1 != 0 && !args.get(k).is_some_and(|&a| prover.is_bool(a)) {
                lanes &= !(1 << k);
            }
        }
        if lanes == 0 {
            break;
        }
    }
    if returns { lanes } else { 0 }
}

/// A body that is what runs when the function is called with the
/// signature the declaration gives.
fn exact_body(m: &Module, i: usize) -> Option<&Function> {
    let d = &m.decls.funcs[i];
    let b = m.bodies.get(i)?.as_ref()?;
    (d.linkage.is_strong_definition() && b.sig == d.sig && d.sig.variadic_from.is_none()).then_some(b)
}

/// Result lanes, from what is known up: a function that returns what a
/// callee returned learns it one round after the callee. Every round only
/// adds lanes proven from lanes already proven, so stopping early is sound.
fn solve_returns(m: &Module, ret: &mut [RetBool], params: &[u64]) {
    // The functions with a lane to look at. Most ask about no callee on the
    // way: theirs are found here, whatever becomes of `ret`.
    let known = &*ret;
    let work: Vec<Option<(&Function, Option<RetBool>)>> = par_map(ret.len(), 64, |i| {
        let b = exact_body(m, i)?;
        if b.sig.returns.iter().take(MAX_LANES).all(|r| !r.ty.is_int()) {
            return None;
        }
        let asked = std::cell::Cell::new(false);
        let ask = |g: FuncId| {
            asked.set(true);
            known[g.index()]
        };
        let lanes = ret_bool_of(b, &ask, params[i]);
        Some((b, (!asked.get()).then_some(lanes)))
    });
    for _ in 0..4 {
        let mut changed = false;
        for (i, w) in work.iter().enumerate() {
            let Some((b, fixed)) = *w else { continue };
            let lanes = fixed.unwrap_or_else(|| ret_bool_of(b, &|g| ret[g.index()], params[i])) | ret[i];
            if lanes != ret[i] {
                ret[i] = lanes;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// The integer parameters of local functions that only calls of this
/// module reach, and that every such call passes a 0 or 1.
///
/// Solved from everything assumed down (a greatest fixed point): a
/// parameter forwarded to itself or along a chain of local calls keeps its
/// fact unless a call somewhere passes another value. Each activation of a
/// candidate starts at a call whose argument is proven from the caller's own
/// facts, which hold by induction on the depth of the call stack.
fn solve_params(m: &Module, ret: &[RetBool]) -> Vec<u64> {
    let nf = m.decls.funcs.len();
    let mut cand: Vec<u64> = (0..nf)
        .map(|i| {
            let (Some(b), d) = (exact_body(m, i), &m.decls.funcs[i]) else {
                return 0;
            };
            let Some(entry) = b.entry_block() else {
                return 0;
            };
            if d.linkage != Linkage::Local
                || d.used
                || b.block_params(entry).len() != d.sig.params.len()
            {
                return 0;
            }
            let plain = d.sig.params.iter().take(MAX_PARAMS).enumerate().filter(|(_, p)| p.ty.is_int() && p.purpose == ArgPurpose::Normal);
            plain.fold(0u64, |acc, (k, _)| acc | 1 << k)
        })
        .collect();
    // Callers this module does not see: through a pointer.
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                cand[g.index()] = 0;
            }
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        cand[p.index()] = 0;
    }
    let named = par_map(m.bodies.len(), 64, |h| {
        let mut named: SmallVec<[FuncId; 4]> = SmallVec::new();
        let Some(b) = &m.bodies[h] else { return named };
        for (_, i) in b.layout_insts() {
            if let InstData::SymbolAddr { sym: Symbol::Func(g), .. } = *b.inst(i) {
                named.push(g);
            }
        }
        named
    });
    for g in named.into_iter().flatten() {
        cand[g.index()] = 0;
    }
    let ret_of = |g: FuncId| ret[g.index()];
    // Each round only drops facts; it ends when a round drops none. What a
    // caller passes depends on its own parameters only: past the first
    // round, one that lost none of them drops nothing it has not dropped.
    let mut callers: Vec<usize> = (0..m.bodies.len()).filter(|&h| m.bodies[h].is_some()).collect();
    loop {
        if cand.iter().all(|&c| c == 0) {
            return cand;
        }
        // The parameters left of each callee with an argument not proven.
        let left = par_map(callers.len(), 64, |x| {
            let h = callers[x];
            let b = m.bodies[h].as_ref().unwrap();
            let mut left: SmallVec<[(FuncId, u64); 4]> = SmallVec::new();
            let mut prover = Prover::new(b, &ret_of, cand[h]);
            for (_, i) in b.layout_insts() {
                let InstData::Call { callee, args } = *b.inst(i) else { continue };
                let want = cand[callee.index()];
                if want == 0 {
                    continue;
                }
                let args = b.list(args);
                if args.len() != m.decls.funcs[callee.index()].sig.params.len() {
                    left.push((callee, 0));
                    continue;
                }
                let mut keep = want;
                for (k, &a) in args.iter().enumerate().take(MAX_PARAMS) {
                    if want >> k & 1 != 0 && !prover.is_bool(a) {
                        keep &= !(1 << k);
                    }
                }
                if keep != want {
                    left.push((callee, keep));
                }
            }
            left
        });
        let mut next = cand.clone();
        for (g, keep) in left.into_iter().flatten() {
            next[g.index()] &= keep;
        }
        if next == cand {
            return cand;
        }
        callers.clear();
        callers.extend((0..m.bodies.len()).filter(|&h| next[h] != cand[h] && m.bodies[h].is_some()));
        cand = next;
    }
}

/// Removes the masks that the calls of the module prove redundant; marks
/// the functions it changed in `touched` and returns their number.
pub fn run(m: &mut Module, touched: &mut BitSet) -> usize {
    if !enabled() {
        return 0;
    }
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    // Nothing to do without a mask of something the function did not
    // compute itself: a call result or an entry parameter.
    let foreign_mask = |b: &Function| {
        let entry = b.entry_block();
        b.layout_insts().any(|(_, i)| {
            masked_operand(b, i).is_some_and(|x| match b.value_def(x) {
                ValueDef::Param(blk, _) => Some(blk) == entry,
                ValueDef::Result(r, _) => matches!(b.inst(r), InstData::Call { .. }),
                ValueDef::Alias(_) => false,
            })
        })
    };
    if !m.bodies.iter().flatten().any(|f| foreign_mask(f)) {
        return 0;
    }
    let mut ret: Vec<RetBool> = vec![0; nf];
    solve_returns(m, &mut ret, &vec![0; nf]);
    let params = solve_params(m, &ret);
    // A function that returns a parameter that is 0 or 1 returns one too.
    if params.iter().any(|&p| p != 0) {
        solve_returns(m, &mut ret, &params);
    }
    let changed = par_map_mut(&mut m.bodies, 64, |i, b| b.as_mut().is_some_and(|b| strip_with(b, &|g| ret[g.index()], params[i])));
    let mut n = 0;
    for (i, _) in changed.into_iter().enumerate().filter(|c| c.1) {
        touched.insert(i);
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// The masks of `name` whose result is still used.
    fn masks(m: &Module, name: &str) -> usize {
        let id = m.decls.func_by_name(name).unwrap();
        let mut f = m.bodies[id.index()].clone().unwrap();
        crate::dce::dce(&mut f);
        f.layout_insts().filter(|&(_, i)| masked_operand(&f, i).is_some()).count()
    }

    fn run_module(src: &str) -> (Module, Module, usize) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let mut touched = BitSet::new(m.decls.funcs.len());
        let n = run(&mut m, &mut touched);
        verify_module(&m).unwrap();
        (orig, m, n)
    }

    fn same_results(a: &Module, b: &Module, name: &str, inputs: &[Vec<Val>]) {
        for args in inputs {
            let x = Interpreter::new(a).call(name, args).unwrap();
            let y = Interpreter::new(b).call(name, args).unwrap();
            assert_eq!(x, y, "{name} {args:?}");
        }
    }

    /// The frontend's shape: every bool lane received is masked.
    const CALLS: &str = r#"
func @is_small(i64) -> i8 local noinline {
block0(v0: i64):
  v1 = iconst.i64 10
  v2 = icmp ult v0, v1
  return v2
}
func @pick(i8, i64) -> i64 local noinline {
block0(v0: i8, v1: i64):
  v2 = iconst.i8 1
  v3 = band v0, v2
  brif v3, block1, block2
block1:
  return v1
block2:
  v4 = iconst.i64 0
  return v4
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @is_small(v0)
  v2 = iconst.i8 1
  v3 = band v1, v2
  v4 = call @pick(v3, v0)
  return v4
}
"#;

    #[test]
    fn masks_between_functions_of_the_module_go() {
        let (orig, m, n) = run_module(CALLS);
        assert_eq!(n, 2);
        assert_eq!(masks(&m, "f"), 0, "the result of a function defined here");
        assert_eq!(masks(&m, "pick"), 0, "a parameter every call gives a 0 or 1");
        same_results(&orig, &m, "f", &[vec![Val::i64(3)], vec![Val::i64(10)], vec![Val::i64(-1)]]);
    }

    #[test]
    fn a_result_stays_masked_when_another_definition_may_run() {
        // Imported: not compiled here. Weak: the linker may keep another
        // object's copy. Indirect: the callee is not known.
        for (decl, call) in [
            ("decl @ext(i64) -> i8 import", "v1 = call @ext(v0)"),
            ("func @ext(i64) -> i8 weak {\nblock0(v0: i64):\n  v1 = iconst.i8 1\n  return v1\n}", "v1 = call @ext(v0)"),
        ] {
            let src = format!("{decl}\nfunc @f(i64) -> i8 export {{\nblock0(v0: i64):\n  {call}\n  v2 = iconst.i8 1\n  v3 = band v1, v2\n  return v3\n}}\n");
            let (_, m, n) = run_module(&src);
            assert_eq!((n, masks(&m, "f")), (0, 1), "{decl}");
        }
        let indirect = r#"
func @f(i64, i64) -> i8 export {
  sig0 = (i64) -> i8
block0(v0: i64, v1: i64):
  v2 = call_indirect sig0, v1(v0)
  v3 = iconst.i8 1
  v4 = band v2, v3
  return v4
}
"#;
        let (_, m, n) = run_module(indirect);
        assert_eq!((n, masks(&m, "f")), (0, 1));
    }

    #[test]
    fn a_result_stays_masked_when_a_return_is_not_a_bool() {
        let src = r#"
func @raw(i64) -> i8 local noinline {
block0(v0: i64):
  v1 = trunc.i8 v0
  return v1
}
func @f(i64) -> i8 export {
block0(v0: i64):
  v1 = call @raw(v0)
  v2 = iconst.i8 1
  v3 = band v1, v2
  return v3
}
"#;
        let (orig, m, n) = run_module(src);
        assert_eq!((n, masks(&m, "f")), (0, 1));
        same_results(&orig, &m, "f", &[vec![Val::i64(0xf0)], vec![Val::i64(0xf1)]]);
    }

    #[test]
    fn a_parameter_stays_masked_when_a_caller_is_not_seen() {
        // Exported and hidden functions have callers in other objects; a
        // function whose address is taken has callers through the pointer.
        for linkage in ["export", "hidden"] {
            let src = format!(
                "func @pick(i8) -> i8 {linkage} noinline {{\nblock0(v0: i8):\n  v1 = iconst.i8 1\n  v2 = band v0, v1\n  return v2\n}}\nfunc @f() -> i8 export {{\nblock0:\n  v0 = iconst.i8 1\n  v1 = call @pick(v0)\n  return v1\n}}\n"
            );
            let (_, m, _) = run_module(&src);
            assert_eq!(masks(&m, "pick"), 1, "{linkage}");
        }
        let taken = r#"
func @pick(i8) -> i8 local noinline {
block0(v0: i8):
  v1 = iconst.i8 1
  v2 = band v0, v1
  return v2
}
func @f() -> i64 export {
block0:
  v0 = iconst.i8 1
  v1 = call @pick(v0)
  v2 = symbol_addr @pick
  return v2
}
"#;
        let (_, m, _) = run_module(taken);
        assert_eq!(masks(&m, "pick"), 1);
        let in_data = r#"
data @table local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @pick
func @pick(i8) -> i8 local noinline {
block0(v0: i8):
  v1 = iconst.i8 1
  v2 = band v0, v1
  return v2
}
func @f() -> i8 export {
block0:
  v0 = iconst.i8 1
  v1 = call @pick(v0)
  return v1
}
"#;
        let (_, m, _) = run_module(in_data);
        assert_eq!(masks(&m, "pick"), 1);
    }

    #[test]
    fn a_parameter_stays_masked_when_one_call_passes_other_bits() {
        let src = r#"
func @pick(i8) -> i8 local noinline {
block0(v0: i8):
  v1 = iconst.i8 1
  v2 = band v0, v1
  return v2
}
func @f(i64) -> i8 export {
block0(v0: i64):
  v1 = iconst.i8 1
  v2 = call @pick(v1)
  v3 = trunc.i8 v0
  v4 = call @pick(v3)
  v5 = bor v2, v4
  return v5
}
"#;
        let (orig, m, _) = run_module(src);
        assert_eq!(masks(&m, "pick"), 1);
        same_results(&orig, &m, "f", &[vec![Val::i64(0xf0)], vec![Val::i64(0xf1)], vec![Val::i64(2)]]);
    }

    #[test]
    fn facts_cross_recursion_and_forwarding() {
        // `walk` returns its own (masked) result and forwards its (masked)
        // parameter; `relay` returns what `walk` returned.
        let src = r#"
func @walk(i8, i64) -> i8 local noinline {
block0(v0: i8, v1: i64):
  v2 = iconst.i8 1
  v3 = band v0, v2
  brif v1, block1, block2
block1:
  v4 = iconst.i64 1
  v5 = isub v1, v4
  v6 = call @walk(v3, v5)
  v7 = band v6, v2
  v8 = bxor v7, v2
  return v8
block2:
  return v3
}
func @relay(i8, i64) -> i8 local noinline {
block0(v0: i8, v1: i64):
  v2 = call @walk(v0, v1)
  return v2
}
func @f(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 5
  v3 = icmp ugt v0, v2
  v4 = call @relay(v3, v1)
  v5 = iconst.i8 1
  v6 = band v4, v5
  return v6
}
"#;
        let (orig, m, _) = run_module(src);
        assert_eq!((masks(&m, "walk"), masks(&m, "f")), (0, 0));
        let inputs: Vec<Vec<Val>> = [(0, 0), (9, 0), (9, 1), (0, 3), (9, 4)].iter().map(|&(a, b)| vec![Val::i64(a), Val::i64(b)]).collect();
        same_results(&orig, &m, "f", &inputs);
    }

    fn strip_fn(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let f = m.bodies.iter_mut().flatten().last().unwrap();
        let changed = strip(f);
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    #[test]
    fn a_join_of_bools_needs_no_mask() {
        // What inlining leaves of `if a { x == 3 } else { b || flag }`: the
        // returns of the callee meet in a block parameter.
        let src = r#"
func @f(i64, i64, i8) -> i8 export {
block0(v0: i64, v1: i64, v2: i8):
  v3 = iconst.i8 1
  brif v0, block1, block2
block1:
  v4 = iconst.i64 3
  v5 = icmp eq v1, v4
  jump block4(v5)
block2:
  brif v1, block3, block4(v3)
block3:
  v6 = band v2, v3
  jump block4(v6)
block4(v7: i8):
  v8 = band v7, v3
  return v8
}
"#;
        let (orig, m, changed) = strip_fn(src);
        assert!(changed);
        assert_eq!(masks(&m, "f"), 1, "the mask of the parameter stays: `f` is exported");
        let inputs: Vec<Vec<Val>> = [(1, 3, 0), (1, 4, 0), (0, 1, 0xfeu8), (0, 1, 0xff), (0, 0, 0)].iter().map(|&(a, b, c)| vec![Val::i64(a), Val::i64(b), Val::i8(c as i8)]).collect();
        same_results(&orig, &m, "f", &inputs);
    }

    #[test]
    fn a_flag_carried_around_a_loop_needs_no_mask() {
        let src = r#"
func @f(i64) -> i8 export {
block0(v0: i64):
  v1 = iconst.i8 0
  v2 = iconst.i8 1
  jump block1(v0, v1)
block1(v3: i64, v4: i8):
  brif v3, block2, block3
block2:
  v5 = iconst.i64 1
  v6 = isub v3, v5
  v7 = bxor v4, v2
  jump block1(v6, v7)
block3:
  v8 = band v4, v2
  return v8
}
"#;
        let (orig, m, changed) = strip_fn(src);
        assert!(changed);
        assert_eq!(masks(&m, "f"), 0);
        same_results(&orig, &m, "f", &[vec![Val::i64(0)], vec![Val::i64(1)], vec![Val::i64(6)]]);
    }

    #[test]
    fn a_join_with_one_unknown_input_keeps_its_mask() {
        // One edge passes a parameter of the (exported) function, another
        // the raw result of a call: neither is known to be 0 or 1.
        for odd in ["v9 = trunc.i8 v0", "v9 = call @ext(v0)"] {
            let src = format!(
                "decl @ext(i64) -> i8 import\nfunc @f(i64, i64) -> i8 export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i8 1\n  brif v1, block1, block2\nblock1:\n  {odd}\n  jump block3(v9)\nblock2:\n  jump block3(v2)\nblock3(v3: i8):\n  v4 = band v3, v2\n  return v4\n}}\n"
            );
            let (_, m, changed) = strip_fn(&src);
            assert!(!changed, "{odd}");
            assert_eq!(masks(&m, "f"), 1);
        }
    }

    #[test]
    fn a_mask_without_bit_zero_is_not_the_identity() {
        let src = r#"
func @f(i64) -> i8 export {
block0(v0: i64):
  v1 = iconst.i64 3
  v2 = icmp eq v0, v1
  v3 = iconst.i8 2
  v4 = band v2, v3
  return v4
}
"#;
        let (_, _, changed) = strip_fn(src);
        assert!(!changed);
    }
}
