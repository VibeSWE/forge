//! Recover a byte predicate from a small control-flow graph.
//!
//! ```text
//! h: x = load.i8 p                  h: x = load.i8 p
//!    switch x, n [9: y, 10: y,         a = icmp ule (isub x, 9), 1
//!                12: y, 13: y, 32: y]  b = icmp ule (isub x, 12), 1
//! y: jump j(1)                 =>      c = icmp eq x, 32
//! n: jump j(0)                         jump j(bor (bor a, b), c)
//! j(v): ...                         j(v): ...
//! ```
//! A classifier (`is_ascii_whitespace`, "must this byte be escaped") is a few
//! tests of one loaded byte that pick one of two results. Branches keep its
//! loop out of the vectorizer, which wants a single chain of blocks. The
//! decision is run for each of the 256 bytes, along the edges that byte takes
//! (a guarded `mask >> x` is never asked about a byte its guard rejects), and
//! the bytes that pick the first result are tested by at most [`MAX_RUNS`]
//! compares of contiguous ranges. What was emitted is evaluated for the 256
//! bytes again before it replaces the branches.
//!
//! Only tests of the byte go away: the blocks folded hold integer operations
//! that cannot trap, on the byte and on constants. A load, a store, a call,
//! a division or a value of the loop ends the decision. The predicate costs
//! more than a branch that is predicted well, so it is tried on a copy of the
//! function first and kept for the loops the vectorizer then takes.

use forge_ir::analysis::{Cfg, Loop};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::*;
use crate::{OptLevel, PassCtx, fold, vectorize};

/// Contiguous ranges of bytes a predicate may test.
const MAX_RUNS: usize = 3;
/// Branches and switches folded into one predicate.
const MAX_DECISIONS: usize = 5;
/// Operations on the byte in the folded blocks (constants are free).
const MAX_OPS: usize = 16;
/// Blocks folded into one predicate, with those that only pass a constant on.
const MAX_FOLDED: usize = 12;
/// Values that depend on which result the byte picks.
const MAX_PICKED: usize = 3;
/// What the vectorizer looks at (`vectorize::MAX_BODY`).
const MAX_LOOP_INSTS: usize = 96;
const MAX_LOOP_BLOCKS: usize = 24;

/// 256 bits, one per byte.
type Table = [u64; 4];

fn bit(t: &Table, x: u8) -> bool {
    t[x as usize / 64] >> (x % 64) & 1 != 0
}

/// What an edge passes to a parameter, for one byte.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Arg {
    Const(Type, u128),
    /// A value made outside the folded blocks.
    Keep(Value),
}

/// Where a byte leaves the decision, and with what.
type Outcome = (Block, SmallVec<[Arg; 4]>);

struct Region {
    /// Ends with the first test. Its terminator is replaced.
    head: Block,
    byte: Value,
    folded: SmallVec<[Block; 8]>,
    /// The bytes that take `yes`. The others take `no`.
    table: Table,
    yes: Outcome,
    no: Outcome,
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let ana = analyses_loops(f);
    let mut uses = None;
    let mut found: Vec<(Block, SmallVec<[Region; 2]>)> = Vec::new();
    for (k, l) in ana.li().loops.iter().enumerate() {
        if let Some(regions) = decisions(f, &ana, k, &mut uses) {
            found.push((l.header, regions));
        }
    }
    drop(ana);
    if found.is_empty() {
        return false;
    }
    let tried = attempt(f, cx, &found);
    found.retain(|&(h, _)| vectorize::takes(&tried, cx, h));
    // The cached analyses are those of the copy now.
    pipe_fast_mark_cfg_dirty();
    fold_all(f, &found)
}

/// A copy of `f` with every decision of `found` folded, as the vectorizer
/// gets it: branches that flatten to a `select` do so first. The passes run
/// as `unroll` runs its own on a copy: the pipeline knows the analyses of
/// `f` only, so each is checked against the copy before it is used.
fn attempt(f: &Function, cx: &PassCtx, found: &[(Block, SmallVec<[Region; 2]>)]) -> Function {
    let mut f = f.clone();
    fold_all(&mut f, found);
    let scalar: &[&str] = if cx.level >= OptLevel::O3 { &["instcombine", "dce"] } else { &[] };
    for pass in ["ifconv", "dce", "cfg_simplify"].iter().chain(scalar) {
        crate::run_pass(pass, &mut f, cx);
    }
    f
}

fn fold_all(f: &mut Function, found: &[(Block, SmallVec<[Region; 2]>)]) -> bool {
    let mut changed = false;
    for r in found.iter().flat_map(|(_, regions)| regions) {
        changed |= rewrite(f, r);
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// The decisions on one byte in loop `k`, when it is an innermost loop that
/// does nothing the vectorizer refuses whatever the branches.
fn decisions(f: &Function, ana: &Analyses, k: usize, uses: &mut Option<Vec<u32>>) -> Option<SmallVec<[Region; 2]>> {
    let li = ana.li();
    let l = &li.loops[k];
    if l.blocks.len() < 2 || l.blocks.len() > MAX_LOOP_BLOCKS || l.blocks.iter().any(|b| li.block_loop[b.index()] != Some(k as u32)) {
        return None;
    }
    let mut insts = 0;
    let mut loads = false;
    for &b in &l.blocks {
        if f.blocks[b.index()].cold {
            return None;
        }
        let (&last, body) = f.block_insts(b).split_last()?;
        if !matches!(f.inst(last), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return None;
        }
        insts += body.len();
        for &i in body {
            match *f.inst(i) {
                InstData::Load { ty, flags, .. } if !flags.contains(MemFlags::VOLATILE) => loads |= ty == Type::I8,
                InstData::Store { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
                ref d if d.is_pure() => {}
                _ => return None,
            }
        }
    }
    if !loads || insts > MAX_LOOP_INSTS {
        return None;
    }
    let lp = LoopCx { f, cfg: &ana.cfg, l };
    let mut regions: SmallVec<[Region; 2]> = SmallVec::new();
    // The first test of a chain comes before the others.
    let mut order: SmallVec<[Block; 16]> = l.blocks.iter().copied().collect();
    order.sort_unstable_by_key(|b| ana.dt().rpo_index[b.index()]);
    for b in order {
        if !regions.iter().any(|r| r.folded.contains(&b)) && let Some(r) = lp.region(b, uses) {
            regions.push(r);
        }
    }
    (!regions.is_empty()).then_some(regions)
}

struct LoopCx<'a> {
    f: &'a Function,
    cfg: &'a Cfg,
    l: &'a Loop,
}

impl LoopCx<'_> {
    fn has(&self, b: Block) -> bool {
        self.l.blocks.contains(&b)
    }

    /// The decision on one byte that starts at the end of `head`.
    fn region(&self, head: Block, uses: &mut Option<Vec<u32>>) -> Option<Region> {
        let f = self.f;
        let t = f.terminator(head)?;
        let (InstData::Brif { cond: on, .. } | InstData::Switch { arg: on, .. }) = *f.inst(t) else { return None };
        let byte = self.loaded_byte(on)?;
        let mut barred: SmallVec<[Block; 4]> = SmallVec::new();
        let (folded, local) = loop {
            let (folded, local) = self.fold_blocks(head, byte, &barred)?;
            // A value a later block reads must still be computed there.
            let uses = uses.get_or_insert_with(|| use_counts(f));
            let mut inside: FxHashMap<Value, u32> = FxHashMap::default();
            for &b in &folded {
                for &i in f.block_insts(b) {
                    f.for_each_arg(i, |v| *inside.entry(f.resolve(v)).or_default() += 1);
                }
            }
            let read_later = |v: &Value| uses[v.index()] > inside.get(v).copied().unwrap_or(0);
            match local.iter().find(|&(v, _)| read_later(v)) {
                Some((_, &b)) => barred.push(b),
                None => break (folded, local),
            }
        };
        // One plain branch is `ifconv`'s, unless it guards a shift by the byte.
        let ops = || folded.iter().flat_map(|&b| f.block_insts(b));
        let decisions = 1 + ops().filter(|&&i| matches!(f.inst(i), InstData::Brif { .. } | InstData::Switch { .. })).count();
        let shifts = || ops().any(|&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr, args: [_, by] } if iconst_of(f, by).is_none()));
        let work = ops().filter(|&&i| !f.inst(i).is_terminator() && f.value_inst_data(f.first_result(i)).and_then(inst_const_bits).is_none()).count();
        let many = matches!(f.inst(t), InstData::Switch { .. }) || decisions > 1 || shifts();
        if !many || decisions > MAX_DECISIONS || work > MAX_OPS {
            return None;
        }
        let mut outcomes: SmallVec<[Outcome; 2]> = SmallVec::new();
        let mut table = Table::default();
        for x in 0..=u8::MAX {
            let o = self.follow(head, byte, x, &folded, &local)?;
            let k = outcomes.iter().position(|p| *p == o).unwrap_or_else(|| {
                outcomes.push(o);
                outcomes.len() - 1
            });
            match k {
                0 => {}
                1 => table[x as usize / 64] |= 1 << (x % 64),
                _ => return None,
            }
        }
        let [no, yes] = <[Outcome; 2]>::try_from(outcomes.into_vec()).ok()?;
        let mut r = Region { head, byte, folded, table, yes, no };
        // `yes` is the side that sets a flag, if one does: the flag is then
        // the predicate itself.
        let sets = |a: &Outcome, b: &Outcome| a.1.iter().zip(&b.1).any(|p| matches!(p, (Arg::Const(_, 1), Arg::Const(_, 0))));
        if r.yes.0 == r.no.0 && sets(&r.no, &r.yes) && !sets(&r.yes, &r.no) {
            std::mem::swap(&mut r.yes, &mut r.no);
            r.table = r.table.map(|w| !w);
        }
        runs(&r.table)?;
        let allowed = |a: &Arg| match *a {
            Arg::Const(ty, bits) => const_data(ty, bits).is_some(),
            Arg::Keep(v) => !f.value_type(v).is_vector(),
        };
        if !self.has(r.yes.0) || !self.has(r.no.0) || !r.yes.1.iter().chain(&r.no.1).all(allowed) {
            return None;
        }
        let picked = r.yes.1.iter().zip(&r.no.1).filter(|(a, b)| a != b).count();
        (r.yes.0 != r.no.0 || picked <= MAX_PICKED).then_some(r)
    }

    /// The `i8` loaded on this trip that `v` is computed from, with constants
    /// and nothing else.
    fn loaded_byte(&self, v: Value) -> Option<Value> {
        let f = self.f;
        let mut byte = None;
        let mut left = 4 * MAX_OPS;
        let mut work: SmallVec<[Value; 8]> = smallvec::smallvec![v];
        while let Some(v) = work.pop() {
            let v = f.resolve(v);
            left = left.checked_sub(1)?;
            match f.value_inst_data(v)? {
                InstData::Load { ty: Type::I8, .. } => {
                    if byte.replace(v).is_some_and(|o| o != v) {
                        return None;
                    }
                }
                d if inst_const_bits(d).is_some() => {}
                d if evaluable(f, d) => f.for_each_arg(f.value_inst(v)?, |a| work.push(a)),
                _ => return None,
            }
        }
        let load = f.value_inst(byte?)?;
        self.l.blocks.iter().any(|&b| f.block_insts(b).contains(&load)).then_some(byte?)
    }

    /// The blocks after `head` that only `head` and each other lead to, and
    /// that compute nothing but functions of `byte`, with every value they
    /// define. `barred` blocks stay out.
    #[allow(clippy::type_complexity)]
    fn fold_blocks(&self, head: Block, byte: Value, barred: &[Block]) -> Option<(SmallVec<[Block; 8]>, FxHashMap<Value, Block>)> {
        let f = self.f;
        let mut folded: SmallVec<[Block; 8]> = SmallVec::new();
        let mut local: FxHashMap<Value, Block> = FxHashMap::default();
        // Whether a value is known for a known byte.
        let mut known: FxHashMap<Value, bool> = FxHashMap::default();
        known.insert(byte, true);
        loop {
            let mut next = None;
            for &b in std::iter::once(&head).chain(&folded) {
                f.for_each_dest(f.terminator(b)?, |bc| {
                    let s = bc.block;
                    let inside = |b: Block| b == head || folded.contains(&b);
                    if next.is_none() && self.has(s) && s != self.l.header && !inside(s) && !barred.contains(&s) && self.cfg.preds(s).iter().all(|&p| inside(p)) {
                        let (known_params, ok) = self.only_reads(s, &mut known);
                        if ok {
                            next = Some((s, known_params));
                        }
                    }
                });
            }
            let Some((b, params)) = next else { break };
            if folded.len() == MAX_FOLDED {
                return None;
            }
            folded.push(b);
            for (&p, ok) in f.block_params(b).iter().zip(params) {
                known.insert(p, ok);
                local.insert(p, b);
            }
            for &i in f.block_insts(b) {
                local.extend(f.inst_results(i).map(|v| (v, b)));
            }
        }
        Some((folded, local))
    }

    /// Whether `b` only computes functions of the byte and branches on them,
    /// and which of its parameters are such functions.
    fn only_reads(&self, b: Block, known: &mut FxHashMap<Value, bool>) -> (SmallVec<[bool; 4]>, bool) {
        let f = self.f;
        let mut params: SmallVec<[bool; 4]> = smallvec::smallvec![true; f.block_params(b).len()];
        for &p in self.cfg.preds(b) {
            let Some(t) = f.terminator(p) else { return (params, false) };
            f.for_each_dest(t, |bc| {
                if bc.block == b {
                    for (ok, &v) in params.iter_mut().zip(f.list(bc.args)) {
                        *ok &= self.is_known(v, known, 8);
                    }
                }
            });
        }
        // Tried with the parameters in place, which a refused block takes back.
        for (&p, &ok) in f.block_params(b).iter().zip(&params) {
            known.insert(p, ok);
        }
        let Some((&last, body)) = f.block_insts(b).split_last() else { return (params, false) };
        let ok = body.iter().all(|&i| f.num_results(i) == 1 && self.is_known(f.first_result(i), known, 8))
            && match *f.inst(last) {
                InstData::Jump { .. } => true,
                InstData::Brif { cond: on, .. } | InstData::Switch { arg: on, .. } => self.is_known(on, known, 8),
                _ => false,
            };
        if !ok {
            for p in f.block_params(b) {
                known.remove(p);
            }
        }
        (params, ok)
    }

    fn is_known(&self, v: Value, known: &mut FxHashMap<Value, bool>, depth: usize) -> bool {
        let f = self.f;
        let v = f.resolve(v);
        if let Some(&k) = known.get(&v) {
            return k;
        }
        match (f.value_inst_data(v), f.value_inst(v)) {
            (Some(d), _) if inst_const_bits(d).is_some() => true,
            (Some(d), Some(i)) if depth > 0 && evaluable(f, d) => {
                let mut ok = true;
                f.for_each_arg(i, |a| ok &= self.is_known(a, known, depth - 1));
                ok
            }
            _ => false,
        }
    }

    /// The edge byte `x` leaves the folded blocks by. Only what decides its
    /// own path is evaluated.
    fn follow(&self, head: Block, byte: Value, x: u8, folded: &[Block], local: &FxHashMap<Value, Block>) -> Option<Outcome> {
        let f = self.f;
        let mut ev = Eval { f, byte, x, seen: SmallVec::new(), params: SmallVec::new() };
        let mut cur = head;
        for _ in 0..=folded.len() {
            let t = f.terminator(cur)?;
            let e = match *f.inst(t) {
                InstData::Jump { .. } => 0,
                InstData::Brif { cond, .. } => usize::from(ev.get(cond)? == 0),
                InstData::Switch { arg, table } => {
                    let on = ev.get(arg)?;
                    let cases = &f.switches[table.index()].cases;
                    cases.iter().position(|&(c, _)| c as u128 == on).unwrap_or(cases.len())
                }
                _ => return None,
            };
            let dest = edge(f, t, e);
            let mut args: SmallVec<[Arg; 4]> = SmallVec::new();
            for &v in f.list(dest.args) {
                let v = f.resolve(v);
                args.push(if let Some(&(_, a)) = ev.params.iter().find(|&&(p, _)| p == v) {
                    a
                } else if let Some((ty, bits)) = const_of(f, v) {
                    Arg::Const(ty, bits)
                } else if local.contains_key(&v) {
                    Arg::Const(f.value_type(v), ev.get(v)?)
                } else {
                    Arg::Keep(v)
                });
            }
            if !folded.contains(&dest.block) {
                return Some((dest.block, args));
            }
            ev.params.extend(f.block_params(dest.block).iter().copied().zip(args));
            cur = dest.block;
        }
        None
    }
}

/// Operations a decision may be made of: integers, no traps, and no promise
/// about the operand (`nonnull`) that only a guard makes true.
fn evaluable(f: &Function, d: &InstData) -> bool {
    let int = |v: Value| f.value_type(v).is_int() && f.value_type(v).bits() <= 64;
    match *d {
        InstData::Unary { op, ty, arg } => {
            use UnaryOp::*;
            matches!(op, Ineg | Bnot | Clz | Ctz | Popcnt | Bswap | Bitrev | Sext | Uext | Trunc) && int(arg) && ty.is_int() && ty.bits() <= 64
        }
        InstData::Binary { op, args: [a, _] } => {
            use BinaryOp::*;
            matches!(op, Iadd | Isub | Imul | Band | Bor | Bxor | Ishl | Ushr | Sshr | Rotl | Rotr | Smin | Smax | Umin | Umax) && int(a)
        }
        InstData::Icmp { args: [a, _], .. } => int(a),
        InstData::Select { args: [a, _], .. } => int(a),
        _ => false,
    }
}

/// The values a byte gives to the functions of it.
struct Eval<'a> {
    f: &'a Function,
    byte: Value,
    x: u8,
    seen: SmallVec<[(Value, u128); 16]>,
    params: SmallVec<[(Value, Arg); 8]>,
}

impl Eval<'_> {
    fn get(&mut self, v: Value) -> Option<u128> {
        let f = self.f;
        let v = f.resolve(v);
        if v == self.byte {
            return Some(self.x as u128);
        }
        if let Some(&(_, r)) = self.seen.iter().find(|&&(o, _)| o == v) {
            return Some(r);
        }
        let r = match self.params.iter().find(|&&(p, _)| p == v) {
            Some(&(_, Arg::Const(_, bits))) => bits,
            Some(&(_, Arg::Keep(o))) => self.get(o)?,
            None => {
                let d = f.value_inst_data(v)?;
                match *d {
                    _ if inst_const_bits(d).is_some() => inst_const_bits(d)?.1,
                    _ if !evaluable(f, d) => return None,
                    InstData::Unary { op, ty, arg } => fold::unary(op, f.value_type(arg), ty, self.get(arg)?)?,
                    InstData::Binary { op, args: [a, b] } => fold::binary(op, f.value_type(a), self.get(a)?, self.get(b)?)?,
                    InstData::Icmp { cc, args: [a, b] } => fold::icmp(cc, f.value_type(a), self.get(a)?, self.get(b)?) as u128,
                    InstData::Select { cond, args: [a, b] } => {
                        let pick = if self.get(cond)? != 0 { a } else { b };
                        self.get(pick)?
                    }
                    _ => return None,
                }
            }
        };
        self.seen.push((v, r));
        Some(r)
    }
}

// --------------------------------------------------------------- the predicate

/// The ranges of bytes of `t`, first and last included. The bytes are a
/// circle: -56..=31 as `i8` is the one range 200..=31.
fn runs(t: &Table) -> Option<SmallVec<[(u8, u8); MAX_RUNS]>> {
    let mut out = SmallVec::new();
    for lo in 0..=u8::MAX {
        if bit(t, lo) && !bit(t, lo.wrapping_sub(1)) {
            if out.len() == MAX_RUNS {
                return None;
            }
            let mut hi = lo;
            while bit(t, hi.wrapping_add(1)) {
                hi = hi.wrapping_add(1);
            }
            out.push((lo, hi));
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The one compare that tests a range: a single byte, or one that starts or
/// ends where `u8` or `i8` does.
fn one_compare(lo: u8, hi: u8) -> Option<(IntCC, u8)> {
    const MIN: u8 = i8::MIN as u8;
    const MAX: u8 = i8::MAX as u8;
    match (lo, hi) {
        _ if lo == hi => Some((IntCC::Eq, lo)),
        (0, _) => Some((IntCC::Ule, hi)),
        (_, u8::MAX) => Some((IntCC::Uge, lo)),
        (MIN, _) => Some((IntCC::Sle, hi)),
        (_, MAX) => Some((IntCC::Sge, lo)),
        _ => None,
    }
}

/// Emits the test for the bytes of `t` into `out`. The same ranges, or the
/// ones between them with every compare turned around, make it.
fn synthesize(f: &mut Function, x: Value, t: &Table, out: &mut Vec<Inst>) -> Option<Value> {
    let (inside, outside) = (runs(t)?, runs(&t.map(|w| !w))?);
    let cost = |r: &[(u8, u8)]| r.iter().map(|&(lo, hi)| if one_compare(lo, hi).is_some() { 1 } else { 2 }).sum::<usize>();
    let negate = cost(&outside) < cost(&inside);
    let mut place = |f: &mut Function, d: InstData| {
        let (i, v) = make1(f, d, Type::I8);
        out.push(i);
        v
    };
    let mut pred = None;
    for (lo, hi) in if negate { outside } else { inside } {
        let byte = |k: u8| InstData::Iconst { ty: Type::I8, imm: k as i64 };
        let (arg, (cc, limit)) = match one_compare(lo, hi) {
            Some(test) => (x, test),
            None => {
                let k = place(f, byte(lo));
                (place(f, InstData::Binary { op: BinaryOp::Isub, args: [x, k] }), (IntCC::Ule, hi.wrapping_sub(lo)))
            }
        };
        let k = place(f, byte(limit));
        let hit = place(f, InstData::Icmp { cc: if negate { cc.inverse() } else { cc }, args: [arg, k] });
        let op = if negate { BinaryOp::Band } else { BinaryOp::Bor };
        pred = Some(match pred {
            Some(p) => place(f, InstData::Binary { op, args: [p, hit] }),
            None => hit,
        });
    }
    pred
}

fn rewrite(f: &mut Function, r: &Region) -> bool {
    let Some(t) = f.terminator(r.head) else { return false };
    let mut new: Vec<Inst> = Vec::new();
    let Some(pred) = synthesize(f, r.byte, &r.table, &mut new) else { return false };
    let holds = |x: u8| Eval { f, byte: r.byte, x, seen: SmallVec::new(), params: SmallVec::new() }.get(pred);
    if !(0..=u8::MAX).all(|x| holds(x) == Some(bit(&r.table, x) as u128)) {
        debug_assert!(false, "byte predicate of {} does not match its table", f.name);
        return false;
    }
    let place = |f: &mut Function, a: Arg, new: &mut Vec<Inst>| match a {
        Arg::Keep(v) => v,
        Arg::Const(ty, bits) => {
            let (i, v) = make_const(f, ty, bits).expect("checked when the region was found");
            new.push(i);
            v
        }
    };
    let widen = |f: &mut Function, v: Value, ty: Type, new: &mut Vec<Inst>| {
        if ty == Type::I8 {
            return v;
        }
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty, arg: v }, ty);
        new.push(i);
        v
    };
    f.insts[t.index()] = if r.yes.0 == r.no.0 {
        let mut args: SmallVec<[Value; 4]> = SmallVec::new();
        for (&a, &b) in r.yes.1.iter().zip(&r.no.1) {
            let v = match (a, b) {
                _ if a == b => place(f, a, &mut new),
                (Arg::Const(ty, 1), Arg::Const(_, 0)) if ty.is_int() && ty.bits() <= 64 => widen(f, pred, ty, &mut new),
                // Small numbers are picked in lanes as narrow as the byte's.
                (Arg::Const(ty, p @ 0..=255), Arg::Const(_, q @ 0..=255)) if ty.is_int() && ty.bits() <= 64 => {
                    let picks = [p, q].map(|k| place(f, Arg::Const(Type::I8, k), &mut new));
                    let (i, v) = make1(f, InstData::Select { cond: pred, args: picks }, Type::I8);
                    new.push(i);
                    widen(f, v, ty, &mut new)
                }
                _ => {
                    let picks = [place(f, a, &mut new), place(f, b, &mut new)];
                    let ty = f.value_type(picks[0]);
                    let (i, v) = make1(f, InstData::Select { cond: pred, args: picks }, ty);
                    new.push(i);
                    v
                }
            };
            args.push(v);
        }
        InstData::Jump { dest: f.block_call(r.yes.0, &args) }
    } else {
        let mut dest = |f: &mut Function, o: &Outcome| {
            let args: SmallVec<[Value; 4]> = o.1.iter().map(|&a| place(f, a, &mut new)).collect();
            f.block_call(o.0, &args)
        };
        let (then_dest, else_dest) = (dest(f, &r.yes), dest(f, &r.no));
        InstData::Brif { cond: pred, then_dest, else_dest }
    };
    for &i in &new {
        f.copy_loc(t, i);
    }
    let insts = &mut f.blocks[r.head.index()].insts;
    let at = insts.len() - 1;
    insts.splice(at..at, new);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::function_to_string;
    use forge_ir::verify::verify_module;

    /// `@f(at, n)` adds up `flag`, the parameter of `block9`, over
    /// `bytes[at..at + n]`. `decide` runs from the load of `x` to there.
    fn count(decide: &str) -> String {
        let bytes: String = (0..512).map(|b| format!("\\{:02x}", b % 256)).collect();
        format!(
            r#"
data @bytes local rodata align 1 = "{bytes}"
data @out local bss align 1 zero 512
decl @opaque(i8) import
func @f(i64, i64) -> i64 export {{
block0(at: i64, n: i64):
  base = symbol_addr @bytes
  out = symbol_addr @out
  zero = iconst.i64 0
  one = iconst.i64 1
  first = iadd base, at
  no = iconst.i8 0
  yes = iconst.i8 1
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, n
  brif more, block2, block10
block10:
  return acc
block2:
  p = iadd first, i
  x = load.i8 notrap p
{decide}
block9(flag: i8):
  w = uext.i64 flag
  sum = iadd acc, w
  i2 = iadd i, one
  jump block1(i2, sum)
}}
"#
        )
    }

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}"));
        m
    }

    fn body(m: &Module) -> &Function {
        m.body(m.decls.func_by_name("f").unwrap()).unwrap()
    }

    /// Runs the pass alone, and says whether it changed `@f`.
    fn only(src: &str, level: OptLevel) -> (Module, bool) {
        let mut m = parse(src);
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let changed = crate::run_pass("byte_pred", f, &cx);
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        (m, changed)
    }

    fn call(m: &Module, at: u64, n: u64) -> forge_interp::Outcome {
        run_outcome(m, m.decls.func_by_name("f").unwrap(), &[Val::u64(at), Val::u64(n)], 1_000_000)
    }

    /// The decision becomes one block without a shift. `@f` adds
    /// `expect(x)` for each of the 256 bytes, after the pass alone and
    /// after O3, which makes a vector loop of it.
    #[track_caller]
    fn folds(src: &str, expect: impl Fn(u8) -> u64) {
        let orig = parse(src);
        let (one, changed) = only(src, OptLevel::O3);
        let t = function_to_string(body(&one), Some(&one.decls));
        assert!(changed, "nothing folded:\n{t}");
        assert!(!t.contains("switch") && !t.contains("ushr"), "{t}");
        let mut full = orig.clone();
        crate::optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap_or_else(|e| panic!("{e}\n{full}"));
        let o3 = function_to_string(body(&full), Some(&full.decls));
        assert!(o3.contains("vicmp.i8x16"), "not vectorized:\n{o3}");
        for x in 0..=u8::MAX {
            for m in [&orig, &one, &full] {
                let r = call(m, x as u64, 1).result;
                assert_eq!(r, Ok(vec![Val::u64(expect(x))]), "byte {x}:\n{m}");
            }
        }
        for at in [0, 1, 7, 130, 250] {
            for n in (0..70).chain([127, 128, 129, 255, 256]) {
                let (a, b) = (call(&orig, at, n), call(&full, at, n));
                check_refines(&a, &b).unwrap_or_else(|e| panic!("at {at}, n {n}: {e}\n{full}"));
            }
        }
    }

    #[track_caller]
    fn stays_at(src: &str, level: OptLevel) {
        let (m, changed) = only(src, level);
        assert!(!changed, "{m}");
        assert_eq!(m.to_string(), parse(src).to_string());
    }

    #[track_caller]
    fn stays(src: &str) {
        stays_at(src, OptLevel::O3);
    }

    const SWITCH: &str = "  switch x, block4 [9: block3, 10: block3, 12: block3, 13: block3, 32: block3]
block3:
  jump block9(yes)
block4:
  jump block9(no)";

    const DIRECT: &str = "  switch x, block9(no) [9: block9(yes), 10: block9(yes), 12: block9(yes), 13: block9(yes), 32: block9(yes)]";

    /// What `u8::is_ascii_whitespace` is: the vertical tab (11) is not.
    fn white(x: u8) -> bool {
        matches!(x, 9 | 10 | 12 | 13 | 32)
    }

    /// `(mask >> x) & 1` behind `x <= 32`.
    const GUARDED: &str = "  top = iconst.i8 32
  low = icmp ule x, top
  brif low, block3, block9(no)
block3:
  by = uext.i64 x
  mask = iconst.i64 4294981120
  hit = ushr mask, by
  hit8 = trunc.i8 hit
  odd = band hit8, yes
  jump block9(odd)";

    #[test]
    fn ascii_whitespace() {
        assert!(!white(0x0b));
        folds(&count(SWITCH), |x| white(x) as u64);
        // The other way around.
        folds(&count(&SWITCH.replace("block9(no)", "block9(t)").replace("block9(yes)", "block9(no)").replace("(t)", "(yes)")), |x| !white(x) as u64);
        // The cases go straight to the join.
        folds(&count(DIRECT), |x| white(x) as u64);
    }

    /// The shift is taken modulo 64: a byte the guard rejects (73 is 64 + 9)
    /// must not be looked up in the mask.
    #[test]
    fn guarded_bit_test() {
        folds(&count(GUARDED), |x| white(x) as u64);
    }

    #[test]
    fn json_escape() {
        let plain = "  c32 = iconst.i8 32
  low = icmp ult x, c32
  brif low, block3, block4
block4:
  quote = iconst.i8 34
  q = icmp eq x, quote
  brif q, block3, block5
block3:
  jump block9(yes)
block5:
  back = iconst.i8 92
  b = icmp eq x, back
  jump block9(b)";
        let escaped = |x: u8| x < 32 || x == b'"' || x == b'\\';
        folds(&count(plain), |x| escaped(x) as u64);
        // What the early passes make of the first two tests.
        let mask = "  c34 = iconst.i8 34
  low = icmp ule x, c34
  brif low, block3, block4
block3:
  by = uext.i64 x
  mask = iconst.i64 21474836479
  sh = ushr mask, by
  hit = band sh, one
  brif hit, block5, block4
block5:
  jump block9(yes)
block4:
  back = iconst.i8 92
  b = icmp eq x, back
  jump block9(b)";
        folds(&count(mask), |x| escaped(x) as u64);
        // The length of the escaped text.
        let len = plain.replace("b = icmp", "e = icmp").replace("jump block9(b)", "brif e, block3, block6\nblock6:\n  jump block9(yes)").replace("block3:\n  jump block9(yes)", "block3:\n  two = iconst.i8 2\n  jump block9(two)");
        folds(&count(&len), |x| 1 + escaped(x) as u64);
    }

    /// Bytes from 0x80 are negative as `i8` and large as `u8`.
    #[test]
    fn signed_and_unsigned_compares() {
        let chain = |cc: &str, k: i64| {
            format!(
                "  k = iconst.i8 {k}
  c = icmp {cc} x, k
  brif c, block3, block4
block3:
  jump block9(yes)
block4:
  five = iconst.i8 5
  d = icmp eq x, five
  brif d, block3, block5
block5:
  hundred = iconst.i8 100
  e = icmp eq x, hundred
  jump block9(e)"
            )
        };
        let more = |x: u8| x == 5 || x == 100;
        folds(&count(&chain("slt", -10)), |x| ((x as i8) < -10 || more(x)) as u64);
        // -128..=31: one range that wraps around as `u8`.
        folds(&count(&chain("slt", 32)), |x| ((x as i8) < 32 || more(x)) as u64);
        folds(&count(&chain("sge", 120)), |x| ((x as i8) >= 120 || more(x)) as u64);
        folds(&count(&chain("ugt", 0xbf)), |x| (x > 0xbf || more(x)) as u64);
        folds(&count(&chain("ult", 32)), |x| (x < 32 || more(x)) as u64);
        // Compares of the byte widened either way.
        for (ext, want) in [("uext", (|x: u8| (x as i64) < 40) as fn(u8) -> bool), ("sext", |x: u8| (x as i8 as i64) < 40)] {
            let wide = chain("slt", 0).replace("k = iconst.i8 0", "k = iconst.i64 40").replace("c = icmp slt x, k", &format!("wide = {ext}.i64 x\n  c = icmp slt wide, k"));
            folds(&count(&wide), |x| (want(x) || more(x)) as u64);
        }
    }

    /// `if white(x) { n += 1 }`: the sides are the rest of the loop.
    #[test]
    fn a_side_that_counts() {
        let src = count(&format!("  i3 = iadd i, one\n{}", SWITCH.replace("block4:\n  jump block9(no)", "block4:\n  jump block1(i3, acc)")));
        let src = src.replace("  i2 = iadd i, one\n", "").replace("block1(i2, sum)", "block1(i3, sum)");
        folds(&src, |x| white(x) as u64);
        // O2 does not make a reduction of `c ? n + 1 : n`.
        stays_at(&src, OptLevel::O2);
        assert!(only(&count(SWITCH), OptLevel::O2).1);
        // Two steps of one counter are no counter to the vectorizer.
        stays(&src.replace("block4:\n  jump block1(i3, acc)", "block4:\n  i4 = iadd i, one\n  jump block1(i4, acc)"));
    }

    /// The trial on a copy replaces the cached analyses. The pipeline must not
    /// take those of the copy for the function's when the pass changes nothing.
    #[test]
    fn a_refused_trial_leaves_no_analyses() {
        // Without a block to remove, nothing else drops them.
        for (src, folds) in [(count(DIRECT), true), (count(DIRECT).replace("sum = iadd acc, w", "sum = bxor acc, w"), false)] {
            let mut m = parse(&src);
            let decls = m.decls.clone();
            let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let _fast = pipe_fast_enter(f, true);
            assert_eq!(crate::run_pass("byte_pred", f, &cx), folds);
            // As before a pass that reads the graph first (`licm`).
            pipe_fast_before_pass(true, true);
            let (cached, fresh) = (analyses(f), Cfg::compute(f));
            for &b in &f.layout {
                assert_eq!(cached.cfg.succs(b), fresh.succs(b), "{b}");
                assert_eq!(cached.cfg.preds(b), fresh.preds(b), "{b}");
            }
        }
    }

    /// Only the second half of this decision folds, and the vectorizer refuses
    /// the loop. In the trial, `ifconv` flattens a branch and its nested
    /// `cfg_simplify` finds nothing to do (`unused` keeps block 16): the cached
    /// analyses are still those from before `ifconv`.
    const HALF: &str = "func @f(i64, i64) -> i64 export {
  ss0 = slot 512 align 1
block0(p: i64, n: i64):
  out = stack_addr ss0
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero)
block1(i: i64):
  c = icmp ugt n, i
  brif c, block2, block4(zero, zero)
block2:
  i2 = iadd i, one
  o = iadd out, i
  q = iadd p, i
  x = load.i8 notrap q
  k0 = iconst.i8 129
  s0 = isub x, k0
  n0 = iconst.i8 62
  c0 = icmp ule s0, n0
  brif c0, block6, block7
block4(j: i64, h: i64):
  a = iadd out, j
  b = load.i8 notrap a
  m = iconst.i64 31
  hm = imul h, m
  w = uext.i64 b
  jw = bxor j, w
  h2 = iadd hm, jw
  j2 = iadd j, one
  last = iconst.i64 255
  e = icmp eq j, last
  brif e, block5, block4(j2, h2)
block5:
  return h2
block6:
  switch x, block16 [9: block13, 10: block13, 12: block13, 13: block13, 32: block13]
block7:
  k1 = iconst.i8 33
  s1 = isub x, k1
  n1 = iconst.i8 127
  c1 = icmp ule s1, n1
  brif c1, block13, block9
block9:
  k2 = iconst.i8 126
  s2 = isub x, k2
  n2 = iconst.i8 2
  c2 = icmp ule s2, n2
  brif c2, block13, block11
block11:
  k3 = iconst.i8 64
  s3 = iadd x, k3
  n3 = iconst.i8 9
  c3 = icmp ult s3, n3
  brif c3, block12, block14
block12:
  c4 = icmp ule x, n3
  brif c4, block13, block14
block13:
  yes = iconst.i8 65
  jump block15(yes)
block14:
  no = iconst.i8 48
  jump block15(no)
block15(r: i8):
  store notrap r, o
  jump block1(i2)
block16:
  unused = iconst.i8 1
  jump block13
}";

    /// Random graphs of up to 7 tests, with every pass verified: also the
    /// analyses that the passes of a trial read.
    #[test]
    fn random_decisions() {
        // The options are read once per process: again in a child with it set.
        if std::env::var_os("FORGE_BYTE_PRED_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "bytepred::tests::random_decisions"])
                .env_remove("FORGE_OPT_DISABLE")
                .env("FORGE_VERIFY_EACH_PASS", "1")
                .env("FORGE_BYTE_PRED_CHILD", "1")
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && log.contains("1 passed"), "{log}");
            return;
        }
        assert!(crate::options().verify_each);
        assert!(!only(HALF, OptLevel::O3).1);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut pick = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        let mut folded = 0;
        for round in 0..300 {
            let tests = 2 + pick(6);
            let mut src = String::new();
            for t in 0..tests {
                // Block 20 + t. The next test, a later one, or a result.
                let mut next = |near: bool| match pick(5) {
                    _ if near && t + 1 < tests => format!("block{}", 21 + t),
                    0 => "block3".to_string(),
                    3 => "block5".to_string(),
                    1 => "block9(yes)".to_string(),
                    2 if t + 2 < tests => format!("block{}", 22 + t),
                    _ => "block4".to_string(),
                };
                let (near, far) = (next(true), next(false));
                let (then, other) = if pick(2) == 0 { (near, far) } else { (far, near) };
                let k = [0, 9, 10, 13, 31, 32, 34, 64, 92, 127, 128, 160, 191, 255][pick(14)];
                let cc = ["eq", "ne", "ult", "ule", "ugt", "slt", "sge"][pick(7)];
                src += &format!("block{}:\n", 20 + t);
                src += &match pick(6) {
                    0 => format!("  switch x, {other} [{k}: {then}, {}: {then}, {}: {then}]\n", (k + 2) % 256, (k + 3) % 256),
                    1 => format!("  a{t} = iconst.i8 {}\n  b{t} = isub x, a{t}\n  k{t} = iconst.i8 {k}\n  c{t} = icmp {cc} b{t}, k{t}\n  brif c{t}, {then}, {other}\n", pick(256)),
                    _ => format!("  k{t} = iconst.i8 {k}\n  c{t} = icmp {cc} x, k{t}\n  brif c{t}, {then}, {other}\n"),
                };
            }
            // Block 5 looks the byte up in a mask: more than `ifconv` moves
            // without a look at the loops.
            let mask = 1u64 << pick(64) | 1 << pick(64) | 1 << pick(64);
            src += &format!("block5:\n  by = uext.i64 x\n  mask = iconst.i64 {}\n  sh = ushr mask, by\n  lo = trunc.i8 sh\n  odd = band lo, yes\n  flip = bxor odd, yes\n  jump block9(flip)\n", mask as i64);
            let src = count(&format!("  jump block20\n{src}block3:\n  jump block9(yes)\nblock4:\n  jump block9(no)"));
            let orig = parse(&src);
            folded += usize::from(only(&src, OptLevel::O3).1);
            let mut full = orig.clone();
            crate::optimize_module(&mut full, OptLevel::O3);
            for x in 0..=u8::MAX {
                assert_eq!(call(&orig, x as u64, 1).result, call(&full, x as u64, 1).result, "round {round}, byte {x}:\n{full}");
            }
            assert_eq!(call(&orig, 0, 400).result, call(&full, 0, 400).result, "round {round}:\n{full}");
        }
        assert!(folded > 50, "{folded}");
    }

    /// Every range, alone and with the bytes around it left out, and tables
    /// of up to four ranges: the predicate is the table, or there is none.
    #[test]
    fn predicates_match_their_tables() {
        let mut m = parse(&count(SWITCH));
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let byte = f.layout.iter().flat_map(|&b| f.block_insts(b)).copied().find(|&i| matches!(f.inst(i), InstData::Load { .. })).map(|i| f.first_result(i)).unwrap();
        let check = |ranges: &[(u8, u8)]| {
            let mut t = Table::default();
            for &(lo, hi) in ranges {
                let mut x = lo;
                loop {
                    t[x as usize / 64] |= 1 << (x % 64);
                    if x == hi {
                        break;
                    }
                    x = x.wrapping_add(1);
                }
            }
            let mut g = f.clone();
            let mut new = Vec::new();
            let p = synthesize(&mut g, byte, &t, &mut new);
            assert_eq!(p.is_some(), runs(&t).is_some(), "{ranges:?}");
            if let Some(p) = p {
                assert!(new.iter().filter(|&&i| !matches!(g.inst(i), InstData::Iconst { .. })).count() < 3 * MAX_RUNS);
                for x in 0..=u8::MAX {
                    let mut ev = Eval { f: &g, byte, x, seen: SmallVec::new(), params: SmallVec::new() };
                    assert_eq!(ev.get(p), Some(bit(&t, x) as u128), "{ranges:?}, byte {x}");
                }
            }
            p.is_some()
        };
        let ends = [0, 1, 2, 9, 31, 32, 63, 64, 65, 126, 127, 128, 129, 191, 192, 193, 253, 254, 255];
        for lo in ends {
            for hi in ends {
                // All 256 bytes are no decision.
                assert_eq!(check(&[(lo, hi)]), hi != lo.wrapping_sub(1), "{lo}..={hi}");
                check(&[(lo, hi), (40, 40)]);
                check(&[(lo, hi), (40, 45), (200, 201)]);
            }
        }
        assert!(check(&[(9, 10), (12, 13), (32, 32)]));
        assert!(!check(&[(1, 1), (3, 3), (5, 5), (7, 7)]));
        assert!(!check(&[]));
    }

    /// Work that a branch keeps from some bytes stays behind it.
    #[test]
    fn guarded_effects_stay() {
        let side = |work: &str| count(&SWITCH.replace("block3:\n  jump block9(yes)", &format!("block3:\n{work}")));
        stays(&side("  q = load.i8 p+1\n  jump block9(q)"));
        stays(&side("  q = load.i8 notrap p+1\n  jump block9(q)"));
        stays(&side("  o = iadd out, i\n  store notrap x, o\n  jump block9(yes)"));
        stays(&side("  q = udiv yes, x\n  jump block9(q)"));
        stays(&side("  q = srem x, no\n  jump block9(q)"));
        stays(&side("  call @opaque(x)\n  jump block9(yes)"));
        stays(&side("  q = atomic_load.i8 relaxed out\n  jump block9(q)"));
        stays(&side("  trap 1"));
        stays(&side("  q = nonnull.i8 x\n  jump block9(q)"));
        // The same behind the second test.
        let deep = |work: &str| count(&GUARDED.replace("  jump block9(odd)", &format!("  brif odd, block5, block9(no)\nblock5:\n{work}")));
        stays(&deep("  q = load.i8 p+1\n  jump block9(q)"));
        stays(&deep("  q = udiv yes, x\n  jump block9(q)"));
        stays(&deep("  trap 1"));
        // A side that leaves the loop: a search.
        stays(&side("  return i"));
    }

    #[test]
    fn other_loops_stay() {
        // Not loaded by a plain load, or not one byte.
        let src = count(SWITCH);
        stays(&src.replace("load.i8 notrap p", "load.i8 volatile p"));
        stays(&src.replace("x = load.i8 notrap p", "x = trunc.i8 i"));
        stays(&src.replace("x = load.i8 notrap p", "y = load.i8 notrap p\n  z = load.i8 notrap p+1\n  x = iadd y, z"));
        // Two bytes.
        stays(&count(&GUARDED.replace("by = uext.i64 x", "y = load.i8 notrap p+1\n  by = uext.i64 y")));
        // Four ranges.
        stays(&count(&SWITCH.replace("32: block3", "32: block3, 40: block3")));
        // More than two results.
        stays(&count(&SWITCH.replace("32: block3", "32: block9(x)")));
        // One branch on one compare is `ifconv`'s.
        stays(&count("  k = iconst.i8 9\n  c = icmp eq x, k\n  brif c, block3, block4\nblock3:\n  jump block9(yes)\nblock4:\n  jump block9(no)"));
        // The vectorizer would not take the rest of these loops.
        stays(&src.replace("  w = uext.i64 flag", "  call @opaque(flag)\n  w = uext.i64 flag"));
        stays(&src.replace("sum = iadd acc, w", "sum = bxor acc, w"));
        stays(&src.replace("w = uext.i64 flag", "far = uext.i64 x\n  t = iadd out, far\n  u = load.i8 notrap t\n  w = uext.i64 u\n  v = uext.i64 flag"));
        stays(&src.replace("jump block1(i2, sum)", "late = icmp eq sum, n\n  brif late, block10, block1(i2, sum)"));
        // No loop.
        stays(&src.replace("jump block1(i2, sum)", "return sum"));
    }

    /// Of more tests than one predicate takes, the last ones make it and the
    /// first stay branches, which `ifconv` flattens.
    #[test]
    fn long_chains() {
        let chain: String = (0..6).map(|k| format!("  k{k} = iconst.i8 {k}\n  c{k} = icmp eq x, k{k}\n  brif c{k}, block3, block2{k}\nblock2{k}:\n")).collect();
        folds(&count(&format!("{chain}  jump block9(no)\nblock3:\n  jump block9(yes)")), |x| (x < 6) as u64);
    }

    /// The loop reads the first flag after the second decision: each makes
    /// its own predicate.
    #[test]
    fn two_decisions_in_one_trip() {
        let first = SWITCH.replace("block9", "block5");
        let src = format!(
            "{first}
block5(flag0: i8):
  c32 = iconst.i8 32
  low = icmp ult x, c32
  brif low, block6, block7
block6:
  jump block9(yes)
block7:
  quote = iconst.i8 34
  q = icmp eq x, quote
  brif q, block6, block8
block8:
  back = iconst.i8 92
  b = icmp eq x, back
  jump block9(b)"
        );
        let src = count(&src);
        let either = src.replace("w = uext.i64 flag", "both = bor flag, flag0\n  w = uext.i64 both");
        folds(&either, |x| (white(x) || x < 32 || x == b'"' || x == b'\\') as u64);
        // The vectorizer does not add two flags to one sum.
        stays(&src.replace("sum = iadd acc, w", "v = uext.i64 flag0\n  part = iadd acc, v\n  sum = iadd part, w"));
    }
}
