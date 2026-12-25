//! Loop rotation for loops whose test is decided on entry.
//!
//! ```text
//! p: jump h(0)                         p: jump h(0)
//! h(i): c = icmp slt i, 50             h(i): jump b
//!       brif c, b, exit(i)      =>     b: ...body...
//! b: ...body...                           i2 = i + 1
//!    i2 = i + 1                           c' = icmp slt i2, 50
//!    jump h(i2)                           brif c', h(i2), exit(i2)
//! ```
//! A `while` loop tests before its first iteration. When the test (a chain
//! of small pure blocks, each leaving the loop on one side: `i < 50 &&
//! tr + ti <= 4.0`) folds to "stay" with the values the loop is entered
//! with, or the loop is entered only on the side of a branch where the same
//! comparison of the same values stays (a copy of the test in front of the
//! loop, as `promote` makes), it moves to the end of the loop's single
//! latch, applied to the values of the next iteration. The first evaluation of the test is gone
//! and the loop has its test at the bottom without the entry jumping over
//! the body to reach it.
//!
//! Requirements: the loop is left only from the test chain, has one latch
//! ending in a plain jump, and the body uses no instruction of the chain
//! (it may use the header's params, which stay). Uses of the chain's values
//! past the loop become the latch's values: the exits are now only reached
//! through the copy of the test.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::fold;
use crate::util::*;

/// Test blocks rotated at once.
const MAX_CHAIN: usize = 3;
/// Instructions in the test chain.
const MAX_CHAIN_INSTS: usize = 12;
const MAX_ROUNDS: usize = 8;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    let mut skip: Vec<Block> = Vec::new();
    for _ in 0..MAX_ROUNDS {
        if !rotate_one(f, &mut skip) {
            break;
        }
        changed = true;
    }
    for _ in 0..MAX_ROUNDS {
        if !simplify_inclusive_range_loop(f) {
            break;
        }
        changed = true;
    }
    for _ in 0..MAX_ROUNDS {
        if !rotate_trivial_nested_brif(f) {
            break;
        }
        changed = true;
    }
    // The loop optimizers have already decided whether to unroll. Remove
    // a redundant latch test without creating additional copies of the loop.
    if cx.level == crate::OptLevel::O3 && cx.decls.x86_64 && f.opt_size == OptSize::None {
        for _ in 0..MAX_ROUNDS {
            if !fuse_final_update_guard(f) {
                break;
            }
            changed = true;
        }
    }
    changed
}

/// A counted loop may conditionally update an iteration-only value before
/// advancing its induction variable. Rotation exposes that both the update
/// guard and the latch decide exactly the same condition:
///
/// ```text
///     body: brif i < N-1, update, latch(old)
///     update: ...; jump latch(new)
///     latch(k): next = i + 1; brif next < N, header(next,k), exit
/// ```
///
/// Header entry establishes i < N, and subsequent iterations get it from
/// the latch. Thus the false update edge exits and the true edge continues.
/// Jump directly to exit on the false edge, keeping the update conditional,
/// and remove the duplicate latch branch. The latch must be pure and none
/// of its values may escape on the exit edge. Ordinary CFG cleanup then
/// exposes the unconditional packed-lane backedge to the existing splitter.
fn fuse_final_update_guard(f: &mut Function) -> bool {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        let h = l.header;
        let preds = cfg.preds(h);
        if preds.len() != 2 {
            continue;
        }
        let Some(&latch) = preds.iter().find(|&&b| dt.dominates(h, b)) else { continue };
        let Some(&pre) = preds.iter().find(|&&b| !dt.dominates(h, b)) else { continue };
        if latch == h {
            continue;
        }
        let Some(lt) = f.terminator(latch) else { continue };
        let InstData::Brif { cond, then_dest: stay, else_dest: exit } = *f.inst(lt) else { continue };
        if stay.block != h || l.blocks.contains(&exit.block) {
            continue;
        }
        let Some(&InstData::Icmp { cc: cc @ (IntCC::Slt | IntCC::Ult), args: [next, bound] }) = f.value_inst_data(cond) else { continue };
        let next = f.resolve(next);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [iv, one] }) = f.value_inst_data(next) else { continue };
        let iv = f.resolve(iv);
        let ValueDef::Param(ih, idx) = f.value_def(iv) else { continue };
        if ih != h || f.resolve(f.list(stay.args)[idx as usize]) != next {
            continue;
        }
        let ty = f.value_type(iv);
        let Some((bt, n)) = iconst_of(f, bound) else { continue };
        if bt != ty || iconst_of(f, one) != Some((ty, 1)) || n == 0 {
            continue;
        }
        // Signed minimum would make N-1 wrap. Limit the transformation to
        // positive signed bounds, and ordinary nonzero unsigned bounds.
        if cc == IntCC::Slt && !fold::icmp(IntCC::Sgt, ty, n, 0) {
            continue;
        }
        let Some(pt) = f.terminator(pre) else { continue };
        let InstData::Jump { dest: entry } = *f.inst(pt) else { continue };
        if entry.block != h {
            continue;
        }
        let Some((it, start)) = iconst_of(f, f.list(entry.args)[idx as usize]) else { continue };
        if it != ty || !fold::icmp(cc, ty, start, n) {
            continue;
        }

        let jp = cfg.preds(latch);
        if jp.len() != 2 || f.block_params(latch).is_empty() {
            continue;
        }
        let mut plan = None;
        for &body in jp {
            let update = jp.iter().copied().find(|&b| b != body).unwrap();
            if body == latch || update == latch || body == update || !dt.dominates(h, body) || cfg.preds(update) != [body] {
                continue;
            }
            let (Some(t), Some(u)) = (f.terminator(body), f.terminator(update)) else { continue };
            let InstData::Brif { cond: guard, then_dest: yes, else_dest: no } = *f.inst(t) else { continue };
            if yes.block != update || no.block != latch {
                continue;
            }
            if !matches!(*f.inst(u), InstData::Jump { dest } if dest.block == latch) {
                continue;
            }
            if !matches!(f.value_inst_data(guard), Some(&InstData::Icmp { cc: gc, args: [v, b] }) if gc == cc && f.resolve(v) == iv && iconst_of(f,b) == Some((ty,n-1))) {
                continue;
            }
            plan = Some((t, guard, yes, update));
            break;
        }
        let Some((t, guard, yes, update)) = plan else { continue };
        // No local calculation or parameter of the latch can be observed
        // on the new bypass edge. Reject effects, trapping operations,
        // escaping SSA definitions, and even exit arguments using them.
        let mut locals: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(latch));
        let mut pure = true;
        for &i in f.block_insts(latch) {
            if i != lt && !matches!(*f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Binary { op: BinaryOp::Iadd, .. }) {
                pure = false;
                break;
            }
            locals.extend(f.inst_results(i));
        }
        if !pure || f.list(exit.args).iter().any(|&v| locals.contains(&f.resolve(v))) {
            continue;
        }
        let mut escaped = false;
        for &b in &f.layout {
            if b == latch {
                continue;
            }
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| escaped |= locals.contains(&f.resolve(v)));
            }
        }
        if escaped {
            continue;
        }
        f.insts[t.index()] = InstData::Brif { cond: guard, then_dest: yes, else_dest: exit };
        f.insts[lt.index()] = InstData::Jump { dest: stay };
        // The latch is no longer reached by the final-round bypass. Its
        // sole predecessor is the update block; carry that exact count,
        // including zero and unknown, instead of preserving the old sum.
        if !f.pgo_block_counts.is_empty() {
            f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
            f.pgo_block_counts[latch.index()] = f.pgo_block_counts[update.index()];
            f.blocks[latch.index()].pgo_trust = f.blocks[update.index()].pgo_trust;
        }
        return true;
    }
    false
}

type Known = SmallVec<[(Value, Type, u128); 12]>;

/// Constant value of `v` on an entry edge: params of `h` are the entry
/// args, chain instructions are looked up in `known`.
fn entry_const(f: &Function, h: Block, entry_args: &[Value], known: &Known, v: Value) -> Option<(Type, u128)> {
    let v = f.resolve(v);
    if let Some(&(_, t, c)) = known.iter().find(|&&(k, _, _)| k == v) {
        return Some((t, c));
    }
    match f.values[v.index()].def {
        ValueDef::Param(pb, i) if pb == h => const_of(f, f.resolve(*entry_args.get(i as usize)?)),
        ValueDef::Param(..) => None,
        _ => const_of(f, v),
    }
}

fn fold_inst(f: &Function, i: Inst, get: &dyn Fn(Value) -> Option<(Type, u128)>) -> Option<(Type, u128)> {
    let rty = f.value_type(f.first_result(i));
    match *f.inst(i) {
        InstData::Iconst { .. } | InstData::Fconst { .. } => const_of(f, f.first_result(i)),
        InstData::Unary { op, ty, arg } => {
            let (at, x) = get(arg)?;
            Some((ty, fold::unary(op, at, ty, x)?))
        }
        InstData::Binary { op, args: [x, y] } => {
            let (_, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::binary(op, rty, a, b)?))
        }
        InstData::Icmp { cc, args: [x, y] } => {
            let (t, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::icmp(cc, t, a, b) as u128))
        }
        InstData::Fcmp { cc, args: [x, y] } => {
            let (t, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::fcmp(cc, t, a, b) as u128))
        }
        InstData::Select { cond, args: [x, y] } => {
            let (_, c) = get(cond)?;
            get(if c != 0 { x } else { y })
        }
        _ => None,
    }
}

/// The test chain from `h` on which every test is decided to stay in the
/// loop when entered with `entry_args`: the blocks and, for each, whether
/// its `then` edge stays.
fn decided_chain(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    in_loop: &BitSet,
    h: Block,
    entry_args: &[Value],
    guards: &[(Value, bool)],
) -> SmallVec<[(Block, bool); 3]> {
    let mut chain: SmallVec<[(Block, bool); 3]> = SmallVec::new();
    let mut known: Known = SmallVec::new();
    let mut ninsts = 0;
    let mut cur = h;
    loop {
        let insts = f.block_insts(cur);
        let Some((&term, body)) = insts.split_last() else { break };
        ninsts += body.len();
        if ninsts > MAX_CHAIN_INSTS || !body.iter().all(|&i| f.inst(i).is_pure() && f.num_results(i) == 1) {
            break;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { break };
        let (tin, ein) = (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index()));
        if tin == ein {
            break;
        }
        for &i in body {
            let c = fold_inst(f, i, &|v| entry_const(f, h, entry_args, &known, v));
            if let Some((t, c)) = c {
                known.push((f.first_result(i), t, c));
            }
        }
        let c = entry_const(f, h, entry_args, &known, cond).map(|(_, c)| c != 0);
        let Some(c) = c.or_else(|| {
            if cur == h {
                guards.iter().copied().find_map(|g| guarded(f, h, entry_args, cond, g))
            } else {
                None
            }
        }) else {
            break;
        };
        if c != tin {
            break;
        }
        let stay = if tin { then_dest } else { else_dest };
        let s = stay.block;
        if s == h || s == cur || chain.iter().any(|&(x, _)| x == s) || cfg.preds(s) != [cur] {
            break;
        }
        chain.push((cur, tin));
        if chain.len() < MAX_CHAIN && stay.args.is_empty() && f.block_params(s).is_empty() {
            cur = s;
        } else {
            break;
        }
    }
    chain
}

/// The value of the header's test `cond` on entry with `entry_args`, when
/// the block entering the loop is reached only on one side of a branch on
/// `guard` (its condition, and whether that side is where it holds), and
/// `cond` compares what the guard compared: the same `icmp` of the same
/// values, the header's params being the entry's arguments.
fn guarded(f: &Function, h: Block, entry_args: &[Value], cond: Value, (g, side): (Value, bool)) -> Option<bool> {
    let ValueDef::Result(i, 0) = f.values[f.resolve(cond).index()].def else { return None };
    let ValueDef::Result(gi, 0) = f.values[f.resolve(g).index()].def else { return None };
    let (&InstData::Icmp { cc, args }, &InstData::Icmp { cc: gcc, args: gargs }) = (f.inst(i), f.inst(gi)) else { return None };
    if !f.block_insts(h).contains(&i) {
        return None;
    }
    let on_entry = |v: Value| match f.values[f.resolve(v).index()].def {
        ValueDef::Param(pb, k) if pb == h => entry_args.get(k as usize).map(|&a| f.resolve(a)),
        ValueDef::Result(d, _) if f.block_insts(h).contains(&d) => None,
        _ => Some(f.resolve(v)),
    };
    let same = |a: Value, ga: Value| {
        let ga = f.resolve(ga);
        let ae = on_entry(a);
        if ae == Some(ga) {
            return true;
        }
        let cmp_a = ae.unwrap_or(a);
        let Some(c) = iconst_of(f, cmp_a) else { return false };
        iconst_of(f, ga) == Some(c) && f.value_type(cmp_a) == f.value_type(ga)
    };
    if same(args[0], gargs[0]) && same(args[1], gargs[1]) {
        if cc == gcc {
            return Some(side);
        }
        if cc == gcc.inverse() {
            return Some(!side);
        }
    }
    if same(args[0], gargs[1]) && same(args[1], gargs[0]) {
        let scc = gcc.swap();
        if cc == scc {
            return Some(side);
        }
        if cc == scc.inverse() {
            return Some(!side);
        }
    }
    None
}

/// Conditions of single-predecessor guard branches leading exclusively to `p`
/// (up to 4 chained guards, e.g. loop-entry guard + hoisted invariant exit guard).
pub(crate) fn guards_of(f: &Function, cfg: &forge_ir::analysis::Cfg, mut p: Block) -> SmallVec<[(Value, bool); 4]> {
    let mut out = SmallVec::new();
    for _ in 0..4 {
        let &[g] = cfg.preds(p) else { break };
        if g == p {
            break;
        }
        if let Some(t) = f.terminator(g)
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
        {
            match (then_dest.block == p, else_dest.block == p) {
                (true, false) => out.push((cond, true)),
                (false, true) => out.push((cond, false)),
                _ => {}
            }
        }
        p = g;
    }
    out
}

/// If `ph` (ending in `Jump(h(entry_args))`) is dominated by single-predecessor
/// guard(s) that decide `h`'s pure `Icmp` header test to enter `body` on
/// iteration 0, returns `Some(body)`.
pub(crate) fn guarded_stay_body(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    in_loop: &BitSet,
    h: Block,
    ph: Block,
) -> Option<Block> {
    let pterm = f.terminator(ph)?;
    let InstData::Jump { dest } = *f.inst(pterm) else { return None };
    if dest.block != h {
        return None;
    }
    let entry_args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(dest.args));
    let pred_guards = guards_of(f, cfg, ph);
    if pred_guards.is_empty() {
        return None;
    }
    let chain = decided_chain(f, cfg, in_loop, h, &entry_args, &pred_guards);
    let &(hk, hk_then) = chain.last()?;
    let stay = edge(f, f.terminator(hk)?, if hk_then { 0 } else { 1 });
    (stay.block != h && in_loop.contains(stay.block.index())).then_some(stay.block)
}

fn rotate_one(f: &mut Function, skip: &mut Vec<Block>) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        let h = l.header;
        if h == entry || skip.contains(&h) {
            continue;
        }
        skip.push(h);
        // One latch ending in a jump, one block entering.
        let mut latches = cfg.preds(h).iter().copied().filter(|&p| dt.dominates(h, p));
        let (Some(latch), None) = (latches.next(), latches.next()) else { continue };
        let mut outside = cfg.preds(h).iter().copied().filter(|&p| !dt.dominates(h, p));
        let (Some(p), None) = (outside.next(), outside.next()) else { continue };
        if !dt.is_reachable(p) || latch == h {
            continue;
        }
        let Some(lterm) = f.terminator(latch) else { continue };
        let InstData::Jump { dest: latch_call } = *f.inst(lterm) else { continue };
        let Some(pterm) = f.terminator(p) else { continue };
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // The chain decided on every entry edge.
        let mut chain: Option<SmallVec<[(Block, bool); 3]>> = None;
        let pred_guards = guards_of(f, cfg, p);
        for e in 0..num_edges(f, pterm) {
            let bc = edge(f, pterm, e);
            if bc.block != h {
                continue;
            }
            let args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
            let mut guards = pred_guards.clone();
            if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(pterm)
                && then_dest.block != else_dest.block
            {
                guards.insert(0, (cond, e == 0));
            }
            let c = decided_chain(f, cfg, &in_loop, h, &args, &guards);
            chain = Some(match chain {
                Some(prev) if prev.len() <= c.len() => prev,
                _ => c,
            });
        }
        let Some(chain) = chain else { continue };
        let Some(&(hk, hk_then)) = chain.last() else { continue };
        let in_chain = |b: Block| chain.iter().any(|&(x, _)| x == b);
        let rinsts: SmallVec<[Inst; 12]> = chain
            .iter()
            .flat_map(|&(x, _)| {
                let insts = f.block_insts(x);
                insts[..insts.len() - 1].iter().copied()
            })
            .collect();
        let body_call = edge(f, f.terminator(hk).unwrap(), if hk_then { 0 } else { 1 });
        let b = body_call.block;
        if in_chain(latch) || in_chain(b) {
            continue;
        }
        // The loop is left only from the chain.
        if l.blocks.iter().any(|&x| !in_chain(x) && f.successors(x).iter().any(|s| !in_loop.contains(s.index()))) {
            continue;
        }
        let is_param = |f: &Function, v: Value| matches!(f.values[v.index()].def, ValueDef::Param(pb, _) if pb == h);
        let is_chain_inst = |f: &Function, v: Value| matches!(f.values[v.index()].def, ValueDef::Result(d, _) if rinsts.contains(&d));
        // No chain instruction is used in the body (or on the edge into it).
        let mut bad = f.list(body_call.args).iter().any(|&v| is_chain_inst(f, f.resolve(v)));
        // Blocks past the loop using chain values.
        let mut past: SmallVec<[Block; 4]> = SmallVec::new();
        for &x in &f.layout {
            if in_chain(x) || !dt.is_reachable(x) {
                continue;
            }
            let inside = in_loop.contains(x.index());
            for &i in f.block_insts(x) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if inside {
                        bad |= is_chain_inst(f, v);
                    } else if (is_param(f, v) || is_chain_inst(f, v)) && !past.contains(&x) {
                        past.push(x);
                    }
                });
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }

        // Copy the chain to the end of the latch, on the latch's values.
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        let latch_args: SmallVec<[Value; 8]> = f.list(latch_call.args).iter().map(|&v| f.resolve(v)).collect();
        let mut sub: SmallVec<[(Value, Value); 16]> = params.iter().copied().zip(latch_args.iter().copied()).collect();
        let lookup = |sub: &[(Value, Value)], v: Value| sub.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n);
        f.blocks[latch.index()].insts.pop();
        let mut at = latch;
        for (k, &(x, then_stays)) in chain.iter().enumerate() {
            let insts: SmallVec<[Inst; 12]> = SmallVec::from_slice(f.block_insts(x));
            let (&term, body) = insts.split_last().unwrap();
            for &i in body {
                let data = *f.inst(i);
                let r = f.first_result(i);
                let (ni, nv) = make1(f, data, f.value_type(r));
                resolve_args(f, ni);
                f.map_args(ni, |a| lookup(&sub, a));
                f.blocks[at.index()].insts.push(ni);
                sub.push((r, nv));
            }
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { unreachable!() };
            let (stay, exit) = if then_stays { (then_dest, else_dest) } else { (else_dest, then_dest) };
            let next = if k + 1 < chain.len() {
                let nb = f.create_block();
                let pos = f.layout.iter().position(|&y| y == at).unwrap();
                f.layout.insert(pos + 1, nb);
                f.blocks[nb.index()].cold = f.blocks[stay.block.index()].cold;
                Some(nb)
            } else {
                None
            };
            let stay_call = match next {
                Some(nb) => BlockCall { block: nb, args: ValueList::default() },
                None => {
                    let args = f.make_list(&latch_args);
                    BlockCall { block: h, args }
                }
            };
            let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| lookup(&sub, f.resolve(v))).collect();
            let exit_call = f.block_call(exit.block, &exit_args);
            let cond = lookup(&sub, f.resolve(cond));
            let (then_dest, else_dest) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
            let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
            f.blocks[at.index()].insts.push(br);
            if let Some(nb) = next {
                at = nb;
            }
        }
        // The header goes straight to the body.
        let body_args: SmallVec<[Value; 8]> = f.list(body_call.args).iter().map(|&v| f.resolve(v)).collect();
        let dest = f.block_call(b, &body_args);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.blocks[h.index()].insts = vec![j];
        // Past the loop, the chain's values are those of the copy.
        for &x in &past {
            for k in 0..f.blocks[x.index()].insts.len() {
                let i = f.blocks[x.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= sub.iter().any(|&(o, _)| o == f.resolve(v)));
                if hit {
                    if f.inst(i).is_terminator() || f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, |v| lookup(&sub, v));
                }
            }
        }
        // The other chain blocks are dead now.
        remove_unreachable_blocks(f);
        return true;
    }
    false
}

/// Rotates a nested loop (`depth >= 2`) whose header is a bare `brif` (a single
/// instruction, e.g. `while mask != 0 { ... mask &= mask - 1; }` inside a SIMD
/// scan or hash-table probe loop) by duplicating that single `brif` into its
/// unconditional-jump predecessors (entry and latch).
///
/// The header becomes a plain `jump` to the loop body (merged by `cfg_simplify`),
/// eliminating the unconditional jump over the inner latch on every outer-loop
/// iteration when the inner loop runs zero times.
fn rotate_trivial_nested_brif(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        if l.depth < 2 {
            continue;
        }
        let h = l.header;
        if h == entry {
            continue;
        }
        let &[term] = f.block_insts(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let then_in = in_loop.contains(then_dest.block.index());
        let else_in = in_loop.contains(else_dest.block.index());
        if then_in == else_in {
            continue;
        }
        let (stay, exit, then_stays) = if then_in { (then_dest, else_dest, true) } else { (else_dest, then_dest, false) };
        if stay.block == h {
            continue;
        }
        let preds: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().collect();
        if preds.len() < 2 || preds.len() > 4 {
            continue;
        }
        // Every predecessor must end in a plain `jump h(...)` and at least one
        // entry must come from outside `l`.
        let mut has_entry = false;
        let mut has_latch = false;
        let mut all_jumps = true;
        for &p in &preds {
            if in_loop.contains(p.index()) {
                has_latch = true;
            } else {
                has_entry = true;
            }
            if !matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
                all_jumps = false;
                break;
            }
        }
        if !all_jumps || !has_entry || !has_latch {
            continue;
        }
        // No block outside `l` may directly reference `h`'s block parameters
        // (once entries can jump straight to `exit`, `h` no longer dominates `exit`).
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        if !params.is_empty() {
            let mut escapes = false;
            for &b in &f.layout {
                if in_loop.contains(b.index()) || !dt.is_reachable(b) {
                    continue;
                }
                for &i in f.block_insts(b) {
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if params.contains(&v) {
                            escapes = true;
                        }
                    });
                    if escapes {
                        break;
                    }
                }
                if escapes {
                    break;
                }
            }
            if escapes {
                continue;
            }
        }
        let cond = f.resolve(cond);
        let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
        let exit_block = exit.block;
        let stay_args: SmallVec<[Value; 8]> = f.list(stay.args).iter().map(|&v| f.resolve(v)).collect();
        let stay_block = stay.block;
        let subst_val = |v: Value, pargs: &[Value]| -> Value {
            params.iter().position(|&p| p == v).map_or(v, |idx| pargs[idx])
        };
        for &p in &preds {
            let pt = f.terminator(p).unwrap();
            let InstData::Jump { dest } = *f.inst(pt) else { unreachable!() };
            let pargs: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
            let pcond = subst_val(cond, &pargs);
            let pexit_args: SmallVec<[Value; 8]> = exit_args.iter().map(|&v| subst_val(v, &pargs)).collect();
            let stay_call = f.block_call(h, &pargs);
            let exit_call = f.block_call(exit_block, &pexit_args);
            let (td, ed) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
            f.insts[pt.index()] = InstData::Brif { cond: pcond, then_dest: td, else_dest: ed };
        }
        let stay_call = f.block_call(stay_block, &stay_args);
        f.insts[term.index()] = InstData::Jump { dest: stay_call };
        return true;
    }
    false
}


#[cfg(test)]
thread_local! {
    /// Negative control: the twin-exit check off.
    static SKIP_SAME_EXIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline(always)]
fn skip_same_exit_check() -> bool {
    #[cfg(test)]
    {
        SKIP_SAME_EXIT.with(|s| s.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The edge from `c` (ending in a two-way branch) that leaves the loop.
fn cmp_exit(f: &Function, c: Block, in_loop: &BitSet) -> Option<BlockCall> {
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(f.terminator(c)?) else { return None };
    match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
        (false, true) => Some(then_dest),
        (true, false) => Some(else_dest),
        _ => None,
    }
}

/// `a` (entered only from `h`) and `b` (entered only from `c`) are two
/// blocks of the same code: no params, no arguments, the same constants and
/// the same `return` or `jump` of the same values (equal constants count as
/// the same value). Run from the same iteration, they do the same thing:
/// both see the values defined at `h` or before it, and they name the same
/// ones. (Lean: `same_code_same_exit`, which gives `exits_agree`.)
fn same_exit_blocks(f: &Function, cfg: &forge_ir::analysis::Cfg, h: Block, a: BlockCall, c: Block, b: BlockCall) -> bool {
    let konst = |v: Value| match f.value_inst_data(v) {
        Some(d @ (InstData::Iconst { .. } | InstData::Fconst { .. })) => Some(*d),
        _ => None,
    };
    let same_value = |x: Value, y: Value| {
        let (x, y) = (f.resolve(x), f.resolve(y));
        x == y || konst(x).is_some_and(|k| konst(y) == Some(k))
    };
    let same_list = |p: ValueList, q: ValueList| {
        let (p, q) = (f.list(p), f.list(q));
        p.len() == q.len() && p.iter().zip(q).all(|(&x, &y)| same_value(x, y))
    };
    let (ia, ib) = (f.block_insts(a.block), f.block_insts(b.block));
    if a.block == b.block
        || !f.list(a.args).is_empty()
        || !f.list(b.args).is_empty()
        || !f.block_params(a.block).is_empty()
        || !f.block_params(b.block).is_empty()
        || cfg.preds(a.block) != [h]
        || cfg.preds(b.block) != [c]
        || ia.len() != ib.len()
    {
        return false;
    }
    let (Some((&ta, ca)), Some((&tb, cb))) = (ia.split_last(), ib.split_last()) else { return false };
    let consts_same = ca.iter().zip(cb).all(|(&x, &y)| {
        matches!(f.inst(x), InstData::Iconst { .. } | InstData::Fconst { .. }) && f.inst(x) == f.inst(y)
    });
    consts_same
        && match (*f.inst(ta), *f.inst(tb)) {
            (InstData::Return { args: p }, InstData::Return { args: q }) => same_list(p, q),
            (InstData::Jump { dest: p }, InstData::Jump { dest: q }) => {
                p.block == q.block && p.block != a.block && p.block != b.block && same_list(p.args, q.args)
            }
            _ => false,
        }
}

/// Simplifies an inclusive-range loop (`for x in start..=end`) from two
/// per-iteration loop checks (`exhausted` / overflow + `x > end`) into a
/// single pre-loop `start > end` entry guard and a single `x == end` latch
/// check with a plain wrapping `x + 1` increment.
///
/// Matches both unrotated (`h(x, exh): brif exh, exit, cmp; cmp: icmp x > end`)
/// and already-rotated (`h(x): icmp x > end; latch: brif ov, exit, h(x+1)`)
/// shapes for unsigned (`uadd_overflow`) and signed (`sadd_overflow`) integer
/// induction variables.
fn simplify_inclusive_range_loop(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());

    // Helper: parse `cmp_b` as a pure comparison block testing `v_cur > end`
    // (exiting to `exit_dest` and staying at `stay_dest`).
    type CmpBlockInfo = (usize, Value, bool, BlockCall, BlockCall, SmallVec<[Inst; 4]>);
    let parse_cmp_block = |f: &Function,
                           cmp_b: Block,
                           h: Block,
                           in_loop: &BitSet,
                           h_params: &[Value],
                           exh_idx: Option<usize>|
     -> Option<CmpBlockInfo> {
        let insts = f.block_insts(cmp_b);
        let (&term, body) = insts.split_last()?;
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
        if then_dest.block == else_dest.block {
            return None;
        }
        let then_in = in_loop.contains(then_dest.block.index());
        let else_in = in_loop.contains(else_dest.block.index());
        if then_in == else_in {
            return None;
        }
        let (stay_call, exit_call, exit_is_then) = if then_in {
            (then_dest, else_dest, false)
        } else {
            (else_dest, then_dest, true)
        };
        if stay_call.block == h || stay_call.block == cmp_b || !f.list(stay_call.args).is_empty() {
            return None;
        }
        if !f.block_params(stay_call.block).is_empty() || cfg.preds(stay_call.block) != [cmp_b] {
            return None;
        }
        let cond = f.resolve(cond);
        let ValueDef::Result(cmp_inst, 0) = f.values[cond.index()].def else { return None };
        if !body.contains(&cmp_inst) {
            return None;
        }
        // Only allow the icmp and any pure iconsts in `cmp_b`.
        let mut local_insts: SmallVec<[Inst; 4]> = SmallVec::new();
        for &bi in body {
            if bi == cmp_inst || matches!(f.inst(bi), InstData::Iconst { .. }) {
                local_insts.push(bi);
            } else {
                return None;
            }
        }
        let InstData::Icmp { cc, args: [a0, a1] } = *f.inst(cmp_inst) else { return None };
        let a0 = f.resolve(a0);
        let a1 = f.resolve(a1);
        let ty = f.value_type(a0);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return None;
        }
        // Exit condition must be strictly `v_cur > end` (unsigned or signed).
        let (v_cur, end, signed) = match (cc, exit_is_then) {
            (IntCC::Ult, true) | (IntCC::Uge, false) => (a1, a0, false),
            (IntCC::Ugt, true) | (IntCC::Ule, false) => (a0, a1, false),
            (IntCC::Slt, true) | (IntCC::Sge, false) => (a1, a0, true),
            (IntCC::Sgt, true) | (IntCC::Sle, false) => (a0, a1, true),
            _ => return None,
        };
        let cur_idx = h_params.iter().position(|&p| p == v_cur)?;
        if exh_idx == Some(cur_idx) {
            return None;
        }
        // `end` must be loop-invariant (either a constant or defined outside `in_loop`).
        let end_inv = match f.values[end.index()].def {
            ValueDef::Param(pb, _) => !in_loop.contains(pb.index()),
            ValueDef::Result(di, _) => {
                matches!(f.inst(di), InstData::Iconst { .. })
                    || f.layout.iter().any(|&b| !in_loop.contains(b.index()) && f.block_insts(b).contains(&di))
            }
            ValueDef::Alias(_) => false,
        };
        if !end_inv {
            return None;
        }
        Some((cur_idx, end, signed, stay_call, exit_call, local_insts))
    };

    for l in &li.loops {
        let h = l.header;
        if h == entry {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // No block other than `h` may be entered from outside the loop.
        if l.blocks.iter().any(|&b| b != h && cfg.preds(b).iter().any(|p| !in_loop.contains(p.index()))) {
            continue;
        }
        let mut entries: SmallVec<[Block; 2]> = SmallVec::new();
        let mut latches: SmallVec<[Block; 2]> = SmallVec::new();
        for &p in cfg.preds(h) {
            if in_loop.contains(p.index()) {
                latches.push(p);
            } else {
                entries.push(p);
            }
        }
        if entries.is_empty() || latches.len() != 1 {
            continue;
        }
        let latch_pred = latches[0];
        let h_params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        if h_params.is_empty() {
            continue;
        }

        // Determine Shape A (unrotated: `h` branches on `v_exh`, then `b_cmp`)
        // or Shape B (rotated: `h` is `b_cmp`, latch branches on `v_ov`).
        let (exh_idx, cmp_b, cur_idx, end, signed, body_b, exit_h, cmp_local_insts, latch_b, ov_inst, ov_block, back_args, exit_l_opt, skip_bridge) = {
            let h_insts = f.block_insts(h);
            // Try Shape A first: `h` has only `brif v_exh, exit_h, cmp_b`.
            let shape_a = (|| {
                let &[h_term] = h_insts else { return None };
                let InstData::Brif { cond, then_dest, else_dest } = *f.inst(h_term) else { return None };
                let v_exh = f.resolve(cond);
                let exh_idx = h_params.iter().position(|&p| p == v_exh)?;
                if f.value_type(v_exh) != Type::I8 {
                    return None;
                }
                if in_loop.contains(then_dest.block.index()) || !in_loop.contains(else_dest.block.index()) {
                    return None;
                }
                let cmp_b = else_dest.block;
                if cmp_b == h || !f.list(else_dest.args).is_empty() || !f.block_params(cmp_b).is_empty() || cfg.preds(cmp_b) != [h] {
                    return None;
                }
                // Every outside entry edge must pass 0 for `v_exh` (either
                // directly `iconst.i8 0`, or a block param of a non-loop block
                // all of whose incoming edges pass `iconst.i8 0`).
                let is_zero_i8 = |val: Value| -> bool {
                    let v = f.resolve(val);
                    if iconst_of(f, v) == Some((Type::I8, 0)) {
                        return true;
                    }
                    if let ValueDef::Param(pb, pk) = f.values[v.index()].def
                        && !in_loop.contains(pb.index())
                        && !cfg.preds(pb).is_empty()
                    {
                        return cfg.preds(pb).iter().all(|&pp| {
                            let Some(pt) = f.terminator(pp) else { return false };
                            let mut any = false;
                            for pe in 0..num_edges(f, pt) {
                                let pbc = edge(f, pt, pe);
                                if pbc.block == pb {
                                    any = true;
                                    let Some(&pa) = f.list(pbc.args).get(pk as usize) else { return false };
                                    if iconst_of(f, f.resolve(pa)) != Some((Type::I8, 0)) {
                                        return false;
                                    }
                                }
                            }
                            any
                        });
                    }
                    false
                };
                for &ep in &entries {
                    let et = f.terminator(ep)?;
                    let mut saw = false;
                    for e in 0..num_edges(f, et) {
                        let bc = edge(f, et, e);
                        if bc.block == h {
                            saw = true;
                            let arg = f.resolve(*f.list(bc.args).get(exh_idx)?);
                            if !is_zero_i8(arg) {
                                return None;
                            }
                        }
                    }
                    if !saw {
                        return None;
                    }
                }
                let (cur_idx, end, signed, stay_call, exit_c, local_insts) =
                    parse_cmp_block(f, cmp_b, h, &in_loop, &h_params, Some(exh_idx))?;
                // Both exits do the same thing: one block with the same
                // arguments, or two blocks of the same code entered only
                // from here (Lean: `exits_agree` in `rotated_refines`,
                // `need_same_exit`).
                if exit_c.block != then_dest.block {
                    if !same_exit_blocks(f, cfg, h, then_dest, cmp_b, exit_c) && !skip_same_exit_check() {
                        return None;
                    }
                } else {
                    let ea_h: SmallVec<[Value; 8]> = f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect();
                    let ea_c: SmallVec<[Value; 8]> = f.list(exit_c.args).iter().map(|&v| f.resolve(v)).collect();
                    if ea_h != ea_c {
                        return None;
                    }
                }
                if latch_pred == h || latch_pred == cmp_b {
                    return None;
                }
                let lt = f.terminator(latch_pred)?;
                let InstData::Jump { dest } = *f.inst(lt) else { return None };
                if dest.block != h {
                    return None;
                }
                let back_args: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                if back_args.len() != h_params.len() {
                    return None;
                }
                let v_next = back_args[cur_idx];
                let v_ov = back_args[exh_idx];
                let ValueDef::Result(ov_inst, 0) = f.values[v_next.index()].def else { return None };
                if !matches!(f.values[v_ov.index()].def, ValueDef::Result(i, 1) if i == ov_inst) {
                    return None;
                }
                let ov_block = l.blocks.iter().copied().find(|&b| f.block_insts(b).contains(&ov_inst))?;
                if !dt.dominates(ov_block, latch_pred) {
                    return None;
                }
                Some((Some(exh_idx), cmp_b, cur_idx, end, signed, stay_call.block, then_dest, local_insts, latch_pred, ov_inst, ov_block, back_args, None, None))
            })();

            if let Some(res) = shape_a {
                res
            } else {
                // Try Shape B: `h` is the `cmp` block and latch branches on `v_ov`.
                let Some((cur_idx, end, signed, stay_call, exit_h, local_insts)) =
                    parse_cmp_block(f, h, h, &in_loop, &h_params, None)
                else {
                    continue;
                };
                // Latch may be `brif v_ov, exit_l, h(back_args)` directly or via a
                // single-pred jump-only bridge block `latch_pred: jump h(back_args)`.
                let Some((latch_b, exit_l, back_args, skip_bridge, v_ov)) = (|| {
                    let lt = f.terminator(latch_pred)?;
                    match *f.inst(lt) {
                        InstData::Brif { cond, then_dest, else_dest } => {
                            if else_dest.block == h && !in_loop.contains(then_dest.block.index()) {
                                let ba: SmallVec<[Value; 8]> = f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect();
                                Some((latch_pred, then_dest, ba, None, f.resolve(cond)))
                            } else {
                                None
                            }
                        }
                        InstData::Jump { dest } if dest.block == h && f.block_insts(latch_pred).len() == 1 && f.block_params(latch_pred).is_empty() && cfg.preds(latch_pred).len() == 1 => {
                            let bp = cfg.preds(latch_pred)[0];
                            if !in_loop.contains(bp.index()) || bp == h {
                                return None;
                            }
                            let bt = f.terminator(bp)?;
                            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(bt) else { return None };
                            if else_dest.block == latch_pred && f.list(else_dest.args).is_empty() && !in_loop.contains(then_dest.block.index()) {
                                let ba: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
                                Some((bp, then_dest, ba, Some(latch_pred), f.resolve(cond)))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                })() else {
                    continue;
                };
                if latch_b == h || back_args.len() != h_params.len() {
                    continue;
                }
                let v_next = back_args[cur_idx];
                let ValueDef::Result(ov_inst, 0) = f.values[v_next.index()].def else { continue };
                if !matches!(f.values[v_ov.index()].def, ValueDef::Result(i, 1) if i == ov_inst) {
                    continue;
                }
                let Some(ov_block) = l.blocks.iter().copied().find(|&b| f.block_insts(b).contains(&ov_inst)) else {
                    continue;
                };
                if !dt.dominates(ov_block, latch_b) {
                    continue;
                }
                // `exit_l` must match `exit_h` with `h_params` substituted by `back_args`.
                if exit_l.block != exit_h.block {
                    continue;
                }
                let eh_args = f.list(exit_h.args);
                let el_args = f.list(exit_l.args);
                if eh_args.len() != el_args.len() {
                    continue;
                }
                let sub_match = eh_args.iter().zip(el_args.iter()).all(|(&a, &b)| {
                    let a = f.resolve(a);
                    let b = f.resolve(b);
                    let expected = h_params.iter().position(|&p| p == a).map_or(a, |k| back_args[k]);
                    expected == b
                });
                if !sub_match {
                    continue;
                }
                (None, h, cur_idx, end, signed, stay_call.block, exit_h, local_insts, latch_b, ov_inst, ov_block, back_args, Some(exit_l), skip_bridge)
            }
        };

        // Check `ov_inst` is `uadd_overflow(v_cur, 1)` (unsigned) or `sadd_overflow(v_cur, 1)` (signed).
        let v_cur = h_params[cur_idx];
        let v_ty = f.value_type(v_cur);
        let want_op = if signed { OverflowOp::Sadd } else { OverflowOp::Uadd };
        let InstData::Overflow { op, args: [oa0, oa1] } = *f.inst(ov_inst) else { continue };
        if op != want_op {
            continue;
        }
        let oa0 = f.resolve(oa0);
        let oa1 = f.resolve(oa1);
        let one_val = if oa0 == v_cur && iconst_of(f, oa1) == Some((v_ty, 1)) {
            oa1
        } else if oa1 == v_cur && iconst_of(f, oa0) == Some((v_ty, 1)) {
            oa0
        } else {
            continue;
        };
        let (v_next, v_ov) = {
            let mut ov_res = f.inst_results(ov_inst);
            (ov_res.next().unwrap(), ov_res.next().unwrap())
        };

        // `exit_h.args` must not reference `v_cur` or `v_exh`.
        let v_exh_opt = exh_idx.map(|k| h_params[k]);
        if f.list(exit_h.args).iter().any(|&a| {
            let a = f.resolve(a);
            a == v_cur || v_exh_opt == Some(a)
        }) {
            continue;
        }

        // Verify uses across the entire function:
        // 1. No block outside `in_loop` directly uses any param of `h` or any local inst of `cmp_b`.
        // 2. `v_exh` (if Shape A) is only used by `h`'s terminator.
        // 3. `v_ov` is only used by `latch_b`'s terminator.
        // 4. `cmp_local_insts` results are only used inside `cmp_b`.
        // 5. Track whether `v_next` has any use other than `back_args[cur_idx]` (so we know
        //    whether we can sink `v_cur + 1` to `latch_b`).
        let h_term = f.terminator(h).unwrap();
        let latch_term = f.terminator(latch_b).unwrap();
        let bridge_term = skip_bridge.and_then(|b| f.terminator(b));
        let mut bad = false;
        let mut next_used_in_body = false;
        // Unrotated input (Shape A): a block past the loop may use the
        // header's params where the body dominates it (a bounds-check
        // panic: they become the new header's), or where an exit dominates
        // it (`return acc`: the exit takes them as params, given on the
        // guard and on the latch, as `exit_args` are).
        let relax = exh_idx.is_some();
        let exit_twin = if relax { cmp_exit(f, cmp_b, &in_loop).filter(|t| t.block != exit_h.block).map(|t| t.block) } else { None };
        let mut body_out: SmallVec<[Block; 4]> = SmallVec::new();
        let mut exit_vals: SmallVec<[Value; 4]> = SmallVec::new();
        for &b in &f.layout {
            if !dt.is_reachable(b) {
                continue;
            }
            let inside = in_loop.contains(b.index());
            let body_dom = relax && !inside && dt.dominates(body_b, b);
            let exit_dom = relax
                && !inside
                && !body_dom
                && (dt.dominates(exit_h.block, b) || exit_twin.is_some_and(|t| dt.dominates(t, b)));
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |raw| {
                    let v = f.resolve(raw);
                    if !inside {
                        if h_params.contains(&v) {
                            if body_dom {
                                if !body_out.contains(&b) {
                                    body_out.push(b);
                                }
                            } else if exit_dom && v != v_cur && v_exh_opt != Some(v) {
                                if !exit_vals.contains(&v) {
                                    exit_vals.push(v);
                                }
                            } else {
                                bad = true;
                            }
                        }
                        if cmp_local_insts.iter().any(|&ci| f.inst_results(ci).any(|r| r == v)) {
                            bad = true;
                        }
                    } else if b != cmp_b && cmp_local_insts.iter().any(|&ci| f.inst_results(ci).any(|r| r == v)) {
                        bad = true;
                    }
                    if v_exh_opt == Some(v) && i != h_term {
                        bad = true;
                    }
                    if v == v_ov && i != latch_term {
                        bad = true;
                    }
                    if v == v_next {
                        let is_back_only = match skip_bridge {
                            Some(_) => Some(i) == bridge_term,
                            None => i == latch_term,
                        };
                        if !is_back_only {
                            next_used_in_body = true;
                        }
                    }
                });
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }
        // The exit gets params only where it is entered from `h` (and `cmp_b`)
        // alone; a twin exit only from `cmp_b` (it goes away).
        if !exit_vals.is_empty() || exit_twin.is_some() {
            let mut preds: SmallVec<[Block; 4]> = SmallVec::from_slice(cfg.preds(exit_h.block));
            preds.sort();
            preds.dedup();
            let mut want: SmallVec<[Block; 2]> = SmallVec::from_slice(&[h]);
            if exit_twin.is_none() {
                want.push(cmp_b);
            }
            want.sort();
            if preds != want || exit_twin.is_some_and(|t| cfg.preds(t) != [cmp_b]) {
                continue;
            }
        }
        // In Shape A, also check `v_ov` only appears once in `latch_term` (at `exh_idx`),
        // and in Shape B, `v_ov` does not appear in `exit_l.args` or `back_args`.
        if let Some(ei) = exh_idx {
            if back_args.iter().enumerate().any(|(k, &v)| k != ei && v == v_ov) {
                continue;
            }
        } else {
            if back_args.contains(&v_ov) || exit_l_opt.is_some_and(|el| f.list(el.args).iter().any(|&a| f.resolve(a) == v_ov)) {
                continue;
            }
        }

        // Everything verified! Perform the rewrite:
        // The merged exit is hot if either twin was (as in `tailmerge`).
        if let Some(t) = exit_twin {
            f.blocks[exit_h.block.index()].cold &= f.blocks[t.index()].cold;
        }
        // 0. The exit takes the header params it uses as params of its own
        //    (passed by `h`; a twin exit from `cmp_b` goes away with it).
        let exit_h = if exit_vals.is_empty() {
            exit_h
        } else {
            let ea = exit_h.block;
            let new_ps: SmallVec<[Value; 4]> = exit_vals.iter().map(|&v| f.append_block_param(ea, f.value_type(v))).collect();
            let region: SmallVec<[Block; 8]> =
                f.layout.iter().copied().filter(|&b| dt.is_reachable(b) && dt.dominates(ea, b) && !dt.dominates(body_b, b)).collect();
            for b in region {
                for k in 0..f.blocks[b.index()].insts.len() {
                    let i = f.blocks[b.index()].insts[k];
                    let mut hit = false;
                    f.for_each_arg(i, |a| hit |= exit_vals.contains(&f.resolve(a)));
                    if hit {
                        if f.inst(i).is_terminator() || f.inst(i).is_call() {
                            crate::thread::clone_lists(f, i);
                        }
                        resolve_args(f, i);
                        f.map_args(i, |a| exit_vals.iter().position(|&v| v == a).map_or(a, |k| new_ps[k]));
                    }
                }
            }
            let h_term = f.terminator(h).unwrap();
            crate::thread::clone_lists(f, h_term);
            append_edge_args(f, h_term, 0, &exit_vals);
            edge(f, h_term, 0)
        };
        // Build kept param indices (all `h_params` except `exh_idx`).
        let kept_idx: SmallVec<[usize; 8]> = (0..h_params.len()).filter(|&k| Some(k) != exh_idx).collect();
        let kept_h_params: SmallVec<[Value; 8]> = kept_idx.iter().map(|&k| h_params[k]).collect();

        // 1. Add mirroring block params to `body_b` (the new loop header).
        let mut body_params: SmallVec<[Value; 8]> = SmallVec::with_capacity(kept_h_params.len());
        for &hp in &kept_h_params {
            let bp = f.append_block_param(body_b, f.value_type(hp));
            body_params.push(bp);
        }
        let body_cur = body_params[kept_idx.iter().position(|&k| k == cur_idx).unwrap()];
        let map_h_to_body = |v: Value| -> Value {
            kept_h_params.iter().position(|&hp| hp == v).map_or(v, |k| body_params[k])
        };

        // 2. Rewrite all uses of `kept_h_params` inside `in_loop \ {h, cmp_b}`
        //    (and in the blocks past the loop the body dominates) to `body_params`.
        for &b in l.blocks.iter().chain(&body_out) {
            if b == h || b == cmp_b {
                continue;
            }
            for k in 0..f.blocks[b.index()].insts.len() {
                let i = f.blocks[b.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |a| hit |= kept_h_params.contains(&f.resolve(a)));
                if hit {
                    if f.inst(i).is_terminator() || f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, &map_h_to_body);
                }
            }
        }

        // 3. Rewrite outside entry edges to `h`: drop `exh_idx` if Shape A.
        if let Some(ei) = exh_idx {
            for &ep in &entries {
                let et = f.terminator(ep).unwrap();
                crate::thread::clone_lists(f, et);
                for e in 0..num_edges(f, et) {
                    let bc = edge(f, et, e);
                    if bc.block == h {
                        let new_args: SmallVec<[Value; 8]> = f
                            .list(bc.args)
                            .iter()
                            .enumerate()
                            .filter(|&(k, _)| k != ei)
                            .map(|(_, &v)| f.resolve(v))
                            .collect();
                        let new_bc = f.block_call(h, &new_args);
                        *edge_mut(f, et, e) = new_bc;
                    }
                }
            }
            f.blocks[h.index()].params.remove(ei);
            for (k, &pv) in f.blocks[h.index()].params.iter().enumerate().skip(ei) {
                f.values[pv.index()].def = ValueDef::Param(h, k as u16);
            }
        }

        // 4. Rebuild `h` as the pre-loop entry guard:
        //    `cmp_inst` (from `cmp_b`), `brif cmp_res, exit_h, body_b(kept_h_params)`.
        let exit_h_args: SmallVec<[Value; 8]> = f.list(exit_h.args).iter().map(|&v| f.resolve(v)).collect();
        let exit_h_call = f.block_call(exit_h.block, &exit_h_args);
        let body_entry_call = f.block_call(body_b, &kept_h_params);
        if cmp_b != h {
            // Move pure `cmp_local_insts` from `cmp_b` to `h`, and rewrite `brif`.
            let cmp_term = f.terminator(cmp_b).unwrap();
            let InstData::Brif { cond, then_dest, .. } = *f.inst(cmp_term) else { unreachable!() };
            let exit_is_then = !in_loop.contains(then_dest.block.index());
            let (then_d, else_d) = if exit_is_then { (exit_h_call, body_entry_call) } else { (body_entry_call, exit_h_call) };
            let new_br = f.make_inst(InstData::Brif { cond: f.resolve(cond), then_dest: then_d, else_dest: else_d }, &[]);
            let mut new_h_insts: Vec<Inst> = cmp_local_insts.into_iter().collect();
            new_h_insts.push(new_br);
            f.blocks[h.index()].insts = new_h_insts;
            f.blocks[cmp_b.index()].insts.clear();
        } else {
            let h_term = f.terminator(h).unwrap();
            crate::thread::clone_lists(f, h_term);
            let InstData::Brif { then_dest, .. } = *f.inst(h_term) else { unreachable!() };
            let stay_edge = if in_loop.contains(then_dest.block.index()) { 0 } else { 1 };
            *edge_mut(f, h_term, stay_edge) = body_entry_call;
        }

        // 5. Replace `ov_inst` with plain `iadd(body_cur, 1)` (at `ov_block` if `v_next`
        //    is used in the body, or sunk to `latch_b` right before the backedge otherwise).
        let (new_next, sunk_add_inst) = if next_used_in_body {
            let (add_i, add_v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [body_cur, one_val] }, v_ty);
            let pos = f.blocks[ov_block.index()].insts.iter().position(|&i| i == ov_inst).unwrap();
            f.blocks[ov_block.index()].insts[pos] = add_i;
            // Alias `v_next` -> `add_v` everywhere.
            f.values[v_next.index()].def = ValueDef::Alias(add_v);
            (add_v, None)
        } else {
            let pos = f.blocks[ov_block.index()].insts.iter().position(|&i| i == ov_inst).unwrap();
            f.blocks[ov_block.index()].insts.remove(pos);
            let (one_i, one_v) = make1(f, InstData::Iconst { ty: v_ty, imm: 1 }, v_ty);
            let (add_i, add_v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [body_cur, one_v] }, v_ty);
            f.values[v_next.index()].def = ValueDef::Alias(add_v);
            (add_v, Some((one_i, add_i)))
        };

        // 6. Rewrite `latch_b` terminator:
        //    `c_done = icmp eq body_cur, end`
        //    `brif c_done, exit_l_call, body_b(new_back_args)`
        let new_back_args: SmallVec<[Value; 8]> = kept_idx
            .iter()
            .map(|&k| {
                if k == cur_idx {
                    new_next
                } else {
                    map_h_to_body(f.resolve(back_args[k]))
                }
            })
            .collect();
        let exit_l_args: SmallVec<[Value; 8]> = if let Some(el) = exit_l_opt {
            f.list(el.args).iter().map(|&v| map_h_to_body(f.resolve(v))).collect()
        } else {
            exit_h_args
                .iter()
                .map(|&a| {
                    h_params
                        .iter()
                        .position(|&p| p == a)
                        .map_or(a, |k| map_h_to_body(f.resolve(back_args[k])))
                })
                .collect()
        };
        let exit_l_call = f.block_call(exit_h.block, &exit_l_args);
        let body_back_call = f.block_call(body_b, &new_back_args);
        let (cmp_i, cmp_v) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [body_cur, end] }, Type::I8);
        let new_latch_br = f.make_inst(InstData::Brif { cond: cmp_v, then_dest: exit_l_call, else_dest: body_back_call }, &[]);
        f.blocks[latch_b.index()].insts.pop();
        if let Some((one_i, add_i)) = sunk_add_inst {
            f.blocks[latch_b.index()].insts.push(one_i);
            f.blocks[latch_b.index()].insts.push(add_i);
        }
        f.blocks[latch_b.index()].insts.push(cmp_i);
        f.blocks[latch_b.index()].insts.push(new_latch_br);

        remove_unreachable_blocks(f);
        // `v_next` is an alias of `add_v` now, and the body may still use
        // it. Hand over operands with no alias left: `compact` and the
        // passes after this one trust them to be resolved in the pipeline.
        resolve_aliases(f);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn final_update_guard_fuses_only_when_latch_is_unobservable() {
        let text = r#"
func @rounds(i32) -> i32 export {
block0(seed: i32):
  z = iconst.i32 0
  jump block1(z, seed)
block1(i: i32, key: i32):
  result = bxor key, i
  nine = iconst.i32 9
  g = icmp slt i, nine
  brif g, block2, block3(key)
block2:
  bump = iconst.i32 13
  updated = iadd key, bump
  jump block3(updated)
block3(k: i32):
  one = iconst.i32 1
  next = iadd i, one
  ten = iconst.i32 10
  more = icmp slt next, ten
  brif more, block1(next, k), block4(result)
block4(out: i32):
  return out
}
"#;
        let orig = parse_module(text).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rounds").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(fuse_final_update_guard(f));
        assert!(!fuse_final_update_guard(f));
        verify_module(&m).unwrap();
        assert_eq!(m.body(id).unwrap().layout_insts().filter(|&(_, i)| matches!(m.body(id).unwrap().inst(i), InstData::Brif { .. })).count(), 1);
        for x in [0, 1, -1, i32::MIN, i32::MAX, 0x1357_2468] {
            let args = [Val::i32(x)];
            check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
        }

        // The proof also applies in unsigned order, including a bound at
        // the maximum representable value. Check signed and unsigned
        // near-boundary entries without ever speculating a wrapped step.
        for variant in [
            text.replace("icmp slt", "icmp ult"),
            text.replace("z = iconst.i32 0", "z = iconst.i32 2147483645")
                .replace("nine = iconst.i32 9", "nine = iconst.i32 2147483646")
                .replace("ten = iconst.i32 10", "ten = iconst.i32 2147483647"),
            text.replace("icmp slt", "icmp ult")
                .replace("z = iconst.i32 0", "z = iconst.i32 4294967293")
                .replace("nine = iconst.i32 9", "nine = iconst.i32 4294967294")
                .replace("ten = iconst.i32 10", "ten = iconst.i32 4294967295"),
        ] {
            let before = parse_module(&variant).unwrap();
            verify_module(&before).unwrap();
            let mut after = before.clone();
            let f = after.bodies[id.index()].as_mut().unwrap();
            assert!(fuse_final_update_guard(f), "{variant}");
            verify_module(&after).unwrap();
            for x in [0, -1, i32::MIN, i32::MAX] {
                let args = [Val::i32(x)];
                check_refines(&run_outcome(&before, id, &args, 5000), &run_outcome(&after, id, &args, 5000)).unwrap();
            }
        }

        // Profiled latch counts must reflect only its remaining incoming
        // edge, without discarding a known cold count or unknown count.
        for update_count in [9, 0, crate::pgo::PGO_COUNT_UNKNOWN] {
            let mut profiled = orig.clone();
            let f = profiled.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1);
            let update = f.layout[2];
            let latch = f.layout[3];
            f.pgo_block_counts = vec![1, 10, update_count, 10, 1];
            let mut expected = f.pgo_block_counts.clone();
            expected[latch.index()] = update_count;
            assert_eq!(f.pgo_block_counts[update.index()], update_count);
            f.blocks[update.index()].pgo_trust = PgoTrust::Rounded;
            assert!(fuse_final_update_guard(f));
            assert_eq!(f.pgo_block_counts, expected);
            assert_eq!(f.blocks[latch.index()].pgo_trust, PgoTrust::Rounded);
            verify_module(&profiled).unwrap();
        }
        let mut partial_profile = orig.clone();
        let f = partial_profile.bodies[id.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(1);
        f.pgo_block_counts = vec![1, 10];
        let latch = f.layout[3];
        assert!(fuse_final_update_guard(f));
        assert_eq!(f.pgo_block_counts[latch.index()], crate::pgo::PGO_COUNT_UNKNOWN);
        verify_module(&partial_profile).unwrap();

        // The tempting rewrite is not valid if the exit observes the old
        // carried key or the induction increment, or if the strict bounds
        // do not differ by exactly one.
        for bad in [
            text.replace("block4(result)", "block4(k)"),
            text.replace("block4(result)", "block4(next)"),
            text.replace("nine = iconst.i32 9", "nine = iconst.i32 8"),
            text.replace("z = iconst.i32 0", "z = iconst.i32 2147483647"),
            text.replace("one = iconst.i32 1", "one = iconst.i32 2"),
            text.replace("ten = iconst.i32 10", "ten = iconst.i32 0"),
            text.replace("jump block1(z, seed)", "brif seed, block1(z, seed), block5")
                .replace("block4(out: i32):\n  return out", "block4(out: i32):\n  return out\nblock5:\n  jump block1(z, seed)"),
            text.replace("func @rounds(i32)", "func @rounds(i32, i64)")
                .replace("block0(seed: i32):", "block0(seed: i32, ptr: i64):")
                .replace("one = iconst.i32 1", "store k, ptr\n  one = iconst.i32 1"),
        ] {
            let mut m = parse_module(&bad).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("rounds").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert!(!fuse_final_update_guard(f), "{bad}");
        }
    }

    #[test]
    fn rotates_trivial_nested_brif_header() {
        let orig = parse_module(
            r#"
func @scan_bits(i64, i32) -> i64 export {
block0(n: i64, seed: i32):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block6(acc), block2
block2:
  i32v = trunc.i32 i
  mask0 = bxor i32v, seed
  jump block3(mask0, acc)
block3(mask: i32, a: i64):
  brif mask, block4, block5(a)
block4:
  one64 = iconst.i64 1
  a1 = iadd a, one64
  m1 = iconst.i32 -1
  pm = iadd mask, m1
  next_mask = band mask, pm
  jump block3(next_mask, a1)
block5(a_out: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, a_out)
block6(res: i64):
  return res
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("scan_bits").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        crate::run_pass("cfg_simplify", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Entry block2 should now branch directly on mask0 instead of jumping to block3.
        assert!(ir.contains("brif "), "expected rotated direct brif:\n{ir}");
        for (n, seed) in [(0u64, 0u32), (1, 0), (5, 0b10101), (8, 0)] {
            let args = [Val::u64(n), Val::i32(seed as i32)];
            check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
        }
    }

    #[test]
    fn simplifies_inclusive_range_loop_to_single_latch_check() {
        let orig = parse_module(
            r#"
func @sum_incl(i8, i8) -> i64 export {
block0(start: i8, end: i8):
  z8 = iconst.i8 0
  z64 = iconst.i64 0
  jump block1(start, z8, z64)
block1(x: i8, exh: i8, acc: i64):
  brif exh, block4(acc), block2
block2:
  gt = icmp ugt x, end
  brif gt, block4(acc), block3
block3:
  x64 = uext.i64 x
  acc1 = iadd acc, x64
  one = iconst.i8 1
  nx, ov = uadd_overflow x, one
  jump block1(nx, ov, acc1)
block4(res: i64):
  return res
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("sum_incl").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("uadd_overflow"), "expected overflow check removed:
{ir}");
        for (start, end) in [(0u8, 0u8), (0, 5), (5, 3), (253, 255), (255, 255), (255, 0)] {
            let args = [Val::i8(start as i8), Val::i8(end as i8)];
            check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
        }
    }

    #[test]
    fn simplify_inclusive_range_loop_aliases_sunk_next_for_extra_header_param() {
        let orig = parse_module(
            r#"
func @last_next(i8, i8) -> i8 export {
block0(start: i8, end: i8):
  z = iconst.i8 0
  jump block1(start, z, z)
block1(x: i8, exh: i8, last: i8):
  brif exh, block4(last), block2
block2:
  gt = icmp ugt x, end
  brif gt, block4(last), block3
block3:
  one = iconst.i8 1
  nx, ov = uadd_overflow x, one
  jump block1(nx, ov, nx)
block4(res: i8):
  return res
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("last_next").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        for (start, end) in [(0u8, 0u8), (0, 5), (5, 3), (253, 255), (255, 255), (255, 0)] {
            let args = [Val::i8(start as i8), Val::i8(end as i8)];
            check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
        }
    }

    /// `for x in s..=e` on `i8` (any `e`) with the two exits of the inlined
    /// `next` as separate blocks (`ea` for the flag, `eb` for the compare),
    /// both using `acc` directly, and a bounds-check panic using `x`.
    fn twin_exit_src(ea: &str, eb: &str) -> String {
        format!(
            r#"
decl @sink(i64) import
decl @panic_bounds(i64, i64) import cold noreturn
func @f(i8, i8, i8) -> i64 export {{
block0(s: i8, e: i8, len: i8):
  z64 = iconst.i64 0
  z8 = iconst.i8 0
  jump block2(z64, s, z8)
block2(acc: i64, x: i8, exh: i8):
  brif exh, block7, block3
block3:
  out = icmp ult e, x
  brif out, block8, block4
block4:
  k = iconst.i8 1
  nx, ov = uadd_overflow k, x
  ok = icmp ugt len, x
  brif ok, block5, block6
block5:
  x64 = uext.i64 x
  call @sink(x64)
  acc1 = iadd acc, x64
  jump block2(acc1, nx, ov)
block6: cold
  x64p = uext.i64 x
  len64 = uext.i64 len
  call @panic_bounds(x64p, len64)
  trap 1
block7:
{ea}
block8:
{eb}
}}
"#
        )
    }

    /// Runs `simplify_inclusive_range_loop` on `@f`; the first input
    /// (`s`, `e`, `len` from edge values) whose outcome differs, if any.
    fn twin_exit_case(src: &str, skip_check: bool) -> (bool, Module, Option<String>) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        SKIP_SAME_EXIT.with(|c| c.set(skip_check));
        let fired = simplify_inclusive_range_loop(m.bodies[id.index()].as_mut().unwrap());
        SKIP_SAME_EXIT.with(|c| c.set(false));
        if verify_module(&m).is_err() {
            return (fired, m, Some("invalid IR".into()));
        }
        const EDGE: [u8; 12] = [0, 1, 2, 3, 100, 126, 127, 128, 200, 253, 254, 255];
        for s in EDGE {
            for e in EDGE {
                for len in [0u8, 3, 128, 255] {
                    let args = [Val::i8(s as i8), Val::i8(e as i8), Val::i8(len as i8)];
                    if let Err(err) = check_refines(&run_outcome(&orig, id, &args, 100_000), &run_outcome(&m, id, &args, 100_000)) {
                        return (fired, m, Some(format!("s={s} e={e} len={len}: {err}")));
                    }
                }
            }
        }
        (fired, m, None)
    }

    // The two exits of the inlined `next` are distinct `return acc` blocks
    // (`merge_ends` merges them only much later), and the panic uses `x`:
    // the exit takes `acc` as a param, the panic the new header's `x`.
    #[test]
    fn simplify_inclusive_range_loop_merges_twin_return_exits() {
        for (ea, eb) in [
            ("  return acc", "  return acc"),
            ("  c5 = iconst.i64 5\n  return c5", "  c6 = iconst.i64 5\n  return c6"),
        ] {
            let (fired, m, bad) = twin_exit_case(&twin_exit_src(ea, eb), false);
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.body(id).unwrap();
            let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
            assert!(fired, "expected the rewrite:\n{ir}");
            assert!(!ir.contains("uadd_overflow"), "{ir}");
            if let Some((b, i, v)) = crate::util::find_aliased_operand(f) {
                panic!("aliased operand {v} in {i} ({b}):\n{ir}");
            }
            assert!(bad.is_none(), "{}\n{ir}", bad.unwrap());
        }
    }

    // A cold flag exit merged with a hot compare exit is hot: the merged
    // block is the loop's normal exit.
    #[test]
    fn simplify_inclusive_range_loop_twin_merge_clears_cold() {
        let src = twin_exit_src("  return acc", "  return acc").replace("block7:\n", "block7: cold\n");
        assert_eq!(src.matches(": cold").count(), 2, "{src}");
        let (fired, m, bad) = twin_exit_case(&src, false);
        let id = m.decls.func_by_name("f").unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(fired && bad.is_none(), "{bad:?}\n{ir}");
        assert_eq!(ir.matches(": cold").count(), 1, "only the panic block stays cold:\n{ir}");
    }

    // Lean: `need_same_exit`. Exits that differ keep the loop as it is;
    // without the check the guard and the latch both take the flag's exit.
    #[test]
    fn simplify_inclusive_range_loop_keeps_different_exits() {
        let src = twin_exit_src("  big = iconst.i64 7777\n  r = iadd acc, big\n  return r", "  return acc");
        let (fired, _, _) = twin_exit_case(&src, false);
        assert!(!fired);
        let (fired, m, bad) = twin_exit_case(&src, true);
        assert!(fired && bad.is_some(), "control: {:?}\n{}", bad, forge_ir::print::module_to_string(&m));
        // One block with a use past it (`jump` to a block using `acc`)
        // takes `acc` as a param in that region too.
        let src = r#"
decl @sink(i64) import
func @f(i8, i8, i8) -> i64 export {
block0(s: i8, e: i8, len: i8):
  z64 = iconst.i64 0
  z8 = iconst.i8 0
  jump block2(z64, s, z8)
block2(acc: i64, x: i8, exh: i8):
  brif exh, block7, block3
block3:
  out = icmp ult e, x
  brif out, block7, block4
block4:
  k = iconst.i8 1
  nx, ov = uadd_overflow k, x
  x64 = uext.i64 x
  call @sink(x64)
  acc1 = iadd acc, x64
  jump block2(acc1, nx, ov)
block7:
  jump block9
block9:
  l64 = uext.i64 len
  r = iadd acc, l64
  return r
}
"#;
        let (fired, m, bad) = twin_exit_case(src, false);
        assert!(fired, "{}", forge_ir::print::module_to_string(&m));
        assert!(bad.is_none(), "{}", bad.unwrap());
    }

    // The next value is also used in the body, off the back edge (`block4`):
    // the increment stays where the overflow add was, and that use must name
    // the new add, not an alias of it. In the pipeline, `compact` trusts the
    // operands to be resolved and panicked on it ("dangling value").
    #[test]
    fn simplify_inclusive_range_loop_leaves_no_aliased_body_use_of_next() {
        let orig = parse_module(
            r#"
func @sum_next(i8, i8, i8) -> i64 export {
block0(start: i8, end: i8, k: i8):
  z8 = iconst.i8 0
  z64 = iconst.i64 0
  jump block1(start, z8, z64)
block1(x: i8, exh: i8, acc: i64):
  brif exh, block6(acc), block2
block2:
  gt = icmp ugt x, end
  brif gt, block6(acc), block3
block3:
  one = iconst.i8 1
  nx, ov = uadd_overflow x, one
  hit = icmp eq x, k
  brif hit, block4, block5(acc)
block4:
  nx64 = uext.i64 nx
  acc2 = iadd acc, nx64
  jump block5(acc2)
block5(acc1: i64):
  jump block1(nx, ov, acc1)
block6(res: i64):
  return res
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("sum_next").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        assert!(!ir.contains("uadd_overflow"), "expected overflow check removed:\n{ir}");
        if let Some((b, i, v)) = crate::util::find_aliased_operand(f) {
            panic!("rotate left aliased operand {v} in {i} ({b}):\n{ir}");
        }
        verify_module(&m).unwrap();
        for (start, end, k) in [(0u8, 0u8, 0u8), (0, 5, 3), (5, 3, 4), (253, 255, 254), (255, 255, 255), (255, 0, 255), (250, 255, 7)] {
            let args = [Val::i8(start as i8), Val::i8(end as i8), Val::i8(k as i8)];
            check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&m, id, &args, 10_000)).unwrap();
        }
    }
}
