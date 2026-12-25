//! The exit of a decoder at the lowest characters, tested only where the
//! answer is open.
//!
//! A loop over the characters of a string that stops at a NUL, or at any
//! character below some `K`, asks two questions about every one-byte
//! character: is the first byte below 128, and, once the paths of the longer
//! characters have come back, is the character below `K`? One comparison
//! answers both: a byte that is at least `K` as a signed number is neither
//! the start of a longer character nor one to stop at.
//!
//! ```text
//! first: brif (b <u 128), short, rest       first: brif (b >s K-1), short, rest
//! short: jump join(uext b)                  short: jump join(uext b)
//! rest:  x = load p+1; ..                   rest:  brif (b >=u 224), far, low
//!        brif (b >=u 224), far, near        low:   brif (b <u K), out, near
//! near:  jump join(two)                 =>  near:  x = load p+1; .. brif (two >=u K), join(two), out
//! far:   .. jump join(three)                far:   x = load p+1; .. brif (three >=u K), join(three), out
//! join(c): brif over, out, test             join(c): brif over, out, stay
//! test:  brif (c <u K), out, stay
//! ```
//!
//! The short turn has little work between its branches and waits for the
//! branch predictor: it is the one that loses a branch. A longer character
//! keeps its test, for a NUL on the flags of the operation that puts it
//! together. No byte after the last character is read: the loads of `rest`
//! move below the new test.
//!
//! The next turn of a longer path starts at the pointer it passes to `join`:
//! that sum comes first in the path, before the work on the character.

use forge_ir::*;
use smallvec::SmallVec;

use crate::util::*;
use crate::{OptLevel, PassCtx, fold};

/// The most blocks of a loop that is looked at.
const MAX_BLOCKS: usize = 32;
/// The fewest branches of a turn that the predictor cannot keep up with.
/// Measured on Zen 4: a turn with three does not gain from having two.
const MIN_BRANCHES: usize = 4;
/// The most longer paths: each gets a test.
const MAX_PATHS: usize = 4;
/// The most blocks of the straight line behind the test of the first byte, and
/// of the one that ends with the test of the character.
const MAX_LINE: usize = 4;
/// The most instructions copied, for the two sides of the test of `rest`.
const MAX_COPIES: usize = 4;
/// The most decoders of a function that are looked at closely.
const MAX_LOOPS: usize = 16;

/// What needs an instruction of `rest`, one bit each.
const STAYS: u8 = 1;
const FAR: u8 = 2;
const NEAR: u8 = 4;

/// An edge of a longer path into `join`, with the arguments of `out` there.
type Path = (Block, usize, SmallVec<[Value; 4]>);

struct Plan {
    first: Block,
    byte: Value,
    /// The arms of `first` for the bytes below 128 and for the others.
    short: BlockCall,
    rest: BlockCall,
    /// The straight line of blocks from `rest` to the next test of the byte.
    line: SmallVec<[Block; 4]>,
    /// The edge of that test that the lowest bytes take, and its block if it
    /// is one of its own (else the edge goes to `join`).
    low_edge: usize,
    near: Option<Block>,
    /// The blocks that only `near` leads to, itself first.
    near_side: Vec<Block>,
    far: Block,
    /// The instructions of `line` and where they are needed.
    needs: Vec<(Inst, u8)>,
    /// The parameter of `join` that is tested, and the block of the test:
    /// what is below `bound` leaves.
    param: usize,
    test: Block,
    bound: u8,
    stay: BlockCall,
    out: Block,
    /// The arguments of `out` for a low byte.
    out_low: SmallVec<[Value; 4]>,
    paths: SmallVec<[Path; 4]>,
}

/// A comparison of a value with a constant, on the right.
fn compare(f: &Function, cond: Value) -> Option<(IntCC, Value, Type, u128)> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(f.resolve(cond))? else { return None };
    match (iconst_of(f, a), iconst_of(f, b)) {
        (None, Some((ty, k))) => Some((cc, f.resolve(a), ty, k)),
        (Some((ty, k)), None) => Some((cc.swap(), f.resolve(b), ty, k)),
        _ => None,
    }
}

/// The value that the branch at the end of `b` compares with a bound from 1
/// to 127, the bound, where what is below it goes and where the rest goes.
fn low_test(f: &Function, b: Block) -> Option<(Value, u8, BlockCall, BlockCall)> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b)?) else { return None };
    let (v, below, bound) = match compare(f, cond) {
        Some((IntCC::Eq, v, _, 0)) => (v, true, 1),
        Some((IntCC::Ne, v, _, 0)) => (v, false, 1),
        Some((IntCC::Ult, v, _, k)) => (v, true, k),
        Some((IntCC::Uge, v, _, k)) => (v, false, k),
        Some((IntCC::Ule, v, _, k)) => (v, true, k.saturating_add(1)),
        Some((IntCC::Ugt, v, _, k)) => (v, false, k.saturating_add(1)),
        _ => (f.resolve(cond), false, 1),
    };
    let (low, rest) = if below { (then_dest, else_dest) } else { (else_dest, then_dest) };
    (1..128).contains(&bound).then_some((v, bound as u8, low, rest))
}

/// A comparison of a byte with a constant, on the right.
fn byte_test(f: &Function, cond: Value) -> Option<(IntCC, Value, u128)> {
    let &InstData::Icmp { args: [a, _], .. } = f.value_inst_data(f.resolve(cond))? else { return None };
    if f.value_type(a) != Type::I8 {
        return None;
    }
    compare(f, cond).map(|(cc, v, _, k)| (cc, v, k))
}

/// The byte that a branch splits at 128, with the arms below and above.
fn ascii_test(f: &Function, b: Block) -> Option<(Value, BlockCall, BlockCall)> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b)?) else { return None };
    let (cc, byte, k) = byte_test(f, cond)?;
    match (cc, k) {
        (IntCC::Ult, 128) | (IntCC::Ule, 127) | (IntCC::Sge, 0) | (IntCC::Sgt, 255) => Some((byte, then_dest, else_dest)),
        (IntCC::Uge, 128) | (IntCC::Ugt, 127) | (IntCC::Slt, 0) | (IntCC::Sle, 255) => Some((byte, else_dest, then_dest)),
        _ => None,
    }
}

/// No effect but its results, and no need to run: skipped or moved down
/// where they are not used.
fn only_values(f: &Function, i: Inst) -> bool {
    f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))
}

fn body(f: &Function, b: Block) -> &[Inst] {
    f.block_insts(b).split_last().map_or(&[], |(_, body)| body)
}

/// The branches of the turn with the fewest of them, inside `blocks`, that
/// goes through `tests` and `next` to `first` and back.
fn branches_a_turn(f: &Function, cfg: &analysis::Cfg, blocks: &[Block], tests: &[Block], [next, first]: [Block; 2]) -> Option<usize> {
    let branch = |b: Block| usize::from(matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Brif { .. })));
    let at = |b: Block| blocks.iter().position(|&x| x == b);
    let mut least = vec![usize::MAX; blocks.len()];
    least[at(next)?] = branch(next);
    let mut changed = true;
    while std::mem::take(&mut changed) {
        for (k, &b) in blocks.iter().enumerate() {
            for &s in cfg.succs(b) {
                let (Some(to), true) = (at(s), least[k] != usize::MAX && s != tests[0]) else { continue };
                let n = least[k] + branch(s);
                if n < least[to] {
                    least[to] = n;
                    changed = true;
                }
            }
        }
    }
    let rest = least[at(first)?];
    (rest != usize::MAX).then(|| rest + tests.iter().map(|&b| branch(b)).sum::<usize>())
}

fn plan(f: &Function, decls: &ModuleDecls, ana: &Analyses, home: &[Block], left: &mut usize, test: Block) -> Option<Plan> {
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let (c, bound, out, stay) = low_test(f, test)?;
    let ValueDef::Param(join, param) = f.value_def(c) else { return None };
    let param = param as usize;
    let l = li.block_loop[join.index()]?;
    let inside = |b: Block| li.block_loop[b.index()] == Some(l) && !f.blocks[b.index()].cold;
    let blocks = &li.loops[l as usize].blocks;
    if blocks.len() > MAX_BLOCKS
        || !blocks.iter().all(|b| li.block_loop[b.index()] == Some(l))
        || !inside(stay.block)
        || li.block_loop[out.block.index()] == Some(l)
        || !(2..=1 + MAX_PATHS).contains(&cfg.preds(join).len())
    {
        return None;
    }
    // Nothing happens before the test but other ways to the same exit.
    let same = |a: BlockCall| {
        let (x, y) = (f.list(a.args), f.list(out.args));
        a.block == out.block && x.len() == y.len() && x.iter().zip(y).all(|(&x, &y)| f.resolve(x) == f.resolve(y))
    };
    let mut tests: SmallVec<[Block; 4]> = SmallVec::from_slice(&[test]);
    while tests[0] != join {
        let (to, &[from]) = (tests[0], cfg.preds(tests[0])) else { return None };
        let on = |a: BlockCall| a.block == to && a.args.is_empty();
        let straight = match *f.inst(f.terminator(from)?) {
            InstData::Jump { dest } => on(dest),
            InstData::Brif { then_dest: a, else_dest: b, .. } => on(a) && same(b) || on(b) && same(a),
            _ => false,
        };
        if !straight || tests.len() == MAX_LINE {
            return None;
        }
        tests.insert(0, from);
    }
    if !tests.iter().all(|&b| inside(b) && body(f, b).iter().all(|&i| only_values(f, i))) {
        return None;
    }

    // The short path and the longer ones.
    let mut short_path = None;
    let mut paths: SmallVec<[Path; 4]> = SmallVec::new();
    // The arguments of `out` on a path that passes `args` to `join`.
    let leave = |args: &[Value]| -> SmallVec<[Value; 4]> {
        f.list(out.args).iter().map(|&v| match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, k) if b == join => f.resolve(args[k as usize]),
            _ => f.resolve(v),
        }).collect()
    };
    for &p in cfg.preds(join) {
        let term = f.terminator(p)?;
        let mut into = (0..num_edges(f, term)).filter(|&k| edge(f, term, k).block == join);
        let (Some(k), None) = (into.next(), into.next()) else { return None };
        if !inside(p) || !matches!(f.inst(term), InstData::Jump { .. } | InstData::Brif { .. }) {
            return None;
        }
        let args: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(edge(f, term, k).args));
        let byte = match f.value_inst_data(f.resolve(args[param])) {
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => Some(f.resolve(arg)),
            _ => None,
        };
        // `first` jumps to `join`, or to a block that only does.
        let first = match cfg.preds(p) {
            &[d] if num_edges(f, term) == 1 && inside(d) && body(f, p).iter().all(|&i| only_values(f, i)) => d,
            _ => p,
        };
        if let Some((tested, below, above)) = ascii_test(f, first)
            && byte == Some(tested)
            && below.block == if first == p { join } else { p }
            && above.block != below.block
        {
            if short_path.replace((first, tested, below, above, leave(&args))).is_some() {
                return None;
            }
        } else {
            paths.push((p, k, leave(&args)));
        }
    }
    let (first, byte, short, rest, out_low) = short_path?;
    if branches_a_turn(f, cfg, blocks, &tests, [stay.block, first])? < MIN_BRANCHES {
        return None;
    }
    *left = left.checked_sub(1)?;
    // The new ways to `out` pass by what is above `join`, but not by the
    // tests: nothing behind it, up to the next turn, reads a value of these.
    // That is so where another way leads to it.
    let above = dt.idom(join)?;
    if dt.idom(out.block).is_none_or(|b| tests.contains(&b)) {
        let (mut seen, mut todo) = (BitSet::new(f.blocks.len()), vec![out.block]);
        seen.insert(out.block.index());
        while let Some(b) = todo.pop() {
            let mut known = true;
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| known &= !match f.value_def(f.resolve(v)) {
                    ValueDef::Param(b, _) => tests.contains(&b),
                    ValueDef::Result(i, _) => tests.contains(&home[i.index()]),
                    ValueDef::Alias(_) => true,
                });
            }
            if !known {
                return None;
            }
            for &s in cfg.succs(b) {
                if li.block_loop[s.index()] != Some(l) && !seen.contains(s.index()) {
                    seen.insert(s.index());
                    todo.push(s);
                }
            }
        }
    }
    // A low byte leaves before `short` and the tests have run.
    let known = |v: Value| match f.value_def(v) {
        ValueDef::Param(b, _) => dt.dominates(b, first),
        ValueDef::Result(i, _) => dt.dominates(home[i.index()], first),
        ValueDef::Alias(_) => false,
    };
    if !dt.dominates(above, first) || paths.iter().any(|&(p, ..)| !dt.dominates(above, p)) || !out_low.iter().all(|&v| known(v)) {
        return None;
    }

    // The way from `rest` to the next test of the byte.
    let mut line: SmallVec<[Block; 4]> = SmallVec::new();
    let (mut b, mut from) = (rest, first);
    let last = loop {
        if b.block == join || !b.args.is_empty() || cfg.preds(b.block) != [from] || !inside(b.block) || line.len() == MAX_LINE {
            return None;
        }
        line.push(b.block);
        from = b.block;
        match *f.inst(f.terminator(from)?) {
            InstData::Jump { dest } => b = dest,
            InstData::Brif { .. } => break from,
            _ => return None,
        }
    };
    let term = f.terminator(last)?;
    let InstData::Brif { cond, .. } = *f.inst(term) else { return None };
    let (cc, tested, k) = byte_test(f, cond)?;
    let low = fold::icmp(cc, Type::I8, 0, k);
    let low_edge = usize::from(!low);
    let (to_near, to_far) = (edge(f, term, low_edge), edge(f, term, 1 - low_edge));
    let own = |a: BlockCall| a.block != join && a.args.is_empty() && cfg.preds(a.block) == [last] && inside(a.block);
    if tested != byte
        || (1..u128::from(bound)).any(|b| fold::icmp(cc, Type::I8, b, k) != low)
        || !own(to_far)
        || !(to_near.block == join || own(to_near))
    {
        return None;
    }
    let (far, near) = (to_far.block, (to_near.block != join).then_some(to_near.block));

    // Where the values of `line` are needed.
    let mut needs: Vec<(Inst, u8)> = line.iter().flat_map(|&b| body(f, b)).map(|&i| (i, 0)).collect();
    if !needs.iter().all(|&(i, _)| only_values(f, i)) {
        return None;
    }
    let at = |needs: &[(Inst, u8)], v: Value| {
        let i = f.value_inst(v).filter(|i| line.contains(&home[i.index()]))?;
        needs.iter().position(|&(n, _)| n == i)
    };
    for &b in &f.layout {
        if !dt.is_reachable(b) {
            continue;
        }
        let side = if line.contains(&b) { None } else if dt.dominates(far, b) { Some(FAR) } else if near.is_some_and(|n| dt.dominates(n, b)) { Some(NEAR) } else { Some(0) };
        for &i in f.block_insts(b) {
            if side.is_none() && i != term {
                continue;
            }
            let mut ok = true;
            f.for_each_arg(i, |v| {
                if let Some(n) = at(&needs, f.resolve(v)) {
                    // The test itself, or an argument of the edge to `join`.
                    let side = side.unwrap_or(if f.resolve(v) == f.resolve(cond) { STAYS } else { NEAR });
                    needs[n].1 |= side;
                    ok &= side != 0;
                }
            });
            if !ok {
                return None;
            }
        }
    }
    // What a load gives cannot be computed above the new test, which only
    // reads the byte.
    let mut loaded = vec![false; needs.len()];
    for n in 0..needs.len() {
        let mut from_load = !f.inst(needs[n].0).is_pure();
        f.for_each_arg(needs[n].0, |v| from_load |= at(&needs, f.resolve(v)).is_some_and(|m| loaded[m]));
        loaded[n] = from_load;
    }
    let mut copies = 0;
    for n in (0..needs.len()).rev() {
        let (i, need) = needs[n];
        let need = match need {
            _ if need & STAYS != 0 || need == FAR | NEAR && !loaded[n] => STAYS,
            _ => need,
        };
        copies += usize::from(need == FAR | NEAR);
        needs[n].1 = need;
        for v in f.inst_args(i) {
            if let Some(m) = at(&needs, f.resolve(v)) {
                needs[m].1 |= need;
            }
        }
    }
    paths.retain(|&mut (p, k, _)| {
        let args = edge(f, f.terminator(p).unwrap(), k).args;
        bound > 1 || !known_nonzero(f, decls, f.list(args)[param])
    });
    let near_side = near.map_or(Vec::new(), |n| f.layout.iter().copied().filter(|&b| dt.is_reachable(b) && dt.dominates(n, b)).collect());
    (copies <= MAX_COPIES).then_some(Plan {
        first, byte, short, rest, line, low_edge, near, near_side, far, needs, param, test, bound, stay, out: out.block, out_low, paths,
    })
}

pub(crate) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0 || !f.pgo_block_counts.is_empty() || f.emit_order.is_empty() {
        return false;
    }
    // Few functions split a byte at 128, the others are done with here.
    f.layout.iter().any(|&b| ascii_test(f, b).is_some()) && decoders(f, cx)
}

#[cold]
#[inline(never)]
fn decoders(f: &mut Function, cx: &PassCtx) -> bool {
    let tests: Vec<Block> = f.layout.iter().copied()
        .filter(|&b| low_test(f, b).is_some_and(|(v, ..)| matches!(f.value_def(v), ValueDef::Param(j, _) if Some(j) != f.entry_block())))
        .collect();
    if tests.is_empty() {
        return false;
    }
    // A use in dead code would keep a value where it is.
    let dead = crate::dce::dce(f);
    let (mut changed, mut left, mut now) = (false, MAX_LOOPS, None);
    for test in tests {
        let (ana, home) = now.get_or_insert_with(|| (analyses_loops(f), inst_blocks(f)));
        if ana.li().loops.is_empty() || left == 0 {
            break;
        }
        if let Some(p) = plan(f, cx.decls, ana, home, &mut left, test) {
            now = None;
            apply(f, p);
            pipe_fast_mark_cfg_dirty();
            changed = true;
        }
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::dce::dce(f);
        crate::layout::layout_rpo(f, Some(cx.decls));
        let mut live = BitSet::new(f.blocks.len());
        for &b in &f.layout {
            live.insert(b.index());
        }
        f.emit_order.retain(|b| live.contains(b.index()));
    }
    dead || changed
}

fn apply(f: &mut Function, p: Plan) {
    // One test of the byte for the short path.
    let term = f.terminator(p.first).unwrap();
    let (k, most) = make_const(f, Type::I8, u128::from(p.bound) - 1).unwrap();
    let (gt, short) = make1(f, InstData::Icmp { cc: IntCC::Sgt, args: [p.byte, most] }, Type::I8);
    f.copy_loc(term, gt);
    let insts = &mut f.blocks[p.first.index()].insts;
    let at = insts.len() - 1;
    insts.splice(at..at, [k, gt]);
    f.insts[term.index()] = InstData::Brif { cond: short, then_dest: p.short, else_dest: p.rest };

    // `rest` only tests the byte again; a low one leaves behind that.
    let last = *p.line.last().unwrap();
    let term = f.terminator(last).unwrap();
    let to_near = edge(f, term, p.low_edge);
    let near = p.near.unwrap_or_else(|| {
        let b = f.append_block();
        let jump = f.make_inst(InstData::Jump { dest: to_near }, &[]);
        f.copy_loc(term, jump);
        f.append_inst(b, jump);
        b
    });
    let leave = f.append_block();
    let cc = if p.bound == 1 { IntCC::Eq } else { IntCC::Ule };
    let (le, is_low) = make1(f, InstData::Icmp { cc, args: [p.byte, most] }, Type::I8);
    let then_dest = f.block_call(p.out, &p.out_low);
    let test = f.make_inst(InstData::Brif { cond: is_low, then_dest, else_dest: BlockCall { block: near, args: ValueList::EMPTY } }, &[]);
    for i in [le, test] {
        f.copy_loc(term, i);
        f.append_inst(leave, i);
    }
    *edge_mut(f, term, p.low_edge) = BlockCall { block: leave, args: ValueList::EMPTY };

    // Its other work moves to the sides that need it.
    let (mut for_near, mut for_far) = (Vec::new(), Vec::new());
    let mut copied: SmallVec<[(Value, Value); 4]> = SmallVec::new();
    for &(i, need) in &p.needs {
        if need & FAR != 0 {
            for_far.push(i);
        }
        if need == NEAR {
            for_near.push(i);
        }
        if need == FAR | NEAR {
            let types: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            let copy = f.make_inst(*f.inst(i), &types);
            f.copy_loc(i, copy);
            copied.extend(f.inst_results(i).zip(f.inst_results(copy)));
            for_near.push(copy);
        }
    }
    for &b in &p.line {
        f.blocks[b.index()].insts.retain(|&i| p.needs.iter().all(|&(n, need)| n != i || need == STAYS));
    }
    f.blocks[p.far.index()].insts.splice(0..0, for_far);
    f.blocks[near.index()].insts.splice(0..0, for_near);
    let near_side = if p.near.is_some() { p.near_side } else { vec![near] };
    let copy_of = |v: Value| copied.iter().find(|&&(old, _)| old == v).map_or(v, |&(_, new)| new);
    if !copied.is_empty() {
        for &b in &near_side {
            for i in f.blocks[b.index()].insts.clone() {
                let new: SmallVec<[Value; 4]> = f.inst_args(i).iter().map(|&v| copy_of(f.resolve(v))).collect();
                let mut new = new.into_iter();
                f.map_args(i, |_| new.next().unwrap());
            }
        }
    }

    // The longer paths test what they pass on.
    let mut ends: SmallVec<[Block; 4]> = SmallVec::new();
    let place = |f: &Function, b: Block| f.emit_order.iter().position(|&x| x == b);
    for (b, k, mut out) in p.paths {
        let (b, k) = if p.near.is_none() && b == last { (near, 0) } else { (b, k) };
        if near_side.contains(&b) {
            out.iter_mut().for_each(|v| *v = copy_of(*v));
        }
        let term = f.terminator(b).unwrap();
        let dest = edge(f, term, k);
        let q = if num_edges(f, term) == 1 {
            b
        } else {
            let q = f.append_block();
            *edge_mut(f, term, k) = BlockCall { block: q, args: ValueList::EMPTY };
            let jump = f.make_inst(InstData::Jump { dest }, &[]);
            f.copy_loc(term, jump);
            f.append_inst(q, jump);
            sink_into(f, b, q);
            falls_into(f, b, k);
            let at = place(f, b).map_or(f.emit_order.len(), |at| at + 1);
            f.emit_order.insert(at, q);
            q
        };
        let term = f.terminator(q).unwrap();
        let mut cond = f.list(dest.args)[p.param];
        if p.bound > 1 {
            let (k, bound) = make_const(f, f.value_type(cond), u128::from(p.bound)).unwrap();
            let (ge, stays) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [cond, bound] }, Type::I8);
            f.copy_loc(term, ge);
            let insts = &mut f.blocks[q.index()].insts;
            let at = insts.len() - 1;
            insts.splice(at..at, [k, ge]);
            cond = stays;
        }
        let else_dest = f.block_call(p.out, &out);
        f.insts[term.index()] = InstData::Brif { cond, then_dest: dest, else_dest };
        step_first(f, q, dest);
        ends.push(q);
    }
    let term = f.terminator(p.test).unwrap();
    f.insts[term.index()] = InstData::Jump { dest: p.stay };

    // The rarer way out of `rest` follows the first path that ends on the
    // other one, which so falls through both tests of the byte.
    let end = f.emit_order.len();
    if p.near.is_some() {
        f.emit_order.insert(place(f, near).unwrap_or(end), leave);
    } else {
        let line = place(f, last);
        let path = ends.iter().filter_map(|&b| place(f, b)).filter(|&at| Some(at) > line).min();
        let at = path.or(line).map_or(end, |at| at + 1);
        f.emit_order.splice(at..at, [leave, near]);
    }
}

/// The path that ends here comes first behind its test, as the edge did.
fn falls_into(f: &mut Function, b: Block, k: usize) {
    let term = f.terminator(b).unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return };
    let Some(&InstData::Icmp { cc, args }) = f.value_inst_data(f.resolve(cond)).filter(|_| k == 1) else { return };
    let (not, cond) = make1(f, InstData::Icmp { cc: cc.inverse(), args }, Type::I8);
    f.copy_loc(term, not);
    let insts = &mut f.blocks[b.index()].insts;
    insts.insert(insts.len() - 1, not);
    f.insts[term.index()] = InstData::Brif { cond, then_dest: else_dest, else_dest: then_dest };
}

/// Moves the pure instructions of `from` that only `to`, one of its
/// successors, reads to the start of it.
fn sink_into(f: &mut Function, from: Block, to: Block) {
    let mut uses = use_counts(f);
    let mut read: SmallVec<[Value; 8]> = f.inst_args(f.terminator(to).unwrap()).iter().map(|&v| f.resolve(v)).collect();
    let mut moved = Vec::new();
    for &i in body(f, from).iter().rev() {
        let mut results = f.inst_results(i);
        let (Some(v), None) = (results.next(), results.next()) else { continue };
        let here = read.iter().filter(|&&r| r == v).count() as u32;
        if here == 0 || uses[v.index()] != here || !f.inst(i).is_pure() {
            continue;
        }
        uses[v.index()] = 0;
        read.extend(f.inst_args(i).iter().map(|&v| f.resolve(v)));
        moved.push(i);
    }
    f.blocks[from.index()].insts.retain(|i| !moved.contains(i));
    f.blocks[to.index()].insts.splice(0..0, moved.into_iter().rev());
}

/// Puts the steps `x + constant` that block `b` passes to `dest` right after
/// the last instruction that reads `x`, or first: the next turn waits for
/// them, and for nothing else of the path.
fn step_first(f: &mut Function, b: Block, dest: BlockCall) {
    let root = |f: &Function, v: Value| {
        let mut v = f.resolve(v);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = f.resolve(arg);
        }
        v
    };
    for k in 0..dest.args.len as usize {
        let step = f.resolve(f.list(dest.args)[k]);
        let Some(i) = f.value_inst(step) else { continue };
        let InstData::Binary { op: BinaryOp::Iadd, args: [x, n] } = *f.inst(i) else { continue };
        let mut insts = body(f, b).to_vec();
        if iconst_of(f, n).is_none() || !insts.contains(&i) {
            continue;
        }
        let (x, n) = (root(f, x), f.value_inst(f.resolve(n)).unwrap());
        let reads = |j: Inst, v: Value| f.inst_args(j).iter().any(|&a| root(f, a) == v);
        // Its constant comes with it.
        insts.retain(|&j| j != i && j != n);
        let at = insts.iter().rposition(|&j| reads(j, x) || f.inst_results(j).any(|v| root(f, v) == x)).map_or(0, |at| at + 1);
        if insts[..at].iter().any(|&j| reads(j, step) || reads(j, f.first_result(n))) {
            continue;
        }
        let own = body(f, b).contains(&n);
        insts.splice(at..at, own.then_some(n).into_iter().chain([i]));
        let old = &mut f.blocks[b.index()].insts;
        let end = old.len() - 1;
        old.splice(..end, insts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// The characters of a text and their sum, up to a zero or until the sum
    /// is above `max`. `main` puts the text at the end of the heap: a byte
    /// read behind it is a trap.
    const SUM: &str = "decl @malloc(i64) -> i64 import
func @main(i64, i64, i64, i64) -> i64, i64 export {
block0(lo: i64, hi: i64, len: i64, max: i64):
  k16 = iconst.i64 16
  s = call @malloc(k16)
  store.i64 lo, s
  store.i64 hi, s+8
  end = iadd s, k16
  p = isub end, len
  n, t = call @f(p, len, max)
  return n, t
}
func @f(i64, i64, i64) -> i64, i64 export {
block0(text: i64, len: i64, max: i64):
  z = iconst.i64 0
  end = iadd text, len
  jump block1(z, z, text)
block1(t: i64, n: i64, p: i64):
  e = icmp eq end, p
  brif e, OUT, block2
block2:
  k1 = iconst.i64 1
  b = load.i8 p
  k128 = iconst.i8 128
  short = icmp ult b, k128
  brif short, block3, block4
block3:
  p1 = iadd p, k1
  one = uext.i32 b
  jump block9(one, p1)
block4:
  k31 = iconst.i8 31
  l8 = band b, k31
  l = uext.i32 l8
  k2 = iconst.i64 2
  p2 = iadd p, k2
  x8 = load.i8 p+1
  k6 = iconst.i32 6
  l6 = ishl l, k6
  k63 = iconst.i8 63
  x6 = band x8, k63
  x = uext.i32 x6
  two = bor l6, x
  k224 = iconst.i8 224
  long = icmp uge b, k224
  brif long, block5, NEAR
block5:
  k3 = iconst.i64 3
  p3 = iadd p, k3
  y8 = load.i8 p+2
  x12 = ishl x, k6
  y6 = band y8, k63
  y = uext.i32 y6
  xy = bor x12, y
  k12 = iconst.i32 12
  l12 = ishl l, k12
  three = bor xy, l12
  k240 = iconst.i8 240
  longest = icmp uge b, k240
  brif longest, block6, block9(three, p3)
block6:
  k4 = iconst.i64 4
  p4 = iadd p, k4
  w8 = load.i8 p+3
  k7 = iconst.i32 7
  l3 = band l, k7
  k18 = iconst.i32 18
  l18 = ishl l3, k18
  xy6 = ishl xy, k6
  h = bor xy6, l18
  w6 = band w8, k63
  w = uext.i32 w6
  four = bor h, w
  jump block9(four, p4)
block7:
  jump block9(two, p2)
block9(c: i32, q: i64):
  over = icmp ult max, t
  brif over, OUT, block10
block10:
  LOW
block11:
  c64 = uext.i64 c
  t2 = iadd t, c64
  n2 = iadd n, k1
  jump block1(t2, n2, q)
block12:
  return n, t
}
";
    /// The source above with `edits`; the exits last, they are in others.
    fn source(edits: &[(&str, &str)]) -> String {
        let (out, edits): (Vec<_>, Vec<_>) = edits.iter().copied().partition(|(a, _)| *a == "OUT");
        let usual = [("NEAR", "block9(two, p2)"), ("LOW", "brif c, block11, OUT")];
        edits.into_iter().chain(usual).chain(out).chain([("OUT", "block12")]).fold(SUM.into(), |src: String, (a, b)| {
            assert!(src.contains(a) || ["NEAR", "LOW", "OUT"].contains(&a), "{a}");
            src.replace(a, b)
        })
    }

    /// The fewest branches from the first test of the loop back to it.
    fn turn(f: &Function) -> usize {
        let cfg = analysis::Cfg::compute(f);
        let mut start = f.layout[0];
        while let &[next] = cfg.succs(start) {
            start = next;
        }
        let mut least = vec![usize::MAX; f.blocks.len()];
        let mut todo = vec![(start, 0)];
        let mut back = usize::MAX;
        while let Some((b, n)) = todo.pop() {
            let n = n + usize::from(cfg.succs(b).len() > 1);
            for &s in cfg.succs(b) {
                if s == start {
                    back = back.min(n);
                } else if n < least[s.index()] {
                    least[s.index()] = n;
                    todo.push((s, n));
                }
            }
        }
        back
    }

    fn optimized(src: &str, level: OptLevel, edit: impl Fn(&mut Function)) -> (Module, Module, bool) {
        let before = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let mut m = before.clone();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::dce::dce(f);
        crate::layout::run(f, &cx);
        edit(f);
        let changed = run(f, &cx);
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
        (before, m, changed)
    }

    fn texts() -> Vec<Vec<u8>> {
        let chars = ['\0', 'a', '\x7f', '\u{80}', 'é', '\u{7ff}', '\u{800}', '日', '\u{ffff}', '\u{10000}', '\u{10ffff}'];
        let mut texts = vec![String::new()];
        for from in [0, 1, 12] {
            for i in from..texts.len() {
                texts.extend(chars.map(|c| format!("{}{c}", texts[i])));
            }
        }
        let mut texts: Vec<Vec<u8>> = texts.into_iter().map(String::into_bytes).collect();
        // What is not UTF-8 gives the same too, as far as it is defined. The
        // longer forms of the one-byte characters:
        for c in [0, 1, 2, 96, 97, 98, 126, 127u8] {
            let (high, low) = (0x80 | c >> 6, 0x80 | c & 63);
            texts.extend([vec![0xc0 | c >> 6, low, b'z'], vec![0xe0, high, low, b'z'], vec![0xf0, 0x80, high, low, b'z']]);
        }
        let mut r = 0x1234_5678_9abc_def1u64;
        for _ in 0..500 {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            let bytes = (r as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835).to_le_bytes();
            texts.push(bytes[..r as usize % 17].iter().map(|b| if b % 5 == 0 { 0 } else { *b }).collect());
        }
        texts
    }

    /// The pass applies, takes a branch from the short turn, and the results
    /// stay the same.
    fn check(edits: &[(&str, &str)]) {
        let src = source(edits);
        let (before, after, changed) = optimized(&src, OptLevel::O3, |_| ());
        let id = after.decls.func_by_name("f").unwrap();
        let (old, new) = (before.bodies[id.index()].as_ref().unwrap(), after.bodies[id.index()].as_ref().unwrap());
        assert!(changed, "{old}");
        assert_eq!(turn(new) + 1, turn(old), "{new}");
        // Every block has its place.
        let sorted = |blocks: &[Block]| {
            let mut blocks: Vec<u32> = blocks.iter().map(|b| b.0).collect();
            blocks.sort_unstable();
            blocks
        };
        assert_eq!(sorted(&new.emit_order), sorted(&new.layout));
        same_results(&before, &after);
    }

    fn same_results(before: &Module, after: &Module) {
        let main = after.decls.func_by_name("main").unwrap();
        for text in texts() {
            let mut slot = [0u8; 16];
            slot[16 - text.len()..].copy_from_slice(&text);
            let [lo, hi] = [0, 8].map(|at| Val::u64(u64::from_le_bytes(slot[at..at + 8].try_into().unwrap())));
            for max in [0, 97, 300, u64::MAX] {
                let args = [lo, hi, Val::u64(text.len() as u64), Val::u64(max)];
                check_refines(&run_outcome(before, main, &args, 1000), &run_outcome(after, main, &args, 1000))
                    .unwrap_or_else(|e| panic!("{text:x?} {max}: {e}\n{}", after.bodies[2].as_ref().unwrap()));
            }
        }
    }

    #[test]
    fn the_short_turn_loses_a_branch() {
        check(&[]);
        // The path of two bytes in a block of its own.
        check(&[("NEAR", "block7")]);
        for (test, k) in [("eq", 0), ("ult", 1), ("ule", 0), ("ult", 97), ("ult", 98), ("ule", 97), ("ult", 127), ("ule", 126)] {
            check(&[("LOW", &format!("k = iconst.i32 {k}\n  low = icmp {test} c, k\n  brif low, OUT, block11"))]);
        }
        for (test, k) in [("ne", 0), ("uge", 1), ("ugt", 0), ("uge", 98), ("ugt", 97), ("ugt", 126)] {
            check(&[("LOW", &format!("k = iconst.i32 {k}\n  low = icmp {test} c, k\n  brif low, block11, OUT"))]);
        }
        // The bound on the left.
        for (test, k, arms) in [("ugt", 98, "OUT, block11"), ("uge", 97, "OUT, block11"), ("ule", 98, "block11, OUT"), ("ult", 97, "block11, OUT")] {
            check(&[("LOW", &format!("k = iconst.i32 {k}\n  low = icmp {test} k, c\n  brif low, {arms}"))]);
        }
        // A path whose value is never zero, but can be below the bound.
        let short_two = ("two = bor l6, x", "one32 = iconst.i32 1\n  two = iadd x, one32");
        check(&[short_two]);
        check(&[short_two, ("LOW", "k = iconst.i32 40\n  low = icmp ult c, k\n  brif low, OUT, block11")]);
        // The path of two bytes has a block of its own.
        check(&[("NEAR", "block7"), ("LOW", "k = iconst.i32 98\n  low = icmp ult c, k\n  brif low, OUT, block11")]);
    }

    #[test]
    fn every_form_of_the_test_of_the_first_byte() {
        for (test, arms) in [
            ("ugt b, k127", "block4, block3"),
            ("ule b, k127", "block3, block4"),
            ("uge b, k128", "block4, block3"),
            ("sge b, k0", "block3, block4"),
            ("slt b, k0", "block4, block3"),
            ("sgt b, km1", "block3, block4"),
            ("sgt k0, b", "block4, block3"),
        ] {
            check(&[
                ("short = icmp ult b, k128", &format!("k127 = iconst.i8 127\n  k0 = iconst.i8 0\n  km1 = iconst.i8 255\n  short = icmp {test}")),
                ("brif short, block3, block4", &format!("brif short, {arms}")),
            ]);
        }
    }

    /// `ascii_test` against every byte, for each condition and constant, on
    /// either side.
    #[test]
    fn the_test_of_the_first_byte_is_exact() {
        let mut found = 0;
        for (&cc, k, swap) in IntCC::ALL.iter().flat_map(|cc| (0..256).flat_map(move |k| [(cc, k, false), (cc, k, true)])) {
            let mut f = Function::default();
            let [b0, below, above] = std::array::from_fn(|_| f.create_block());
            let byte = f.append_block_param(b0, Type::I8);
            let (i, c) = make_const(&mut f, Type::I8, k).unwrap();
            let args = if swap { [c, byte] } else { [byte, c] };
            let (icmp, cond) = make1(&mut f, InstData::Icmp { cc, args }, Type::I8);
            let (then_dest, else_dest) = (f.block_call(below, &[]), f.block_call(above, &[]));
            let brif = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
            for i in [i, icmp, brif] {
                f.append_inst(b0, i);
            }
            let holds = |v: u128| if swap { fold::icmp(cc, Type::I8, k, v) } else { fold::icmp(cc, Type::I8, v, k) };
            let expected = [below, above].into_iter().find(|&b| (0..256).all(|v| holds(v) == ((b == below) == (v < 128))));
            let got = ascii_test(&f, b0).map(|(v, low, high)| {
                assert_eq!((v, low.block == high.block), (byte, false));
                low.block
            });
            assert_eq!(got, expected, "{cc:?} {k} {swap}");
            found += usize::from(got.is_some());
        }
        assert_eq!(found, 16);
    }

    /// The exit gets the values of the path that leaves, also those computed
    /// on both sides of the second test.
    #[test]
    fn exits_with_arguments() {
        let out = [("block12:\n  return n, t", "block12(r: i64, s: i64):\n  return r, s")];
        for args in ["block12(n, t)", "block12(t, n)", "block12(len, max)"] {
            check(&[out[0], ("OUT", args)]);
        }
        // The low bits of the last character, `x` for two bytes.
        for (near, seven) in [("block9(two, p2, x)", "two"), ("block9(x, p2, x)", "two"), ("block7", "two"), ("block7", "x")] {
            check(&[
                ("block12:\n  return n, t", "block12(r: i64, s: i32):\n  s64 = uext.i64 s\n  return r, s64"),
                ("brif e, OUT", "none = iconst.i32 0\n  brif e, block12(n, none)"),
                ("block9(c: i32, q: i64)", "block9(c: i32, q: i64, low: i32)"),
                ("block9(one, p1)", "block9(one, p1, none)"),
                ("block9(two, p2)", &format!("block9({seven}, p2, x)")),
                ("block9(three, p3)", "block9(three, p3, y)"),
                ("block9(four, p4)", "block9(four, p4, w)"),
                ("NEAR", near),
                ("OUT", "block12(n, low)"),
            ]);
        }
    }

    /// The end of the text leaves to `block12`, the tests to `block13`.
    const OWN: [(&str, &str); 2] = [("brif e, OUT", "brif e, block12"), ("OUT", "block13")];
    /// Another way out, at the end of the turn: three branches without the
    /// test of the sum.
    const LATER: [(&str, &str); 2] = [
        ("brif over, OUT, block10", "jump block10"),
        ("  jump block1(t2, n2, q)", "  even = icmp eq t2, max\n  brif even, block12, block1(t2, n2, q)"),
    ];

    /// What is behind the exit reads what is known in front of the character.
    #[test]
    fn exits_of_their_own() {
        let end = "block12:\n  return n, t";
        let own = &format!("{end}\nblock13:\n  t13 = bxor t, len\n  return t13, n")[..];
        check(&[OWN[0], OWN[1], (end, own)]);
        check(&[OWN[0], OWN[1], LATER[0], LATER[1], (end, own)]);
        // It goes on where the end of the text does.
        check(&[
            ("brif e, OUT", "brif e, block12(n, t)"),
            OWN[1],
            (end, "block12(r: i64, s: i64):\n  return r, s\nblock13:\n  n13 = iadd n, k16\n  jump block12(n13, t)"),
            ("z = iconst.i64 0", "z = iconst.i64 0\n  k16 = iconst.i64 16"),
        ]);
        // It starts the loop again, once.
        check(&[
            OWN[0],
            OWN[1],
            ("  jump block1(z, z, text)", "  jump block14(z, z)\nblock14(turn: i64, s: i64):\n  jump block1(s, z, text)"),
            (end, &format!("{end}\nblock13:\n  more = iadd turn, k1\n  brif turn, block12, block14(more, n)")),
        ]);
    }

    #[test]
    fn several_ways_to_the_exit_before_the_test() {
        let two = "brif over, OUT, block15\nblock15:\n  many = icmp ult max, n\n  brif many, OUT, block10";
        check(&[("brif over, OUT, block10", two)]);
        check(&[("brif over, OUT, block10", &two.replace("brif many, OUT, block10", "few = icmp ule n, max\n  brif few, block10, OUT"))]);
        check(&[("brif over, OUT, block10", two), ("block12:\n  return n, t", "block12(r: i64, s: i64):\n  return r, s"), ("OUT", "block12(t, n)")]);
    }

    /// Decoders one behind the other: each starts with what the last one left.
    #[test]
    fn each_loop_of_a_function() {
        let src = source(&[]);
        let (start, end) = (src.find("block1(t:").unwrap(), src.find("block12:").unwrap());
        let body = &src[start..end];
        let defined = |l: &'static str| -> Vec<&'static str> {
            match l.split_once(" = ") {
                Some((names, _)) => names.trim().split(", ").collect(),
                None => l.split(['(', ',']).filter_map(|w| Some(w.split_once(": ")?.0.trim())).collect(),
            }
        };
        let names: Vec<&str> = SUM.lines().skip_while(|l| !l.starts_with("block1(t:")).flat_map(defined).collect();
        // The loop with blocks and values of its own.
        let again = |k: usize| {
            let (mut text, mut word) = (String::new(), String::new());
            for c in body.chars() {
                if c.is_ascii_alphanumeric() || c == '_' {
                    word.push(c);
                    continue;
                }
                match word.strip_prefix("block") {
                    Some(n) => text += &format!("block{}", n.parse::<usize>().unwrap() + 100 * k),
                    None if names.contains(&&word[..]) => text += &format!("{word}_{k}"),
                    None => text += &word,
                }
                word.clear();
                text.push(c);
            }
            text
        };
        for (loops, changed) in [(2, 2), (MAX_LOOPS + 2, MAX_LOOPS)] {
            let mut src = src.clone();
            for k in 1..loops {
                let (block, from) = (100 * k, if k == 1 { String::new() } else { format!("_{}", k - 1) });
                let last = format!("block{}:\n  return n{from}, t{from}", block - 88);
                assert!(src.contains(&last));
                src = src.replace(&last, &format!("block{}:\n  jump block{}(t{from}, n{from}, text)\n{}block{}:\n  return n_{k}, t_{k}", block - 88, block + 1, again(k), block + 12));
            }
            let (before, after, _) = optimized(&src, OptLevel::O3, |_| ());
            let f = after.bodies[after.decls.func_by_name("f").unwrap().index()].as_ref().unwrap();
            let signed = f.layout.iter().flat_map(|&b| f.block_insts(b)).filter(|&&i| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Sgt, .. })).count();
            assert_eq!(signed, changed, "{f}");
            if loops == 2 {
                same_results(&before, &after);
            }
        }
    }

    #[test]
    fn loops_that_stay() {
        let end = "block12:\n  return n, t";
        let own = |lines: &str| format!("{end}\nblock13:\n{lines}");
        for edits in [
            // Three branches a turn.
            &[("brif over, OUT, block10", "jump block10")][..],
            // Not the lowest characters, or not the character.
            &[("LOW", "k5 = iconst.i32 5\n  five = icmp eq c, k5\n  brif five, OUT, block11")],
            &[("LOW", "k5 = iconst.i32 5\n  high = icmp ugt c, k5\n  brif high, OUT, block11")],
            &[("LOW", "k = iconst.i32 98\n  low = icmp slt c, k\n  brif low, OUT, block11")],
            &[("LOW", "brif q, block11, OUT")],
            // None or all of the one-byte characters.
            &[("LOW", "k = iconst.i32 0\n  low = icmp ult c, k\n  brif low, OUT, block11")],
            &[("LOW", "k = iconst.i32 128\n  low = icmp ult c, k\n  brif low, OUT, block11")],
            &[("LOW", "k = iconst.i32 127\n  low = icmp ule c, k\n  brif low, OUT, block11")],
            &[("LOW", "k = iconst.i32 4294967295\n  low = icmp ule c, k\n  brif low, OUT, block11")],
            // The next test of the byte splits the low ones.
            &[("k224 = iconst.i8 224", "k224 = iconst.i8 50"), ("LOW", "k = iconst.i32 98\n  low = icmp ult c, k\n  brif low, OUT, block11")],
            // Not all of the one-byte characters, or another number.
            &[("k128 = iconst.i8 128", "k128 = iconst.i8 127")],
            &[("k128 = iconst.i8 128", "k128 = iconst.i8 129")],
            &[("one = uext.i32 b", "one = popcnt.i32 l0"), ("k1 = iconst.i64 1", "k1 = iconst.i64 1\n  l0 = iconst.i32 7")],
            // Characters start with two bytes.
            &[
                ("b = load.i8 p", "b = load.i16 p"),
                ("k128 = iconst.i8", "k128 = iconst.i16"),
                ("l8 = band b,", "b8 = trunc.i8 b\n  l8 = band b8,"),
                ("k224 = iconst.i8", "k224 = iconst.i16"),
                ("k240 = iconst.i8", "k240 = iconst.i16"),
            ],
            // The two tests leave with different values.
            &[
                ("block12:\n  return n, t", "block12(r: i64):\n  return r, t"),
                ("brif e, OUT", "brif e, block12(n)"),
                ("brif over, OUT", "brif over, block12(max)"),
                ("OUT", "block12(n)"),
            ],
            // The exit needs what the short path computes.
            &[
                ("block12:\n  return n, t", "block12(r: i64):\n  return r, t"),
                ("brif e, OUT", "brif e, block12(n)"),
                ("OUT", "block12(q)"),
            ],
            // Or what the tests do.
            &[
                ("block12:\n  return n, t", "block12(r: i64, s: i64):\n  return r, s"),
                ("over = icmp ult max, t", "u = iadd t, len\n  over = icmp ult max, t"),
                ("brif e, OUT", "brif e, block12(n, t)"),
                ("OUT", "block12(n, u)"),
            ],
            // What is behind the exit reads the character, the place behind
            // it, or a value of the tests.
            &[OWN[0], OWN[1], (end, &own("  c13 = uext.i64 c\n  return c13, t"))],
            &[OWN[0], OWN[1], (end, &own("  return q, t"))],
            &[OWN[0], OWN[1], (end, &own("  o13 = uext.i64 over\n  return o13, t"))],
            // So does the block that a later exit shares with it.
            &[
                OWN[0],
                OWN[1],
                LATER[0],
                ("  jump block1(t2, n2, q)", "  even = icmp eq t2, max\n  brif even, block14, block1(t2, n2, q)"),
                (end, &own("  jump block14\nblock14:\n  c14 = uext.i64 c\n  return c14, t")),
            ],
            // The tests leave to two blocks, one is behind two ways, or there
            // are too many.
            &[("brif e, OUT", "brif e, block12"), ("brif over, OUT", "brif over, block12"), OWN[1], (end, &own("  return t, n"))],
            &[("brif over, OUT, block10", "brif over, block15, block10\nblock15:\n  many = icmp ult max, n\n  brif many, OUT, block10")],
            &[("brif over, OUT, block10", "brif over, OUT, block15\nblock15:\n  a = icmp eq n, max\n  brif a, OUT, block16\nblock16:\n  b16 = icmp eq t, len\n  brif b16, OUT, block17\nblock17:\n  c17 = icmp eq n, len\n  brif c17, OUT, block10")],
            // Effects before the test, or a read that has to stay.
            &[("LOW", "store.i64 t, text\n  brif c, block11, OUT")],
            &[("brif over, OUT, block10", "brif over, OUT, block15\nblock15:\n  store.i64 n, text\n  many = icmp ult max, n\n  brif many, OUT, block10")],
            &[("over = icmp ult max, t", "seen = load.i64 volatile text\n  over = icmp ult seen, t")],
            &[("x8 = load.i8 p+1", "x8 = load.i8 volatile p+1")],
            // The second test reads the second byte: a zero must not.
            &[("long = icmp uge b, k224", "bx = band b, x8\n  long = icmp uge bx, k224")],
        ] {
            let src = source(edits);
            let (_, after, changed) = optimized(&src, OptLevel::O3, |_| ());
            assert!(!changed, "{edits:?}\n{}", after.bodies[2].as_ref().unwrap());
        }
        // A long body.
        let chain: String = (20..45).map(|b| format!("  jump block{b}\nblock{b}:\n")).collect();
        let (.., changed) = optimized(&source(&[("  n2 = iadd n, k1\n", &format!("  n2 = iadd n, k1\n{chain}"))]), OptLevel::O3, |_| ());
        assert!(!changed);
    }

    #[test]
    fn other_levels_targets_and_functions_stay() {
        let src = source(&[]);
        assert!(optimized(&src, OptLevel::O3, |_| ()).2);
        assert!(!optimized(&src, OptLevel::O2, |_| ()).2);
        assert!(!optimized(&src, OptLevel::O3, |f| f.opt_size = OptSize::Size).2);
        assert!(!optimized(&src, OptLevel::O3, |f| f.pgo_block_counts = vec![1; f.blocks.len()]).2);
        assert!(!optimized(&src, OptLevel::O3, |f| f.emit_order.clear()).2);
        assert!(!optimized(&src, OptLevel::O3, |f| f.blocks.iter_mut().for_each(|b| b.cold = true)).2);
        let mut m = parse_module(&src).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let f = m.bodies[2].as_mut().unwrap();
        crate::layout::run(f, &cx);
        assert!(!run(f, &cx), "not x86-64");
    }
}
