//! Compare the first byte inline for lexicographic slice comparisons.
//! Tree searches over strings often decide the ordering on this byte.
//!
//! At O3 a `memcmp` whose result is only tested against zero (slice and
//! string `==`), in a loop that searches for one slice and calls nothing else
//! ([`SearchLoops`]), compares up to 16 bytes inline with overlapping loads
//! ([`expand_eq`]); longer slices still call `memcmp`.

use crate::{PassCtx, util::make1};
use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::*;

fn min_length(f: &Function, len: Value) -> bool {
    match f.value_inst_data(len) {
        Some(InstData::Binary { op: BinaryOp::Umin, .. }) => true,
        Some(&InstData::Select { cond, args }) => match f.value_inst_data(cond) {
            Some(InstData::Icmp {
                cc: IntCC::Ult | IntCC::Ule,
                args: cmp,
            }) => args == *cmp,
            Some(InstData::Icmp {
                cc: IntCC::Ugt | IntCC::Uge,
                args: [a, b],
            }) => args == [*b, *a],
            _ => false,
        },
        _ => false,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let allow_short = cx.level == crate::OptLevel::O3 && f.ptr_ty() == Type::I64;
    let mut sites = Vec::new();
    // Equality-only sites (`[u8] == [u8]`): no `min_length`, every use tests
    // the result against zero. Kept apart from `sites`, so their number does
    // not move the cap of the ordering sites below.
    let mut eq_sites = Vec::new();
    // Not in a `no_builtins` crate ([`ModuleDecls::no_builtins`]): it may be
    // the one that defines `memcmp`, and its compares stay as it wrote them.
    // (The ladder makes no call of its own; this only leaves such code alone.)
    let allow_eq = allow_short && !cx.decls.no_builtins;
    for (b, i) in f.layout_insts() {
        let InstData::Call { callee, args } = *f.inst(i) else { continue };
        let d = &cx.decls.funcs[callee.index()];
        if d.linkage != Linkage::Import || d.name != "memcmp" || f.blocks[b.index()].cold {
            continue;
        }
        let &[a, rhs, len] = f.list(args) else { continue };
        if f.num_results(i) == 1
            && f.value_type(f.first_result(i)) == Type::I32
            && [a, rhs, len].iter().all(|&v| f.value_type(v) == f.ptr_ty())
            && !matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Invoke { .. }))
        {
            if min_length(f, len) {
                sites.push((b, i, [a, rhs, len]));
            } else if allow_eq {
                eq_sites.push((b, i, [a, rhs, len]));
            }
        }
    }
    if !eq_sites.is_empty() {
        let ok = zero_tested(f, &eq_sites.iter().map(|s| f.first_result(s.1)).collect::<Vec<_>>());
        let mut k = 0;
        eq_sites.retain(|_| {
            k += 1;
            ok[k - 1]
        });
    }
    if sites.is_empty() && eq_sites.is_empty() {
        return false;
    }
    // Split from the end so earlier sites stay in the original block.
    // The inline short compare costs ~35 instructions per site: O3 only,
    // not on wasm32 (where it grows a module by kilobytes and runs more
    // instructions than `memcmp`). For giant functions with > 16 sites (such as
    // `regex_syntax::unicode::class` dispatch tables), keep non-loop sites
    // compact to avoid ~10 KB of duplicate inline ladders while still expanding
    // hot loop sites (e.g. `drift_sort`/`ipnsort` slice comparators).
    let loop_blocks: Option<Vec<bool>> = if allow_short && (sites.len() > 16 || !eq_sites.is_empty()) {
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let li = LoopInfo::compute(f, &cfg, &dt);
        // The equality ladder (~20 instructions a site) has no evidence that
        // the length is short. It goes only into loops, at most `EQ_SITES_MAX`
        // times in a function, all loops counted (past that, none), and of
        // those only into the ones a search spends its time in: see
        // `SearchLoops`. Elsewhere the call stays; a constant length is
        // instcombine's (`MAX_MEMCMP_INLINE`).
        eq_sites.retain(|s| li.block_loop[s.0.index()].is_some());
        if eq_sites.len() > EQ_SITES_MAX {
            eq_sites.clear();
        }
        if !eq_sites.is_empty() {
            let s = SearchLoops { f, cfg: &cfg, dt: &dt, li: &li, iblock: crate::util::inst_blocks(f) };
            eq_sites.retain(|&(b, _, args)| s.fixed_side(b, args));
            let compares: Vec<Inst> = eq_sites.iter().chain(&sites).map(|s| s.1).collect();
            eq_sites.retain(|&(b, ..)| s.only_calls(b, &compares));
        }
        Some(li.block_loop.iter().map(Option::is_some).collect())
    } else {
        None
    };
    let in_loop = |b: Block| loop_blocks.as_ref().is_none_or(|l| l[b.index()]);
    let short_ok = |b: Block, n: usize| allow_short && (n <= 16 || in_loop(b));
    // Every expansion splits its block after the call: expand from the end of
    // the layout, so earlier sites (of either kind) stay where they were.
    let (n_ord, n_eq) = (sites.len(), eq_sites.len());
    if n_ord == 0 && n_eq == 0 {
        return false;
    }
    let uses = crate::util::use_counts(f);
    let mut all: Vec<(Block, Inst, [Value; 3], bool)> =
        sites.into_iter().map(|(b, i, a)| (b, i, a, false)).chain(eq_sites.into_iter().map(|(b, i, a)| (b, i, a, true))).collect();
    if n_ord > 0 && n_eq > 0 {
        let order: std::collections::HashMap<Inst, usize> = f.layout_insts().enumerate().map(|(k, (_, i))| (i, k)).collect();
        all.sort_by_key(|s| order[&s.1]);
    }
    let mut changed = false;
    for &(b, i, args, eq) in all.iter().rev() {
        if eq {
            expand_eq(f, b, i, args);
            changed = true;
        } else {
            expand(f, b, i, args, &uses, short_ok(b, n_ord));
            changed = true;
        }
    }
    if changed {
        crate::util::resolve_aliases(f);
    }
    changed
}

/// The loops around the equality sites of a function, to tell a search (one
/// key against many, and nothing else to call) from an element-by-element
/// compare of two sequences or a loop that works on what it compares. This
/// decides only what is worth expanding: every site is correct to expand.
struct SearchLoops<'a> {
    f: &'a Function,
    cfg: &'a Cfg,
    dt: &'a DomTree,
    li: &'a LoopInfo,
    iblock: Vec<Block>,
}

impl SearchLoops<'_> {
    fn inside(&self, b: Block, l: u32) -> bool {
        let mut at = self.li.block_loop[b.index()];
        while let Some(k) = at {
            if k == l {
                return true;
            }
            at = self.li.loops[k as usize].parent;
        }
        false
    }

    /// `v` is the same on every turn of loop `l`.
    fn invariant(&self, v: Value, l: u32) -> bool {
        match self.f.value_def(v) {
            ValueDef::Param(b, _) => !self.inside(b, l),
            ValueDef::Result(i, _) => {
                matches!(self.f.inst(i), InstData::Iconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. })
                    || !self.inside(self.iblock[i.index()], l)
            }
            ValueDef::Alias(_) => false,
        }
    }

    /// `v` is equal to a value of [`Self::invariant`] in block `b`: it is one,
    /// or `b` is only reached through the equal side of a branch on
    /// `v == that value` (the length check of a slice `==`).
    fn fixed(&self, v: Value, b: Block, l: u32) -> bool {
        if self.invariant(v, l) {
            return true;
        }
        let v = self.f.resolve(v);
        let mut at = Some(b);
        while let Some(d) = at.filter(|&d| self.inside(d, l)) {
            if let Some(&InstData::Brif { cond, then_dest, else_dest }) = self.f.terminator(d).map(|t| self.f.inst(t))
                && let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [x, y] }) = self.f.value_inst_data(cond)
            {
                let (x, y) = (self.f.resolve(x), self.f.resolve(y));
                let equal = if cc == IntCC::Eq { then_dest.block } else { else_dest.block };
                if then_dest.block != else_dest.block
                    && ((x == v && self.invariant(y, l)) || (y == v && self.invariant(x, l)))
                    && self.cfg.preds(equal).len() == 1
                    && self.dt.dominates(equal, b)
                {
                    return true;
                }
            }
            at = self.dt.idom(d);
        }
        false
    }

    /// One side of the compare in block `b` is the same slice (pointer and
    /// length) on every turn of the innermost loop around it.
    fn fixed_side(&self, b: Block, [a, rhs, len]: [Value; 3]) -> bool {
        self.li.block_loop[b.index()].is_some_and(|l| (self.invariant(a, l) || self.invariant(rhs, l)) && self.fixed(len, b, l))
    }

    /// Every call the innermost loop around block `b` makes outside cold
    /// blocks is one of `compares`, the calls this pass replaces for short
    /// lengths. The ladder pays by making a turn free of calls, so that the
    /// loop keeps its values in registers a call would clobber; next to
    /// another call it saves only the compare's own.
    fn only_calls(&self, b: Block, compares: &[Inst]) -> bool {
        self.li.block_loop[b.index()].is_some_and(|l| {
            self.li.loops[l as usize].blocks.iter().filter(|&&x| !self.f.blocks[x.index()].cold).all(|&x| {
                self.f.block_insts(x).iter().all(|&i| !self.f.inst(i).is_call() || compares.contains(&i))
            })
        })
    }
}

/// For each of `vs`, whether it is only tested against zero: every use is
/// an `icmp eq` or `icmp ne` of it and a constant zero, or the condition (and
/// no other operand) of a `brif` or a `select`. Such a value may be replaced by any value that is
/// zero exactly when it is (Lean: `wave29_eq_short_eq_and_cold_spill_sinking.lean`,
/// `zero_tested_refines`, and `sign_use_breaks` for a use outside this set).
/// One walk over the function for all of them.
fn zero_tested(f: &Function, vs: &[Value]) -> Vec<bool> {
    let index: std::collections::HashMap<Value, usize> = vs.iter().enumerate().map(|(k, &v)| (f.resolve(v), k)).collect();
    // 0: unused so far, 1: only zero tests so far, 2: some other use.
    let mut state = vec![0u8; vs.len()];
    let mut hits: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
    for (_, i) in f.layout_insts() {
        hits.clear();
        f.for_each_arg(i, |a| {
            if let Some(&k) = index.get(&f.resolve(a)) {
                hits.push(k);
            }
        });
        for (j, &k) in hits.iter().enumerate() {
            let v = f.resolve(vs[k]);
            let ok = !hits[..j].contains(&k)
                && !hits[j + 1..].contains(&k)
                && match *f.inst(i) {
                    InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } => {
                        let other = if f.resolve(x) == v { y } else { x };
                        f.iconst_value(f.resolve(other)) == Some(0)
                    }
                    InstData::Brif { cond, .. } | InstData::Select { cond, .. } => f.resolve(cond) == v,
                    _ => false,
                };
            state[k] = if ok { state[k].max(1) } else { 2 };
        }
    }
    state.into_iter().map(|s| s == 1).collect()
}

fn emit(f: &mut Function, b: Block, data: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, data, ty);
    f.append_inst(b, i);
    v
}

fn finish(f: &mut Function, b: Block, data: InstData) {
    let i = f.make_inst(data, &[]);
    f.append_inst(b, i);
}

#[derive(Clone, Copy)]
struct TieBreak {
    extend: Inst,
    select: Inst,
    equal: Value,
}

/// Rust slice ordering uses the length difference when the prefix matches.
/// On the unequal edge the byte difference already decides the result.
fn tie_break(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<TieBreak> {
    let &[extend, select, ..] = after else { return None };
    if !matches!(*f.inst(extend), InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg } if arg == cmp) {
        return None;
    }
    let wide = f.first_result(extend);
    let InstData::Select { cond, args: [nonzero, equal] } = *f.inst(select) else { return None };
    (cond == wide && nonzero == wide && uses[cmp.index()] == 1 && uses[wide.index()] == 2)
        .then_some(TieBreak { extend, select, equal })
}

/// A match on the sign of the comparison can branch directly on the
/// unsigned bytes. The join still handles empty slices and equal bytes.
fn ordering_targets(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<[BlockCall; 2]> {
    let &[left, right, order, term] = after else { return None };
    if ![left, right].iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. })) {
        return None;
    }
    let [l, r] = [left, right].map(|i| f.first_result(i));
    let InstData::Binary { op: BinaryOp::Isub, args } = *f.inst(order) else { return None };
    let InstData::Switch { arg, table } = *f.inst(term) else { return None };
    // A direct edge skips all four instructions. None of their results,
    // or the comparison itself, may be used in a successor.
    if (args != [l, r] && args != [r, l])
        || arg != f.first_result(order)
        || uses[cmp.index()] != 2
        || [l, r, arg].iter().any(|v| uses[v.index()] != 1)
    {
        return None;
    }
    let (x, y, true, vals) = crate::instcombine::ord3(f, arg, 0)? else { return None };
    let outcomes = if x == cmp && f.iconst_value(y) == Some(0) {
        [vals[0], vals[2]]
    } else if y == cmp && f.iconst_value(x) == Some(0) {
        [vals[2], vals[0]]
    } else {
        return None;
    };
    let table = &f.switches[table.index()];
    Some(outcomes.map(|v| table.cases.iter().find(|(k, _)| *k as u128 == v).map_or(table.default, |c| c.1)))
}

/// Whether every use of `v` reads at most its sign: an `icmp` of it against
/// zero. (A branch on it tests zero as well, but is left out: a use in a
/// terminator is not worth the extra matching.)
fn sign_compared(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    for (_, i) in f.layout_insts() {
        let InstData::Icmp { args: [x, y], .. } = *f.inst(i) else {
            let mut uses = false;
            f.for_each_arg(i, |a| uses |= f.resolve(a) == v);
            if uses {
                return false;
            }
            continue;
        };
        for (a, b) in [(x, y), (y, x)] {
            if f.resolve(a) == v && !matches!(f.iconst_value(f.resolve(b)), Some(0)) {
                return false;
            }
        }
    }
    true
}

fn expand(f: &mut Function, b: Block, call: Inst, [a, rhs, len]: [Value; 3], uses: &[u32], can_short: bool) {
    let pos = f.block_insts(b).iter().position(|&i| i == call).unwrap();
    let tie = tie_break(f, &f.block_insts(b)[pos + 1..], f.first_result(call), uses);
    let last = tie.map_or(call, |t| t.select);
    let old = f.first_result(last);
    let after = pos + if tie.is_some() { 3 } else { 1 };
    let targets = ordering_targets(f, &f.block_insts(b)[after..], old, uses);
    // The short expansion computes memcmp's sign, not its value: it may stand
    // in for the result only where every use reads it as a sign. The ordering
    // pattern above proved that for its two compares; otherwise every use of
    // the replaced value must be an `icmp` against zero.
    let short = can_short && (targets.is_some() || sign_compared(f, old));
    let ty = f.value_type(old);
    let tail = f.blocks[b.index()].insts.split_off(after);
    f.blocks[b.index()].insts.truncate(pos);
    let [first, fallback, cont] = [(); 3].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == b).unwrap() + 1;
    f.layout.splice(at..at, [first, fallback, cont]);
    f.emit_order.clear();
    f.blocks[cont.index()].insts = tail;
    let result = f.append_block_param(cont, ty);
    let empty = tie.map_or_else(|| emit(f, b, InstData::Iconst { ty: Type::I32, imm: 0 }, Type::I32), |t| t.equal);
    let then_dest = f.block_call(first, &[]);
    let else_dest = f.block_call(cont, &[empty]);
    finish(f, b, InstData::Brif { cond: len, then_dest, else_dest });

    let [x, y] = [a, rhs].map(|addr| {
        let byte = emit(
            f,
            first,
            InstData::Load {
                ty: Type::I8,
                addr,
                offset: 0,
                flags: MemFlags::default(),
            },
            Type::I8,
        );
        emit(
            f,
            first,
            InstData::Unary {
                op: UnaryOp::Uext,
                ty,
                arg: byte,
            },
            ty,
        )
    });
    let (cond, then_dest) = if let Some(targets) = targets {
        let unequal = f.create_block();
        f.layout.insert(at + 1, unequal);
        let less = emit(f, unequal, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
        let [then_dest, else_dest] = targets.map(|edge| {
            let args: smallvec::SmallVec<[Value; 4]> = f.list(edge.args).iter().copied().collect();
            f.block_call(edge.block, &args)
        });
        finish(f, unequal, InstData::Brif { cond: less, then_dest, else_dest });
        let ne = emit(f, first, InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
        (ne, f.block_call(unequal, &[]))
    } else {
        let diff = emit(f, first, InstData::Binary { op: BinaryOp::Isub, args: [x, y] }, ty);
        (diff, f.block_call(cont, &[diff]))
    };
    let else_dest = f.block_call(fallback, &[]);
    finish(
        f,
        first,
        InstData::Brif {
            cond,
            then_dest,
            else_dest,
        },
    );

    let (tail_block, raw) = if short {
        let (join, raw) = short_compare(f, fallback, call, [a, rhs, len]);
        (join, Some(raw))
    } else {
        (fallback, None)
    };
    let dest_arg = match (tie, raw) {
        (None, Some(raw)) => raw,
        _ => {
            if let Some(t) = tie {
                match raw {
                    Some(raw) => {
                        let InstData::Unary { arg, .. } = f.inst_mut(t.extend) else { unreachable!() };
                        *arg = raw;
                    }
                    None => f.append_inst(tail_block, call),
                }
                f.append_inst(tail_block, t.extend);
            }
            let (slow_inst, slow_result) = make1(f, *f.inst(last), ty);
            f.append_inst(tail_block, slow_inst);
            copy_loc(f, last, slow_inst);
            slow_result
        }
    };
    let dest = f.block_call(cont, &[dest_arg]);
    finish(f, tail_block, InstData::Jump { dest });
    f.replace_uses(old, result);
}

fn copy_loc(f: &mut Function, from: Inst, to: Inst) {
    if let Some(&loc) = f.locs.get(from.index()) && loc != 0 {
        f.locs.resize(f.insts.len(), 0);
        f.locs[to.index()] = loc;
    }
}

/// Longest slice [`expand_eq`] compares without calling `memcmp`.
const EQ_MAX: i64 = 16;

/// Most equality sites of one function [`expand_eq`] expands; with more, it
/// expands none.
const EQ_SITES_MAX: usize = 16;

/// Replaces an equality-only `memcmp(a, b, len)` (see [`zero_tested`]) with
/// a value `d` of type `i64` that is zero exactly when the first `len` bytes
/// of `a` and `b` are equal, computed without a call for `1 <= len <= 16`:
/// - `(len - 1) >u 15` (`len == 0` or `len > 16`): `d = 0` for `len == 0`,
///   otherwise `d = sext(memcmp(a, b, len))` (the original call).
/// - `8 <= len <= 16`: two `i64` windows per slice, `[0, 8)` and
///   `[len - 8, len)`: `d = (a0 ^ b0) | (a1 ^ b1)`.
/// - `4 <= len <= 7`: the same with `i32` windows `[0, 4)`, `[len - 4, len)`.
/// - `1 <= len <= 3`: bytes `0`, `len >> 1` and `len - 1`.
///
/// Every load lies inside `[0, len)` of both slices, which `memcmp` reads
/// anyway, and the windows cover `[0, len)` (Lean:
/// `wave29_eq_short_eq_and_cold_spill_sinking.lean`, `ladder_correct`,
/// `ladder_in_bounds`; `w8_needs_len_le_16`, `w4_needs_len_le_8`,
/// `bytes_need_len_le_3` show that each window size stops being exact past
/// its range). Every use of the result tests it against zero: an `icmp eq`
/// or `icmp ne` now compares `d` with an `i64` zero, a `brif` branches on `d`,
/// a `select` chooses on `d`
/// (`expand_eq_refines`).
fn expand_eq(f: &mut Function, b: Block, call: Inst, [a, rhs, len]: [Value; 3]) {
    let pty = f.ptr_ty();
    let raw = f.resolve(f.first_result(call));
    let pos = f.block_insts(b).iter().position(|&i| i == call).unwrap();
    let tail = f.blocks[b.index()].insts.split_off(pos + 1);
    f.blocks[b.index()].insts.truncate(pos);
    let [small, w8, le7, w4, w13, big, slow, cont] = [(); 8].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == b).unwrap() + 1;
    f.layout.splice(at..at, [small, w8, le7, w4, w13, big, slow, cont]);
    f.emit_order.clear();
    // No block is marked cold: nothing says which lengths are common.
    f.blocks[cont.index()].insts = tail;
    let d = f.append_block_param(cont, Type::I64);
    // Uses first: the call keeps its result for the slow path below.
    let (zi, zero64) = make1(f, InstData::Iconst { ty: Type::I64, imm: 0 }, Type::I64);
    f.blocks[cont.index()].insts.insert(0, zi);
    let users: Vec<Inst> = f
        .layout_insts()
        .filter(|&(_, i)| {
            let mut hit = false;
            f.for_each_arg(i, |v| hit |= f.resolve(v) == raw);
            hit
        })
        .map(|(_, i)| i)
        .collect();
    for i in users {
        let raw_first = matches!(*f.inst(i), InstData::Icmp { args: [x, _], .. } if f.resolve(x) == raw);
        match f.inst_mut(i) {
            // `zero_tested`: one operand is `raw`, the other a zero.
            InstData::Icmp { args, .. } => *args = if raw_first { [d, zero64] } else { [zero64, d] },
            InstData::Brif { cond, .. } | InstData::Select { cond, .. } => *cond = d,
            _ => unreachable!("zero_tested admits only icmp, brif and select uses"),
        }
    }

    let iconst = |f: &mut Function, b: Block, ty: Type, imm: i64| emit(f, b, InstData::Iconst { ty, imm }, ty);
    let branch = |f: &mut Function, b: Block, cond: Value, then: Block, other: Block| {
        let then_dest = f.block_call(then, &[]);
        let else_dest = f.block_call(other, &[]);
        finish(f, b, InstData::Brif { cond, then_dest, else_dest });
    };
    let above = |f: &mut Function, b: Block, x: Value, imm: i64| {
        let k = iconst(f, b, pty, imm);
        emit(f, b, InstData::Icmp { cc: IntCC::Ugt, args: [x, k] }, Type::I8)
    };
    // `len - 1 >u EQ_MAX - 1`: `len == 0` wraps around to the top.
    let m1 = iconst(f, b, pty, -1);
    let lm1 = emit(f, b, InstData::Binary { op: BinaryOp::Iadd, args: [len, m1] }, pty);
    let c = above(f, b, lm1, EQ_MAX - 1);
    branch(f, b, c, big, small);
    // `len == 0` is equal and must not reach the byte path (Lean:
    // `zero_len_bytes_path_reads_outside`); `len > 16` calls `memcmp`.
    let z = iconst(f, big, Type::I64, 0);
    let then_dest = f.block_call(slow, &[]);
    let else_dest = f.block_call(cont, &[z]);
    finish(f, big, InstData::Brif { cond: len, then_dest, else_dest });
    f.append_inst(slow, call);
    let wide = emit(f, slow, InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg: raw }, Type::I64);
    let dest = f.block_call(cont, &[wide]);
    finish(f, slow, InstData::Jump { dest });

    let c = above(f, small, len, 7);
    branch(f, small, c, w8, le7);
    let c = above(f, le7, len, 3);
    branch(f, le7, c, w4, w13);
    let xor_or = |f: &mut Function, blk: Block, ty: Type, pairs: &[(Value, Value)]| {
        let mut acc = None;
        for &(x, y) in pairs {
            let t = emit(f, blk, InstData::Binary { op: BinaryOp::Bxor, args: [x, y] }, ty);
            acc = Some(match acc {
                None => t,
                Some(p) => emit(f, blk, InstData::Binary { op: BinaryOp::Bor, args: [p, t] }, ty),
            });
        }
        let v = acc.unwrap();
        if ty == Type::I64 { v } else { emit(f, blk, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: v }, Type::I64) }
    };
    for (blk, size) in [(w8, 8u32), (w4, 4)] {
        let ty = Type::int(size * 8).unwrap();
        let load = |f: &mut Function, addr: Value, offset: i32| {
            emit(f, blk, InstData::Load { ty, addr, offset, flags: MemFlags::default() }, ty)
        };
        let mut pairs = [(a, rhs); 2];
        for (k, p) in pairs.iter_mut().enumerate() {
            let [x, y] = [a, rhs].map(|base| {
                if k == 0 {
                    load(f, base, 0)
                } else {
                    let end = emit(f, blk, InstData::Binary { op: BinaryOp::Iadd, args: [base, len] }, pty);
                    load(f, end, -(size as i32))
                }
            });
            *p = (x, y);
        }
        let v = xor_or(f, blk, ty, &pairs);
        let dest = f.block_call(cont, &[v]);
        finish(f, blk, InstData::Jump { dest });
    }
    {
        let one = iconst(f, w13, pty, 1);
        let half = emit(f, w13, InstData::Binary { op: BinaryOp::Ushr, args: [len, one] }, pty);
        let byte = |f: &mut Function, base: Value, idx: Option<Value>, offset: i32| {
            let addr = match idx {
                Some(i) => emit(f, w13, InstData::Binary { op: BinaryOp::Iadd, args: [base, i] }, pty),
                None => base,
            };
            emit(f, w13, InstData::Load { ty: Type::I8, addr, offset, flags: MemFlags::default() }, Type::I8)
        };
        let mut pairs = [(a, rhs); 3];
        for (p, (idx, offset)) in pairs.iter_mut().zip([(None, 0), (Some(half), 0), (Some(len), -1)]) {
            *p = (byte(f, a, idx, offset), byte(f, rhs, idx, offset));
        }
        let v = xor_or(f, w13, Type::I8, &pairs);
        let dest = f.block_call(cont, &[v]);
        finish(f, w13, InstData::Jump { dest });
    }
}

/// Longest prefix [`short_compare`] orders without calling `memcmp`.
const SHORT_MAX: i64 = 16;

/// Orders the `len` (1 to `SHORT_MAX`) byte prefixes that share their first
/// byte without a call:
/// - `len == 1`: returns `0` immediately (byte 0 already matched in `first`,
///   zero extra loads).
/// - `len ∈ {2, 3}`: loads byte `1` and byte `len - 1` and packs
///   `(byte[1] << 8) | byte[len - 1]` into `order` (zero unaligned loads,
///   zero `bswap`).
/// - `len ∈ 4..=SHORT_MAX`: as in `instcombine`'s constant-length `memcmp`,
///   each prefix is read as two big-endian words of 4 or 8 bytes, the second
///   one ending at `len` (overlapping the first: the shared bytes are equal
///   when it decides).
///
/// Longer prefixes still call `memcmp`. Returns the block that joins both
/// paths and its parameter, which stands for `memcmp`'s result (only its sign
/// is meaningful).
fn short_compare(f: &mut Function, entry: Block, call: Inst, [a, rhs, len]: [Value; 3]) -> (Block, Value) {
    let pty = f.ptr_ty();
    let rty = f.value_type(f.first_result(call));
    let [slow, small, le8, le3, w8, w4, w23, order, join] = [(); 9].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == entry).unwrap() + 1;
    f.layout.splice(at..at, [small, le8, le3, w8, w4, w23, order, slow, join]);
    let raw = f.append_block_param(join, rty);
    let iconst = |f: &mut Function, b: Block, imm: i64| emit(f, b, InstData::Iconst { ty: pty, imm }, pty);
    let above = |f: &mut Function, b: Block, imm: i64| {
        let k = iconst(f, b, imm);
        emit(f, b, InstData::Icmp { cc: IntCC::Ugt, args: [len, k] }, Type::I8)
    };
    let branch = |f: &mut Function, b: Block, cond: Value, then: Block, other: Block| {
        let then_dest = f.block_call(then, &[]);
        let else_dest = f.block_call(other, &[]);
        finish(f, b, InstData::Brif { cond, then_dest, else_dest });
    };
    let c = above(f, entry, SHORT_MAX);
    branch(f, entry, c, slow, small);
    let c = above(f, small, 8);
    branch(f, small, c, w8, le8);
    let c = above(f, le8, 3);
    branch(f, le8, c, w4, le3);
    // `1 <= len <= 3` and byte 0 already matched: `len == 1` is identically equal.
    let zero = emit(f, le3, InstData::Iconst { ty: rty, imm: 0 }, rty);
    let c = above(f, le3, 1);
    let then_dest = f.block_call(w23, &[]);
    let else_dest = f.block_call(join, &[zero]);
    finish(f, le3, InstData::Brif { cond: c, then_dest, else_dest });

    let [x, y] = [(); 2].map(|_| f.append_block_param(order, Type::I64));
    // `len ∈ {2, 3}`: pack `(byte[1] << 8) | byte[len - 1]` in `I32` (zero-cost
    // `Uext` to `I64` on x86-64) and fold `-1` directly into `[base + len - 1]`.
    {
        let sh8 = emit(f, w23, InstData::Iconst { ty: Type::I32, imm: 8 }, Type::I32);
        let pack = |f: &mut Function, base: Value| {
            let b1 = emit(f, w23, InstData::Load { ty: Type::I8, addr: base, offset: 1, flags: MemFlags::default() }, Type::I8);
            let end_addr = emit(f, w23, InstData::Binary { op: BinaryOp::Iadd, args: [base, len] }, pty);
            let bl = emit(f, w23, InstData::Load { ty: Type::I8, addr: end_addr, offset: -1, flags: MemFlags::default() }, Type::I8);
            let b1 = emit(f, w23, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: b1 }, Type::I32);
            let bl = emit(f, w23, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: bl }, Type::I32);
            let hi = emit(f, w23, InstData::Binary { op: BinaryOp::Ishl, args: [b1, sh8] }, Type::I32);
            let packed = emit(f, w23, InstData::Binary { op: BinaryOp::Bor, args: [hi, bl] }, Type::I32);
            emit(f, w23, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: packed }, Type::I64)
        };
        let [xa, xb] = [a, rhs].map(|base| pack(f, base));
        let dest = f.block_call(order, &[xa, xb]);
        finish(f, w23, InstData::Jump { dest });
    }
    for (b, size) in [(w8, 8u32), (w4, 4)] {
        let ty = Type::int(size * 8).unwrap();
        let word = |f: &mut Function, base: Value, at_end: bool| {
            let (addr, offset) = if at_end {
                (emit(f, b, InstData::Binary { op: BinaryOp::Iadd, args: [base, len] }, pty), -(size as i32))
            } else {
                (base, 0)
            };
            let l = emit(f, b, InstData::Load { ty, addr, offset, flags: MemFlags::default() }, ty);
            emit(f, b, InstData::Unary { op: UnaryOp::Bswap, ty, arg: l }, ty)
        };
        let [x0, y0, x1, y1] = [(a, false), (rhs, false), (a, true), (rhs, true)].map(|(base, end)| word(f, base, end));
        let ne = emit(f, b, InstData::Icmp { cc: IntCC::Ne, args: [x0, y0] }, Type::I8);
        let [mut xs, mut ys] = [[x0, x1], [y0, y1]].map(|[p, q]| emit(f, b, InstData::Select { cond: ne, args: [p, q] }, ty));
        if size < 8 {
            [xs, ys] = [xs, ys].map(|arg| emit(f, b, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64));
        }
        let dest = f.block_call(order, &[xs, ys]);
        finish(f, b, InstData::Jump { dest });
    }
    let gt = emit(f, order, InstData::Icmp { cc: IntCC::Ugt, args: [x, y] }, Type::I8);
    let lt = emit(f, order, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
    let [gt, lt] = [gt, lt].map(|arg| emit(f, order, InstData::Unary { op: UnaryOp::Uext, ty: rty, arg }, rty));
    let sign = emit(f, order, InstData::Binary { op: BinaryOp::Isub, args: [gt, lt] }, rty);
    let dest = f.block_call(join, &[sign]);
    finish(f, order, InstData::Jump { dest });

    let (slow_call, slow_raw) = make1(f, *f.inst(call), rty);
    f.append_inst(slow, slow_call);
    copy_loc(f, call, slow_call);
    let dest = f.block_call(join, &[slow_raw]);
    finish(f, slow, InstData::Jump { dest });
    (join, raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::{function_to_string, module_to_string};
    use forge_ir::verify::{verify_function, verify_module};

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{src}"));
        m
    }

    fn apply_at(m: &mut Module, level: crate::OptLevel) -> bool {
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        let mut changed = false;
        for b in m.bodies.iter_mut().flatten() {
            let did = run(b, &cx);
            changed |= did;
            verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("verify after slicecmp: {e}\n{b}"));
        }
        changed
    }

    #[test]
    fn short_compare_inlines_len_1_2_3_without_memcmp() {
        let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @cmp_sign(i64, i64, i64, i64) -> i32 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(a: i64, b: i64, n: i64, k: i64):
  left = stack_addr ss0
  right = stack_addr ss1
  store a, left
  store b, right
  len = umin n, k
  raw = call @memcmp(left, right, len)
  z = iconst.i32 0
  gt = icmp sgt raw, z
  lt = icmp slt raw, z
  gt32 = uext.i32 gt
  lt32 = uext.i32 lt
  res = isub gt32, lt32
  return res
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply_at(&mut opt, crate::OptLevel::O3));
        let f = opt.body(opt.decls.func_by_name("cmp_sign").unwrap()).unwrap();
        let t = function_to_string(f, Some(&opt.decls));
        // `slow` (`call @memcmp`) must only be reachable from the `len > 16` check,
        // never from the `len <= 3` branch.
        let slow_block = f
            .layout_insts()
            .find(|&(_, i)| matches!(f.inst(i), InstData::Call { .. }))
            .expect("fallback memcmp call")
            .0;
        let edges = crate::util::incoming_edges(f);
        assert_eq!(edges[slow_block.index()].len(), 1, "slow memcmp must have only the len > 16 predecessor:\n{t}");

        let oid = orig.decls.func_by_name("cmp_sign").unwrap();
        let nid = opt.decls.func_by_name("cmp_sign").unwrap();
        let byte_vals: [u8; 4] = [0x00, 0x41, 0x80, 0xff];
        // Exhaustively test len = 1, 2, 3 across every byte position differing, equal, and unsigned boundary values.
        for len in [1u64, 2, 3] {
            for &b0 in &[0x00u8, 0x7f, 0x80, 0xff] {
                for &a1 in &byte_vals {
                    for &b1 in &byte_vals {
                        for &a2 in &[0x00u8, 0x7f, 0xff] {
                            for &b2 in &[0x00u8, 0x7f, 0xff] {
                                let a = u64::from_le_bytes([b0, a1, a2, 0xaa, 0, 0, 0, 0]);
                                let b = u64::from_le_bytes([b0, b1, b2, 0x55, 0, 0, 0, 0]);
                                let args = [Val::u64(a), Val::u64(b), Val::u64(len), Val::u64(len)];
                                let before = run_outcome(&orig, oid, &args, 1_000_000);
                                let after = run_outcome(&opt, nid, &args, 1_000_000);
                                check_refines(&before, &after).unwrap_or_else(|e| {
                                    panic!("len={len} a=[{b0:#x},{a1:#x},{a2:#x}] b=[{b0:#x},{b1:#x},{b2:#x}]: {e}\n{t}")
                                });
                            }
                        }
                    }
                }
            }
            // Also test byte 0 differing for len = 1, 2, 3.
            for (a0, b0) in [(0x00u8, 0xff), (0xff, 0x00), (0x7f, 0x80), (0x80, 0x7f)] {
                let a = u64::from_le_bytes([a0, 0x11, 0x22, 0, 0, 0, 0, 0]);
                let b = u64::from_le_bytes([b0, 0x11, 0x22, 0, 0, 0, 0, 0]);
                let args = [Val::u64(a), Val::u64(b), Val::u64(len), Val::u64(len)];
                check_refines(
                    &run_outcome(&orig, oid, &args, 1_000_000),
                    &run_outcome(&opt, nid, &args, 1_000_000),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn short_compare_len_1_2_3_never_overreads_exact_slots() {
        // Exact-size stack slots (1, 2, 3 bytes, align 1) ensure any out-of-bounds
        // or over-wide load immediately traps in the interpreter.
        let src = r#"
decl @memcmp(i64, i64, i64) -> i32 import nounwind
func @eq1(i8, i8, i64, i64) -> i8 export {
  ss0 = slot 1 align 1
  ss1 = slot 1 align 1
block0(a0: i8, b0: i8, n: i64, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store a0, p0
  store b0, p1
  len = umin n, k
  raw = call @memcmp(p0, p1, len)
  z = iconst.i32 0
  eq = icmp eq raw, z
  return eq
}
func @ord2(i8, i8, i8, i8, i64, i64) -> i64 export {
  ss0 = slot 2 align 1
  ss1 = slot 2 align 1
block0(a0: i8, a1: i8, b0: i8, b1: i8, n: i64, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store a0, p0
  store a1, p0+1
  store b0, p1
  store b1, p1+1
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(p0, p1, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  z = iconst.i64 0
  gt = icmp sgt order, z
  lt = icmp slt order, z
  gt64 = uext.i64 gt
  lt64 = uext.i64 lt
  res = isub gt64, lt64
  return res
}
func @ord3(i8, i8, i8, i8, i8, i8, i64, i64) -> i64 export {
  ss0 = slot 3 align 1
  ss1 = slot 3 align 1
block0(a0: i8, a1: i8, a2: i8, b0: i8, b1: i8, b2: i8, n: i64, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  store a0, p0
  store a1, p0+1
  store a2, p0+2
  store b0, p1
  store b1, p1+1
  store b2, p1+2
  diff = isub n, k
  len = umin n, k
  raw = call @memcmp(p0, p1, len)
  wide = sext.i64 raw
  order = select wide, wide, diff
  z = iconst.i64 0
  gt = icmp sgt order, z
  lt = icmp slt order, z
  gt64 = uext.i64 gt
  lt64 = uext.i64 lt
  res = isub gt64, lt64
  return res
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply_at(&mut opt, crate::OptLevel::O3));

        // 1-byte exact slot
        let (o1, n1) = (orig.decls.func_by_name("eq1").unwrap(), opt.decls.func_by_name("eq1").unwrap());
        for (a0, b0) in [(0u8, 0), (0x41, 0x41), (0x41, 0x42), (0xff, 0x00)] {
            for (n, k) in [(0u64, 0), (0, 1), (1, 0), (1, 1)] {
                let args = [Val::i8(a0 as i8), Val::i8(b0 as i8), Val::u64(n), Val::u64(k)];
                let a = run_outcome(&orig, o1, &args, 1_000_000);
                let b = run_outcome(&opt, n1, &args, 1_000_000);
                assert!(b.result.is_ok(), "eq1 trapped: {:?}", b.result);
                check_refines(&a, &b).unwrap();
            }
        }

        // 2-byte exact slot (including tie-break with len=1 vs len=2)
        let (o2, n2) = (orig.decls.func_by_name("ord2").unwrap(), opt.decls.func_by_name("ord2").unwrap());
        for (a0, a1, b0, b1) in [
            (0x50u8, 0x10, 0x50, 0x10),
            (0x50, 0x00, 0x50, 0xff),
            (0x50, 0x80, 0x50, 0x7f),
            (0x50, 0x7f, 0x50, 0x80),
            (0x50, 0x10, 0x51, 0x00),
        ] {
            for (n, k) in [(0u64, 0), (1, 1), (1, 2), (2, 1), (2, 2)] {
                let args = [
                    Val::i8(a0 as i8),
                    Val::i8(a1 as i8),
                    Val::i8(b0 as i8),
                    Val::i8(b1 as i8),
                    Val::u64(n),
                    Val::u64(k),
                ];
                let a = run_outcome(&orig, o2, &args, 1_000_000);
                let b = run_outcome(&opt, n2, &args, 1_000_000);
                assert!(b.result.is_ok(), "ord2 trapped: {:?}", b.result);
                check_refines(&a, &b).unwrap();
            }
        }

        // 3-byte exact slot (every byte position differing + tie-breaks)
        let (o3, n3) = (orig.decls.func_by_name("ord3").unwrap(), opt.decls.func_by_name("ord3").unwrap());
        for (a0, a1, a2, b0, b1, b2) in [
            (0x61u8, 0x62, 0x63, 0x61, 0x62, 0x63), // equal
            (0x60, 0x62, 0x63, 0x61, 0x62, 0x63),   // byte 0 <
            (0x62, 0x62, 0x63, 0x61, 0x62, 0x63),   // byte 0 >
            (0x61, 0x00, 0xff, 0x61, 0x01, 0x00),   // byte 1 < (byte 2 opposite)
            (0x61, 0xff, 0x00, 0x61, 0x80, 0xff),   // byte 1 > (unsigned, byte 2 opposite)
            (0x61, 0x62, 0x7f, 0x61, 0x62, 0x80),   // byte 2 < (unsigned)
            (0x61, 0x62, 0x80, 0x61, 0x62, 0x7f),   // byte 2 > (unsigned)
        ] {
            for (n, k) in [(0u64, 0), (1, 3), (3, 1), (2, 3), (3, 2), (3, 3)] {
                let args = [
                    Val::i8(a0 as i8),
                    Val::i8(a1 as i8),
                    Val::i8(a2 as i8),
                    Val::i8(b0 as i8),
                    Val::i8(b1 as i8),
                    Val::i8(b2 as i8),
                    Val::u64(n),
                    Val::u64(k),
                ];
                let a = run_outcome(&orig, o3, &args, 1_000_000);
                let b = run_outcome(&opt, n3, &args, 1_000_000);
                assert!(b.result.is_ok(), "ord3 trapped: {:?}", b.result);
                check_refines(&a, &b).unwrap();
            }
        }
    }

    #[test]
    fn cap_above_16_sites_still_expands_loop_sites_at_o3() {
        // 17 non-loop sites + 1 loop site in the same function: at O3, the loop site
        // must still get the inline short-prefix ladder (emitting `bswap`), while
        // non-loop sites stay compact (only 1 site expands to `bswap`, not 18).
        let mut ir = String::from(
            "decl @memcmp(i64, i64, i64) -> i32 import nounwind\n\
             func @many(i64, i64, i64, i64) -> i32 export {\n\
             block0(a: i64, b: i64, n: i64, m: i64):\n\
               k = umin n, m\n\
               z32 = iconst.i32 0\n\
               acc0 = iconst.i32 0\n",
        );
        for idx in 0..17 {
            ir.push_str(&format!(
                "  c{idx} = call @memcmp(a, b, k)\n  e{idx} = icmp eq c{idx}, z32\n  u{idx} = uext.i32 e{idx}\n  acc{} = iadd acc{idx}, u{idx}\n",
                idx + 1
            ));
        }
        ir.push_str(
            "  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, acc17)\n\
             block1(i: i64, acc: i32):\n\
               cl = call @memcmp(a, b, k)\n\
               el = icmp eq cl, z32\n\
               ul = uext.i32 el\n\
               accn = iadd acc, ul\n\
               inext = iadd i, one\n\
               cond = icmp ult inext, n\n\
               brif cond, block1(inext, accn), block2(accn)\n\
             block2(res: i32):\n\
               return res\n}\n",
        );
        let mut m = parse::parse_module(&ir).unwrap();
        assert!(apply_at(&mut m, crate::OptLevel::O3));
        let (_, f) = m.defined_funcs().next().unwrap();
        let bswaps = f
            .layout_insts()
            .filter(|&(_, i)| matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bswap, .. }))
            .count();
        // Each short_compare emits 8 bswaps (w8: 4x i64 + w4: 4x i32); exactly 1 loop site => 8 bswaps (vs 144 uncapped).
        assert_eq!(bswaps, 8, "expected only the 1 loop site to expand short_compare (got {bswaps} bswaps)");
    }

    /// `len`-byte slices in exact-size slots (any load outside `[0, len)`
    /// traps in the interpreter), bytes taken from three words per side, and
    /// the compare in a loop (of one turn) as [`run`] wants. Every use shape
    /// that [`zero_tested`] admits, plus one that it rejects.
    fn eq_module(n: usize) -> String {
        let size = n.max(1);
        let mut body = String::new();
        for (side, slot) in [("x", "p0"), ("y", "p1")] {
            for j in 0..n {
                body += &format!(
                    "  {side}s{j} = iconst.i64 {sh}\n  {side}w{j} = ushr {side}{w}, {side}s{j}\n  {side}b{j} = trunc.i8 {side}w{j}\n  store {side}b{j}, {slot}+{j}\n",
                    sh = 8 * (j % 8),
                    w = j / 8
                );
            }
        }
        let head = |name: &str, ret: &str| {
            format!(
                "func @{name}(i64, i64, i64, i64, i64, i64, i64) -> {ret} export {{\n  ss0 = slot {size} align 1\n  ss1 = slot {size} align 1\nblock0(x0: i64, x1: i64, x2: i64, y0: i64, y1: i64, y2: i64, len: i64):\n  p0 = stack_addr ss0\n  p1 = stack_addr ss1\n{body}  c0 = iconst.i64 0\n  jump block9(c0)\nblock9(it: i64):\n  raw = call @memcmp(p0, p1, len)\n  i1 = iconst.i64 1\n  nx = iadd it, i1\n  more = icmp ult nx, i1\n  brif more, block9(nx), block8\nblock8:\n  z = iconst.i32 0\n"
            )
        };
        let mut m = String::from("decl @memcmp(i64, i64, i64) -> i32 import nounwind\n");
        m += &head("eq", "i8");
        m += "  r = icmp eq raw, z\n  return r\n}\n";
        m += &head("ne_rev", "i8");
        m += "  r = icmp ne z, raw\n  return r\n}\n";
        m += &head("br", "i64");
        m += "  brif raw, block1, block2\nblock1:\n  one = iconst.i64 7\n  return one\nblock2:\n  two = iconst.i64 9\n  return two\n}\n";
        m += &head("sel", "i64");
        m += "  zero = iconst.i64 0\n  one = iconst.i64 1\n  r = select raw, zero, one\n  return r\n}\n";
        m += &head("sign", "i8");
        m += "  r = icmp slt raw, z\n  return r\n}\n";
        m
    }

    fn eq_args(n: usize, a: &[u8; 24], b: &[u8; 24]) -> Vec<Val> {
        let w = |s: &[u8; 24], k: usize| Val::u64(u64::from_le_bytes(s[8 * k..8 * k + 8].try_into().unwrap()));
        vec![w(a, 0), w(a, 1), w(a, 2), w(b, 0), w(b, 1), w(b, 2), Val::u64(n as u64)]
    }

    #[test]
    fn eq_ladder_matches_memcmp_for_every_len_0_to_24_inside_exact_slots() {
        for n in 0..=24usize {
            let orig = parse(&eq_module(n));
            let mut opt = orig.clone();
            assert!(apply_at(&mut opt, crate::OptLevel::O3), "n={n}");
            for name in ["eq", "ne_rev", "br", "sel"] {
                let (oid, nid) = (orig.decls.func_by_name(name).unwrap(), opt.decls.func_by_name(name).unwrap());
                let f = opt.body(nid).unwrap();
                let t = function_to_string(f, Some(&opt.decls));
                let calls = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count();
                assert_eq!(calls, 1, "{name}: only the len > 16 fallback calls memcmp:\n{t}");
                assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::I64, .. })), "{name}:\n{t}");
                let base: [u8; 24] = std::array::from_fn(|k| (k as u8).wrapping_mul(37) ^ 0x5a);
                let mut cases = vec![(base, base)];
                for j in 0..n {
                    for (u, v) in [(0x00u8, 0x80u8), (0xff, 0x7f), (0x01, 0x00)] {
                        let (mut a, mut b) = (base, base);
                        a[j] = u;
                        b[j] = v;
                        cases.push((a, b));
                        cases.push((b, a));
                    }
                }
                for (a, b) in cases {
                    let args = eq_args(n, &a, &b);
                    let before = run_outcome(&orig, oid, &args, 1_000_000);
                    let after = run_outcome(&opt, nid, &args, 1_000_000);
                    assert!(after.result.is_ok(), "{name} n={n} trapped: {:?}\n{t}", after.result);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{name} n={n} a={a:?} b={b:?}: {e}\n{t}"));
                }
            }
        }
    }

    #[test]
    fn eq_ladder_leaves_sign_uses_and_lower_levels_alone() {
        let src = eq_module(5);
        let orig = parse(&src);
        let mut opt = orig.clone();
        apply_at(&mut opt, crate::OptLevel::O3);
        let id = opt.decls.func_by_name("sign").unwrap();
        assert_eq!(function_to_string(opt.body(id).unwrap(), Some(&opt.decls)), function_to_string(orig.body(id).unwrap(), Some(&orig.decls)));
        for level in [crate::OptLevel::O1, crate::OptLevel::O2] {
            let mut m = orig.clone();
            assert!(!apply_at(&mut m, level), "{level:?}: the inline ladder is O3 only");
        }
    }

    /// Negative control for [`zero_tested`]: forced onto a use that reads the
    /// sign, the ladder's value (only zero-or-not like `memcmp`'s) gives the
    /// wrong answer.
    #[test]
    fn eq_ladder_without_zero_tested_guard_miscompiles_a_sign_use() {
        let orig = parse(&eq_module(5));
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("sign").unwrap();
        let f = opt.bodies[id.index()].as_mut().unwrap();
        assert_eq!(zero_tested(f, &[f.first_result(f.layout_insts().find(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).unwrap().1)]), [false]);
        let (b, call) = f.layout_insts().find(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).unwrap();
        let InstData::Call { args, .. } = *f.inst(call) else { unreachable!() };
        let &[a, rhs, len] = f.list(args) else { unreachable!() };
        expand_eq(f, b, call, [a, rhs, len]);
        crate::util::resolve_aliases(f);
        verify_function(f, Some(&opt.decls)).unwrap();
        // `memcmp(base, x)` is negative, `base ^ x` is not.
        let base = [0u8; 24];
        let mut x = base;
        x[2] = 0x01;
        let mut miscompiled = false;
        for (p, q) in [(x, base), (base, x)] {
            let args = eq_args(5, &p, &q);
            let before = run_outcome(&orig, id, &args, 1_000_000);
            let after = run_outcome(&opt, id, &args, 1_000_000);
            miscompiled |= check_refines(&before, &after).is_err();
        }
        assert!(miscompiled, "the guard must be load-bearing");
    }

    /// `n` equality sites in one block, in a loop or not, then an ordering
    /// site there too if `ord`.
    fn eq_sites_module(n: usize, in_loop: bool, ord: bool) -> String {
        let mut src = String::from("decl @memcmp(i64, i64, i64) -> i32 import nounwind\nfunc @many(i64, i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, n: i64, k: i64):\n  z = iconst.i32 0\n  acc0 = iconst.i64 0\n");
        if in_loop {
            src += "  jump block1(acc0)\nblock1(it: i64):\n";
        }
        for j in 0..n {
            src += &format!("  r{j} = call @memcmp(a, b, n)\n  e{j} = icmp eq r{j}, z\n  w{j} = uext.i64 e{j}\n  acc{} = iadd acc{j}, w{j}\n", j + 1);
        }
        if ord {
            src += &format!("  len = umin n, k\n  o = call @memcmp(a, b, len)\n  g = icmp sgt o, z\n  gw = uext.i64 g\n  res = iadd acc{n}, gw\n");
        } else {
            src += &format!("  res = iadd acc{n}, acc0\n");
        }
        if in_loop {
            src += "  i1 = iconst.i64 1\n  nx = iadd it, i1\n  more = icmp ult nx, n\n  brif more, block1(nx), block2\nblock2:\n";
        }
        src + "  return res\n}\n"
    }

    #[test]
    fn eq_sites_expand_only_in_loops_up_to_a_hard_cap() {
        let count = |m: &Module, pred: &dyn Fn(&InstData) -> bool| {
            let f = m.body(m.decls.func_by_name("many").unwrap()).unwrap();
            f.layout_insts().filter(|&(_, i)| pred(f.inst(i))).count()
        };
        let i32_loads = |d: &InstData| matches!(d, InstData::Load { ty: Type::I32, .. });
        // 16 sites in a loop: every one gets the ladder (its `w4` block loads
        // four `i32` windows).
        let mut m = parse(&eq_sites_module(16, true, false));
        assert!(apply_at(&mut m, crate::OptLevel::O3));
        assert_eq!(count(&m, &i32_loads), 16 * 4);
        // 17 in a loop: none (the cap holds in loops too); one outside a
        // loop: none (no call per turn to save).
        for (n, in_loop) in [(17, true), (1, false)] {
            let mut m = parse(&eq_sites_module(n, in_loop, false));
            assert!(!apply_at(&mut m, crate::OptLevel::O3), "n={n} in_loop={in_loop}");
        }
        // 17 equality sites and one ordering site in a loop: the equality
        // sites stay calls, the ordering site keeps its full short ladder
        // (its own count is 1), as without the equality sites.
        let mut m = parse(&eq_sites_module(17, true, true));
        assert!(apply_at(&mut m, crate::OptLevel::O3));
        assert_eq!(count(&m, &|d| matches!(d, InstData::Call { .. })), 18, "17 capped equality calls plus the ordering fallback");
        assert_eq!(count(&m, &|d| matches!(d, InstData::Unary { op: UnaryOp::Bswap, .. })), 8, "the ordering site keeps its short ladder");
        // An ordering site and an equality site in one block of a loop: both
        // expand (from the end of the block) and the result refines.
        let mut src2 = String::from("decl @memcmp(i64, i64, i64) -> i32 import nounwind\nfunc @two(i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 16 align 1\n  ss1 = slot 16 align 1\nblock0(x: i64, y: i64, n: i64, k: i64):\n  a = stack_addr ss0\n  b = stack_addr ss1\n  store x, a\n  store x, a+8\n  store y, b\n  store x, b+8\n  z = iconst.i32 0\n  c0 = iconst.i64 0\n  jump block1(c0)\nblock1(it: i64):\n");
        src2 += "  r0 = call @memcmp(a, b, n)\n  e0 = icmp ne r0, z\n  len = umin n, k\n  o = call @memcmp(a, b, len)\n  ow = sext.i64 o\n  ew = uext.i64 e0\n  res = iadd ew, ow\n";
        src2 += "  i1 = iconst.i64 1\n  nx = iadd it, i1\n  more = icmp ult nx, i1\n  brif more, block1(nx), block2\nblock2:\n  return res\n}\n";
        let orig = parse(&src2);
        let mut opt = orig.clone();
        assert!(apply_at(&mut opt, crate::OptLevel::O3));
        let (oid, nid) = (orig.decls.func_by_name("two").unwrap(), opt.decls.func_by_name("two").unwrap());
        let f = opt.body(nid).unwrap();
        let n32 = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::I32, .. })).count();
        assert_eq!(n32, 4, "the equality site expands (its `w4` windows)");
        for (x, y) in [(0u64, 0u64), (1, 0), (0x8000_0000_0000_0000, 0), (0x00ff, 0x01ff)] {
            for (n, k) in [(0u64, 0u64), (3, 3), (8, 16), (16, 9), (16, 16)] {
                let args = [Val::u64(x), Val::u64(y), Val::u64(n), Val::u64(k)];
                let before = run_outcome(&orig, oid, &args, 1_000_000);
                let after = run_outcome(&opt, nid, &args, 1_000_000);
                assert!(after.result.is_ok());
                check_refines(&before, &after).unwrap_or_else(|e| panic!("x={x:#x} y={y:#x} n={n} k={k}: {e}"));
            }
        }
    }

    const KEYS: [&[u8]; 6] = [b"pods", b"", b"default-ns", b"0123456789abcdef", b"a-name-of-twenty-chr", b"get"];

    /// One slice (three words and a length, as arguments) against a table of
    /// [`KEYS`]: `count` counts the equal ones (as `if k == key { n += 1 }`
    /// is after if-conversion), `find` returns the index of the first. The
    /// length given to `memcmp` is the table's; the check before the call
    /// ties it to the argument.
    fn search_module() -> String {
        let mut setup = String::from("  t = stack_addr ss0\n  tab = stack_addr ss1\n  store t0, t\n  store t1, t+8\n  store t2, t+16\n");
        let mut slots = String::from("  ss0 = slot 24 align 8\n  ss1 = slot 96 align 8\n");
        for (j, k) in KEYS.iter().enumerate() {
            slots += &format!("  ss{} = slot 24 align 8\n", j + 2);
            setup += &format!("  p{j} = stack_addr ss{}\n", j + 2);
            let mut bytes = [0u8; 24];
            bytes[..k.len()].copy_from_slice(k);
            for w in 0..3 {
                let imm = i64::from_le_bytes(bytes[8 * w..8 * w + 8].try_into().unwrap());
                setup += &format!("  c{j}x{w} = iconst.i64 {imm}\n  store c{j}x{w}, p{j}+{}\n", 8 * w);
            }
            setup += &format!("  l{j} = iconst.i64 {}\n  store p{j}, tab+{}\n  store l{j}, tab+{}\n", k.len(), 16 * j, 16 * j + 8);
        }
        let head = |name: &str| {
            format!(
                "func @{name}(i64, i64, i64, i64) -> i64 export {{\n{slots}block0(t0: i64, t1: i64, t2: i64, tlen: i64):\n{setup}  zero = iconst.i64 0\n  one = iconst.i64 1\n  step = iconst.i64 16\n  num = iconst.i64 {}\n  jump block1(zero, zero, tab)\nblock1(i: i64, n: i64, at: i64):\n  more = icmp ult i, num\n  brif more, block2, block5\nblock2:\n  i1 = iadd i, one\n  next = iadd at, step\n  q = load.i64 at\n  len = load.i64 at+8\n  same = icmp eq tlen, len\n  brif same, block3, block1(i1, n, next)\nblock3:\n  raw = call @memcmp(q, t, len)\n",
                KEYS.len()
            )
        };
        let mut m = String::from("decl @memcmp(i64, i64, i64) -> i32 import nounwind\n");
        m += &head("count");
        m += "  inc = select raw, zero, one\n  n1 = iadd n, inc\n  jump block1(i1, n1, next)\nblock5:\n  return n\n}\n";
        m += &head("find");
        m += "  brif raw, block1(i1, n, next), block4\nblock4:\n  return i\nblock5:\n  none = iconst.i64 -1\n  return none\n}\n";
        m
    }

    /// The side of [`SearchLoops::fixed_side`] that is transformed.
    #[test]
    fn eq_ladder_expands_a_search_for_one_slice() {
        let orig = parse(&search_module());
        let mut opt = orig.clone();
        assert!(apply_at(&mut opt, crate::OptLevel::O3));
        for name in ["count", "find"] {
            let (oid, nid) = (orig.decls.func_by_name(name).unwrap(), opt.decls.func_by_name(name).unwrap());
            let f = opt.body(nid).unwrap();
            let i32_loads = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::I32, .. })).count();
            assert_eq!(i32_loads, 4, "{name}: the ladder's `w4` windows");
            let mut hits = 0;
            for k in KEYS {
                let mut cases = vec![k.to_vec(), [k, b"x"].concat()];
                for j in 0..k.len() {
                    let mut other = k.to_vec();
                    other[j] ^= 0x80;
                    cases.push(other);
                    cases.push(k[..j].to_vec());
                }
                for c in cases {
                    let mut bytes = [0u8; 24];
                    bytes[..c.len()].copy_from_slice(&c);
                    let w = |n: usize| Val::u64(u64::from_le_bytes(bytes[8 * n..8 * n + 8].try_into().unwrap()));
                    let args = [w(0), w(1), w(2), Val::u64(c.len() as u64)];
                    let before = run_outcome(&orig, oid, &args, 1_000_000);
                    let after = run_outcome(&opt, nid, &args, 1_000_000);
                    assert!(after.result.is_ok(), "{name} {c:?} trapped: {:?}", after.result);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{name} {c:?}: {e}"));
                    hits += usize::from(KEYS.contains(&c.as_slice()));
                }
            }
            assert!(hits >= KEYS.len(), "{name}: some searches succeed");
        }
    }

    /// `no_builtins` ([`ModuleDecls::no_builtins`]): the same searches keep
    /// their calls.
    #[test]
    fn eq_ladder_stays_out_of_no_builtins_crates() {
        let src = search_module();
        assert!(apply_at(&mut parse(&src), crate::OptLevel::O3));
        let mut m = parse(&format!("no_builtins\n{src}"));
        assert!(m.decls.no_builtins);
        let before = module_to_string(&m);
        assert!(!apply_at(&mut m, crate::OptLevel::O3));
        assert_eq!(module_to_string(&m), before);
    }

    /// The side of [`SearchLoops::fixed_side`] that keeps the call: nothing
    /// changes.
    #[test]
    fn eq_ladder_leaves_element_by_element_compares_alone() {
        // `x[i] == y[i]` over two tables of slices; `fixed` makes one side
        // the same slice on every turn, `len` names the length `memcmp` gets,
        // `sides` orders the targets of the length check.
        let module = |py: &str, ny: &str, sides: &str| {
            format!(
                "decl @memcmp(i64, i64, i64) -> i32 import nounwind\nfunc @all_eq(i64, i64, i64, i64, i64) -> i64 export {{\nblock0(x: i64, y: i64, num: i64, kp: i64, kn: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero)\nblock1(i: i64):\n  more = icmp ult i, num\n  brif more, block2, block6\nblock2:\n  four = iconst.i64 4\n  o = ishl i, four\n  ax = iadd x, o\n  ay = iadd y, o\n  px = load.i64 ax\n  nx = load.i64 ax+8\n  py = load.i64 ay\n  ny = load.i64 ay+8\n  same = icmp eq nx, {ny}\n  brif same, {sides}\nblock3:\n  raw = call @memcmp(px, {py}, nx)\n  brif raw, block5, block4\nblock4:\n  i1 = iadd i, one\n  jump block1(i1)\nblock5:\n  return zero\nblock6:\n  return one\n}}\n"
            )
        };
        let expands = |src: &str| {
            let orig = parse(src);
            let mut m = orig.clone();
            let did = apply_at(&mut m, crate::OptLevel::O3);
            let id = orig.decls.func_by_name("all_eq").unwrap();
            let same = function_to_string(m.body(id).unwrap(), Some(&m.decls)) == function_to_string(orig.body(id).unwrap(), Some(&orig.decls));
            assert_eq!(did, !same);
            did
        };
        let eq = "block3, block5";
        assert!(!expands(&module("py", "ny", eq)), "both slices change");
        assert!(!expands(&module("py", "kn", eq)), "only the length is the same");
        assert!(!expands(&module("kp", "ny", eq)), "only the pointer is the same");
        assert!(!expands(&module("kp", "kn", "block5, block3")), "the unequal side says nothing about the length");
        // The same loop with one fixed slice is a search.
        let search = module("kp", "kn", eq);
        assert!(expands(&search));
        // Not with another call on every turn (the loop has no call-free turn
        // to win), unless that call is in a cold block.
        let decl = "func @all_eq(";
        let with_call = |body: &str| {
            let src = search.replacen(decl, &format!("decl @work(i64) -> i64 import nounwind\n{decl}"), 1);
            let out = src.replacen("block4:\n", body, 1);
            assert_ne!(out, src);
            out
        };
        assert!(!expands(&with_call("block4:\n  w = call @work(i)\n")), "a call on every turn");
        let rare = "block4:\n  odd = icmp eq px, i\n  brif odd, block7, block8\nblock7: cold\n  w = call @work(i)\n  jump block8\nblock8:\n";
        assert!(expands(&with_call(rare)), "a call in a cold block");
        assert!(!expands(&with_call(&rare.replace(" cold", ""))), "the same call in a warm block");
    }

    /// The filter of [`SearchLoops`] only takes sites away: a function over
    /// the cap stays as it is, also when few of its sites are searches.
    #[test]
    fn eq_cap_counts_every_loop_site_not_only_the_searches() {
        let module = |others: usize| {
            let mut src = String::from("decl @memcmp(i64, i64, i64) -> i32 import nounwind\nfunc @f(i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, n: i64):\n  z = iconst.i32 0\n  one = iconst.i64 1\n  jump block1(a, one)\nblock1(p: i64, x0: i64):\n");
            for j in 0..others {
                src += &format!("  r{j} = call @memcmp(p, p, n)\n  e{j} = icmp eq r{j}, z\n  w{j} = uext.i64 e{j}\n  x{} = iadd x{j}, w{j}\n", j + 1);
            }
            src += &format!("  p1 = iadd p, one\n  m1 = icmp ult p1, b\n  brif m1, block1(p1, x{others}), block2(a, x{others})\nblock2(q: i64, y: i64):\n  s = call @memcmp(q, b, n)\n  se = icmp eq s, z\n  sw = uext.i64 se\n  y1 = iadd y, sw\n  q1 = iadd q, one\n  m2 = icmp ult q1, b\n  brif m2, block2(q1, y1), block3\nblock3:\n  return y1\n}}\n");
            src
        };
        for (others, expands) in [(EQ_SITES_MAX - 1, true), (EQ_SITES_MAX, false)] {
            assert_eq!(apply_at(&mut parse(&module(others)), crate::OptLevel::O3), expands, "one search and {others} other compares");
        }
    }
}
